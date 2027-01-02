"""Google Colab CLI (``google-colab-cli``) GPU training launcher for MahjongAI.

Provisions a Colab runtime with automatic GPU downgrade (default ``L4 -> T4``),
uploads the local repository source archive, runs ``agent.train_pipeline`` on
the remote GPU, downloads the trained ``discard_model.keras``, and stops the
remote VM on exit.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime
import hashlib
import math
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile

from agent.agent import (
    EPISODES_FILENAME,
    LAST_CHECKPOINT_FILENAME,
    MASKS_FILENAME,
    TRAINING_STATE_FILENAME,
)
from agent.train_pipeline import (
    add_shared_training_args,
    validate_shared_training_args,
)

DEFAULT_GPU = "L4"
SUPPORTED_ACCELERATORS = ("H100", "A100", "L4", "G4", "T4", "CPU")
GPU_DOWNGRADE_LADDER = ("H100", "A100", "L4", "T4")
UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024
UPLOAD_CHUNK_MAX_ATTEMPTS = 3
_REMOTE_UPLOAD_PARTS_DIR = "/content/output/.upload_parts"
_RESCUE_ARTIFACT_FILENAMES = (
    TRAINING_STATE_FILENAME,
    LAST_CHECKPOINT_FILENAME,
    "discard_model.keras",
    "discard_data.npy",
    "discard_labels.npy",
    MASKS_FILENAME,
    EPISODES_FILENAME,
)

_AUTH_ERROR_PATTERN = re.compile(
    r"\b(?:http\s+40[13]|status(?:\s+code)?\s*[:=]?\s*40[13]|"
    r"unauthorized|forbidden|authentication|credentials|oauth|invalid_grant)\b",
    re.IGNORECASE,
)
_NOT_FOUND_PATTERN = re.compile(r"\b(?:404|not found|no such file)\b", re.IGNORECASE)

_REMOTE_SETUP_SCRIPT = """\
import importlib.util
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
from pathlib import Path

repo_dir = Path("/content/MahjongAI")
if repo_dir.exists():
    shutil.rmtree(repo_dir)
repo_dir.mkdir(parents=True, exist_ok=True)
Path("/content/output/.upload_parts").mkdir(parents=True, exist_ok=True)

with tarfile.open("/content/mahjongai.tar.gz", "r:gz") as tar:
    if sys.version_info >= (3, 12):
        tar.extractall(repo_dir, filter="data")
    else:
        tar.extractall(repo_dir)

def run(cmd, cwd=None):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)

pyproject_bytes = (repo_dir / "pyproject.toml").read_bytes()
project = tomllib.loads(pyproject_bytes.decode("utf-8"))["project"]

def _parse_dependency(spec):
    match = re.match(r"^[A-Za-z0-9_.-]+", spec.strip())
    if match is None:
        raise ValueError(f"Could not parse package name from dependency spec: {spec!r}")
    return match.group(0).lower().replace("-", "_"), spec

core_deps = [_parse_dependency(spec) for spec in project.get("dependencies", [])]
ml_deps = [
    _parse_dependency(spec)
    for spec in project.get("optional-dependencies", {}).get("ml", [])
]

if core_deps and any(importlib.util.find_spec(pkg) is None for pkg, _ in core_deps):
    install_core = [
        spec for pkg, spec in core_deps
        if pkg != "numpy" or importlib.util.find_spec(pkg) is None
    ]
    if install_core:
        run([sys.executable, "-m", "pip", "install", "-q", *install_core])
if ml_deps and any(importlib.util.find_spec(pkg) is None for pkg, _ in ml_deps):
    run([sys.executable, "-m", "pip", "install", "-q", *(spec for _, spec in ml_deps)])
run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(repo_dir)])

# Check environment in a subprocess so the parent kernel never initializes CUDA memory.
check_code = "; ".join(
    [
        "import agent, env.mahjong_v0, keras, mahjong, tensorflow as tf",
        "print(f'[colab-vm] MahjongAI ready (obs={env.mahjong_v0.OBSERVATION_SHAPE})')",
        "gpus = tf.config.list_physical_devices('GPU')",
        "print(f'[colab-vm] TensorFlow={tf.__version__}, Keras={keras.__version__}, GPUs={gpus}')",
    ]
)
run([sys.executable, "-c", check_code], cwd=repo_dir)
"""

_REMOTE_REASSEMBLE_SCRIPT = """\
import hashlib
import os
from pathlib import Path

parts_dir = Path(os.environ["MAHJONG_PARTS_DIR"])
part_prefix = os.environ["MAHJONG_PART_PREFIX"]
part_count = int(os.environ["MAHJONG_PART_COUNT"])
target_path = Path(os.environ["MAHJONG_TARGET_PATH"])
expected_sha256 = os.environ["MAHJONG_EXPECTED_SHA256"]

target_path.parent.mkdir(parents=True, exist_ok=True)
tmp_target = target_path.with_name(f".{target_path.name}.reassemble")
hasher = hashlib.sha256()
part_paths = [parts_dir / f"{part_prefix}{idx:04d}" for idx in range(part_count)]

try:
    with tmp_target.open("wb") as out_fh:
        for part_path in part_paths:
            with part_path.open("rb") as part_fh:
                while True:
                    block = part_fh.read(1024 * 1024)
                    if not block:
                        break
                    hasher.update(block)
                    out_fh.write(block)
    actual_sha256 = hasher.hexdigest()
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"Checksum mismatch reassembling {target_path.name}: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )
    tmp_target.replace(target_path)
except Exception:
    tmp_target.unlink(missing_ok=True)
    raise
finally:
    for part_path in part_paths:
        part_path.unlink(missing_ok=True)

print(f"[colab-vm] Reassembled {target_path} ({target_path.stat().st_size} bytes, sha256 ok)", flush=True)
"""

_REMOTE_TRAIN_SCRIPT = """\
import os
import subprocess
import sys

cmd = [
    sys.executable,
    "-u",
    "-m",
    "agent.train_pipeline",
    "--output-dir",
    "/content/output",
    "--agent",
    os.environ["MAHJONG_AGENT"],
    "--episodes",
    os.environ["MAHJONG_EPISODES"],
    "--epochs",
    os.environ["MAHJONG_EPOCHS"],
    "--batch-size",
    os.environ["MAHJONG_BATCH_SIZE"],
    "--lr",
    os.environ["MAHJONG_LR"],
    "--eval-episodes",
    os.environ["MAHJONG_EVAL_EPISODES"],
    "--seed",
    os.environ["MAHJONG_SEED"],
]
if os.environ.get("MAHJONG_MIXED_PRECISION") == "1":
    cmd.append("--mixed-precision")
if os.environ.get("MAHJONG_REUSE_DATA") == "1":
    cmd.append("--reuse-data")
if os.environ.get("MAHJONG_RESUME") == "1":
    cmd.append("--resume")

print("$", " ".join(cmd), flush=True)
env = {**os.environ, "PYTHONUNBUFFERED": "1"}
proc = subprocess.Popen(
    cmd,
    cwd="/content/MahjongAI",
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise SystemExit(rc)
"""


def _normalize_accelerator(name: str) -> str:
    normalized = name.strip().upper()
    if normalized not in SUPPORTED_ACCELERATORS:
        raise ValueError(
            f"Unsupported accelerator {name!r}. Expected one of {', '.join(SUPPORTED_ACCELERATORS)}."
        )
    return normalized


def resolve_gpu_chain(
    gpu: str = DEFAULT_GPU,
    *,
    allow_fallback: bool = True,
    custom_fallbacks: Sequence[str] | None = None,
) -> list[str]:
    """Build the ordered accelerator preference chain for Colab provisioning."""
    primary = _normalize_accelerator(gpu)

    if custom_fallbacks is not None:
        chain = [primary]
        for candidate in custom_fallbacks:
            normalized = _normalize_accelerator(candidate)
            if normalized not in chain:
                chain.append(normalized)
        return chain

    if not allow_fallback or primary == "CPU":
        return [primary]

    if primary in GPU_DOWNGRADE_LADDER:
        start = GPU_DOWNGRADE_LADDER.index(primary)
        return list(GPU_DOWNGRADE_LADDER[start:])

    # Non-ladder GPU (e.g. G4) downgrades to T4.
    return [primary, "T4"]


def _is_auth_failure(output: str) -> bool:
    return _AUTH_ERROR_PATTERN.search(output) is not None


def provision_session(
    *,
    colab_prefix: Sequence[str],
    session: str,
    gpu_chain: Sequence[str],
) -> str:
    """Provision a Colab session, downgrading through ``gpu_chain`` on allocation failures."""
    if not gpu_chain:
        raise ValueError("gpu_chain must contain at least one accelerator")

    attempts: list[str] = []
    for idx, accelerator in enumerate(gpu_chain):
        cmd = [*colab_prefix, "new", "-s", session]
        if accelerator != "CPU":
            cmd.extend(["--gpu", accelerator])
        print(
            f"[train-colab] Provisioning Colab session '{session}' (accelerator: {accelerator})...",
            flush=True,
        )
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.stdout:
            print(result.stdout, end="", flush=True)
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr, flush=True)

        if result.returncode == 0:
            print(f"[train-colab] Allocated Colab session '{session}' on {accelerator}.", flush=True)
            return accelerator

        combined = f"{result.stdout}\n{result.stderr}".strip()
        attempts.append(f"{accelerator}: {combined or f'exit code {result.returncode}'}")
        if _is_auth_failure(combined):
            raise RuntimeError(
                f"Colab authentication failed while allocating {accelerator}: {combined}"
            )
        if idx + 1 < len(gpu_chain):
            next_accel = gpu_chain[idx + 1]
            print(
                f"[train-colab] Failed to allocate {accelerator}; downgrading to {next_accel}...",
                file=sys.stderr,
                flush=True,
            )

    summary = "; ".join(attempts)
    raise RuntimeError(
        f"Failed to provision Colab session '{session}' across accelerators "
        f"{', '.join(gpu_chain)}: {summary}"
    )


def _find_repo_root() -> Path:
    root = Path(__file__).resolve().parent.parent
    required = ("pyproject.toml", "mahjong", "env", "agent")
    if all((root / item).exists() for item in required):
        return root
    cwd = Path.cwd()
    if all((cwd / item).exists() for item in required):
        return cwd
    raise FileNotFoundError(
        "Could not locate MahjongAI repository root (expected pyproject.toml, mahjong/, env/, agent/)."
    )


def _package_repo(repo_root: Path, tarball_path: Path) -> None:
    def _filter(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(tarinfo.name).parts
        if "__pycache__" in parts or tarinfo.name.endswith(".pyc"):
            return None
        return tarinfo

    include_items = ["pyproject.toml", "README.md", "mahjong", "env", "agent"]
    if (repo_root / "scripts" / "train.py").exists():
        include_items.append("scripts/train.py")

    with tarfile.open(tarball_path, "w:gz") as tar:
        for rel in include_items:
            src = repo_root / rel
            if src.exists():
                tar.add(src, arcname=rel, filter=_filter)


def _run_checked(cmd: Sequence[str], *, input_text: str | None = None, step_label: str) -> None:
    result = subprocess.run(cmd, input=input_text, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"{step_label} failed with exit code {result.returncode}")


def _upload_file(
    *,
    colab_prefix: Sequence[str],
    session: str,
    local_path: Path,
    remote_path: str,
    chunk_size: int = UPLOAD_CHUNK_BYTES,
    max_attempts: int = UPLOAD_CHUNK_MAX_ATTEMPTS,
) -> None:
    """Upload a local file to Colab, chunking large files to avoid single-PUT write timeouts."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    if max_attempts <= 0:
        raise ValueError(f"max_attempts must be > 0, got {max_attempts}")
    total_bytes = local_path.stat().st_size
    if total_bytes <= chunk_size:
        print(f"[train-colab] Uploading {local_path} -> {remote_path}...", flush=True)
        _run_checked(
            [*colab_prefix, "upload", "-s", session, str(local_path), remote_path],
            step_label=f"Upload {local_path.name}",
        )
        return

    total_chunks = math.ceil(total_bytes / chunk_size)
    total_mib = total_bytes / (1024 * 1024)
    part_prefix = f"{local_path.name}.part."
    print(
        f"[train-colab] Uploading {local_path} -> {remote_path} "
        f"in {total_chunks} chunks ({total_mib:.1f} MiB)...",
        flush=True,
    )

    hasher = hashlib.sha256()
    uploaded_bytes = 0
    with tempfile.TemporaryDirectory() as chunk_tmp_dir:
        chunk_file = Path(chunk_tmp_dir) / "chunk.bin"
        with local_path.open("rb") as src_fh:
            for idx in range(total_chunks):
                chunk_data = src_fh.read(chunk_size)
                hasher.update(chunk_data)
                chunk_file.write_bytes(chunk_data)
                remote_part = f"{_REMOTE_UPLOAD_PARTS_DIR}/{part_prefix}{idx:04d}"

                for attempt in range(1, max_attempts + 1):
                    result = subprocess.run(
                        [*colab_prefix, "upload", "-s", session, str(chunk_file), remote_part],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if result.returncode == 0:
                        break
                    detail = f"{result.stderr}\n{result.stdout}".strip()
                    summary = detail.splitlines()[-1].strip() if detail else f"exit code {result.returncode}"
                    if _is_auth_failure(detail):
                        raise RuntimeError(
                            f"Colab authentication failed while uploading {local_path.name} "
                            f"chunk {idx + 1}/{total_chunks}: {summary}"
                        )
                    if attempt < max_attempts:
                        print(
                            f"[train-colab]   chunk {idx + 1}/{total_chunks} failed "
                            f"(attempt {attempt}/{max_attempts}: {summary}); retrying...",
                            file=sys.stderr,
                            flush=True,
                        )
                    else:
                        raise RuntimeError(
                            f"Upload {local_path.name} chunk {idx + 1}/{total_chunks} failed "
                            f"after {max_attempts} attempts: {summary}"
                        )

                uploaded_bytes += len(chunk_data)
                uploaded_mib = uploaded_bytes / (1024 * 1024)
                print(
                    f"[train-colab]   chunk {idx + 1}/{total_chunks} uploaded "
                    f"({uploaded_mib:.1f}/{total_mib:.1f} MiB)",
                    flush=True,
                )

    print(f"[train-colab] Reassembling {remote_path} on Colab VM...", flush=True)
    _run_checked(
        [
            *colab_prefix,
            "exec",
            "-s",
            session,
            "--timeout",
            "0",
            "--env",
            f"MAHJONG_PARTS_DIR={_REMOTE_UPLOAD_PARTS_DIR}",
            "--env",
            f"MAHJONG_PART_PREFIX={part_prefix}",
            "--env",
            f"MAHJONG_PART_COUNT={total_chunks}",
            "--env",
            f"MAHJONG_TARGET_PATH={remote_path}",
            "--env",
            f"MAHJONG_EXPECTED_SHA256={hasher.hexdigest()}",
        ],
        input_text=_REMOTE_REASSEMBLE_SCRIPT,
        step_label=f"Reassemble {local_path.name}",
    )


def _download_atomic(
    *,
    colab_prefix: Sequence[str],
    session: str,
    remote_path: str,
    target_path: Path,
) -> tuple[str, str]:
    """Download a remote Colab file atomically via a .part sibling.

    Returns ``("ok", "")``, ``("not_found", detail)``, or ``("error", detail)``.
    """
    part_path = target_path.with_name(f".{target_path.name}.part")
    try:
        result = subprocess.run(
            [*colab_prefix, "download", "-s", session, remote_path, str(part_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            if not part_path.exists():
                return ("error", f"download exited 0 without writing {part_path}")
            part_path.replace(target_path)
            return ("ok", "")
        part_path.unlink(missing_ok=True)
        detail = f"{result.stderr}\n{result.stdout}".strip()
        if not detail or _NOT_FOUND_PATTERN.search(detail):
            return ("not_found", detail)
        summary = detail.splitlines()[-1].strip()
        return ("error", f"exit code {result.returncode}: {summary}")
    except Exception as exc:
        part_path.unlink(missing_ok=True)
        return ("error", str(exc))


def _rescue_remote_artifacts(
    *,
    colab_prefix: Sequence[str],
    session: str,
    local_out: Path,
) -> list[str]:
    """Best-effort atomic download of saved model/dataset files before VM teardown."""
    local_out.mkdir(parents=True, exist_ok=True)
    rescued: list[str] = []
    print(
        f"[train-colab] Attempting to rescue saved artifacts from /content/output -> {local_out}/...",
        flush=True,
    )
    for filename in _RESCUE_ARTIFACT_FILENAMES:
        remote_path = f"/content/output/{filename}"
        target_path = local_out / filename
        status, detail = _download_atomic(
            colab_prefix=colab_prefix,
            session=session,
            remote_path=remote_path,
            target_path=target_path,
        )
        if status == "ok" and target_path.exists():
            rescued.append(filename)
            print(f"[train-colab] Rescued {remote_path} -> {target_path}", flush=True)
        elif status == "not_found":
            print(
                f"[train-colab] Skipped {filename} (not yet saved on remote VM).",
                flush=True,
            )
        elif status == "error":
            print(
                f"[train-colab] Warning: could not rescue {filename} ({detail})",
                file=sys.stderr,
                flush=True,
            )
    return rescued


def _print_resume_hint(
    *,
    rescued: Sequence[str],
    output_dir: Path,
    seed: int,
    session: str,
    keep_session: bool,
) -> None:
    rescued_set = set(rescued)
    has_data = {"discard_data.npy", "discard_labels.npy"}.issubset(rescued_set)
    has_model = bool({LAST_CHECKPOINT_FILENAME, "discard_model.keras"} & rescued_set)
    if not has_data and not has_model:
        print(
            "[train-colab] No resumable artifacts were saved on the remote VM before interruption.",
            flush=True,
        )
        return

    cmd_parts = [
        "uv run mahjong-train-colab",
        f"--output-dir {shlex.quote(str(output_dir))}",
        f"--seed {seed}",
    ]
    if keep_session:
        cmd_parts.append(f"--attach --session {shlex.quote(session)} --keep-session")
    if has_data:
        cmd_parts.append("--reuse-data")
    if has_model:
        cmd_parts.append("--resume")
    print(f"[train-colab] To continue later, run:\n  {' '.join(cmd_parts)}", flush=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Provision a Google Colab GPU VM via `colab` CLI (with automatic GPU downgrade), "
            "upload the local MahjongAI code, train the discard model, download artifacts, and stop the VM."
        )
    )
    parser.add_argument(
        "--gpu",
        default=DEFAULT_GPU,
        help=(
            f"Preferred accelerator ({', '.join(SUPPORTED_ACCELERATORS)}; default: {DEFAULT_GPU}). "
            "Automatically downgrades along H100 -> A100 -> L4 -> T4 if unavailable unless --no-gpu-fallback is set."
        ),
    )
    parser.add_argument(
        "--gpu-fallbacks",
        default=None,
        help="Optional comma-separated fallback accelerators to try after --gpu (e.g. 'T4,CPU').",
    )
    parser.add_argument(
        "--no-gpu-fallback",
        action="store_true",
        help="Fail immediately if --gpu cannot be allocated instead of downgrading.",
    )
    parser.add_argument(
        "--session",
        default=None,
        help="Colab session name (default: mahjong-train-<timestamp>).",
    )
    parser.add_argument(
        "--attach",
        action="store_true",
        help=(
            "Attach to an existing running Colab --session instead of provisioning a new VM. "
            "When paired with --reuse-data/--resume, reuses artifacts already in remote /content/output."
        ),
    )
    add_shared_training_args(
        parser,
        output_dir_help="Local directory to save downloaded model/data (default: data).",
    )
    parser.add_argument(
        "--reuse-data",
        action="store_true",
        help=(
            "Reuse existing discard_data.npy, discard_labels.npy, and optional "
            f"{MASKS_FILENAME}/{EPISODES_FILENAME} (uploaded from --output-dir)."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from an existing discard_model.keras checkpoint (uploaded from --output-dir).",
    )
    parser.add_argument(
        "--no-mixed-precision",
        action="store_true",
        help="Disable --mixed-precision on GPU.",
    )
    parser.add_argument(
        "--download-data",
        action="store_true",
        help=(
            "Also download discard_data.npy, discard_labels.npy, and optional "
            f"{MASKS_FILENAME}/{EPISODES_FILENAME} (when present)."
        ),
    )
    parser.add_argument(
        "--keep-session",
        action="store_true",
        help="Keep the Colab VM running after completion.",
    )
    parser.add_argument(
        "--auth",
        choices=("oauth2", "adc"),
        default=None,
        help="Auth strategy passed to `colab --auth`.",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> list[str]:
    if args.attach and not args.session:
        raise ValueError("--attach requires --session <name>")
    validate_shared_training_args(args)

    custom_fallbacks: list[str] | None = None
    if args.gpu_fallbacks is not None:
        custom_fallbacks = [item for item in args.gpu_fallbacks.split(",") if item.strip()]
    return resolve_gpu_chain(
        args.gpu,
        allow_fallback=not args.no_gpu_fallback,
        custom_fallbacks=custom_fallbacks,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    gpu_chain = _validate_args(args)

    if shutil.which("colab") is None:
        raise RuntimeError(
            "'colab' CLI not found on PATH. Install it with: uv tool install google-colab-cli"
        )

    repo_root = _find_repo_root()
    session = args.session or f"mahjong-train-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    local_out = args.output_dir.resolve()

    upload_artifacts: list[tuple[Path, str]] = []
    if not args.attach:
        if args.reuse_data:
            for filename in ("discard_data.npy", "discard_labels.npy"):
                upload_artifacts.append((local_out / filename, f"/content/output/{filename}"))
            for optional_name in (MASKS_FILENAME, EPISODES_FILENAME):
                local_optional = local_out / optional_name
                if local_optional.is_file():
                    upload_artifacts.append((local_optional, f"/content/output/{optional_name}"))
        if args.resume:
            local_last_ckpt = local_out / LAST_CHECKPOINT_FILENAME
            local_best_model = local_out / "discard_model.keras"
            if local_last_ckpt.is_file():
                upload_artifacts.append(
                    (local_last_ckpt, f"/content/output/{LAST_CHECKPOINT_FILENAME}")
                )
            else:
                upload_artifacts.append((local_best_model, "/content/output/discard_model.keras"))
            local_state = local_out / TRAINING_STATE_FILENAME
            if local_state.is_file():
                upload_artifacts.append((local_state, f"/content/output/{TRAINING_STATE_FILENAME}"))
        missing_local = [
            str(local_path) for local_path, _ in upload_artifacts if not local_path.is_file()
        ]
        if missing_local:
            raise FileNotFoundError(
                "Required local artifact(s) not found for --reuse-data/--resume: "
                + ", ".join(missing_local)
            )

    colab_prefix = ["colab"]
    if args.auth is not None:
        colab_prefix.extend(["--auth", args.auth])

    session_active = False
    training_started = False

    def _rescue_if_needed() -> None:
        if session_active and training_started:
            rescued = _rescue_remote_artifacts(
                colab_prefix=colab_prefix,
                session=session,
                local_out=local_out,
            )
            _print_resume_hint(
                rescued=rescued,
                output_dir=args.output_dir,
                seed=args.seed,
                session=session,
                keep_session=args.keep_session,
            )

    def _handle_signal(signum, _frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)

    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tarball = Path(tmp_dir) / "mahjongai.tar.gz"
            print(f"[train-colab] Packaging local repository -> {tarball}", flush=True)
            _package_repo(repo_root, tarball)

            if args.attach:
                print(
                    f"[train-colab] Attaching to existing Colab session '{session}'...",
                    flush=True,
                )
                allocated_accel = "attached"
                session_active = True
            else:
                allocated_accel = provision_session(
                    colab_prefix=colab_prefix,
                    session=session,
                    gpu_chain=gpu_chain,
                )
                session_active = True

            print("[train-colab] Uploading source archive to /content/mahjongai.tar.gz...", flush=True)
            _run_checked(
                [*colab_prefix, "upload", "-s", session, str(tarball), "/content/mahjongai.tar.gz"],
                step_label="Upload source archive",
            )

            print("[train-colab] Extracting code and installing core dependencies on Colab VM...", flush=True)
            _run_checked(
                [*colab_prefix, "exec", "-s", session, "--timeout", "0"],
                input_text=_REMOTE_SETUP_SCRIPT,
                step_label="Remote environment setup",
            )

            for local_path, remote_path in upload_artifacts:
                _upload_file(
                    colab_prefix=colab_prefix,
                    session=session,
                    local_path=local_path,
                    remote_path=remote_path,
                )

            use_mixed_precision = "0" if (args.no_mixed_precision or allocated_accel == "CPU") else "1"
            print(
                f"[train-colab] Running MahjongAI training on Colab ({allocated_accel})...",
                flush=True,
            )
            training_started = True
            _run_checked(
                [
                    *colab_prefix,
                    "exec",
                    "-s",
                    session,
                    "--timeout",
                    "0",
                    "--env",
                    f"MAHJONG_AGENT={args.agent}",
                    "--env",
                    f"MAHJONG_EPISODES={args.episodes}",
                    "--env",
                    f"MAHJONG_EPOCHS={args.epochs}",
                    "--env",
                    f"MAHJONG_BATCH_SIZE={args.batch_size}",
                    "--env",
                    f"MAHJONG_LR={args.lr}",
                    "--env",
                    f"MAHJONG_EVAL_EPISODES={args.eval_episodes}",
                    "--env",
                    f"MAHJONG_SEED={args.seed}",
                    "--env",
                    f"MAHJONG_MIXED_PRECISION={use_mixed_precision}",
                    "--env",
                    f"MAHJONG_REUSE_DATA={'1' if args.reuse_data else '0'}",
                    "--env",
                    f"MAHJONG_RESUME={'1' if args.resume else '0'}",
                ],
                input_text=_REMOTE_TRAIN_SCRIPT,
                step_label="Remote training",
            )
            training_started = False

            local_out.mkdir(parents=True, exist_ok=True)
            for state_filename in (TRAINING_STATE_FILENAME, LAST_CHECKPOINT_FILENAME):
                local_state_file = local_out / state_filename
                dl_status, dl_detail = _download_atomic(
                    colab_prefix=colab_prefix,
                    session=session,
                    remote_path=f"/content/output/{state_filename}",
                    target_path=local_state_file,
                )
                if dl_status == "ok":
                    print(
                        f"[train-colab] Downloaded /content/output/{state_filename} -> {local_state_file}",
                        flush=True,
                    )
                elif dl_status == "error":
                    print(
                        f"[train-colab] Warning: failed to download {state_filename} ({dl_detail})",
                        file=sys.stderr,
                        flush=True,
                    )

            local_model = local_out / "discard_model.keras"
            local_last_ckpt = local_out / LAST_CHECKPOINT_FILENAME
            print(f"[train-colab] Downloading trained model -> {local_model}", flush=True)
            model_status, model_detail = _download_atomic(
                colab_prefix=colab_prefix,
                session=session,
                remote_path="/content/output/discard_model.keras",
                target_path=local_model,
            )
            if model_status == "not_found" and args.resume and local_model.is_file():
                print(
                    "[train-colab] No epoch improved upon previous best; "
                    f"keeping existing local {local_model}.",
                    flush=True,
                )
            elif model_status == "not_found" and args.resume and local_last_ckpt.is_file():
                print(
                    "[train-colab] No epoch improved upon previous best (no remote discard_model.keras); "
                    f"latest checkpoint saved to {local_last_ckpt}.",
                    flush=True,
                )
            elif model_status != "ok":
                raise RuntimeError(
                    f"Download trained model failed ({model_detail or model_status})"
                )

            if args.download_data:
                print(f"[train-colab] Downloading generated dataset -> {local_out}/", flush=True)
                for filename in ("discard_data.npy", "discard_labels.npy"):
                    _run_checked(
                        [
                            *colab_prefix,
                            "download",
                            "-s",
                            session,
                            f"/content/output/{filename}",
                            str(local_out / filename),
                        ],
                        step_label=f"Download {filename}",
                    )
                for optional_name in (MASKS_FILENAME, EPISODES_FILENAME):
                    opt_status, opt_detail = _download_atomic(
                        colab_prefix=colab_prefix,
                        session=session,
                        remote_path=f"/content/output/{optional_name}",
                        target_path=local_out / optional_name,
                    )
                    if opt_status == "not_found":
                        print(
                            f"[train-colab] Skipped {optional_name} "
                            "(not found on remote VM; legacy dataset).",
                            flush=True,
                        )
                    elif opt_status == "error":
                        print(
                            f"[train-colab] Warning: failed to download {optional_name} ({opt_detail})",
                            file=sys.stderr,
                            flush=True,
                        )

            print(f"[train-colab] Done! Trained model saved to: {local_model}", flush=True)
            return 0
    except KeyboardInterrupt:
        print("\n[train-colab] Interrupted by user.", flush=True)
        _rescue_if_needed()
        return 130
    except RuntimeError:
        _rescue_if_needed()
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        if session_active and not args.keep_session:
            print(f"[train-colab] Stopping Colab session '{session}'...", flush=True)
            stop_result = subprocess.run(
                [*colab_prefix, "stop", "-s", session],
                check=False,
            )
            if stop_result.returncode != 0:
                print(
                    f"[train-colab] Warning: failed to stop session '{session}'; "
                    f"run 'colab sessions' / 'colab stop -s {session}'.",
                    file=sys.stderr,
                    flush=True,
                )
        elif session_active:
            print(
                f"[train-colab] Keeping Colab session '{session}' alive (--keep-session). "
                f"Stop it later with: colab stop -s {session}",
                flush=True,
            )


if __name__ == "__main__":
    raise SystemExit(main())
