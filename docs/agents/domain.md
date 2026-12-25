# Domain Docs

Single-context repo layout: `GLOSSARY.md` at repo root and ADRs under `docs/adr/`.

- If `GLOSSARY.md` or `docs/adr/` do not exist yet, proceed silently without creating them upfront; `$domain-modeling` creates them lazily when terms or decisions are resolved.
- When `GLOSSARY.md` exists, use its canonical vocabulary in proposals, issue titles, and tests; note missing concepts for `$domain-modeling`.
- If a change contradicts an existing ADR, surface it explicitly (`Contradicts ADR-XXXX (...)`) before altering the decision.
