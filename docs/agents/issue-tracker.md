# Issue tracker: GitHub

Issues and specs for this repo live as GitHub issues.

- **Tracker key format**: `#<number>`
- **Default PR base branch**: `main`
- **Tool preference**: Prefer T3 Code native issue/PR tools (`read_issue`, `link_issue`, `pull_request_*`) when available; use the `gh` CLI for tracker operations they don't cover (creating/editing/labeling issues, sub-issues, blocking edges).

## Conventions

- **Create an issue**: `gh issue create --title "..." --body "..."`. Use a heredoc for multi-line bodies.
- **Read an issue**: `gh issue view <number> --json number,title,body,labels,comments`.
- **List issues**: `gh issue list --state open --json number,title,body,labels,comments --jq '[.[] | {number, title, body, labels: [.labels[].name], comments: [.comments[].body]}]'` with appropriate `--label` and `--state` filters.
- **Comment on an issue**: `gh issue comment <number> --body "..."`
- **Apply / remove labels**: `gh issue edit <number> --add-label "..."` / `--remove-label "..."`
- **Close**: `gh issue close <number> --comment "..."`

Infer the repo from `git remote -v`; `gh` does this automatically when run inside a clone.

## Blocking edges & sub-issues

Used by `$to-tickets` and `$implement-spec` to build and walk the ticket task graph:

- **Sub-issue of a parent**: `gh issue create --parent <parent> ...`, or `gh issue edit <parent> --add-sub-issue <child>` afterwards (`gh` 2.94+). Older `gh`: `gh api --method POST repos/<owner>/<repo>/issues/<parent>/sub_issues -F sub_issue_id=<child-db-id>` (numeric database id). Without sub-issues, put `Part of #<parent>` at the top of the child body.
- **Blocking edge (native)**: `gh api --method POST repos/<owner>/<repo>/issues/<child>/dependencies/blocked_by -F issue_id=<blocker-db-id>`, where `<blocker-db-id>` is the blocker's numeric **database id** (`gh api repos/<owner>/<repo>/issues/<n> --jq .id`, _not_ `#number` or `node_id`). GitHub reports `issue_dependencies_summary.blocked_by` (open blockers count). Where native dependencies aren't available, fall back to a `Blocked by: #<n>, #<n>` line in the child body.
- **Frontier check**: a ticket is unblocked when `issue_dependencies_summary.blocked_by == 0` (or every issue in its `Blocked by` line is closed).

## Pull requests as a triage surface

**PRs as a request surface: no.** _(Set to `yes` if this repo treats external PRs as feature requests; `$triage` reads this flag.)_

When set to `yes`, PRs run through the same labels and states as issues, using the `gh pr` equivalents:

- **Read a PR**: `gh pr view <number> --json number,title,body,labels,comments` and `gh pr diff <number>` for the diff.
- **List external PRs for triage**: `gh api --paginate 'repos/{owner}/{repo}/pulls?state=open' --jq '.[] | select(.author_association | IN("OWNER","MEMBER","COLLABORATOR") | not) | {number, title, author: .user.login, author_association, labels: [.labels[].name]}'`.
- **Comment / label / close**: `gh pr comment`, `gh pr edit --add-label`/`--remove-label`, `gh pr close`.

GitHub shares one number space across issues and PRs, so a bare `#42` may be either: resolve with `gh pr view 42 --json number,title,body` and fall back to `gh issue view 42 --json number,title,body,comments`.

## When a skill says "publish to the issue tracker"

Create a GitHub issue.

## When a skill says "fetch the relevant ticket"

Read it via `read_issue` (if available) or **Read an issue** above.
