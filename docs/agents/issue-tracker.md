# Issue Tracker: GitHub

- **Tracker key format**: `#<number>`
- **Default PR base branch**: `main`
- **PRs as a request surface**: `no` (`$triage` reads this flag; do not triage external PRs as feature requests).
- **Tool preference**: Prefer T3 Code native issue/PR tools (`read_issue`, `link_issue`, `pull_request_*`) when available; fall back to `gh` CLI for creating/editing/labeling issues, sub-issues, and blocking edges.

## GitHub API Quirks (Sub-Issues & Dependencies)

Used by `$to-tickets` and `$implement-spec`:

- **Sub-issue**: `gh issue create --parent <parent> ...` or `gh issue edit <parent> --add-sub-issue <child>` (`gh` 2.94+). Fallback API: `POST repos/<owner>/<repo>/issues/<parent>/sub_issues -F sub_issue_id=<child-db-id>`, or `Part of #<parent>` at top of body.
- **Blocking edge**: `POST repos/<owner>/<repo>/issues/<child>/dependencies/blocked_by -F issue_id=<blocker-db-id>`. Pass the blocker's numeric **database id** (`gh api repos/<owner>/<repo>/issues/<n> --jq .id`), not `#number` or `node_id`. Frontier check: unblocked when `issue_dependencies_summary.blocked_by == 0` (or every issue in a fallback `Blocked by: #<n>` line is closed).
- **Shared number space**: A bare `#<n>` may be an issue or PR; check `gh pr view <n> --json number,title,body` and fall back to `gh issue view <n> --json number,title,body,comments`.
