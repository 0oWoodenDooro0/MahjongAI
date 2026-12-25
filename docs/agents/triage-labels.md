# Triage Labels

The workflow skills (`$triage`, `$to-spec`, `$to-tickets`) speak in terms of five canonical state roles. This file maps those roles to the actual label strings used in this repo's issue tracker.

| Canonical role    | Label in our tracker | Meaning                                  |
| ----------------- | -------------------- | ---------------------------------------- |
| `needs-triage`    | `needs-triage`       | Maintainer needs to evaluate this issue  |
| `needs-info`      | `needs-info`         | Waiting on reporter for more information |
| `ready-for-agent` | `ready-for-agent`    | Fully specified, ready for an agent      |
| `ready-for-human` | `ready-for-human`    | Requires human implementation            |
| `wontfix`         | `wontfix`            | Will not be actioned                     |

`$triage` also uses two category labels (`bug`, `enhancement`). `$to-spec` and `$to-tickets` apply the `ready-for-agent` label automatically when publishing.

When a skill mentions a role (e.g. "apply the `ready-for-agent` triage label"), use the corresponding label string from the **Label in our tracker** column. Edit that column to match whatever vocabulary this repo actually uses.
