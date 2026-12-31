# map/effects/CONTEXT.md

Change-impact index: pick the row, open exactly the cards listed,
in order. Do not open other cards. Facts live in the cards, not here.

## Change → cards to open

| Change | Open, in order |
|---|---|
| Admission, `cwnd`, KV pressure, slot files, queue reasons | [../objects/task-gate-aimd.md](../objects/task-gate-aimd.md), then [../processes/dispatch-http-wait.md](../processes/dispatch-http-wait.md) |
| Same-`session_id` queueing or cancel while waiting | [../objects/session-lease.md](../objects/session-lease.md), then [../processes/dispatch-http-wait.md](../processes/dispatch-http-wait.md) |
| Profile fields, discovery, `max_slots` / health, `switch_profile` | [../objects/engine-profile.md](../objects/engine-profile.md), then [../processes/profile-switch.md](../processes/profile-switch.md) |
| Background jobs, timeout promotion, `<background-job-completed>` | [../objects/job-registry.md](../objects/job-registry.md), then [../objects/tool-sandbox.md](../objects/tool-sandbox.md) |
| Prompt bytes, tool descriptions, dispatch protocol, `castor contracts` | [../objects/contracts.md](../objects/contracts.md), then the owning object card |
| `AccessClass::ReadOnly` paths, read-only bash scheduling, sandbox refusals, AST gate, Code Mode proxies | [../objects/tool-sandbox.md](../objects/tool-sandbox.md), then [../objects/contracts.md](../objects/contracts.md) |
| Wait endpoint, status port, MCP reload after a binary swap | [../processes/live-swap.md](../processes/live-swap.md), then [../processes/dispatch-http-wait.md](../processes/dispatch-http-wait.md) |

## External referrers

These live outside this repo and are not cards; they read the
facts above, so a change that alters them must be re-checked
against the owning card:

- `~/.castor/config.json` — runtime config file (precedence:
  env > file > defaults; see [../objects/engine-profile.md](../objects/engine-profile.md)).
- `../usecastor.github.io/scripts/sync-ledger.mjs` — external
  ledger sync that refers to this repo from outside it.
- `D:\LLM\launchers\` — host launcher scripts outside the
  sandbox; they are not part of the live tree and have no card.

## Rule

If a change matches no row, it has no verified card yet — derive
it from `src/...` first, then add the card; do not guess from
this index.
