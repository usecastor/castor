# map/AGENTS.md

L0 catalog for the Part 2 system map. Start here, then open exactly one
card; do not read the whole map. Invariants live in
[../AGENTS.md](../AGENTS.md); crate-level facts live in
[../CONTEXT.md](../CONTEXT.md). How to walk the map (universes, order,
ghost rule) lives in [CONTEXT.md](CONTEXT.md).

## Catalog

### Objects (`map/objects/`)

| Card | What it pins |
|---|---|
| [task-gate-aimd.md](objects/task-gate-aimd.md) | `TaskGate` slot files plus persisted AIMD `cwnd` in `tasks/aimd.json` |
| [session-lease.md](objects/session-lease.md) | One active task per `session_id` via `Locks::acquire` |
| [engine-profile.md](objects/engine-profile.md) | `EngineProfileConfig` data plus generic `/health`/`/props` slot/health discovery |
| [job-registry.md](objects/job-registry.md) | Per-session background jobs and proactive `<background-job-completed>` delivery |
| [contracts.md](objects/contracts.md) | Canonical Cloud/Local LLM contract registry and `castor contracts --check` drift gate |
| [tool-sandbox.md](objects/tool-sandbox.md) | Shared sandbox policy, `AccessClass` path classification, and the scheduler's read-only bash classifier |

### Processes (`map/processes/`)

| Card | What it pins |
|---|---|
| [dispatch-http-wait.md](processes/dispatch-http-wait.md) | `castor_coworker` dispatch → `SessionLease` → `TaskGate(AIMD)` → `/tasks/wait` |
| [profile-switch.md](processes/profile-switch.md) | `castor_server` / `castor server profile` → stop → `activate_profile` → start → health |
| [live-swap.md](processes/live-swap.md) | `scripts/dev_swap_binary.ps1`, Cargo hardlink renames, `18021` status-server refresh, MCP reload boundary |

### Change-impact index

- [effects/CONTEXT.md](effects/CONTEXT.md) — map a common change to the
  exact cards to open, including external referrers.

## Name collisions

Same or similar names, different owners. Never merge them:

| Name | Live owner | Not this |
|---|---|---|
| `EngineProfileConfig` | `src/config.rs:195` — persisted profile data | `EngineProfile` at `src/engine/backend.rs:247` — discovered runtime profile |
| `TaskGate` / `SlotGuard` | `src/task/semaphore.rs:82`, `src/task/semaphore.rs:391` — slot files | `SessionLease` at `src/task/session_lease.rs:29` — lockfile per `session_id` |
| `SessionLease` | `src/task/session_lease.rs:29` | `Locks` at `src/state/mod.rs:172` — generic lockfile primitive it reuses |
| `BackgroundJobRegistry` | `src/tools/shell/jobs.rs:320` — per-session job state | `process::execute` at `src/tools/shell/process.rs:353` — one foreground spawn that may promote into the registry |
| `castor_server` | MCP tool, `src/mcp/mod.rs:925` — engine lifecycle actions | `StatusServer` at `src/task/wait.rs:55` — `18021` long-poll HTTP server |
| `SandboxPolicy` | `src/tools/sandbox/mod.rs:156` — read/write root policy | `SandboxConfig` at `src/config.rs:124` — config knobs the policy consults |
| `contracts` | `src/contracts/mod.rs:49` — `all_contracts()` registry | `castor contracts` CLI at `src/cli.rs:1600` — render/check entry point |

## Rules

- Every card is `status: verified` and cites `src/...:line` (or
  `scripts/...` for the live-swap process). A claim without a live citation
  is a ghost — do not write it as fact.
- No engine, model, or profile name is assumed anywhere in this map.
- Regenerate indexes after adding or changing cards:
  `python -I _tools/index.py map/objects` and
  `python -I _tools/index.py map/processes`.
