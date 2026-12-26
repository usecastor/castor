---
title: Profile Switch
description: castor_server switch_profile or castor server profile stops the running engine, activates a profile, then starts and health-checks it.
status: verified
type: process
consumes: [../objects/engine-profile.md]
produces: [../objects/engine-profile.md]
---

# Profile Switch

## Input

A profile name via MCP `castor_server` `switch_profile`
(`src/mcp/mod.rs:1006`) or CLI `castor server profile <name>`
(`src/cli.rs:1829`). The name must exist in `profiles`; active
tasks refuse the switch unless `force` (`src/cli.rs:1129`,
`src/cli.rs:1132`).

## Movement

1. Validate the profile exists and refuse active tasks unless
   `force` (`src/cli.rs:1129`).
2. If the current engine is healthy (`canary()`), stop it first;
   already-down is fine (`src/cli.rs:1133`).
3. Activate under the `config-write` lock:
   `config::activate_profile_in_dir(state.root(), name)`
   (`src/cli.rs:1138`).
4. Reload config from state; refuse when a configured `base_url`
   names an external engine with no `launch_command`
   (`src/cli.rs:1143`, `src/cli.rs:1144`).
5. Boot the new engine (`EngineLifecycle::boot`); `AlreadyRunning`
   is accepted, other errors fail (`src/cli.rs:1148`).
6. Report health via `server_status_report`; success only when
   `report.healthy`, otherwise the switch reports
   "activated but engine did not become healthy"
   (`src/cli.rs:1152`, `src/cli.rs:1159`).

## Output

Either `profile {name} active; engine restarted: {model}` or an
error naming the failed step. Activation syncs top-level
`launch_command` / `stop_command` / `base_url` / `model` /
`max_context` / `max_slots` from the profile
(`src/config.rs:2371`, `src/config.rs:2389`).

## Consumes

- [engine-profile.md](../objects/engine-profile.md) — profile
  data and generic discovery.

## Produces

- The activated profile state in [engine-profile.md](../objects/engine-profile.md).

## Hits

- Engine restart order: stop before activate, boot after reload.
- External-engine refusal and health failure reporting.

## Does not hit

- Slot admission — [task-gate-aimd.md](../objects/task-gate-aimd.md).
- Concurrency cap changes — `set_concurrency` / `reset_aimd`
  (`src/cli.rs:1184`).
- MCP server restart — switching the engine does not reload the
  MCP server.

## See

- [engine-profile.md](../objects/engine-profile.md)
- `src/cli.rs:1123`
- `src/mcp/mod.rs:1006`
