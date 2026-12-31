# src/task

## Job

Own task records, the cross-process slot gate plus AIMD window,
per-session leases, and the long-poll status server.

## Files owned

`mod.rs`, `preflight.rs`, `registry.rs`, `semaphore.rs`, `session_lease.rs`,
`verification.rs`, `wait.rs`, `trace.rs`, `trace.html`.

## Inputs and dependencies

State layout and lockfiles from `src/state`; config caps from
`src/config.rs`; worker acquisition from `src/mcp/worker.rs`.
Gate and lease cards: `map/objects/task-gate-aimd.md`,
`map/objects/session-lease.md`.

## Check

```bash
cargo test --lib task
```
