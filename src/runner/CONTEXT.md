# src/runner

## Job

Run the multi-turn session loop: chat turns, tool phases,
watchdog, context budgeting, and terminal outcomes.

## Files owned

`mod.rs`, `session.rs`, `context.rs`, `messages.rs`,
`skeleton.rs`, `watchdog.rs`, `loop_detector.rs`, `events.rs`,
`provenance.rs`, `salvage.rs`, `tests.rs`.

## Inputs and dependencies

Engine `ChatEngine` from `src/engine`; tool execution from
`src/tools`; background-job notices from
`src/tools/shell/jobs.rs`. Proactive job delivery is pinned in
`map/objects/job-registry.md`.

## Check

```bash
cargo test --lib runner
```
