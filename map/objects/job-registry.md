---
title: Job Registry
description: Per-session background child registry that promotes timed-out foreground shells and delivers exits proactively.
status: verified
type: object
---

# Job Registry

## One sentence

`BackgroundJobRegistry` owns per-session background children in
process-group / Windows Job Object isolation, streams their output
into bounded buffers, and drains each exit exactly once as a
`<background-job-completed>` notice for the runner.

## Why this shape

A foreground timeout must not kill work that can still finish, so
`process::execute` hands the still-running child to the registry
instead of terminating the tree when promotion is enabled
(`src/tools/shell/process.rs:694`). Proactive delivery avoids a
poll loop: the registry marks each exit reported once, and the
runner appends the notice onto the newest tool result
(`src/tools/shell/jobs.rs:469`, `src/runner/session.rs:210`).

## Shape

- `BackgroundJobRegistry` is per-session; dropping it terminates
  every live job tree, so no child outlives its session
  (`src/tools/shell/jobs.rs:656`).
- Per-stream capture cap is 256 KiB; overflow is counted as dropped
  and flags truncation (`src/tools/shell/jobs.rs:21`).
- `take_newly_completed` drains exited, unreported jobs in
  registration order; `notified` swap claims each exit exactly once
  (`src/tools/shell/jobs.rs:469`).
- Tail preview keeps the last 20 lines / 2,048 bytes of combined
  stdout/stderr (`src/tools/shell/jobs.rs:24`).
- `spawn_background` registers a fresh child with its own process
  group or `KILL_ON_JOB_CLOSE` job object
  (`src/tools/shell/jobs.rs:728`).
- `register_promoted` takes the timed-out foreground child and its
  live pipe pumps into the same shared buffers, so post-promotion
  bytes land in the job's streams with no re-seed window
  (`src/tools/shell/jobs.rs:405`).
- The runner renders `<background-job-completed job_id="..." exit_code="..." elapsed_ms="...">tail</background-job-completed>`
  and appends it append-only, preserving the KV prefix
  (`src/runner/session.rs:194`).
- `CompositeExecutor::take_completed_job_notices` delegates to the
  registry (`src/tools/mod.rs:778`).

## Connected to

- [tool-sandbox.md](tool-sandbox.md) — shell spawns are policy
  validated before registration (`src/tools/shell/mod.rs:49`).
- [dispatch-http-wait.md](../processes/dispatch-http-wait.md) —
  jobs run inside dispatched sessions.

## If you change this

### Hits

- `bash` timeout promotion, `run_in_background`, `job` inspection /
  kill, and finish-guard nudges for still-running jobs.
- Bounded tail delivery: changing caps changes what the model sees
  on exit, not just storage.

### Does not hit

- Task admission — [task-gate-aimd.md](task-gate-aimd.md).
- HTTP `/tasks/wait` completion — that waits on task records, not
  job exits (`src/task/wait.rs:13`).
- Foreground capture bounds themselves — `src/tools/shell/process.rs:58`.

## Surfaces

- `job(job_id=..., wait_ms=...)` and `job(job_id=..., kill=true)`.
- Promotion notice returned from `bash` (`src/tools/shell/process.rs:719`).

## See

- [tool-sandbox.md](tool-sandbox.md)
- `src/tools/shell/jobs.rs:320`
- `src/runner/session.rs:187`
