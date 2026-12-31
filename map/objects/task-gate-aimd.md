---
title: TaskGate and AIMD
description: Cross-process slot gate plus persisted AIMD window that caps concurrent tasks by engine slots and KV pressure.
status: verified
type: object
---

# TaskGate and AIMD

## One sentence

`TaskGate` admits at most `max_slots` live tasks across all processes
through JSON slot files, while persisted AIMD state in
`tasks/aimd.json` shrinks or grows the live `cwnd` from KV pressure and
cache behavior.

## Why this shape

Slot files (`src/task/semaphore.rs:3`) make admission cross-process
without a daemon: atomic `O_EXCL` create plus write-temp-then-rename
publishes, ownership-checked unlink frees, and dead-owner slots are
reclaimed (`src/task/semaphore.rs:6`). A second, persisted AIMD window
(`src/task/semaphore.rs:511`) lets the same gate use a live capacity
that reacts to engine pressure instead of a fixed config number alone.

## Shape

- `TaskGate::new(state, max_slots)` clamps capacity to at least 1 and
  uses the default 1s poll (`src/task/semaphore.rs:136`).
- `acquire(task_id)` queues FIFO before attempting a claim; only the
  queue head may claim a free/stale slot (no barging), and a dropped
  waiter future removes its own queue position. Aborts with
  `GateError::TaskTerminal` if the task record turns terminal while
  waiting (`src/task/semaphore.rs:172`).
- `SlotGuard` releases exactly once on drop, waking the head waiter
  (`src/task/semaphore.rs:443`).
- `aimd_path` is `<state>/tasks/aimd.json`; `read_aimd` initializes
  `cwnd` to `max_cap` when absent/corrupt and clamps into
  `1..=max_cap` (`src/task/semaphore.rs:592`, `src/task/semaphore.rs:603`).
- Multiplicative decrease: KV pressure above `0.82` of context, or a
  warm cache miss (`prompt >= 32768`, cached ratio `< 0.50`,
  `active_tasks >= 2`) halves `cwnd` (`src/task/semaphore.rs:553`,
  `src/task/semaphore.rs:689`).
- Additive increase: cached ratio `>= 0.85` and pressure below `0.68`
  of context, after a 5s cooldown, adds 1 (`src/task/semaphore.rs:554`,
  `src/task/semaphore.rs:689`).
- Soft pause above `0.92` pressure with at least two active tasks;
  tasks are never killed (`src/task/semaphore.rs:555`,
  `src/task/semaphore.rs:717`).
- `aimd_snapshot` hard-clamps `config_cap` by engine slots (unknown
  slots fail safe to `1`), then by persisted `cwnd`
  (`src/task/semaphore.rs:734`).
- Worker entry reads the live `cwnd` and sizes the gate to it before
  `gate.acquire` (`src/mcp/worker.rs:261`, `src/mcp/worker.rs:268`,
  `src/mcp/worker.rs:270`).

## Connected to

- [session-lease.md](session-lease.md) — acquired first, before the
  gate, so queued workers do not stampede the engine
  (`src/mcp/worker.rs:202`).
- [engine-profile.md](engine-profile.md) — discovered `max_slots`
  feeds the hard cap in `aimd_snapshot`
  (`src/task/semaphore.rs:734`).
- [dispatch-http-wait.md](../processes/dispatch-http-wait.md) — the
  process that consumes this gate.

## If you change this

### Hits

- Admission, queueing, cancel-during-wait, and stale-slot recovery.
- `slots: active/cwnd` text in dispatch acks (`src/mcp/mod.rs:277`).
- Concurrency snapshots and `reset_aimd` on cap changes
  (`src/task/semaphore.rs:680`).

### Does not hit

- Per-session serialization — that is [session-lease.md](session-lease.md).
- Engine discovery itself — that is [engine-profile.md](engine-profile.md).
- Background job exit delivery — that is [job-registry.md](job-registry.md).

## Surfaces

- `tasks/slots/slot_N.json` and `tasks/aimd.json` under the state dir.
- `castor_server` `set_concurrency` and `castor concurrency`
  (`src/cli.rs:1184`).

## See

- [session-lease.md](session-lease.md)
- [engine-profile.md](engine-profile.md)
- [dispatch-http-wait.md](../processes/dispatch-http-wait.md)
- `src/task/semaphore.rs:1`
