---
title: SessionLease
description: One active task per session_id, enforced with a cross-process lockfile via Locks::acquire.
status: verified
type: object
---

# SessionLease

## One sentence

`SessionLease` serializes tasks sharing a `session_id` — one holder
per session, distinct sessions independent — by reusing the generic
lockfile primitive instead of a workspace lease.

## Why this shape

The lease keys only on the canonical `session_id`
(`src/task/session_lease.rs:1`): distinct sessions may share a working
directory, so a workspace-wide lease would serialize unrelated work.
Reusing `Locks::acquire` (`src/task/session_lease.rs:3`) inherits
`O_EXCL` create, dead-PID reclaim, and TTL handling
(`src/state/mod.rs:211`) without a second lock implementation.

## Shape

- `SessionLease::try_acquire(state, session_id)` calls
  `Locks::acquire(&name, SESSION_LEASE_TTL_MS)`; `Ok(None)` means
  another process holds it (`src/task/session_lease.rs:37`).
- TTL is 600,000 ms; queued waiters poll every 25 ms and check
  `cancel` on every poll (`src/task/session_lease.rs:13`,
  `src/task/session_lease.rs:95`).
- `lock_name` is a readable slug plus a stable FNV-1a hash of the
  canonical `session_id`, so slug-colliding ids never collide and
  path-unsafe ids never reach the filesystem
  (`src/task/session_lease.rs:76`).
- `Drop` releases ownership-checked, so a reclaimed lease is never
  stolen back (`src/task/session_lease.rs:65`).
- Worker acquisition is cancel-aware on both waits: a terminal record
  aborts without holding (`src/mcp/worker.rs:226`).

## Connected to

- [task-gate-aimd.md](task-gate-aimd.md) — lease is taken before the
  gate slot (`src/mcp/worker.rs:242`).
- [dispatch-http-wait.md](../processes/dispatch-http-wait.md) — the
  process that consumes this lease.

## If you change this

### Hits

- Same-`session_id` queueing, cancellation while waiting, and
  `queue_reason = "session_lease"` on queued records
  (`src/mcp/worker.rs:247`).
- Warm-session sequential follow-ups versus concurrent distinct
  sessions.

### Does not hit

- Global concurrency — that is [task-gate-aimd.md](task-gate-aimd.md).
- Workspace containment — that is [tool-sandbox.md](tool-sandbox.md).
- The lockfile primitive itself — `src/state/mod.rs:211`.

## Surfaces

- `<state>/locks/session_<slug>_<hash>.lock` lockfiles.
- Dispatch ack `session=` field (`src/mcp/mod.rs:287`).

## See

- [task-gate-aimd.md](task-gate-aimd.md)
- [dispatch-http-wait.md](../processes/dispatch-http-wait.md)
- `src/task/session_lease.rs:1`
