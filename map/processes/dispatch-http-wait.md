---
title: Dispatch HTTP Wait
description: Single or batch castor_coworker dispatch through SessionLease and TaskGate(AIMD), returning one HTTP long-poll wait command.
status: verified
type: process
consumes: [../objects/session-lease.md, ../objects/task-gate-aimd.md]
produces: [../objects/session-lease.md, ../objects/task-gate-aimd.md]
---

# Dispatch HTTP Wait

## Input

A `castor_coworker` call with one dispatch or a batch of items
(single or `tasks: [...]`). The caller supplies prompt, `cwd`,
optional `session_id`, `reasoning_effort`, `extensions`, `skills`,
`test_command`, and `timeout_ms`; the server normalizes this to
dispatch rows before spawning (`src/mcp/mod.rs:567`). A legacy
`read_only` field is rejected explicitly (`src/mcp/mod.rs:455`).

## Movement

1. Parse arguments and load config fresh; ensure the state dir
   (`src/mcp/mod.rs:546`, `src/mcp/mod.rs:550`,
   `src/mcp/mod.rs:559`).
2. Normalize single or batch input into rows, auto-generating a
   `session_id` when omitted (`src/mcp/mod.rs:567`,
   `src/mcp/mod.rs:608`).
3. Register each task record and spawn-and-detach an in-process
   worker immediately - no blocking wait on the worker
   (`src/mcp/mod.rs:609`, `src/mcp/mod.rs:655`).
4. Inside the worker, acquire the per-session lease first
   (cancel-aware queue), then read the live AIMD `cwnd` and size
   the gate to it (`src/mcp/worker.rs:239`,
   `src/mcp/worker.rs:261`, `src/mcp/worker.rs:268`).
5. Acquire a FIFO slot with `TaskGate::new(state, cwnd)` and
   `gate.acquire(task_id)`; terminal-while-queued aborts without
   holding (`src/mcp/worker.rs:270`,
   `src/task/semaphore.rs:140`).
6. Ensure the status server if it is down, using
   `probe_status_port_for_state` then `ensure_status_server`
   (`src/mcp/mod.rs:662`, `src/mcp/mod.rs:670`).
7. Return exactly one ack: live `slots:` text plus one wait
   command - `/task/{id}/wait` for one task, `/tasks/wait?...&mode=any`
   for a batch (`src/mcp/mod.rs:288`, `src/mcp/mod.rs:279`,
   `src/mcp/mod.rs:299`).
8. The caller runs that HTTP long-poll; the status server wakes on
   terminal transition or disk-mirror poll, and batch `mode=any`
   returns a `next_wait_url` for pending ids
   (`src/task/wait.rs:8`, `src/task/wait.rs:13`).

## Output

One ack carrying `task=` / `tasks=` pairs, `status=queued`, live
`slots: active/cwnd (free: K, cap: M)`, and exactly one wait
command (`src/mcp/mod.rs:279`). Gate/lease state is produced in
the sense that the process leaves a held lease and slot (or a
queue reason) until the worker drops them
(`src/mcp/worker.rs:278`).

## Consumes

- [session-lease.md](../objects/session-lease.md)
- [task-gate-aimd.md](../objects/task-gate-aimd.md)

## Produces

- Held lease and slot state from
  [session-lease.md](../objects/session-lease.md) and
  [task-gate-aimd.md](../objects/task-gate-aimd.md), plus the
  single HTTP wait command.

## Hits

- Same-`session_id` queueing, AIMD `cwnd` sizing, cancel-during-
  wait, and the single-wait-command invariant.
- Status-server bring-up on dispatch (`src/mcp/mod.rs:670`).

## Does not hit

- Engine profile switching — [profile-switch.md](profile-switch.md).
- Background job exit delivery — [job-registry.md](../objects/job-registry.md).
- Polling `castor_task` status — the wait command is HTTP-only.

## See

- [session-lease.md](../objects/session-lease.md)
- [task-gate-aimd.md](../objects/task-gate-aimd.md)
- `src/mcp/mod.rs:545`
- `src/task/wait.rs:115`
