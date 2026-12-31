---
title: Live Swap
description: dev_swap_binary.ps1 renames locked binaries and Cargo hardlinks aside, rebuilds release, and leaves MCP reload to the next restart.
status: verified
type: process
consumes: [../objects/task-gate-aimd.md]
produces: [../objects/task-gate-aimd.md]
---

# Live Swap

## Input

A locked running `target/release/castor.exe` (and possibly locked
Cargo hardlink copies under `target/release/deps/` and
`target/release/build/castor/*/out/`). Plain `cargo build --release`
would fail to link while the binary is live
(`scripts/dev_swap_binary.ps1:5`).

## Movement

1. Remove a stale unlocked `castor.exe.prev`; leave a locked one
   in place (`scripts/dev_swap_binary.ps1:113`).
2. Rename the locked `castor.exe` aside to `castor.exe.prev`;
   if rename fails, copy to a timestamped `*.prev` and unlink the
   original (`scripts/dev_swap_binary.ps1:124`).
3. Move locked Cargo hardlink copies aside to `*.<epoch>.prev`
   (deps `castor*.exe` and build `out/castor.exe`), cleaning
   unlocked `*.prev` files in those dirs
   (`scripts/dev_swap_binary.ps1:152`).
4. Run `cargo build --release` from the repo root; fail on a
   non-zero exit (`scripts/dev_swap_binary.ps1:170`).
5. Verify a fresh `castor.exe` exists and report its timestamp
   (`scripts/dev_swap_binary.ps1:182`).
6. Status-server refresh is separate, not scripted: a fresh
   `mcp` start probes then spawns the `18021` status server via
   `ensure_status_server` (default `status: 18021` at
   `src/config.rs:181`, `src/task/wait.rs:1154`), and its
   periodic reaper reclaims stale slots
   (`src/task/wait.rs:139`).
7. MCP reload boundary: dispatched tasks run in-process inside
   the MCP server, so the fresh binary is picked up only on the
   next MCP server restart
   (`scripts/dev_swap_binary.ps1:25`).

## Output

A fresh `target/release/castor.exe` on disk. The running MCP
server keeps serving old code until restart; the `18021` status
server refresh happens on the next `mcp` bring-up, not inside
the swap script. The object-card state touched is the slot
state reaped by the refreshed status server
([task-gate-aimd.md](../objects/task-gate-aimd.md)).

## Consumes

- [task-gate-aimd.md](../objects/task-gate-aimd.md) — stale
  slot state the refreshed status server reaps.

## Produces

- Reaped slot state from [task-gate-aimd.md](../objects/task-gate-aimd.md)
  after the next status-server refresh; the fresh binary itself
  has no object card.

## Hits

- Link failures on locked binaries / hardlink inodes, stale
  `.prev` cleanup, and the restart-only reload boundary.

## Does not hit

- Engine profile switching — [profile-switch.md](profile-switch.md).
- Dispatch admission — [dispatch-http-wait.md](dispatch-http-wait.md);
  a swap does not change gates, only the binary on disk.

## See

- [task-gate-aimd.md](../objects/task-gate-aimd.md)
- `scripts/dev_swap_binary.ps1:1`
- `src/task/wait.rs:1182`
