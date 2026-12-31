---
title: Tool Sandbox
description: Shared sandbox policy and AccessClass path classification across native tools, shell, and Code Mode.
status: verified
type: object
---

# Tool Sandbox

## One sentence

One `SandboxPolicy` (read/write roots, path containment, binary
fail-fast) enforces the same policy for native tools, shell children,
and Code Mode `tools.*` proxies; every path resolves to
`AccessClass::ReadWrite`, `AccessClass::ReadOnly`, or
`AccessClass::Deny`.

## Why this shape

The policy is the single source of truth that filesystem tools and
kernel confinement derive allowed-path classification from, so the
two layers never disagree (`src/tools/sandbox/mod.rs:142`). Code
Mode routes every nested `tools.*` call back into the Rust
`CompositeExecutor`, preserving sandbox, AST gate, and shell
scanner enforcement instead of trusting the Python worker
(`src/tools/codemode.rs:10`).

## Shape

- Five path layers: canonicalize the workspace root, refuse symlink
  escapes, refuse out-of-tree absolute paths, normalize traversal,
  and binary magic-number sniff (`src/tools/sandbox/mod.rs:3`).
- `SandboxPolicy::resolve` classifies `ReadWrite` (under a write
  root), `ReadOnly` (under a read root), or `Deny`
  (`src/tools/sandbox/mod.rs:107`); `AccessClass` is defined at
  `src/tools/sandbox/mod.rs:115` with `ReadOnly` at
  `src/tools/sandbox/mod.rs:119`.
- `FsExecutor::resolve_with` permits reads on RO ∪ RW and writes
  only on RW (`src/tools/fs.rs:308`); a read-only write denial carries
  the binding directive (`src/tools/fs.rs:308`).
- AST write paths go through the sandbox layers, and `ast_replace`
  reparses and rolls back on any ERROR node
  (`src/tools/ast.rs:9`, `src/tools/ast.rs:11`).
- Shell `run_async` canonicalizes `cwd`, validates with
  `validate_with_context`, and only then spawns
  (`src/tools/shell/mod.rs:38`).
- Scheduler read-lane classifier: `is_read_only_bash_command` classifies
  provably read-only `bash` commands (`src/tools/shell/readonly.rs:496`),
  including compound commands (`|`, `&&`, `||`, `;`) validated per
  segment and fail-closed on unknown constructs, so `is_readonly_bash_call`
  can route them to the concurrent Phase-1 read lane
  (`src/runner/session.rs:376`); background spawns stay on the serialized
  barrier. This is a scheduling optimization, not an authorization gate:
  mutations are governed by the sandbox policy.
- Code Mode exposes `PROXY_TOOLS` (`src/tools/codemode.rs:126`; `delegate` is deliberately not proxied - it is a native worker tool) and
  routes every proxy call through the Rust executor; the Python worker
  installs an audit hook before user code runs, enforcing writes,
  `.env`/credential reads, and network denial inside the worker
  (`src/tools/codemode.rs:24`, `src/tools/codemode.rs:417`).
- Platform child confinement: Linux Landlock + seccomp
  (`src/tools/sandbox/linux.rs:1`), macOS Seatbelt
  (`src/tools/sandbox/macos.rs:1`), Windows Job Object + restricted
  token (`src/tools/sandbox/windows.rs:1`).

## Connected to

- [job-registry.md](job-registry.md) — background spawns inherit
  the same sandbox knobs.
- [contracts.md](contracts.md) — Local contracts pin the binding
  denial behavior described here.

## If you change this

### Hits

- Every file, shell, and `execute` call path; a policy change is
  never a per-task bypass (`src/tools/sandbox/mod.rs:95`).
- Scheduler read-lane classification: `is_read_only_bash_command`
  (`src/tools/shell/readonly.rs:496`) and `is_readonly_bash_call`
  (`src/runner/session.rs:376`) must stay aligned.

### Does not hit

- Task admission or engine discovery — those are separate gates.
- `web` fetching policy beyond the sandbox knobs — `src/tools/web.rs`.

## Surfaces

- Tool refusals tagged `Access denied`, `Execution blocked`, or
  `binary file`.
- `SandboxError::BinaryFile` for binary reads
  (`src/tools/sandbox/binary.rs:17`).

## See

- [job-registry.md](job-registry.md)
- [contracts.md](contracts.md)
- `src/tools/mod.rs:1`
- `src/tools/codemode.rs:1`
