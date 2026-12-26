---
title: Tool Sandbox
description: Shared sandbox policy and read_only enforcement across native tools, shell, and Code Mode.
status: verified
type: object
---

# Tool Sandbox

## One sentence

One `SandboxPolicy` (read/write roots, path containment, binary
fail-fast) plus a `read_only` gate in `CompositeExecutor` enforce
the same policy for native tools, shell children, and Code Mode
`tools.*` proxies.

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
  (`src/tools/sandbox/mod.rs:107`).
- `FsExecutor::resolve_with` permits reads on RO ∪ RW and writes
  only on RW; a read-only write denial carries the binding
  directive (`src/tools/fs.rs:308`).
- AST write paths go through the sandbox layers, and `ast_replace`
  reparses and rolls back on any ERROR node
  (`src/tools/ast.rs:9`, `src/tools/ast.rs:11`).
- Shell `run_async` canonicalizes `cwd`, validates with
  `validate_with_context`, and only then spawns
  (`src/tools/shell/mod.rs:38`).
- Native `read_only` gate: allowed names are exactly `read_file`,
  `list_dir`, `search_code`, `web` (+ aliases), `finish`,
  `execute`, and `bash` whose command classifies as read-only
  (`src/tools/mod.rs:96`); `run_in_background` is rejected
  (`src/tools/mod.rs:798`).
- Code Mode `READ_ONLY_PROXY_TOOLS` excludes writes, `job`, and
  `ast_*` mutation; `bash` still passes the Rust read-only
  classifier (`src/tools/codemode.rs:141`).
- The Python worker installs an audit hook before user code runs,
  enforcing writes, `.env`/credential reads, and network denial
  inside the worker (`src/tools/codemode.rs:24`).
- Platform child confinement: Linux Landlock + seccomp
  (`src/tools/sandbox/linux.rs:1`), macOS Seatbelt
  (`src/tools/sandbox/macos.rs:1`), Windows Job Object + restricted
  token (`src/tools/sandbox/windows.rs:1`).

## Connected to

- [job-registry.md](job-registry.md) — background spawns inherit
  the same sandbox knobs.
- [contracts.md](contracts.md) — Local contracts pin the
  `read_only` and binding-denial behavior described here.

## If you change this

### Hits

- Every file, shell, and `execute` call path; a policy change is
  never a per-task bypass (`src/tools/sandbox/mod.rs:95`).
- `read_only` dispatches: native and Code Mode allowlists must
  stay in sync.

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
