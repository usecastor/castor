# src/tools

## Job

Execute tools under one sandbox policy: filesystem, AST, shell
(with background jobs), web, extensions, and Code Mode.

## Files owned

`mod.rs`, `fs.rs`, `ast.rs`, `codemode.rs`, `delegate.rs`, `graph.rs`,
`web.rs`, `extensions.rs`, `write_lock.rs`; `shell/mod.rs`, `shell/process.rs`,
`shell/jobs.rs`, `shell/readonly.rs`, `shell/scanner.rs`,
`shell/tests.rs`; `sandbox/mod.rs`, `sandbox/path.rs`,
`sandbox/binary.rs`, `sandbox/cap.rs`, `sandbox/env.rs`,
`sandbox/linux.rs`, `sandbox/macos.rs`, `sandbox/windows.rs`,
`sandbox/tests.rs`.

## Inputs and dependencies

Sandbox knobs from `src/config.rs`; runner `ToolExecutor` from
`src/runner`. Enforcement is pinned in
`map/objects/tool-sandbox.md` and `map/objects/job-registry.md`.

## Check

```bash
cargo test --lib tools
```
