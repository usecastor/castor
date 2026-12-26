# src/mcp

## Job

Serve the three MCP tools (`castor_coworker`, `castor_task`,
`castor_server`), spawn-and-detach workers, and return one HTTP
wait command per dispatch.

## Files owned

`mod.rs`, `worker.rs`, `dgi.rs`, `receipt.rs`,
`dgi_anchors.json`, `dgi_live_probe_fixture.json`.

## Inputs and dependencies

Config and state dir from `src/config.rs` / `src/state`;
gates from `src/task`; engine client from `src/engine`;
session loop from `src/runner`. Dispatch gates are pinned in
`map/objects/task-gate-aimd.md` and `map/objects/session-lease.md`.

## Check

```bash
cargo test --lib mcp
```
