# src/contracts

## Job

Register every Cloud and Local LLM-facing contract surface and
gate drift against live constants.

## Files owned

`mod.rs`, `cloud.rs`, `local.rs`, `render.rs`.

## Inputs and dependencies

Live constants from `src/tools`, `src/runner`, and `src/mcp`;
rendering entry point in `src/cli.rs` (`run_contracts`). The
registry is pinned in `map/objects/contracts.md`.

## Check

```bash
castor contracts --check
```
