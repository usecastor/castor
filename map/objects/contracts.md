---
title: Contracts
description: Canonical registry of Cloud and Local LLM-facing contract surfaces, with bound numeric facts and a drift gate.
status: verified
type: object
---

# Contracts

## One sentence

`all_contracts()` is the single registry of every prompt surface the
runtime actually sends — Cloud-facing and Local-facing — with numeric
facts bound to live Rust constants and a drift gate behind
`castor contracts --check`.

## Why this shape

Contract bodies live next to the live constants they describe, and
bound numeric facts are re-asserted in unit tests so a drifted
literal fails the gate (`src/contracts/mod.rs:9`). Keeping Cloud and
Local surfaces in one registry means a change to a dispatch protocol
or worker prompt is checked in one place instead of drifting between
docs and code.

## Shape

- `ContractEntry` carries a stable kebab-case `id`, `title`,
  `Audience` (Cloud or Local), `source_location`, `body`, and
  `bound_constants` (`src/contracts/mod.rs:30`).
- `all_contracts()` concatenates `cloud::entries()` and
  `local::entries()`, plus the DGI rubric entry under the `mcp`
  feature (`src/contracts/mod.rs:49`).
- Cloud contracts own the handshake instructions and dispatch
  protocol (`src/contracts/cloud.rs:20`, `src/contracts/cloud.rs:56`);
  Local contracts own the worker system prompt builder
  (`src/contracts/local.rs:37`).
- `render::filter` partitions by `all` / `cloud` / `local`;
  `render_summary`, `render_markdown`, `render_json`, and
  `render_html` are pure, side-effect-free renderers
  (`src/contracts/render.rs:12`).
- `run_check` fails on an empty registry or empty body and requires
  every rendered format to serialize without panicking
  (`src/contracts/render.rs:196`).
- `cli::run_contracts` routes `--check` to `run_check` and returns
  `contracts check: OK (registry canonical)` on success
  (`src/cli.rs:1606`).
- Tests re-assert every bound constant against live values and
  require all bodies to be engine-/model-/profile-agnostic
  (`src/contracts/mod.rs:243`, `src/contracts/mod.rs:321`).

## Connected to

- [engine-profile.md](engine-profile.md) — contracts must discover
  profiles generically, never name one.
- [tool-sandbox.md](tool-sandbox.md) - Local contracts pin the
  `AccessClass::ReadOnly`, scheduler read-lane, and sandbox behavior the
  tools enforce.
- [job-registry.md](job-registry.md) — Local contracts pin the
  `<background-job-completed>` delivery shape.

## If you change this

### Hits

- Any prompt byte served to a model, tool schema description, or
  dispatch protocol text.
- `castor contracts` output in `summary`, `full` / `markdown`,
  `json`, and `html` formats.

### Does not hit

- Runtime behavior that contracts merely describe — change the
  source constant and the bound-constant test fails until the
  contract is updated.
- Non-LLM-facing docs (`README.md`, `AGENTS.md`).

## Surfaces

- `castor contracts --check`, `castor contracts --format <format>`
  (`src/cli.rs:1600`).

## See

- [engine-profile.md](engine-profile.md)
- [tool-sandbox.md](tool-sandbox.md)
- `src/contracts/mod.rs:1`
