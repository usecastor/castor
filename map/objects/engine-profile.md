---
title: Engine Profile
description: Persisted EngineProfileConfig data plus generic OpenAI-compatible health and slot discovery over any engine.
status: verified
type: object
---

# Engine Profile

## One sentence

A profile is pure data (`EngineProfileConfig`) resolved into the
effective config, while `EngineProfile::discover` fingerprints any
OpenAI-compatible engine generically from `/v1/models`, `/health`,
and `/props`.

## Why this shape

Profiles carry no engine, model, or name assumption
(`src/config.rs:186`): every field is optional and only overrides
what it sets, with environment variables still taking precedence
(`src/config.rs:189`). Discovery reads generic field spellings
(`max_slots` / `total_slots` / `slots_total`) identically for any
engine, with no engine-product branching
(`src/engine/backend.rs:205`).

## Shape

- `EngineProfileConfig` fields: `launch_command`, `stop_command`,
  `base_url`, `max_context`, `max_slots`, `model`, `description`
  (`src/config.rs:195`).
- `active_profile_config` resolves only a present `profiles` entry;
  a dangling name resolves to `None` (`src/config.rs:439`).
- `effective_max_slots` prefers discovered capacity, then configured
  `max_slots`, then the active profile's `max_slots`
  (`src/config.rs:447`); `hard_ceiling` fails safe to `1` when
  capacity is unknown (`src/config.rs:457`).
- `EngineProfile::discover` probes models first, then `/health`,
  then `/props`, then the models payload for slot capacity, and
  treats a failed or field-less probe as non-gating
  (`src/engine/backend.rs:290`).
- `health_from_json` parses optional `max_slots`, `active_seqs`,
  `vram_free_gb`, and `max_ctx`; absent fields report `None`, never
  a fabricated value (`src/engine/backend.rs:221`).
- `is_managed` is strictly whether a `launch_command` is configured,
  never an engine product name (`src/engine/backend.rs:255`).
- `effective_hard_ceiling(config_cap, slots)` is
  `config_cap.min(slots.unwrap_or(1)).max(1)`
  (`src/engine/backend.rs:242`).

## Connected to

- [task-gate-aimd.md](task-gate-aimd.md) — discovered slots feed
  the hard cap.
- [profile-switch.md](../processes/profile-switch.md) — the process
  that activates a profile and restarts the engine.
- [contracts.md](contracts.md) — profile surfaces are bound to
  generic discovery, not names.

## If you change this

### Hits

- `profiles` / `status` reporting, `switch_profile`, and
  concurrency hard caps.
- Auto-binding: `None` or `"auto"` model binds only when exactly one
  model is served (`src/engine/backend.rs:354`).

### Does not hit

- Slot admission itself — [task-gate-aimd.md](task-gate-aimd.md).
- Engine boot/stop mechanics — `src/engine/lifecycle.rs:587`,
  `src/engine/lifecycle.rs:841`.
- Config precedence outside profiles — `src/config.rs:742`.

## Surfaces

- `~/.castor/config.json` `profiles` / `active_profile` entries.
- `castor_server` `profiles`, `switch_profile`, `status`
  (`src/mcp/mod.rs:982`, `src/mcp/mod.rs:1006`).

## See

- [task-gate-aimd.md](task-gate-aimd.md)
- [profile-switch.md](../processes/profile-switch.md)
- `src/config.rs:195`
- `src/engine/backend.rs:247`
