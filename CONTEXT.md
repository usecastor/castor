# CONTEXT.md

Present-state overview of the Castor crate. Routing lives in
[AGENTS.md](AGENTS.md); the public summary lives in [README.md](README.md);
this file is the single home for crate-level facts.

## Crate

Castor is a Rust MCP harness (single binary, `src/main.rs` + `src/lib.rs`).
A cloud peer plans and reviews; the local `castor_coworker` executes repo
work in a sandboxed, AST-gated workspace through any OpenAI-compatible
engine. There are exactly three MCP tools: `castor_coworker`,
`castor_task`, and `castor_server`.

## Concurrency

- Default cap is **8** concurrent tasks (`max_concurrent_tasks`, default 8
  in `src/config.rs`).
- An AIMD window (`src/task/semaphore.rs`) clamps admission by engine
  slots and KV pressure: multiplicative decrease on KV pressure above
  82% of context or a warm-turn cache miss, additive increase on a
  clean, cache-hot turn below 68% pressure, and a soft pause above 92%.
- `SessionLease` (`src/task/session_lease.rs`) allows one active task per
  `session_id`; distinct sessions run independently and queued waiters
  abort on cancel.

## Waiting

Waiting is unconditional and HTTP-only: every dispatch spawns-and-detaches
and returns one long-poll command — `/task/{id}/wait` for a single task
or `/tasks/wait` for a batch (`mode=all|any`). There is no MCP wait
action and no status-poll loop.

## Engine, profiles, and CLI/MCP symmetry

- Profiles are pure data (launch/stop command, model, `max_context`,
  `max_slots`, `base_url`, description). Discover them via `profiles` /
  `status`; never assume a name, model, or engine.
- MCP `castor_server` has 7 actions: `status`, `start`, `stop`,
  `restart`, `profiles`, `switch_profile`, `set_concurrency`.
- The CLI mirrors the MCP surfaces: `server` (including profile
  switching), `tasks` (list/status/cancel/cancel_all/kill), plus
  `concurrency` inspection/update and `doctor` health checks.

## Tools

- `castor_coworker` accepts a single dispatch or a batch of 1..=8 items.
- Background shell jobs are delivered **proactively** to the model as
  they exit, without polling.
- Code Mode (`execute`) is a persistent per-session Python 3 REPL whose
  `tools.*` proxy routes through the same sandbox, AST gate, and shell
  scanner as native tools.

## Directory roles

- `src/` — production code: CLI, config, engine, MCP, runner, task,
  tools, contracts, state, telemetry.
- `tests/` — integration tests.
- `scripts/` — build/dev helpers, DGI golden-set and anchor fixture
  generation (`gen_dgi_golden.py`, `gen_dgi_fixture.py`), the motion MCP
  server, and the live binary swap (`dev_swap_binary.ps1`).
- `evals/` — DGI datasets and evaluation (`evals/dgi/`, `evals/tasks/`).
- `skills/` — runtime skill definitions (`skills/*/SKILL.md`).
- `_archive/` — superseded material only (`EXPORT.md`,
  `gen_calibration_500k.py`, `swe-rebench/`); not part of the live tree.

## External referrers

- `~/.castor/config.json` — runtime config file (precedence: env >
  file > defaults).
- `../usecastor.github.io/scripts/sync-ledger.mjs` — external ledger
  sync that refers to this repo from outside it.
