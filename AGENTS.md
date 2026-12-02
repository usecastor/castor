# AGENTS.md - Castor Operating Contract

Canonical machine-readable contract for any agent or human reading, editing,
testing, or releasing this repository.

Precedence: `AGENTS.md` > `CLAUDE.md` / `GEMINI.md` > `CONTRIBUTING.md` > `README.md`.
If two documents disagree, this file wins and the discrepancy is a bug.

---

## 0. What Castor Is

Castor is a local-first agent microkernel written in Rust (2024 edition). A
cloud Lead Architect calls three MCP tools; a locally served, OpenAI-compatible
peer model performs the file, shell, and search work inside a zero-trust
sandbox.

```
Lead Architect (cloud)
    |  MCP over stdio - castor_coworker, castor_task, castor_server
    v
castor  (Rust MCP server; :18021 wait, :18022 SSE proxy)
    v
Local engine (:18020) -> llama.cpp | vLLM | SGLang | Ollama | LM Studio | OpenAI-compatible
```

The crate is a dual-target lib + bin. `bin/castor.js` is a thin npm/npx shim.

---

## 1. Personas and Hard Limits

| Persona | Runtime | Mandate | Limits |
|---|---|---|---|
| **Lead Architect** | Cloud orchestrator | Architecture, decomposition, supervision, synthesis. Dispatch independent single-concern slices against the same workspace so they share one warm KV prefix. | Never bulk-read source into cloud context. Never author repo code directly. Never size concurrency manually; the slot semaphore admits work by token budget. Never substitute local shell/file edits when the coworker is unavailable. |
| **Execution Coworker** | Local engine inside the Castor runtime | Exploration, editing, git and Python via `bash`, AST surgery, visual/PDF inspection, web/academic research. | Never authors high-level plans. Never escapes the workspace root. Tool refusals are binding. |
| **Optimizer (Evo)** | Local batch runner | Propose -> evaluate -> select/revert against a deterministic fitness metric. | Snapshot before mutating. Revert on regression. Never edit outside the candidate's snapshot list. |

Honest attribution: claim coworker collaboration only when a `castor_coworker`
call was dispatched and its output incorporated.

---

## 2. Build, Run, Verify

Prerequisites: Rust >= 1.85, Node >= 22 (optional shim), Git. No GPU is needed
for the offline test gate.

```bash
cargo build
cargo run -- mcp                 # MCP server on stdio
./target/debug/castor install --client all
./target/debug/castor stats      # telemetry card
./target/debug/castor stats --verify
./target/debug/castor archive    # move stale debris, never delete
```

Verification gates (all must pass before a commit):

```bash
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-features
```

The offline suite is deterministic and never starts, probes, or restarts a
serving engine. Live GPU suites are `#[ignore]`-gated and require
`ALLOW_ENGINE_INTERRUPT=1`.

---

## 3. Configuration

Precedence: `CASTOR_*` environment > `$CASTOR_STATE_DIR/config.json` > defaults.
One key per setting; no aliases.

| Variable | Default | Meaning |
|---|---|---|
| `CASTOR_MODEL` | auto | Model id; discovered from `/v1/models` when unset. |
| `CASTOR_BASE_URL` | `http://127.0.0.1:18020/v1` | OpenAI-compatible endpoint. |
| `CASTOR_API_KEY` | `local-token` | Bearer token sent to the engine. |
| `CASTOR_ENGINE_TYPE` | unset | `llama.cpp` \| `vllm` \| `sglang` \| `ollama` \| `lmstudio` \| `openai`. |
| `CASTOR_PROFILE` | unset | Named profile from `config.json` `profiles`. |
| `CASTOR_MAX_CONTEXT` | auto | Context ceiling; adopted from `max_model_len` when unset. |
| `CASTOR_MAX_CONCURRENT_TASKS` | `4` | Cross-process execution slots. |
| `CASTOR_LAUNCH_COMMAND` / `CASTOR_STOP_COMMAND` | profile | Engine lifecycle overrides. |
| `CASTOR_BOOT_TIMEOUT_SECS` | `180` | Engine boot deadline. |
| `CASTOR_TURN_TIMEOUT_SECS` | `600` | Per-turn watchdog. |
| `CASTOR_MAX_TURN_REASONING_TOKENS` | `16384` | Reasoning budget per turn; `0` disables. |
| `CASTOR_PORT_ENGINE` / `STATUS` / `PROXY` | `18020` / `18021` / `18022` | Serving, wait, and SSE proxy ports. |
| `CASTOR_STATE_DIR` | `~/.castor` | Tasks, sessions, leases, logs, telemetry, archive. |
| `CASTOR_TOOL_PREFIX` | `castor` | MCP tool namespace. |
| `CASTOR_TOOL_SPILL_BYTES` | `8192` | Max tool output before spilling to disk. |
| `CASTOR_WORKSPACE_SKELETON` | `true` | Prepend the deterministic workspace skeleton. |
| `CASTOR_DGI_REJECT_MARGIN` / `CASTOR_DGI_TIMEOUT_SECS` | `0.75` / internal | DGI admission margin and timeout. |
| `CASTOR_DGI_BYPASS_WARM_SESSION` | `true` | Bypass DGI for resumed warm sessions. |
| `CASTOR_SEARXNG_URL` / `CASTOR_BRAVE_API_KEY` | `http://127.0.0.1:8888/` / unset | Search backends. |
| `CASTOR_OPENALEX_EMAIL` / `CASTOR_OPENALEX_API_KEY` | unset | `paper_lookup` polite pool. |
| `CASTOR_SYSTEM_WATTS` (or `CASTOR_POWER_WATTS`) | `250` | Active system draw used by the energy estimate. |
| `CASTOR_IDLE_WATTS` | `30` | Idle draw. |
| `CASTOR_ELECTRICITY_RATE` (or `..._USD`) | `0.18` | $/kWh. |
| `CASTOR_STATS_NO_CACHE` | unset | Set to bypass the telemetry projection cache. |
| `CASTOR_VISION` / `CASTOR_ENABLE_VISION` | unset | Multimodal guard settings. |

Features: `default = ["mcp", "ast"]`; `evals`, `evo`, `paper`, `full`.

---

## 4. Architecture Invariants

### 4.1 Warm KV Prefix
`build_worker_system_prompt` produces a byte-identical prefix per canonicalized
workspace: static persona + `[Workspace]` root + top-level skeleton. Prompt
specific retrieval attaches to the user turn. Resumed sessions preserve the
prefix. Never inject a timestamp, session id, or prompt text into the system
prompt.

### 4.2 Slot Semaphore
Concurrency is file-backed and token-budgeted against `max_context`
(`src/task/semaphore/`). Admission is FIFO; saturation defers rather than
overcommits; KV-pool backpressure ranks by `context_tokens` descending. Never
add a manual concurrency knob.

### 4.3 Runner
- Reasoning-budget exhaustion is a distinct terminal status, followed by a
  salvage pass. Task records never report a salvaged session as a clean
  completion; the `stats` card may fold salvage into its completed bucket for
  brevity, while `stats.json` keeps the separate counter.
- Stall/timeout retries preserve the message prefix and the original reasoning
  effort; the nudge is appended at the tail. Never mutate
  `chat_template_kwargs` mid-session.
- Tool refusals (`Access denied`, `Execution blocked`, `binary file`) are
  binding; do not route around them.

### 4.4 Stream Proxy
Loopback only, singleton lock, per-chunk SSE forwarding, UTF-8 reassembly,
mid-stream error translation, repetition circuit breaker, multimodal request
sanitization. Upstream 4xx is passed through verbatim.

### 4.5 Telemetry Contract
The session ledger (`<state>/sessions/*/events.jsonl`) plus terminal task
records are the only authority. `stats.json` is a projection rewritten on every
derivation.

- The projection cache is keyed by `(size, mtime)` for sessions **and** task
  records. A `final` event is not proof that a ledger will not grow: resumed
  dispatches append after it.
- Cache-read tokens are counted only when the engine reports them. Never
  synthesize a cache hit from a previous prompt, a ratio, or a model family.
- Decode and prefill speed are engine-reported only:
  `llama.cpp` `timings{prompt_n,prompt_ms,cache_n,predicted_n,predicted_ms}`
  and SGLang `meta_info{...,request_received_ts,prefill_finished_ts,e2e_latency}`.
  vLLM publishes `metrics{time_to_first_token_ms, queue_time_ms,
  generation_time_ms}` when started with `--enable-per-request-metrics`.
  Plain OpenAI-compatible servers publish none.
  Client `ttft_ms` / `total_ms` / `tokens_per_sec` are end-to-end
  observations, never hardware metrics.
- Sessions recorded before engine timings existed are backfilled from
  `<state>/telemetry/velocity_backfill.json`, produced by
  `scripts/backfill_velocity.py` from engine-measured request traces. Native
  engine timings always win, and the sidecar records the method.
- `inference_compute_ms` is the sum of per-request prefill + decode. It can
  exceed session wall clock when slots overlap and is labelled accordingly.
- Cost uses a list price with a 5-minute cache TTL. Benchmark: Claude
  Sonnet 5 ($2.00 uncached prompt, $0.20 cache read, $2.50 cache write,
  $10.00 output per MTok). Cache tokens whose previous turn is older than the
  TTL are billed as writes.
- Task totals include every terminal status on disk, including statuses the
  registry does not model. The denominator is the full histogram.
- `castor stats --verify` re-derives with the cache disabled and exits non-zero
  on drift.
- Totals cover the whole recorded history by default, including the
  historical baseline; `--live-only` restricts the derivation to ledgers on
  disk. Local power is always estimated from session wall clock, using engine
  compute time when available and the full active draw otherwise.

### 4.6 Archive, Never Delete
`castor archive` moves dispatch JobSpecs, log/scratch debris older than 14 days,
superseded telemetry artifacts, and the legacy baseline into
`<state>/archive/<epoch-ms>/`. Session ledgers and terminal task records stay.

---

## 5. Tools, Sandbox, AST

Lean core: `read_file`, `write_file`, `edit_file`, `list_dir`, `search_code`,
`bash`, `web_search`, `web_fetch`, plus `finish`. Feature-gated:
`ast_search` / `ast_replace` (`ast`), `paper_lookup` (`paper`), `python_repl`
and git helpers where configured.

- Path containment: five layers in `src/tools/sandbox/` (lexical normalization,
  canonical root, symlink realpath, out-of-tree refusal, binary sniffer).
- Shell gate: lexical scanner in `src/tools/shell/scanner.rs` blocks destructive
  commands before execution.
- `edit_file`: exact -> CRLF/LF normalized -> trimmed -> relative-indent
  matching, uniqueness guard, line-ending preservation, syntax gate.
- `write_file`: atomic temp-file swap plus a strict syntax gate.
- Prefer `ast_search` / `ast_replace` for structural work; `ast_replace` rolls
  back per file on syntax error.

Never weaken containment or scanner rules without explicit approval.

---

## 6. Code and Documentation Style

- Rust: 4-space indent, 2024 edition, `cargo fmt` and clippy clean.
- `.gitattributes` pins LF; only `*.bat` / `*.cmd` are CRLF.
- Present-state truth only. No changelogs, dates, version snapshots, ticket
  tags, or lab diaries in code comments or active docs.
- Temporary scripts and artifacts go in `<workspace>/.scratch/` (never
  committed).
- Keep paths relative or env-driven. No hardcoded drive letters, home
  directories, or usernames.
- Surface errors unadulterated: fail fast, never mask an HTTP status or a
  failed write.
- `CLAUDE.md` and `GEMINI.md` must remain byte-identical.

---

## 7. Release Contract

- Triple lock: `Cargo.toml` version, `package.json` version, and git tag
  `vX.Y.Z` must match exactly.
- Before tagging: `cargo test --all-features`, `cargo clippy --all-targets
  --all-features -- -D warnings`, and `cargo fmt --check`.
- Push `main`, tag, push the tag, then `gh run watch` to completion. On failure
  inspect `gh run view --log-failed`.
- npm publishes via GitHub OIDC trusted publishing (`--provenance`); no static
  `NPM_TOKEN`.

---

## 8. Never

- Commit `.evo/`, `.scratch/`, archives, or `*.log`.
- Let file or shell operations escape the workspace root.
- Dump binary bytes into text buffers; PDFs are parsed in memory.
- Delete or weaken a failing test.
- Report a derived or estimated number as an engine measurement.
- Interrupt a running serving engine during the default test gate.
- Use cloud shell/file tools in place of the coworker.
