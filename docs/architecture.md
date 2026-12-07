# Architecture

<img src="assets/architecture.svg"
     alt="Castor system architecture" width="100%">

## Flow

1. **Cloud Architect** (Claude Code, Google Antigravity, Cursor) plans and dispatches a
   prompt via the MCP tool `castor_coworker(prompt, cwd)`.
2. **stdio MCP transport** carries the request to the **Castor Microkernel**, an in-process
   Rust runtime providing an 8-tool core and zero-trust workspace containment.
3. **Castor → Serving Engine** over one OpenAI-compatible wire contract
   (`/v1/chat/completions`, SSE streaming). The engine (Strata, Seppia, llama.cpp, vLLM,
   SGLang, Ollama, or any OpenAI-compatible API) executes the tool loop (reading, editing,
   grepping, running tests) at **$0 cloud token cost**.
4. The **concise, verified deliverable** returns to the cloud architect for final synthesis.

For long tasks, the microkernel yields a durable task ID and a long-poll wait hook on
`:18021` so the cloud supervisor sleeps at $0 and wakes the millisecond execution
completes (see *Zero-Turn Reactive Lifecycle* below).

### Why the split matters

| Dimension | Pure Cloud Agent | Local Model Alone | **Castor Dual-Agent** |
|---|---|---|---|
| **Architectural reasoning** | Top-tier | Limited by model size & context | **Cloud frontier** (Claude, Gemini, Antigravity, Cursor) |
| **Hands-on tool loop** | Every file read, grep, and log re-billed at cloud rates | Runs locally with limited planning quality | **Local serving engine ($0 cloud tokens)** |
| **Cost per iteration** | Cloud API billed per token every turn | ~$0 (weak planning) | **~$0 cloud cost** (only verified deliverables cross the wire) |
| **Context window load** | Grows rapidly with raw terminal dumps & logs | Same | Isolated entirely to local engine context |
| **Loop latency** | Network round-trip per tool invocation | Local | **Local in-process tool dispatch** |
| **Safety & containment** | Vendor-dependent | DIY | **Zero-trust workspace containment pipeline** |

In a cloud-only agent, every tool output (reading 20 files, running `cargo test`, grepping the codebase) is re-sent and re-billed at cloud rates on every subsequent turn. Castor inverts this: the hands-on tool loop executes in-tree against the local serving engine at **$0 cloud cost**, returning only verified deliverables to the cloud.

---

## Core Components

### 1. The Backend-Agnostic Wire Contract

Castor speaks exactly one protocol — the OpenAI-compatible API — with zero hardcoded
backend switches (`src/engine/backend.rs`, `src/engine/provider.rs`):

- **`/v1/chat/completions`** with SSE streaming and an optional **top-level
  `reasoning_effort`** field (serialized verbatim, omitted when unset).
- **Universal discovery**: `GET /v1/models` binds the model id and `max_model_len`;
  `/health` confirms readiness. When `model` is unset (or `"auto"`), the profile binds
  to the single served model; when `max_context` is unset, the engine-reported
  `max_model_len` is adopted.
- **OpenAI `json_schema` DGI probe** (see below) — no engine-specific probe dialects.
- **`extra_body` JSON passthrough**: extra top-level keys from `config.json` merge into
  every chat-completion request body without clobbering core `model` / `messages` /
  `stream`, so exotic engine knobs work declaratively.
- **Optional managed lifecycle**: `launch_command` / `stop_command` boot and tear down
  the engine. Windows spawning uses handle-inherit safety so the parent console cannot
  be torn down with the child, and the launched process tree is recorded in
  `<state>/engine.pid` so `stop` terminates exactly the tree Castor started
  (`src/engine/lifecycle.rs`).

Any OpenAI-compatible endpoint works identically: Strata, Seppia, llama.cpp, vLLM,
SGLang, Ollama, LM Studio, or a remote API.

### 2. DGI (Decomposition Granularity Index)

A **pre-execution firewall** that stops compound "mega-prompt" thrashing before it burns
compute or leases a slot. A **1-forward-pass logit classifier** against the serving engine —
a single-token decode with `max_tokens: 1`, `temperature: 0`, `logprobs: true`,
`top_logprobs: 20`, `reasoning_effort: "none"` and `chat_template_kwargs: {"enable_thinking":
false}`, no `response_format` (`src/mcp/dgi.rs`) — classifies the dispatch prompt (wrapped in
neutralizing `<dispatch>` tags the model must never execute or answer) with a strictly
binary rule:

```
delta_z = logsumexp(OVER*) - logsumexp(AD*)   (token-0 top_logprobs)
REJECT  if delta_z > 0.0
ADMIT   otherwise
```

The margin (`CASTOR_DGI_REJECT_MARGIN`, default `0.0`) is calibrated against the live
Strata probe (`evals/dgi/calibration_results.json`): every `ADMIT`-class dispatch scores
strictly below -2 log-odds and every high-signal monolith clears 0.0 by a wide margin, so
the old `0.75` hysteresis band bought zero false-reject protection while costing recall on
genuine monoliths; a one-sided top-20 (ADMIT-only) is a confident ADMIT. The gate injects **no** advisory text into the worker prompt — it only
decides admit vs. fail-fast. **Warm sessions** (continuations of an already-warm context)
bypass the probe entirely with zero overhead. Because the probe is a plain
`/v1/chat/completions` shape with no structured-output contract, it works against any
conformant endpoint without engine-specific branches; backends that omit logprobs fall
back to a token-0 / content prefix scan (fail-closed unless `CASTOR_DGI_FAIL_OPEN`).

### 3. Zero-Turn Reactive Lifecycle

Tasks exceeding the sync window (default **15 s**, tunable via `CASTOR_SYNC_TIMEOUT_SECS`)
yield a durable task ID and a CLI/HTTP long-poll wait hook:

```bash
castor wait <task-id>
# or HTTP long-poll directly:
curl -N "http://127.0.0.1:18021/task/<task-id>/wait?timeout_s=3600"
```

The cloud supervisor blocks on that URL at **$0 token cost** and wakes reactively the
millisecond execution completes without polling loops or prompt re-sends.
Implemented in [`src/task/`](../src/task/).

### 4. Minimal FIFO TaskGate

A cancel-aware slot gate (`src/task/semaphore.rs`). Slots are cross-process leases on disk; waiters re-read their task record
while queued so a cancelled task frees its slot immediately, and RAII guards release
the slot on every exit path. `max_concurrent_tasks` defaults to **1** (the `N=1` local
GPU era) and is configurable for multi-slot endpoints.

### 5. Streaming Bounded Salvage & KV-Prefix Invariance

A degenerate-stream circuit breaker halts runaway output mid-stream; a bounded salvage
pass (`src/runner/salvage.rs`) recovers the session under two hard invariants:

- The salvage dispatch preserves the session's `reasoning_effort` unchanged and appends
  directives strictly to the prompt tail, so the KV-cache prefix stays valid and
  recovery costs seconds instead of a cold prefill.
- Salvage events dispatch to the live Trace UI (`castor trace`, `:18030`) as they
  happen, so a stalled run is observable while it is being salvaged.

### 6. Observation Masking & Context Ceilings

- **85% Tier-1 observation mask**: once accumulated history crosses 85% of
  `max_context`, stale tool observations are masked while the system/user prefix stays
  byte-stable, preserving 97–99.6% KV-cache prefix reuse (`src/runner/context.rs`).
- **Resume watermark**: persisted histories resume while within the ceiling-aligned
  watermark and roll over with a `[Prior Session Summary]` block (carrying a grounded
  `Mutated files:` receipt) once over budget.

### 7. Lean 8-Tool Core

Eight core tools cover all workspace execution without bloat:

```
read_file · write_file · edit_file · list_dir · search_code · bash · web_search · web_fetch
```

Git operations (`git status`, `diff`, `log`, `commit`) and ad-hoc Python run natively through `bash`. One optional feature gate extends capabilities:

- `ast`: Structural `ast_search` and `ast_replace` via ast-grep with automatic syntax rollback (enabled by default).

The crate surface is lean: `default = ["mcp", "ast"]` — nothing else.

On top of the workspace tools, every build advertises the **`finish` control-flow termination tool**: it is *not* a workspace action (the session runner intercepts it after Phases 1→2→3 — and resolves the terminal outcome, never dispatching it to the executor). Its non-empty `summary` argument becomes the final report, so a model ends a session by calling `finish` rather than ending with plain text alone. Bounded plain-text nudges, a one-shot empty-`summary` rejection, and a one-shot unverified-code-edit verification intercept keep the loop honest and loop-proof.

### 8. Lazy Skills Engine

Compatible with the [`agentskills.io`](https://agentskills.io) `SKILL.md` standard. Skills are
indexed in the system prompt with just their name and summary, and loaded on demand only when
the active task requires them. This preserves the **Turn-1 KV prefix cache** across tasks in the
same workspace so repeat prompts avoid full re-prefill penalties.

### 9. Native Windows + Native POSIX

There is no WSL bridging anywhere. The shell sandbox uses Windows Job Objects on Windows
and POSIX process-tree kills on Linux/macOS; the AST gate and path containment run
identically on both platforms.

---

## Telemetry Projection

`<state>/sessions/*/events.jsonl` and the terminal task records are the only
authority. `castor stats` folds them into `telemetry/stats.json` on demand and
persists the result; the projection cache is keyed by `(size, mtime)` so
appended dispatches and task status transitions invalidate it.

- Cache-read tokens come from engine usage only.
- Decode and prefill speed come from engine-reported timings when the serving
  engine publishes them (e.g. llama.cpp `timings`, SGLang `meta_info`, or vLLM
  per-request `metrics`). Sessions recorded before those fields existed are
  backfilled per session from engine-measured request traces.

---

## The Canonical Reference Stack

The deployment these numbers come from: **Qwen4-35B-A3B (`UD-IQ4_XS`)** on native
Windows **Strata** (`qwen4-opt` + causal `DFlash2` speculative decoding, `int8` KV
with `65K` resident, `--no-prefill-borrow`, `temp=1.0`, `reasoning_effort=high`, zero
SSD KV writes, `N=1`, `262,144` daily context window; Qwen4 is natively `1,048,576`
context, with `seppia --quant kv=seal2 --ctx 1048576` available as a specialty 1M
engine).

Verified Strata benchmarks: **259.3 tok/s** @ 41K, **250.3 tok/s** @ 96K, **240.0 tok/s**
@ 129K, **202.6 tok/s** @ 249K; **0.577s TTFT / 270.3 tok/s** on cached `41K → +1.7K`
Castor turns; **5/5** multi-needle recall at both `131K` and `245K`; `22.79 GiB` VRAM,
`6–9.8 GB` RAM.

The 92-day production ledger (`4 Sep – 5 Dec 2026`, live `castor stats`): **64,908 turns**,
**1,523 sessions**, **89,577 tool calls** (97.4% success), **3.73B tokens** (3.65B prompt,
3.41B cached = **94.2%** cache hit), **76.8M output tokens**. Primary peer-equivalent
counterfactual (Claude Sonnet 5 / GPT-6.2-Sol, 5-min cache TTL): **$1,979.49** cloud API
vs **$11.34** local power (62.99 kWh @ $0.18/kWh) — **$1,968.15 saved** (99.43% lower,
177x cheaper). The same workload priced at flagship tiers models to **$3,280.65**
(Claude Opus 5.5 / Gemini 4 Argon) and **$6,561.29** (GPT-6.2-Astra / Opus 5.5 Fast).