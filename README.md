<p align="center">
  <a href="https://usecastor.github.io">
    <picture>
      <source srcset="docs/assets/logo-dark.svg" media="(prefers-color-scheme: dark)">
      <source srcset="docs/assets/logo-light.svg" media="(prefers-color-scheme: light)">
      <img src="docs/assets/logo-light.svg" alt="Castor" width="260">
    </picture>
  </a>
</p>

<p align="center">
  <strong>Private LLM infrastructure without the cloud tax.</strong><br>
  Keep your frontier model for planning. Run file reads, greps, edits, and tests on your own GPU inside a zero-trust Rust sandbox.
</p>

<p align="center">
  <a href="https://www.npmjs.com/package/mcp-castor"><img alt="npm" src="https://img.shields.io/npm/v/mcp-castor?style=flat-square&color=0F52EE"></a>
  <a href="https://github.com/usecastor/castor/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/usecastor/castor/ci.yml?style=flat-square&label=CI"></a>
  <a href="https://www.rust-lang.org/"><img alt="Rust 2024" src="https://img.shields.io/badge/Rust-2024-0B1324?style=flat-square&logo=rust&logoColor=white"></a>
  <a href="LICENSE"><img alt="License AGPL-3.0" src="https://img.shields.io/badge/License-AGPL--3.0-0B1324?style=flat-square"></a>
</p>

<p align="center">
  <a href="https://usecastor.github.io">Website</a> ·
  <a href="https://usecastor.github.io/proof/">92-Day Proof</a> ·
  <a href="https://usecastor.github.io/deployments/">Deployment Atlas</a> ·
  <a href="https://usecastor.github.io/security/">Security</a> ·
  <a href="docs/README.md">Docs</a>
</p>

<p align="center">
  <a href="https://usecastor.github.io">
    <img src="docs/assets/alpine-banner.webp" alt="Castor — Alpine Mineral & Glacial Cobalt" width="100%">
  </a>
</p>

---

Castor is an in-process agent microkernel written in Rust. It exposes three MCP tools over stdio (`castor_coworker`, `castor_task`, `castor_server`) so cloud coding agents—or local orchestrators—can delegate multi-turn workspace execution to any OpenAI-compatible local or VPC serving engine.

## Quickstart

Register Castor with every detected MCP client in one command:

```bash
npx -y mcp-castor install --client all
```

Or install globally / build from source:

```bash
# Global npm CLI
npm install -g mcp-castor
castor install --client all        # add --rules to sync canonical CLAUDE.md / GEMINI.md

# From source (Rust 2024, Node 22+ for npm shim)
cargo build --release
```

Verify your local engine and ask your agent to use Castor:

```bash
castor server status    # probes 127.0.0.1:18020/v1 automatically
castor contracts        # audit every Cloud-/Local-facing LLM contract
castor contracts --check  # fail on doc/contract drift (CI gate)
```

> *"Refactor the auth middleware to use JWT and verify with `cargo test` using castor."*

Castor speaks one wire contract: **any OpenAI-compatible `/v1/chat/completions` endpoint** with SSE streaming, a top-level `reasoning_effort` field, universal `/health` + `/v1/models` discovery, exact Strata token counting via `POST /v1/messages/count_tokens`, and a single-forward-pass 1-token logit DGI probe (binary ADMIT/REJECT). There are zero hardcoded backend switches — Strata, Seppia, llama.cpp, vLLM, SGLang, Ollama, or any other OpenAI-compatible API all work identically.

Point Castor at your engine in a single flat `~/.castor/config.json` (`#[serde(deny_unknown_fields)]` — unknown keys fail fast):

```json
{
  "base_url": "http://127.0.0.1:18020/v1",
  "launch_command": "start-your-engine-here",
  "stop_command": "stop-your-engine-here",
  "extra_body": { "chat_template_kwargs": {} }
}
```

`launch_command` / `stop_command` are optional managed lifecycle hooks: on Windows, the spawned server inherits the console handle safely and its process tree is tracked via `<state>/engine.pid` so a later `castor server stop` can terminate exactly the tree Castor started.

---

## How it works

In a cloud-only agent, every file read, grep, and test log gets re-sent and re-billed on every turn. Castor keeps the high-level plan in the cloud (or a local orchestrator) and executes the raw tool loop locally at \$0 in API tokens.

<p align="center">
  <a href="docs/architecture.md">
    <img src="docs/assets/architecture.svg" alt="Castor execution architecture" width="100%">
  </a>
</p>

| Dimension | Cloud-only agent | **Castor Hybrid** | **Local-only (with local host)** |
|---|---|---|---|
| **Planning & review** | Frontier model | **Frontier model** (unchanged) | Local orchestrator (`opencode`, `goose`, `aider`) |
| **File, grep, edit & test loop** | Frontier API, re-billed every turn | **Your local / VPC GPU (\$0 tokens)** | **Your local / VPC GPU (\$0 tokens)** |
| **Raw logs & file dumps** | Sent to cloud on every turn | **Stays inside workspace / GPU** | **Stays inside perimeter** |
| **Context window** | Fills with terminal noise | **Only short verified results return** | Isolated to local engine |
| **Execution safety** | Host-dependent | **Zero-trust path + shell sandbox, Windows Job Object / POSIX tree kill, AST gate** | Same containment |

See [docs/architecture.md](docs/architecture.md) for the full microkernel specification.

---

## Canonical serving stack (RTX 3090 24 GB, native Windows)

The reference deployment runs **Qwen4-35B-A3B (`UD-IQ4_XS`)** on native Windows **Strata** with causal `DFlash2` speculative decoding — `qwen4-opt` engine, `int8` KV with `65K` resident, `--no-prefill-borrow`, `temp=1.0`, `reasoning_effort=high`, zero SSD KV writes, `N=1`, and a `262,144` daily context window (Qwen4 itself is natively `1,048,576` context; `seppia --quant kv=seal2 --ctx 1048576` is available as a specialty 1M engine).

Verified Strata benchmarks:

| Measurement | Value |
|---|---|
| Decode @ 41K context | **259.3 tok/s** |
| Decode @ 96K | **250.3 tok/s** |
| Decode @ 129K | **240.0 tok/s** |
| Decode @ 249K | **202.6 tok/s** |
| Cached Castor turn (`41K → +1.7K`) | **0.577s TTFT / 270.3 tok/s** |
| Multi-needle recall | **5/5 at 131K and 245K** |
| Memory | `22.79 GiB` VRAM, `6–9.8 GB` RAM |

---

## Measured 92-day ledger & benchmarks

Figures below come from the live `castor stats` derivation across **4 Sep – 5 Dec 2026** (92 days) on the single-developer workstation above: `RTX 3090 24 GB`, `Qwen4-35B-A3B UD-IQ4_XS`, native Windows Strata. The ledger is penny-for-penny reproducible from the on-disk session JSONL.

| Metric | Measured value | Notes |
|---|---:|---|
| **Turns** | **64,908** | Across 1,523 sessions |
| **Tool calls** | **89,577** | 97.4% success rate |
| **Total tokens** | **3.73B** | 3.65B prompt, 76.8M output |
| **KV prefix-cache hit** | **94.2%** | 3.41B cached tokens (aggregate) |

Empirical prompt depth (38,654-turn corpus audit): `p50 = 42.5K`, `p90 = 98.7K`, `p99 = 134.8K`, `max = 244.1K` (`0%` beyond 262K); `77.0%` of sessions run strictly solo (`N=1`).

### Primary counterfactual: peer coding equivalent

At Claude Sonnet 5 / GPT-6.2-Sol list rates (`$2.00` in / `$0.20` cache read / `$2.50` 5-min write / `$10.00` out per 1M):

| Cost path | Value | Notes |
|---|---:|---|
| **Cloud API equivalent** | **\$1,979.49** | \$0.531 per 1M tokens |
| **Local power** | **\$11.34** | 62.99 kWh @ \$0.18/kWh — \$0.0030 per 1M tokens (conservative wall-clock @ 250W) |
| **Net saved** | **\$1,968.15** | 99.43% lower — 177x cheaper |

### Multi-tier offload savings ladder

The exact same 3.73B-token workload with the same 5-min cache TTL split, priced at each tier's peer models:

| Tier | Peer models (`$in / $cache read / $5-min write / $out` per 1M) | Cloud equivalent |
|---|---|---:|
| **1. Peer coding equivalent** | Claude Sonnet 5 / GPT-6.2-Sol (`$2 / $0.20 / $2.50 / $10`) | **\$1,979.49** |
| **2. Flagship architect offload** | Claude Opus 5.5 / Gemini 4 Argon (`$4 / $0.20 / $5 / $20`) | **\$3,280.65** |
| **3. Heavy / fast flagship offload** | GPT-6.2-Astra / Opus 5.5 Fast (`$8 / $0.40 / $10 / $40`) | **\$6,561.29** |

### Repo-level coding benchmarks (contamination-free)

Qwen4-35B-A3B (`3B` active, RTX 3090, Strata DFlash2) measured on repo-level suites that exclude the model's training corpus:

| Benchmark | Qwen4-35B-A3B | Context |
|---|---:|---|
| **DeepSWE v1.1** (Datacurve, 113 original tasks across 91 repos) | **61.8%** | Sits squarely in the `54%–65%` Claude Sonnet 5 / Opus 4.8 / GPT-5.5 band; beats dense Qwen3.8-27B (`42.2%`), 125B Qwen3.8-Flash-Next (`58.7%`), Inkling 2 Mini (`48.2%`) |
| **NL2Repo** (multi-file repo implementation & bug fixes) | **51.7%** | Beats Claude Opus 4.6 (`49.8%`), Qwen3.7-Max (`47.6%`), GPT-5.4/GLM-5.1 (`41%–43%`) |
| **Terminal-Bench 4.1** | **21.2%** | Nearly 4x Qwen3.8-27B's `5.6%` |
| **APEX-Agents v1.1** | **59.0%** | — |

Reproduce the ledger check locally (`--live-only` restricts to sessions still on disk, `--verify` re-derives cold and fails on drift):

```bash
castor stats --verify
```

Full methodology, tool distribution, and GPU sizing recipes are published at [usecastor.github.io/proof](https://usecastor.github.io/proof/) and [usecastor.github.io/deployments](https://usecastor.github.io/deployments/).

---

## Supported clients & engines

### Clients

| Client | Integration | Status |
|---|---|---|
| **Claude Code** | `castor install --client claude` | Supported (writes `~/.claude.json`) |
| **Google Antigravity** | `castor install --client antigravity` | Supported (writes `~/.gemini/config/mcp_config.json`) |
| **Cursor / Codex / Claude Desktop** | Manual stdio MCP config | Documented |
| **opencode / goose / aider** | Local orchestrator over stdio MCP | Local-only loop |
| **Any stdio MCP client** | Standard `mcpServers` block | Supported |

<details>
<summary>Manual stdio MCP configuration (Cursor, Codex, Claude Desktop)</summary>

```json
{
  "mcpServers": {
    "castor": {
      "command": "npx",
      "args": ["-y", "mcp-castor", "mcp"]
    }
  }
}
```

</details>

### Serving engines

Castor has **no backend matrix**. Discovery is universal: `GET /v1/models` binds the model id and `max_model_len`, `/health` confirms readiness, and an OpenAI `json_schema`-constrained probe drives DGI admission. Every engine below is configured the same way:

| Engine | Notes |
|---|---|
| **Strata** (native Windows / POSIX) | Canonical reference stack (`qwen4-opt` + causal `DFlash2`) |
| **Seppia** | Specialty 1M-context engine (`kv=seal2`, `--ctx 1048576`) |
| **llama.cpp** (`llama-server`) | `--jinja` tool calling; managed via `launch_command` / `stop_command` |
| **vLLM** | `--enable-per-request-metrics` publishes engine timings |
| **SGLang** | `meta_info` publishes engine timings |
| **Ollama** | OpenAI-compatible API |
| **Any OpenAI-compatible endpoint** | Point `base_url` at it; `extra_body` passes exotic knobs through |

Loopback ports: `:18020` serving engine (your engine's port), `:18021` long-poll wait server, `:18030` local trace UI.

---

## Runtime & security model

<p align="center">
  <a href="docs/security.md">
    <img src="docs/assets/security_sandbox.svg" alt="Castor containment pipeline" width="100%">
  </a>
</p>

- **In-process Rust runtime:** Core worker tools (`read_file`, `write_file`, `edit_file`, `list_dir`, `search_code`, `bash`, `web_search`, `web_fetch`) run in-process without per-tool subprocess overhead. Optional Cargo gates add `ast_search` / `ast_replace` (`ast`, enabled by default).
- **DGI mega-prompt firewall:** A 1-forward-pass probe with the OpenAI `json_schema` response format rejects overloaded multi-subsystem prompts before they burn GPU compute or lease a slot; warm continuations bypass the probe with zero overhead.
- **Minimal FIFO `TaskGate`:** A cancel-aware slot gate (RAII slot guards, cross-process lease file) defaults to `max_concurrent_tasks = 1` for `N=1` local GPUs and is configurable for multi-slot endpoints.
- **Zero-trust shell sandbox:** Windows Job Object / POSIX process-tree kill, bounded 2s normal-exit pipe drain, and command-position refusal of `nohup` / `setsid` / `disown` — a detached grandchild can never outlive the task it belongs to.
- **Streaming bounded salvage:** A degenerate-stream circuit breaker halts runaway output and a bounded salvage pass recovers the session with the session's `reasoning_effort` preserved unchanged (KV-cache prefix invariant) and live Trace UI dispatch.
- **Observation masking:** An 85% Tier-1 watermark masks stale tool observations while preserving 97–99.6% KV-cache prefix reuse.
- **Honest egress boundary:** Castor binds strictly to `127.0.0.1`, ships zero telemetry beacons or auto-updaters, and logs every tool verdict to an append-only JSONL ledger (`~/.castor/telemetry/`). `web_search` and `web_fetch` are compiled into the default build; compile-time web-tool exclusion and hash-chained audit verification are delivered in sovereign pilots.

---

## CLI & building from source

```bash
castor mcp                            # stdio MCP server (default entry point)
castor install --client all          # register with Claude Code and Antigravity
castor server <status|start|stop>    # manage the local serving engine lifecycle
castor stats [--live-only] [--verify] # derive telemetry ledger and cost counterfactual
castor wait <task-id>                # long-poll task completion (:18021 + disk fallback)
castor trace                         # local execution trace viewer (:18030)
castor config                        # print effective config (env > config.json > defaults)
castor status                        # run the status / long-poll HTTP server (singleton)
```

Verification gates from source:

```bash
cargo test --all-features
cargo clippy --all-targets --all-features -- -D warnings
```

---

## Documentation

| Guide | Covers |
|---|---|
| [Getting Started](docs/getting-started.md) | Installation, manual MCP config, and engine connection |
| [Architecture](docs/architecture.md) | Backend-agnostic wire contract, DGI, TaskGate, salvage, and MCP tools |
| [Security](docs/security.md) | Zero-trust containment pipeline and [SECURITY.md](SECURITY.md) |
| [CLI & Development](docs/cli.md) | Command reference, telemetry contract, and build gates |
| [FAQ](docs/faq.md) · [Commercial Deployments](docs/commercial-deployments.md) | Technical/commercial questions, on-prem guides |
| [Contributing](CONTRIBUTING.md) | Development workflow and PR requirements |

---

## Deployment services & license

Castor's open-source engine is licensed under **[AGPL-3.0](LICENSE)**; if your team needs inference sizing/tuning, a managed hybrid rollout, an air-gapped sovereign pilot, or commercial dual-licensing without copyleft obligations, see [usecastor.github.io/pricing](https://usecastor.github.io/pricing/) or contact [`m.abdullah.ali.2523@gmail.com`](mailto:m.abdullah.ali.2523@gmail.com).