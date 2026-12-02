<div align="center">

<a href="#the-receipts">
  <img src="docs/assets/hero-savings.svg"
       alt="Castor: 99.4% below cloud list price. $1,810.65 at Claude Sonnet 5 rates vs $10.62 in local electricity over 88 days and 3.26B tokens, at 111.2 tok/s decode."
       width="100%">
</a>

# Castor

### Keep your frontier model. Stop paying it to read files.

Castor lets Claude Code, Antigravity, and Cursor hand the grunt work (reading, grepping, editing, running tests) to a model on **your own GPU**.<br>
The cloud model still does the thinking. Your cloud bill drops to almost nothing.

<p>
  <a href="https://www.npmjs.com/package/mcp-castor"><img alt="npm" src="https://img.shields.io/badge/npm-mcp--castor-d97706?logo=npm&logoColor=white"></a>
  <a href=".github/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/badge/CI-Passing-1d4ed8?logo=githubactions&logoColor=white"></a>
  <a href="https://www.rust-lang.org/"><img alt="Rust" src="https://img.shields.io/badge/Rust-2024_Edition-1d4ed8?logo=rust&logoColor=white"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-AGPL--3.0-161e2e"></a>
</p>

```bash
npx -y mcp-castor install --client all
```

<sub>One command. Registers with every MCP client it finds. No config file needed.</sub>

</div>

---

## Where your tokens actually go

Watch a cloud coding agent work and you'll see that **most of what you pay for isn't thinking.** It's the agent reading 20 files, grepping, running `cargo test`, and reading the logs. Then every one of those outputs gets **sent again and billed again on every later turn.**

Castor splits the job in two:

| | Cloud-only agent | **With Castor** |
|---|---|---|
| Planning & architecture | Frontier model | **Frontier model** (unchanged) |
| Reading, grepping, editing, testing | Frontier model, billed per token, every turn | **Your local GPU, \$0 in tokens** |
| What reaches the cloud | Every raw log and file dump | **Only the short, verified result** |
| Cloud context window | Fills up with terminal noise | **Stays clean** |

> **You keep frontier-quality planning. You stop paying frontier prices for `cat` and `grep`.**

---

## The receipts

These numbers come from `castor stats`, which projects the session ledger
plus the historical baseline. The window covers **4 Sep to 30 Nov 2026**, including 432 earlier
sessions folded in from the historical baseline (`--live-only` restricts the
card to ledgers still on disk).

<div align="center">

| | |
|---:|:---|
| **\$1,810.65** | Claude Sonnet 5 API list price for the same workload (\$2 uncached / \$0.20 read / \$2.50 write after the 5-minute TTL / \$10 output per MTok) |
| **\$10.62** | local electricity upper bound: 59.0 kWh at 250 W over 236 h of session wall clock, \$0.18/kWh |
| **\$1,800.03** | below list price, a **99.41% margin** |
| **3.26 B** | tokens processed locally instead of billed |
| **57,478** | agent turns across 1,393 sessions |
| **97.3%** | tool-call success rate across 79,035 calls |
| **93.8%** | KV prefix-cache hit rate on cache-eligible prompt tokens |

</div>

Velocity: **111.2 tok/s token-weighted decode**, **914 tok/s fresh prefill**, and **12.8k tok/s effective ingestion** including cache reads.
New vLLM sessions report these natively (`--enable-per-request-metrics`), as do
llama.cpp (`timings`) and SGLang (`meta_info`). Sessions recorded before those
timings existed are backfilled per session from 3,176 engine-measured vLLM
requests; the card labels the
backfilled turns and `telemetry/velocity_backfill.json` records the method.

Run `castor stats --verify` yourself: it re-derives with the projection cache
disabled and fails on any drift.

The dated Nov 2026 report and its dashboard screenshot are kept under
[`docs/archive/`](docs/archive/); their figures used full-rate prompt pricing
and do not reproduce.

---

## See it work

<div align="center">
<a href="docs/assets/demo.mp4">
  <img src="docs/assets/demo.webp"
       alt="Castor in action: cloud architect dispatches, local engine executes" width="100%">
</a>
<sub>The cloud model plans → Castor runs the edit-and-test loop locally → a short, verified result goes back. <a href="docs/assets/demo.mp4">Watch in 1080p60</a>.</sub>
</div>

---

## Why engineers trust it

- **Built in Rust and fast.** Tool calls run in-process in under 0.1 ms, with no network round trip per `grep`.
- **Sandboxed by default.** A zero-trust containment pipeline blocks path escapes, symlink tricks, and destructive shell commands before anything runs.
- **Hard to wedge.** A pre-flight check rejects oversized "mega-prompts". A token-budgeted scheduler keeps concurrent tasks from overloading your VRAM. A stream guard kills runaway output loops.
- **No polling bill.** Long tasks hand back a wait hook, so your cloud agent sleeps for \$0 and wakes up the moment the work is done.
- **Works with what you already run.** Any OpenAI-compatible engine works, and it's auto-detected.

<div align="center">

| Cloud clients | Local engines |
|:---:|:---:|
| Claude Code · Google Antigravity · Cursor · Claude Desktop · any MCP client | vLLM · llama.cpp · LM Studio · SGLang · Ollama · any OpenAI-compatible `/v1` |

</div>

---

## Get started in 60 seconds

**1. Install**

```bash
npx -y mcp-castor install --client all
```

**2. Point it at your engine.** If your engine is on the default `127.0.0.1:18020`, Castor finds it automatically. If not:

```bash
export CASTOR_BASE_URL="http://127.0.0.1:1234/v1"   # e.g. LM Studio
```

**3. Ask your cloud agent as usual**

> *"Refactor the auth middleware to use JWT and verify with `cargo test` using castor."*

That's it. For engine profiles, manual MCP config, and per-engine notes, see **[Getting Started](docs/getting-started.md)**.

---

## Documentation

| | |
|---|---|
| 🚀 **[Getting Started](docs/getting-started.md)** | Install, manual MCP config, engine setup, supported clients and engines |
| 🧠 **[Architecture](docs/architecture.md)** | DGI firewall, zero-turn lifecycle, token-budget semaphore, stream proxy, Evo, MCP tool surface |
| 🛡️ **[Security](docs/security.md)** | The zero-trust workspace containment pipeline |
| ⌨️ **[CLI & Development](docs/cli.md)** | Command reference, building from source, test gate |
| ⚙️ **[Engine Profiles](docs/engine-profiles.md)** · **[llama.cpp](docs/llama-cpp.md)** | Serving-engine tuning and managed `llama-server` |

---

## License

**[AGPL-3.0](LICENSE)** open source. Network-deployed modifications must publish their source.

**Commercial dual-licensing** is available for proprietary embedding without copyleft obligations. Contact [`m.abdullah.ali.2523@gmail.com`](mailto:m.abdullah.ali.2523@gmail.com).
