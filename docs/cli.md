# CLI Reference & Development

## CLI Reference

```bash
# Model Context Protocol stdio server (default entry point)
castor mcp

# Register with MCP clients (claude | antigravity | all)
castor install --client all

# Manage the local serving engine lifecycle (status | start | stop)
castor server status

# Run the status / long-poll HTTP server (singleton, :18021)
castor status

# Wait for a background task to complete (long-poll HTTP + disk fallback)
castor wait <task-id> [--timeout-s 3600]

# Interactive Castor Trace visualizer web server (:18030)
castor trace

# Inspect effective configuration (env > config.json > defaults)
castor config

# Operational telemetry card (JSONL event ledger -> derived stats)
castor stats [-s 24h] [-d] [-j] [--extremes] [--live-only] [--verify]
```

See [`src/cli.rs`](../src/cli.rs) for the authoritative CLI definition.

`castor stats` is the source of the savings figures shown in the project README. Run it
against your own ledger to measure your own savings.

### Telemetry contract

- The session ledger is the authority. `stats.json` is a projection and is
  rewritten on every derivation.
- The projection cache is keyed by file size and mtime, including for
  sessions that already wrote `final`; `--verify` re-derives cold and exits
  non-zero on any mismatch.
- Cache-read tokens are counted only when the engine reports them. No ratio or
  previous-turn heuristics exist.
- Decode and prefill speed are engine-reported when the serving engine publishes
  per-request timings (e.g. llama.cpp `timings`, SGLang `meta_info`, or vLLM
  `--enable-per-request-metrics`). Plain OpenAI-compatible servers produce no
  velocity number. Sessions recorded before those fields existed are backfilled
  from engine-measured request traces; native timings always win, and the card
  labels the backfilled turn count.
- Cost uses the benchmark model's list price. The default is Claude Sonnet 5
  with a 5-minute cache TTL; cache reads only qualify for the read rate when the
  previous turn lands inside the TTL.
- Totals cover the whole recorded history by default. `--live-only` restricts
  the card to ledgers still on disk.
- Task totals include every terminal status found on disk, including statuses
  the registry does not model.

### Archiving

`castor archive` (state maintenance) moves, never deletes, stale dispatch
JobSpecs and log/scratch debris older than 14 days into
`<state>/archive/<epoch-ms>/`. Session ledgers and terminal task results stay
where they are: they are the telemetry authority.

---

## Building & Verification

```bash
# Clone repository
git clone https://github.com/usecastor/castor.git
cd castor

# Build release binary
cargo build --release

# Offline test gate (deterministic unit and integration harnesses)
cargo test --all-features

# Strict Clippy gate (zero warnings enforced)
cargo clippy --all-targets --all-features -- -D warnings
```

The crate surface is lean: `default = ["mcp", "ast"]`. The offline suite is
deterministic and never starts, probes, or restarts a serving engine; live GPU
suites are `#[ignore]`-gated.

The full environment-variable inventory and contributor contract live in
[`AGENTS.md`](../AGENTS.md) and [`CONTRIBUTING.md`](../CONTRIBUTING.md).