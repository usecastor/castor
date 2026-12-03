# Castor: Frequently Asked Questions (FAQ)

> Comprehensive technical, commercial, and regulatory FAQ for Castor Technologies.

---

## 1. Technical & Architecture Questions

### Q1: Why did you build Castor in Rust instead of Python?
**A**: Most AI agent frameworks (e.g. LangChain, CrewAI, AutoGen, OpenHands) are written in Python or TypeScript. While easy to prototype, they suffer from high memory overhead, unpredictable garbage collection pauses, fragile subprocess management, and poor sandbox security.  
Castor is written in Rust (2024 edition) as an in-process agent microkernel. It dispatches tool calls in sub-millisecond time (<0.1ms), enforces strict memory safety via `mimalloc`, and embeds tree-sitter AST parsers directly into memory without spawning external child processes for every edit.

### Q2: What is the `Qwen3.8-27B` serving recipe?
**A**: Our primary single-workstation recipe runs `Qwen3.8-27B-W4A16-AutoRound` on `vLLM`:
1. **AutoRound W4A16 Quantization**: Fits the 27B dense model cleanly inside 24 GB VRAM (`RTX 3090 / 4090 / 5090`) with `150K`–`262K` context.
2. **Engine-Measured Throughput**: Throughput is read strictly from engine-reported per-request timings (`vLLM --enable-per-request-metrics`, `llama.cpp timings`, `SGLang meta_info`), with older sessions labelled as backfilled. Across the 88-day ledger (`4 Sep – 1 Dec 2026`), token-weighted decode averaged `111.1 tok/s` (`127 tok/s` single-stream peak), `914 tok/s` fresh prefill, and `3,659 tok/s` effective ingestion.
3. **PagedAttention & Prefix Caching**: Keeps the Turn-1 system prompt and workspace skeleton stable across turns; across the 88-day ledger, `93.9%` of cache-eligible prompt tokens were served from KV cache.

### Q3: How does the In-Memory AST Syntax Gate work?
**A**: When an autonomous agent attempts to edit a file via `edit_file` or `ast_replace`, Castor applies the diff in memory and immediately parses the rewritten buffer using `tree-sitter`. If the tree contains any `ERROR` or `UNDEFINED` syntax nodes, the write is aborted and an error is returned to the model with the exact parse failure coordinates. This guarantees that hallucinated syntax errors never corrupt the user's repository on disk.

### Q4: How does the 5-Layer Sandbox prevent escapes?
**A**: Castor enforces a defense-in-depth pipeline tested against 137 attack vectors:
1. **Layer 1: Lexical Normalizer** (strips null bytes, resolves tilde prefixes, collapses relative `.` and `..` dots).
2. **Layer 2: Canonical Root Guard** (locks execution to the canonicalized workspace root).
3. **Layer 3: Symlink Realpath Resolver** (resolves symlinks to their physical inode; aborts if the real path points outside the root).
4. **Layer 4: Out-of-Tree Refusal** (rejects any attempt to read, write, or list outside the workspace boundary).
5. **Layer 5: Binary File Sniffer** (inspects magic numbers to prevent dumping raw binary bytes into string buffers).
6. **Shell Lexical Scanner**: A regex/tokenizing security gate in `shell.rs` that blocks destructive commands (`rm -rf /`, `mkfs`, fork bombs, device writes, and sudo elevation) before execution.

---

## 2. Commercial, Pricing & ROI Questions

### Q5: "Claude Haiku 5.5 is $0.10 per million tokens. Why should I buy a GPU?"
**A**:
1. **Autonomous Volume**: Autocomplete uses 500 tokens. An autonomous agent uses millions of tokens across a complex task. The 88-day ledger (`4 Sep – 1 Dec 2026`) processed **3.30 billion tokens**. At Claude Sonnet 5 list rates (`$3` uncached / `$0.30` cache read / `$15` output per 1M), that workload models to **$2,617.90** (`93.9%` of cache-eligible prompt tokens are cache reads) vs **$12.31** in local electricity (`68.4 kWh` at `250 W`, `$0.18/kWh`; hardware excluded).
2. **Regulatory & Egress Compliance**: In air-gapped or NDA-bound environments where code cannot leave the network boundary, a local orchestrator (`opencode`, `goose`, `aider`) paired with Castor's sovereign pilot keeps execution, tools, and inference inside your perimeter.
3. **Operating Safety**: Raw inference endpoints provide tokens, not a sandbox. Castor wraps local execution in a 5-layer path containment pipeline, lexical shell scanner, Linux 5.13+ Landlock confinement, 27-grammar tree-sitter AST gate, and a token-budgeted slot semaphore.

### Q6: What deployment services do you offer?
**A**: Alongside the free AGPL-3.0 open-source engine, Castor Technologies offers fixed-scope engagements published at [usecastor.github.io/pricing](https://usecastor.github.io/pricing/):
- **Deployment Review (Free, 30 min):** Go / no-go assessment on your hardware, stack, and token profile.
- **Deployment X-ray ($2,500 fixed, 5 business days):** Benchmarks three candidate stacks on your GPU and delivers the winning launch config and report.
- **Performance Sprint ($8,500 fixed, 10 business days):** Tunes engine, quantization, batching, and prefix caching against your workload (no fee if the agreed metric is not improved).
- **Hybrid Rollout ($5,500 fixed, 5 business days):** Wires Castor, your engine, routing, and sandbox policy for up to 10 seats.
- **Sovereign Pilot ($18,000 fixed, 4 weeks):** Air-gapped build with outbound web tools excluded, local orchestrator integration, hash-chained audit ledger, SSO/SAML, and egress attestation (up to 10 seats).

### Q7: What are the commercial licensing options?
**A**:
- **Open-Source Core**: Free under [AGPL-3.0](../LICENSE).
- **Team License**: `$29 / seat / month` (minimum 5 seats) for packaged hybrid deployments.
- **Commercial Dual-License**: Available for proprietary embedding without AGPL copyleft obligations. Contact [`m.abdullah.ali.2523@gmail.com`](mailto:m.abdullah.ali.2523@gmail.com).

---

## 3. Compliance & Enterprise Security Questions

### Q8: Does Castor make external network calls?
**A**: Castor ships zero telemetry beacons, zero auto-updaters, and zero crash reporters, and binds its local engine, status, and proxy ports strictly to `127.0.0.1` (`:18020–:18022`). However, the default open-source build **does** compile in `web_search` and `web_fetch` in the worker tool core; compile-time outbound web-tool exclusion and verifiable egress attestation (`ss` / `netstat` / socket capture) are delivered as part of the Sovereign Pilot. See [usecastor.github.io/security](https://usecastor.github.io/security/).

### Q9: How does Castor support regulated audit requirements?
**A**: Castor ships a 5-layer path sandbox + lexical shell scanner (`137` regression vectors: `123` blocked, `14` allowed), an in-memory 27-grammar tree-sitter AST gate, and an append-only JSONL ledger (`~/.castor/telemetry/`) recording tool verdicts and token timings. Hash-chained audit verification (`castor audit verify`), SSO/SAML, and signed offline bundles are delivered in the Sovereign Pilot. We do not claim SOC 2, ISO 27001, CMMC, or cATO certifications.
