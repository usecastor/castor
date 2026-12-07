<p align="center">
  <a href="https://usecastor.dev">
    <picture>
      <source srcset="assets/logo-dark.svg" media="(prefers-color-scheme: dark)">
      <source srcset="assets/logo-light.svg" media="(prefers-color-scheme: light)">
      <img src="assets/logo-light.svg" alt="Castor" width="240">
    </picture>
  </a>
</p>

<p align="center">
  <strong>Private AI without the cloud tax.</strong><br>
  We replace $10k–$50k/month cloud AI bills and legacy GPU stacks with tuned 2026 open models and Castor's zero-trust Rust MCP runtime — across coding agents, internal DB/RAG analysts, SRE and log triage, and confidential document workflows. Keep your frontier model for planning; run the raw tool loop on your own GPU inside a zero-trust sandbox.
</p>

<p align="center">
  <a href="https://www.npmjs.com/package/mcp-castor"><img alt="npm" src="https://img.shields.io/npm/v/mcp-castor?style=flat-square&color=0F52EE"></a>
  <a href="https://github.com/usecastor/castor/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/usecastor/castor/ci.yml?style=flat-square&label=CI"></a>
  <a href="https://www.rust-lang.org/"><img alt="Rust 2024" src="https://img.shields.io/badge/Rust-2024-0B1324?style=flat-square&logo=rust&logoColor=white"></a>
  <a href="https://github.com/usecastor/castor/blob/main/LICENSE"><img alt="License AGPL-3.0" src="https://img.shields.io/badge/License-AGPL--3.0-0B1324?style=flat-square"></a>
</p>

<p align="center">
  <a href="https://usecastor.dev">Website</a> ·
  <a href="https://usecastor.dev/proof/">Proof Ledger</a> ·
  <a href="https://usecastor.dev/deployments/">Deployment Atlas</a> ·
  <a href="https://usecastor.dev/security/">Security</a> ·
  <a href="https://usecastor.dev/notes/">Field Notes</a>
</p>

<p align="center">
  <a href="https://usecastor.dev">
    <img src="assets/alpine-banner.webp" alt="Castor — Alpine Mineral & Glacial Cobalt" width="100%">
  </a>
</p>

---

### Quickstart

```bash
npx -y mcp-castor install --client all
```

- **In-process Rust runtime (`< 0.1 ms` tool dispatch):** Exposes `castor_coworker`, `castor_task`, and `castor_server` over stdio MCP so Claude Code, Antigravity, and Cursor can offload workspace execution to any OpenAI-compatible serving engine — `llamAmpere`, `llama.cpp`, `Strata`, `vLLM`, `SGLang` — on local or VPC GPUs.
- **Single-GPU floor, cluster ceiling:** The verified RTX 3090 reference stack (174.7 tok/s decode @ 14K, 4/4 needle recall, 500K daily context window) is the floor, not the ceiling — the same runtime, prompts, and caches scale to L40S, A100, H100, and multi-GPU VPC clusters.
- **DGI firewall & token-budget semaphore:** Rejects overloaded mega-prompts before they burn GPU compute, bounds concurrent KV cache allocation, and keeps cloud orchestrator contexts clean.
- **Zero-trust containment:** Five-layer canonical path validation, lexical shell scanning, Windows Job Object & POSIX process-group isolation, and a 27-grammar tree-sitter AST syntax gate with atomic rollback.

### Public Repositories

| Repository | Purpose | License |
|---|---|---|
| [`usecastor/castor`](https://github.com/usecastor/castor) | Core Rust MCP microkernel, 5-layer sandbox, AST syntax gate, token-budget semaphore, telemetry ledger, and `mcp-castor` npm shim | AGPL-3.0-only *(dual-license available)* |
| [`usecastor/usecastor.github.io`](https://github.com/usecastor/usecastor.github.io) | Public site, live production telemetry ledger, benchmark proof, field notes, and GPU deployment atlas | AGPL-3.0-only |
| [`usecastor/.github`](https://github.com/usecastor/.github) | Organization profile, Contributor License Agreement ([`CLA.md`](../CLA.md)), and security policy | — |

### Services & Security

- **Book a free 30-minute deployment review:** [cal.com/muhammad-abdullah-ali-castor/review](https://cal.com/muhammad-abdullah-ali-castor/review)
- **Inference tuning, hybrid rollouts, sovereign air-gapped pilots & commercial licensing:** [usecastor.dev/pricing](https://usecastor.dev/pricing/) or [`abdullah@usecastor.dev`](mailto:abdullah@usecastor.dev)
- **Security advisories:** Report privately via GitHub Security Advisories or [`security@usecastor.dev`](mailto:security@usecastor.dev)