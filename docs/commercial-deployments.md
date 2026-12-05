# Castor: Commercial & On-Premises Deployment Guide

> **Audience**: Enterprise DevSecOps Leads, CISO Teams, Engineering Directors, and Offshore Software Development Studios.  
> **Applicability**: DoD CMMC Level 2 enclaves, ITAR/CUI environments, FinTech/Healthcare, and private software house workstations.

---

## 1. Executive Summary

Castor provides an in-process, zero-trust autonomous agent microkernel that turns on-premises GPU infrastructure into an uncapped, 24/7 software engineering team. By pairing with any local OpenAI-compatible serving engine — the canonical reference stack being Qwen4-35B-A3B (`UD-IQ4_XS`) on native Windows Strata with causal `DFlash2` speculative decoding — Castor delivers:

- **Engine-reported throughput** when the serving engine publishes per-request timings; `castor stats` never infers velocity.
- **$0 Marginal API Cost on Local Execution**: Offloads bulk file reads, greps, edits, and test runs to local or VPC GPUs.
- **Loopback-Only Infrastructure & Containment**: Verified layered path containment, lexical shell scanner with detachment refusal, Windows Job Object / POSIX process-tree kill, and loopback-only listeners, with compile-time outbound web-tool exclusion delivered in sovereign pilots.
- **In-Memory AST Syntax Verification**: Pre-validates every code modification via 27 bundled tree-sitter grammars before disk commit, preventing repository breakage.

---

## 2. Supported Deployment Topologies

```mermaid
graph TD
    subgraph Topology1 ["Topology A: Local Team Appliance (Agencies & Dev Studios)"]
        WS["Office Workstation<br>(1x RTX 3090/4090 24GB)"]
        SRV["OpenAI-Compatible Serving Engine<br>(:18020) + Castor (:18021 wait / :18030 trace)"]
        GIT["Local Git Server<br>(GitLab / GitHub Enterprise)"]
        DEV1["Developer 1 (Claude Code / Cursor)"]
        DEV2["Developer 2 (Antigravity IDE)"]
        DEV3["Developer N (VS Code / CLI)"]
        
        DEV1 & DEV2 & DEV3 -->|Local Subnet MCP| SRV
        SRV <--> WS
        SRV <--> GIT
    end

    subgraph Topology2 ["Topology B: Air-Gapped Defense / SCIF Enclave"]
        SCIF["Disconnected Server Enclave<br>(No Internet Adapter)"]
        CAST_SEC["Castor Hardened Microkernel<br>(Signed Offline Bundle)"]
        AUDIT["Tamper-Evident JSONL Audit Ledger<br>(cATO / NIST 800-171 Compliance)"]
        
        SCIF --> CAST_SEC --> AUDIT
    end
```

### Topology A: Local Team Appliance (Software Agencies)
- **Target**: Boutique software engineering houses (10–50 developers) in regions like Pakistan, India, Eastern Europe, and LatAm.
- **Hardware Requirement**: A single shared workstation equipped with 1x NVIDIA RTX 3090 / 4090 (24GB VRAM) running the canonical Qwen4-35B-A3B Strata stack, or a small endpoint pool for multi-slot serving.
- **Connectivity**: Local office LAN. Developers connect over stdio or local network MCP without internet access.
- **Outcome**: Replaces expensive cloud seats, saves thousands monthly, and enables agencies to market "Zero-Egress Client IP Protection" to international clients.

### Topology B: Air-Gapped Defense Enclave (CMMC Level 2 & SCIF)
- **Target**: DoD contractors, aerospace firms, intelligence enclaves, and sovereign government agencies.
- **Hardware Requirement**: Certified on-premises server (1U/2U rackmount with NVIDIA A100/H100/L40S or RTX 6000 Ada).
- **Connectivity**: 100% disconnected / air-gapped network with physical network isolation.
- **Outcome**: Restores autonomous AI coding capabilities to developers inside classified or compliance-restricted enclaves where commercial cloud assistants (Claude, Copilot) are legally banned.

---

## 3. Deployment Checklist (Hybrid & Sovereign)

For teams deploying Castor on a workstation or shared GPU server:

### Step 1: Pre-Flight Hardware Verification
- GPU with $\ge 24\text{ GB}$ VRAM (NVIDIA CUDA Compute Capability $\ge 8.6$) for the canonical 35B-A3B stack.
- Host OS: native Windows 11 or native POSIX (Linux/macOS). Castor runs natively on both — there is no WSL layer.
- Storage: fast NVMe SSD for model weights (the reference stack keeps KV resident in VRAM with zero SSD KV writes).

### Step 2: Serving Engine Initialization
Launch any OpenAI-compatible server on `127.0.0.1:18020`. The canonical reference stack is **Qwen4-35B-A3B (`UD-IQ4_XS`)** on native Windows **Strata** (`qwen4-opt` + causal `DFlash2` speculative decoding): `int8` KV with `65K` resident, `--no-prefill-borrow`, `temp=1.0`, `reasoning_effort=high`, `N=1`, `262,144` daily context window. Verified benchmarks: 259.3 / 250.3 / 240.0 / 202.6 tok/s at 41K / 96K / 129K / 249K context, 0.577s TTFT on cached turns, 22.79 GiB VRAM.

Alternatively, llama.cpp, vLLM, SGLang, Ollama, Seppia (specialty 1M-context engine), or any other OpenAI-compatible API work identically — Castor has zero hardcoded backend switches.

### Step 3: Castor Microkernel Configuration
One flat file at `~/.castor/config.json` (Windows: `C:\Users\<user>\.castor\config.json`), `deny_unknown_fields`:

```json
{
  "base_url": "http://127.0.0.1:18020/v1",
  "api_key": "local-token",
  "max_concurrent_tasks": 1,
  "boot_timeout_secs": 180,
  "launch_command": "your-engine-start-command",
  "stop_command": "your-engine-stop-command"
}
```

`max_concurrent_tasks` defaults to 1 (`N=1` single-GPU); raise it only for multi-slot endpoints. `extra_body` is available for exotic engine knobs. Verify with `castor server status` and `castor config`.

### Step 4: IDE & Client Integration
Register Castor across developer machines:
```bash
# Auto-register with Claude Code and Antigravity IDE:
castor install --client all
```
The client now dispatches tasks directly into Castor's containment sandbox.

---

## 4. Verification & Boundary Controls

Every sovereign pilot includes:
1. **Outbound Egress Attestation**: Compile-time web-tool exclusion (`web_search`/`web_fetch` removed) plus reproducible socket inspection (`ss`, `netstat`) verifying loopback-only listeners.
2. **Signed Runbook & Offline Bundle**: Checksums, install/rollback scripts, and SSO/SAML integration for the pilot seats.
3. **Hash-Chained Audit Ledger**: Extends the shipped append-only JSONL session log (`~/.castor/telemetry/`) with hash chaining and audit verification.

---

## 5. Commercial Services & Licensing

- **Open-Source Core**: AGPL-3.0 (`castor` binary + `mcp-castor` npm shim).
- **Deployment X-ray**: `$2,500` fixed (5 business days) — benchmark three candidate stacks on your GPU and hand over the winning launch config.
- **Performance Sprint**: `$8,500` fixed (10 business days) — engine, quantization, batching, prefix cache, and speculative decode tuning (no fee if agreed metric is not improved).
- **Hybrid Rollout**: `$5,500` fixed (5 business days, up to 10 seats) — Castor, engine wiring, team routing, and sandbox policy configured together.
- **Team License**: `$29 / seat / month` (minimum 5 seats) for packaged hybrid deployments.
- **Sovereign Pilot**: `$18,000` fixed (4 weeks, up to 10 seats) — air-gapped build, local orchestrator integration, hash-chained audit ledger, SSO/SAML, and egress attestation.

*Inquiries & Pilot Bookings*: [`m.abdullah.ali.2523@gmail.com`](mailto:m.abdullah.ali.2523@gmail.com) | [`https://usecastor.github.io`](https://usecastor.github.io)