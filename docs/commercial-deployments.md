# Castor: Commercial & On-Premises Deployment Guide

> **Audience**: Enterprise DevSecOps Leads, CISO Teams, Engineering Directors, and Offshore Software Development Studios.  
> **Applicability**: DoD CMMC Level 2 enclaves, ITAR/CUI environments, FinTech/Healthcare, and private software house workstations.

---

## 1. Executive Summary

Castor provides an in-process, zero-trust autonomous agent microkernel that turns on-premises GPU infrastructure into an uncapped, 24/7 software engineering team. By pairing with local OpenAI-compatible serving engines (such as vLLM or llama.cpp) running Qwen3.8-27B with Multi-Token Prediction (MTP), Castor delivers:

- **Engine-reported throughput** across concurrent developer streams; `castor stats` shows decode/prefill only when the serving engine publishes per-request timings.
- **$0 Marginal API Cost on Local Execution**: Offloads bulk file reads, greps, edits, and test runs to local or VPC GPUs.
- **Loopback-Only Infrastructure & Containment**: Verified 5-layer path containment, lexical shell scanner, Linux Landlock confinement, and loopback-only listeners (`127.0.0.1:18020–18022`), with compile-time outbound web-tool exclusion delivered in sovereign pilots.
- **In-Memory AST Syntax Verification**: Pre-validates every code modification via 27 bundled tree-sitter grammars before disk commit, preventing repository breakage.

---

## 2. Supported Deployment Topologies

```mermaid
graph TD
    subgraph Topology1 ["Topology A: Local Team Appliance (Agencies & Dev Studios)"]
        WS["Office Workstation<br>(1x or 2x RTX 3090/4090 24GB)"]
        SWARM["Castor MTP Swarm Engine<br>(:18020 / :18021 / :18022)"]
        GIT["Local Git Server<br>(GitLab / GitHub Enterprise)"]
        DEV1["Developer 1 (Claude Code / Cursor)"]
        DEV2["Developer 2 (Antigravity IDE)"]
        DEV3["Developer N (VS Code / CLI)"]
        
        DEV1 & DEV2 & DEV3 -->|Local Subnet MCP| SWARM
        SWARM <--> WS
        SWARM <--> GIT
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
- **Hardware Requirement**: A single shared workstation equipped with 1x or 2x NVIDIA RTX 3090 / 4090 (24GB VRAM each).
- **Connectivity**: Local office LAN. Developers connect over stdio or local network MCP without internet access.
- **Outcome**: Replaces expensive cloud seats, saves $1,500–$5,000 monthly, and enables agencies to market "Zero-Egress Client IP Protection" to international clients.

### Topology B: Air-Gapped Defense Enclave (CMMC Level 2 & SCIF)
- **Target**: DoD contractors, aerospace firms, intelligence enclaves, and sovereign government agencies.
- **Hardware Requirement**: Certified on-premises server (1U/2U rackmount with NVIDIA A100/H100/L40S or RTX 6000 Ada).
- **Connectivity**: 100% disconnected / air-gapped network with physical network isolation.
- **Outcome**: Restores autonomous AI coding capabilities to developers inside classified or compliance-restricted enclaves where commercial cloud assistants (Claude, Copilot) are legally banned.

---

## 3. Deployment Checklist (Hybrid & Sovereign)

For teams deploying Castor on a workstation or shared GPU server:

### Step 1: Pre-Flight Hardware Verification
- GPU with $\ge 24\text{ GB}$ VRAM (NVIDIA CUDA Compute Capability $\ge 8.6$).
- Host OS: Windows 11 with WSL2 (Ubuntu 22.04/24.04) or native Enterprise Linux (RHEL 9 / Rocky Linux / Ubuntu Server).
- Storage: 100 GB fast NVMe SSD for model weights and KV cache swap space.

### Step 2: Serving Engine Initialization
Deploy the HyperQwen MTP serving recipe via the unified launcher:
```bash
# In WSL2 or Native Linux:
bash scripts/wsl/start_swarm.sh
```
This launcher automatically initializes:
- `Qwen3.8-27B-W4A16-AutoRound-fast` (27B dense model quantized to ~17GB VRAM).
- `SPEC=mtp`, `DRAFT_TOKENS=3` (Multi-Token Prediction; throughput is read from the engine's own timings, never inferred).
- `MAX_SEQS=4`, `MAX_LEN=150000` (4 concurrent streams with 150k context window).
- `PREFIX_CACHE=1` (PagedAttention prefix caching for warm workspace prompts).

### Step 3: Castor Microkernel Configuration
Set the local endpoint environment in `~/.castor/config.json`:
```json
{
  "base_url": "http://127.0.0.1:18020/v1",
  "api_key": "local-token",
  "model": "auto",
  "max_concurrent_tasks": 4,
  "max_context": 150000,
  "workspace_skeleton": true
}
```

### Step 4: IDE & Client Integration
Register Castor across developer machines:
```bash
# Auto-register with Claude Code and Antigravity IDE:
castor install --client all
```
The client now dispatches tasks directly into Castor's 5-layer containment sandbox.

---

## 4. Verification & Boundary Controls

Every sovereign pilot includes:
1. **Outbound Egress Attestation**: Compile-time web-tool exclusion (`web_search`/`web_fetch` removed) plus reproducible socket inspection (`ss`, `netstat`) verifying loopback-only listeners (`127.0.0.1:18020–18022`).
2. **Signed Runbook & Offline Bundle**: Checksums, install/rollback scripts, and SSO/SAML integration for the pilot seats.
3. **Hash-Chained Audit Ledger**: Extends the shipped append-only JSONL session log (`~/.castor/telemetry/`) with hash chaining and `castor audit verify`.

---

## 5. Commercial Services & Licensing

- **Open-Source Core**: AGPL-3.0 (`castor` binary + `mcp-castor` npm shim).
- **Deployment X-ray**: `$2,500` fixed (5 business days) — benchmark three candidate stacks on your GPU and hand over the winning launch config.
- **Performance Sprint**: `$8,500` fixed (10 business days) — engine, quantization, batching, prefix cache, and speculative decode tuning (no fee if agreed metric is not improved).
- **Hybrid Rollout**: `$5,500` fixed (5 business days, up to 10 seats) — Castor, engine profile, team routing, and sandbox policy wired together.
- **Team License**: `$29 / seat / month` (minimum 5 seats) for packaged hybrid deployments.
- **Sovereign Pilot**: `$18,000` fixed (4 weeks, up to 10 seats) — air-gapped build, local orchestrator integration, hash-chained audit ledger, SSO/SAML, and egress attestation.

*Inquiries & Pilot Bookings*: [`m.abdullah.ali.2523@gmail.com`](mailto:m.abdullah.ali.2523@gmail.com) | [`https://usecastor.github.io`](https://usecastor.github.io)
