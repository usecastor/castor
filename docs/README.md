# Documentation Index

Active specifications for the current source tree. Every number in these
documents is either read from the code or produced by `castor stats`, which
projects the session ledgers on disk and reports engine timings only.

---

## Guides

- [`getting-started.md`](getting-started.md) - Install, MCP client registration, connecting a local serving engine, and the supported client/engine matrix.
- [`architecture.md`](architecture.md) - System flow, DGI, zero-turn lifecycle, token-budget semaphore, stream proxy, Evo, the 8-tool core, skills, and the MCP tool surface.
- [`security.md`](security.md) - The zero-trust workspace containment pipeline.
- [`cli.md`](cli.md) - CLI reference, telemetry derivation, archive policy, building, and the test gate.
- [`commercial-deployments.md`](commercial-deployments.md) - On-premises enterprise and software studio setup guide (Hybrid rollouts, Sovereign air-gapped pilots).
- [`faq.md`](faq.md) - Technical, commercial, and regulatory frequently asked questions.

## Active Specifications

- [`engine-profiles.md`](engine-profiles.md) - Pluggable serving-engine profiles (`bonsai-max`, `hyperqwen-huge`, generic OpenAI endpoints) and the `CASTOR_ENGINE_TYPE` / `CASTOR_PROFILE` configuration contract.
- [`llama-cpp.md`](llama-cpp.md) - Managed `llama.cpp` (`llama-server`) startup/shutdown, GGUF models, tool-calling flags, and optional live `#[ignore]`-gated tests.

## Archive

- [`archive/`](archive/) - Superseded reports and screenshots, retained for reference. Not authoritative.

---

## Related References

- **MCP Server Architecture**: [`src/mcp/mod.rs`](../src/mcp/mod.rs) & [`src/main.rs`](../src/main.rs)
- **Canonical Operating Contract**: [`AGENTS.md`](../AGENTS.md)
- **Benchmark Suites**: [`benchmarks/`](../benchmarks/) (SWE-bench validation)
