# Getting Started

Install Castor, connect a serving engine, and dispatch your first task.

---

## 1. Install & Register

Register Castor with every detected MCP client in one command:

```bash
# One-shot, no global install required:
npx -y mcp-castor install --client all

# …or install globally first:
npm install -g mcp-castor
castor install --client all
```

Prefer manual wiring? Drop this into your client's MCP config (`claude_desktop_config.json`, `~/.gemini/config/mcp_config.json`, or Cursor MCP settings):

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

### Supported cloud clients

| Client | Registration |
|---|---|
| **Claude Code** | `castor install --client claude` |
| **Google Antigravity** | `castor install --client antigravity` (writes `~/.gemini/config/mcp_config.json`) |
| **Claude Desktop** | `claude_desktop_config.json` (manual or via installer) |
| **Cursor** | Cursor MCP configuration |
| **Any MCP client** | stdio MCP — standard JSON server configuration |

---

## 2. Connect Your Engine

Castor is backend-agnostic: it speaks one OpenAI-compatible wire contract and has zero
hardcoded backend switches. Launch any OpenAI-compatible server — Strata, Seppia,
llama.cpp, vLLM, SGLang, Ollama, LM Studio, or a remote API — and point Castor at it.

Out of the box, Castor probes `http://127.0.0.1:18020/v1` automatically:
`GET /v1/models` binds the model id and `max_model_len`, and `/health` confirms
readiness. When `model` is unset (or `"auto"`), Castor binds to the engine's single
served model; when `max_context` is unset, it adopts the engine-reported
`max_model_len`.

Configuration is one flat file — `~/.castor/config.json` (or
`C:\Users\<user>\.castor\config.json` on Windows):

```json
{
  "base_url": "http://127.0.0.1:18020/v1",
  "api_key": "local-token",
  "max_concurrent_tasks": 1,
  "boot_timeout_secs": 180,
  "launch_command": "your-engine-start-command",
  "stop_command": "your-engine-stop-command",
  "extra_body": { "chat_template_kwargs": {} }
}
```

Notes on the contract:

- The schema is `#[serde(deny_unknown_fields)]` — unknown keys fail fast, with no
  aliases and no migration.
- `extra_body` merges extra top-level keys into every chat-completion request body
  without clobbering `model` / `messages` / `stream`, so exotic engine knobs work
  declaratively.
- `launch_command` / `stop_command` are optional managed lifecycle. On Windows the
  spawned engine inherits handles safely, and its process tree is tracked in
  `<state>/engine.pid` so `castor server stop` terminates exactly the tree Castor
  launched.
- `CASTOR_*` environment variables always win over the file. There are no profiles,
  no `CASTOR_PROFILE`, and no `engine_type` — the full env inventory is in
  [`AGENTS.md`](../AGENTS.md) §3.

`max_concurrent_tasks` defaults to **1** (single local GPU); raise it only for
multi-slot endpoints.

Verify the connection:

```bash
castor server status   # prints: healthy: model <id> listed — or the verbatim failure reason
castor config          # print the effective config with per-field provenance
```

---

## 3. Pair Program at $0

Prompt your cloud agent:

> *"Refactor auth middleware to use JWT and verify with `cargo test` using castor."*

The cloud architect plans. Castor executes the edit-and-test loop against the local model
in-tree at **$0 cloud token cost**. Only concise, verified deliverables return to the cloud.

---

## Next

- [Architecture](architecture.md): how the microkernel, wire contract, DGI, TaskGate, and salvage work.
- [Security](security.md): the zero-trust workspace containment pipeline.
- [CLI & Development](cli.md): command reference, building, and the test gate.