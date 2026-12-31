//! MCP server implementation.
//!
//! Serves three tools over stdio: `<prefix>_coworker`, `<prefix>_task`,
//! `<prefix>_server`.
//!
//! All logging goes to stderr; stdout is reserved for JSON-RPC frames.

pub mod dgi;
pub mod receipt;
pub mod worker;

use rmcp::model::{
    CacheScope, CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock,
    ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
};
use rmcp::serve_server;
use rmcp::service::RequestContext;
use rmcp::transport::stdio;
use rmcp::{RoleServer, ServerHandler};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::runner::events;
use crate::state::StateDir;
use crate::task::semaphore::TaskGate;

/// Default tool-name prefix (matches `config::Config::tool_prefix` default).
pub const DEFAULT_TOOL_PREFIX: &str = "castor";

/// Base tool names (without prefix).
pub const TOOL_COWORKER: &str = "coworker";
pub const TOOL_TASK: &str = "task";
pub const TOOL_SERVER: &str = "server";

/// The three base tool names, in canonical order.
pub const TOOL_BASE_NAMES: [&str; 3] = [TOOL_COWORKER, TOOL_TASK, TOOL_SERVER];

/// One item of a batch `coworker` dispatch (`tasks`). `cwd` falls back to
/// the top-level `cwd` when omitted.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct BatchTaskItem {
    /// Single-concern task for this item.
    pub prompt: String,
    /// Working directory for this item (must be an existing directory).
    /// Falls back to the top-level `cwd` when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extensions: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skills: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_command: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

/// Input schema for the `coworker` tool.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct CoworkerParams {
    /// Single-concern task, inquiry, or architectural instruction for the local peer engineer — the only channel for repository work. Required unless `tasks` is non-empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// Working directory for the peer's tools (must be an existing directory). Required unless every `tasks` item supplies its own `cwd`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    /// Batch dispatch: 1..=8 tasks spawned concurrently in one call.
    /// When non-empty, `prompt`/`cwd` are optional (`cwd` acts as the
    /// per-item fallback) and each item spawns-and-detaches immediately.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tasks: Option<Vec<BatchTaskItem>>,
    /// Named persistent session ID (maintains KV-cache and conversation context across turns).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Per-dispatch reasoning-effort tier (`none` | low | medium | high |
    /// `xhigh`). When absent, the dispatch inherits the configured session
    /// tier (`CASTOR_REASONING_EFFORT`, default `high`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Optional stdio extensions (e.g. `["uvx free-search-mcp"]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extensions: Option<Vec<String>>,
    /// Skill names to inject by name (there is no keyword auto-matching).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skills: Option<Vec<String>>,
    /// Verification command the worker must run before reporting done.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_command: Option<String>,
    /// Task timeout in ms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

/// Input schema for the `task` tool.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct TaskParams {
    /// Task ID (required for `status`, `cancel`, and `kill`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    /// Action to perform (status, cancel, cancel_all, list, kill, stats).
    #[schemars(with = "TaskActionKind")]
    pub action: String,
    /// Number of terminal (finished) tasks `list` shows, newest first (default 10, clamped to 1..=100).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
}

/// Input schema for the `server` tool.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct ServerParams {
    /// Lifecycle action (status, start, stop, restart, profiles,
    /// switch_profile, set_concurrency).
    #[schemars(with = "ServerActionKind")]
    pub action: String,
    /// Force stop even if a task is actively executing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force: Option<bool>,
    /// Profile name (required for `switch_profile`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    /// New concurrency cap (required for `set_concurrency`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_concurrent_tasks: Option<usize>,
}

/// Valid `task` actions. The JSON Schema carries this as an explicit enum
/// (`TaskActionKind`) so MCP clients can self-validate before dispatch.
pub const TASK_ACTIONS: [&str; 6] = ["status", "cancel", "cancel_all", "list", "kill", "stats"];

/// Valid `server` lifecycle actions (explicit JSON Schema enum via
/// [`ServerActionKind`]).
pub const SERVER_ACTIONS: [&str; 7] = [
    "status",
    "start",
    "stop",
    "restart",
    "profiles",
    "switch_profile",
    "set_concurrency",
];

/// Maximum number of tasks in one batch `coworker` dispatch.
pub const BATCH_MAX_TASKS: usize = 8;

/// Schema-side enum view of [`TASK_ACTIONS`]. The `serde` renames pin the
/// wire values to the snake_case action strings the dispatch match arms
/// expect (schemars derives the JSON Schema consts from them).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[allow(dead_code)]
pub enum TaskActionKind {
    /// Inspect a live task's status, turn metrics, and output.
    Status,
    /// Cancel one task by id.
    Cancel,
    /// Cancel every active/queued task.
    CancelAll,
    /// List all task records.
    List,
    /// Kill a task's worker process tree and cancel it.
    Kill,
    /// View operational telemetry stats.
    Stats,
}

/// Schema-side enum view of [`SERVER_ACTIONS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[allow(dead_code)]
pub enum ServerActionKind {
    /// Check engine health and active model.
    Status,
    /// Boot the serving engine.
    Start,
    /// Stop the serving engine.
    Stop,
    /// Stop and boot the serving engine.
    Restart,
    /// List configured profiles.
    Profiles,
    /// Switch the active profile and restart the engine.
    SwitchProfile,
    /// Change the live concurrency cap.
    SetConcurrency,
}

/// Safe wall-clock bounds for a dispatch `timeout_ms` (10 s ..= 1 h).
pub const TIMEOUT_MS_MIN: u64 = 10_000;
pub const TIMEOUT_MS_MAX: u64 = 3_600_000;

/// Clamp a dispatch `timeout_ms` into [`TIMEOUT_MS_MIN`, [`TIMEOUT_MS_MAX`]].
/// Values below the floor are raised (a sub-10 s ceiling would kill any real
/// session before its first turn completes); values above the cap are
/// lowered (a >1 h ceiling hides wedged workers from the gate).
pub fn clamp_timeout_ms(ms: u64) -> u64 {
    ms.clamp(TIMEOUT_MS_MIN, TIMEOUT_MS_MAX)
}

/// Bounds for the `list` action's terminal-task window.
pub const TASK_LIST_LIMIT_MIN: usize = 1;
pub const TASK_LIST_LIMIT_DEFAULT: usize = 10;
pub const TASK_LIST_LIMIT_MAX: usize = 100;

/// Clamp a `list` `limit` into [`TASK_LIST_LIMIT_MIN`, [`TASK_LIST_LIMIT_MAX`]].
pub fn clamp_task_list_limit(limit: usize) -> usize {
    limit.clamp(TASK_LIST_LIMIT_MIN, TASK_LIST_LIMIT_MAX)
}

/// Generate a collision-resistant default session id using the single
/// process-wide generator shared with delegated child tasks, so top-level
/// dispatch and delegation can never collide on
/// `castor_session_{ms}_{pid}_{seq}_{nonce}`.
pub fn generate_default_session_id() -> String {
    crate::task::registry::generate_session_id()
}

/// Validate a dispatch `cwd` at dispatch time, before any worker spawn: the
/// path must exist and be a directory. Fails fast with a clear error instead
/// of spawning a worker that dies on its first tool call.
pub fn validate_cwd_dir(cwd: &str) -> Result<(), String> {
    let path = std::path::Path::new(cwd);
    if !path.exists() {
        return Err(format!(
            "Error: cwd '{cwd}' does not exist. Provide an explicit, existing working \
             directory."
        ));
    }
    if !path.is_dir() {
        return Err(format!(
            "Error: cwd '{cwd}' is not a directory. Provide an explicit, existing \
             directory."
        ));
    }
    Ok(())
}

/// Render the `list` action's response: every active (queued/executing)
/// task plus the `limit` newest terminal tasks, newest first, one compact
/// line per task, and a footer when older terminal tasks are hidden. A task
/// list can grow without bound; this bounds the response while keeping
/// every task that still needs attention visible.
/// Live slot summary: `slots: {active}/{cwnd} (free: {free}, cap: {cap})`
/// where `active` is executing tasks, `cwnd` the live AIMD window, and
/// `cap` the configured `max_concurrent_tasks` ceiling.
pub fn format_slots(active: usize, cwnd: usize, cap: usize) -> String {
    format!(
        "slots: {active}/{cwnd} (free: {}, cap: {cap})",
        cwnd.saturating_sub(active)
    )
}

/// Live slots line for `state`/`cap` (AIMD `cwnd` read from disk).
pub async fn live_slots_text(
    state: &StateDir,
    registry: &crate::task::registry::TaskRegistry,
    cap: usize,
) -> String {
    let cwnd = crate::task::semaphore::read_aimd(state, cap.max(1)).cwnd.max(1);
    let active = registry.active_task_count().await;
    format_slots(active, cwnd, cap.max(1))
}

/// Batch HTTP long-poll wait command for `ids` (wakes on the first terminal
/// task and returns `next_wait_url` for the rest).
pub fn batch_wait_command(status_port: u16, ids: &[String]) -> String {
    let curl = if cfg!(windows) { "curl.exe" } else { "curl" };
    format!(
        "{curl} -fsS --max-time 3600 --retry 10 --retry-delay 2 --retry-connrefused --retry-all-errors --keepalive-time 30 http://127.0.0.1:{status_port}/tasks/wait?ids={}&mode=any&timeout_s=3600",
        ids.join(",")
    )
}

/// Compact spawn-and-detach ack for one dispatch batch: task/session pairs,
/// status, live slots, and exactly one HTTP long-poll curl command.
pub fn format_dispatch_ack(
    dispatched: &[(String, String)],
    slots: &str,
    status_port: u16,
) -> String {
    if dispatched.len() == 1 {
        let (id, session) = &dispatched[0];
        format!(
            "task={id} session={session} status=queued {slots}\nwait: {}",
            wait_command(status_port, id)
        )
    } else {
        let pairs: Vec<String> = dispatched
            .iter()
            .map(|(id, session)| format!("{id}:{session}"))
            .collect();
        let ids: Vec<String> = dispatched.iter().map(|(id, _)| id.clone()).collect();
        format!(
            "tasks={} status=queued {slots}\nwait: {}",
            pairs.join(","),
            batch_wait_command(status_port, &ids)
        )
    }
}

fn format_task_list_with_slots(
    tasks: &[crate::task::registry::TaskRecord],
    limit: usize,
    slots: Option<&str>,
) -> String {
    use crate::task::registry::TaskStatus;
    if tasks.is_empty() {
        return "No tasks found.".to_string();
    }
    // Newest first: terminal recency comes from the terminal transition,
    // falling back to creation time.
    let recency = |t: &crate::task::registry::TaskRecord| t.ended_at.unwrap_or(t.created_at);
    let mut active: Vec<_> = tasks
        .iter()
        .filter(|t| matches!(t.status, TaskStatus::Queued | TaskStatus::Executing))
        .collect();
    active.sort_by_key(|t| std::cmp::Reverse(recency(t)));
    let mut terminal: Vec<_> = tasks
        .iter()
        .filter(|t| !matches!(t.status, TaskStatus::Queued | TaskStatus::Executing))
        .collect();
    terminal.sort_by_key(|t| std::cmp::Reverse(recency(t)));

    let mut out = String::from(
        "Status | ID | Created (UTC) | last_prompt_tokens | queue_reason\n---|---|---|---|---\n",
    );
    if let Some(slots) = slots {
        out.push_str(&format!("{slots}\n"));
    }
    let push_row = |t: &crate::task::registry::TaskRecord, out: &mut String| {
        out.push_str(&format!(
            "{} | {} | {} | {} | {}\n",
            t.status,
            t.id,
            crate::telemetry::iso_from_ms(t.created_at),
            t.last_prompt_tokens
                .map_or_else(|| "-".to_string(), |v| v.to_string()),
            t.queue_reason.as_deref().unwrap_or("-")
        ));
    };
    for t in &active {
        push_row(t, &mut out);
    }
    for t in terminal.iter().take(limit) {
        push_row(t, &mut out);
    }

    if terminal.len() > limit {
        out.push_str(&format!(
            "(showing {} of {} terminal tasks; pass limit=K for more)\n",
            limit,
            terminal.len()
        ));
    }
    out
}

/// Valid reasoning-effort tiers for OpenAI-compatible serving engines
/// (including Qwen4 on Strata, which supports `xhigh`, `high`, and `low`, and
/// maps `medium` to `high`). Reject unknown values early before dispatch.
pub const REASONING_EFFORT_TIERS: [&str; 4] = ["xhigh", "high", "medium", "low"];

/// Validate a per-dispatch `reasoning_effort` value against
/// [`REASONING_EFFORT_TIERS`].
///
/// `Ok(())` when the value is absent or a known tier; `Err` with a clear,
/// self-explanatory message naming the bad value and the valid set when it
/// is not.
pub fn validate_reasoning_effort(v: Option<&str>) -> Result<(), String> {
    let Some(v) = v.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(());
    };
    if REASONING_EFFORT_TIERS.contains(&v) {
        Ok(())
    } else {
        Err(format!(
            "Invalid reasoning_effort '{v}': expected one of [{}]. The served \
             engine template rejects other tiers with HTTP 400.",
            REASONING_EFFORT_TIERS.join(", ")
        ))
    }
}

/// The MCP server handler.
#[derive(Debug, Clone)]
pub struct CastorMcpServer {
    /// Tool-name prefix (e.g. "castor" → "castor_coworker").
    pub prefix: String,
}

impl CastorMcpServer {
    /// Create a new server with the given tool-name prefix.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Build a prefixed tool name.
    pub fn tool_name(&self, base: &str) -> String {
        if self.prefix.is_empty() {
            base.to_string()
        } else {
            format!("{}_{}", self.prefix, base)
        }
    }

    /// Build the three `Tool` definitions with their JSON schemas.
    pub fn tools(&self) -> Vec<Tool> {
        let empty = std::sync::Arc::new(serde_json::Map::new());
        // The coworker description is feature-aware: the default build
        // exposes the workspace tool set plus the `execute` Code-Mode REPL;
        // `ast` adds structural AST surgery. Git runs via `bash`.
        // Canonical descriptions come from the contract registry
        // (`crate::contracts::cloud`): the single source of truth for the
        // bytes a Cloud client sees in `tools/list`.
        let coworker_desc = if cfg!(feature = "ast") {
            crate::contracts::cloud::COWORKER_TOOL_DESCRIPTION_AST
        } else {
            crate::contracts::cloud::COWORKER_TOOL_DESCRIPTION
        };
        vec![
            Tool::new(self.tool_name(TOOL_COWORKER), coworker_desc, empty.clone())
                .with_input_schema::<CoworkerParams>(),
            Tool::new(
                self.tool_name(TOOL_TASK),
                crate::contracts::cloud::TASK_TOOL_DESCRIPTION,
                empty.clone(),
            )
            .with_input_schema::<TaskParams>(),
            Tool::new(
                self.tool_name(TOOL_SERVER),
                crate::contracts::cloud::SERVER_TOOL_DESCRIPTION,
                empty,
            )
            .with_input_schema::<ServerParams>(),
        ]
    }

    /// Process-wide config for the MCP handlers. The memoized
    /// `config::load` cache is fingerprinted on the `CASTOR_*` environment,
    /// so a handler racing a concurrent `CASTOR_STATE_DIR` mutation (a test
    /// pin, a sibling process) would otherwise deserialize a stale cached
    /// `Config` pointing at the wrong state dir. `load_fresh` bypasses the
    /// cache and always resolves the environment as it is right now.
    fn load_config_fresh() -> Result<crate::config::LoadedConfig, crate::config::ConfigError> {
        crate::config::load_with(|key| std::env::var(key).ok())
    }

    /// Reject the removed legacy `read_only` dispatch field explicitly instead
    /// of silently accepting it as an unknown JSON key.
    fn reject_legacy_coworker_fields(v: &Value) -> Result<(), String> {
        let Some(obj) = v.as_object() else {
            return Ok(());
        };
        if obj.contains_key("read_only") {
            return Err(
                "Error: 'read_only' is no longer supported; removal of read-only dispatch mode \
                 means this field must be omitted."
                    .to_string(),
            );
        }
        if let Some(tasks) = obj.get("tasks").and_then(Value::as_array) {
            for (i, item) in tasks.iter().enumerate() {
                if item
                    .as_object()
                    .is_some_and(|task| task.contains_key("read_only"))
                {
                    return Err(format!(
                        "Error: tasks[{i}]: 'read_only' is no longer supported; removal of \
                         read-only dispatch mode means this field must be omitted."
                    ));
                }
            }
        }
        Ok(())
    }

    /// Parse and validate the `coworker` tool's JSON arguments: single-task
    /// (`prompt`/`cwd`) or batch (`tasks`, 1..=8). Normalizes batch items
    /// (cwd fallback + validation, reasoning-tier validation, timeout
    /// clamping) and single dispatches into a ready-to-spawn shape.
    fn parse_coworker_args(args: Option<Value>) -> Result<CoworkerParams, String> {
        let Some(v) = args else {
            return Err("Missing arguments for coworker tool".into());
        };
        Self::reject_legacy_coworker_fields(&v)?;
        let mut params: CoworkerParams =
            serde_json::from_value(v).map_err(|e| format!("Invalid coworker arguments: {e}"))?;
        // A caller-supplied `session_id` names a directory under
        // `state/sessions`; validate it with the same strict validator
        // `create_child` uses (rejects `..`, separators, drive prefixes,
        // NUL/control chars, whitespace, Windows reserved names, empty and
        // over-long ids) before any dispatch shape is accepted.
        if let Some(session_id) = &params.session_id {
            crate::tools::delegate::validate_session_id(session_id).map_err(|reason| {
                format!("Error: invalid 'session_id' '{session_id}': {reason}")
            })?;
        }
        if let Some(tasks) = &mut params.tasks {
            if tasks.is_empty() {
                return Err(
                    "Error: 'tasks' must contain 1..=8 items when supplied.".to_string(),
                );
            }
            if tasks.len() > BATCH_MAX_TASKS {
                return Err(format!(
                    "Error: batch 'tasks' has {} items; maximum is {BATCH_MAX_TASKS}.",
                    tasks.len()
                ));
            }
            for (i, item) in tasks.iter_mut().enumerate() {
                if let Some(session_id) = &item.session_id {
                    crate::tools::delegate::validate_session_id(session_id).map_err(|reason| {
                        format!("Error: tasks[{i}]: invalid 'session_id' '{session_id}': {reason}")
                    })?;
                }
                if item.prompt.trim().is_empty() {
                    return Err(format!("Error: tasks[{i}] prompt cannot be empty."));
                }
                crate::task::preflight::lint_verification_contract(
                    &item.prompt,
                    item.test_command.as_deref(),
                )
                .map_err(|e| format!("Error: tasks[{i}]: {e}"))?;
                validate_reasoning_effort(item.reasoning_effort.as_deref())
                    .map_err(|e| format!("Error: tasks[{i}]: {e}"))?;
                if let Some(ms) = item.timeout_ms {
                    item.timeout_ms = Some(clamp_timeout_ms(ms));
                }
                let cwd = item.cwd.clone().or_else(|| params.cwd.clone());
                let Some(cwd) = cwd else {
                    return Err(format!(
                        "Error: tasks[{i}] cwd is required (no item cwd and no top-level cwd)."
                    ));
                };
                validate_cwd_dir(cwd.trim())?;
                item.cwd = Some(cwd);
            }
            return Ok(params);
        }
        let Some(prompt) = params.prompt.clone() else {
            return Err(
                "Error: 'prompt' is required unless 'tasks' is non-empty.".to_string(),
            );
        };
        if prompt.trim().is_empty() {
            return Err("Error: Prompt cannot be empty.".into());
        }
        crate::task::preflight::lint_verification_contract(
            &prompt,
            params.test_command.as_deref(),
        )
        .map_err(|e| format!("Error: {e}"))?;
        let Some(cwd) = params.cwd.clone() else {
            return Err("Error: 'cwd' is required unless 'tasks' is non-empty.".to_string());
        };
        validate_reasoning_effort(params.reasoning_effort.as_deref())
            .map_err(|e| format!("Error: {e}"))?;
        validate_cwd_dir(cwd.trim())?;
        if let Some(ms) = params.timeout_ms {
            params.timeout_ms = Some(clamp_timeout_ms(ms));
        }
        Ok(params)
    }

    async fn handle_coworker(&self, args: Option<Value>) -> CallToolResult {
        let params = match Self::parse_coworker_args(args) {
            Ok(p) => p,
            Err(e) => return CallToolResult::error(vec![ContentBlock::text(e)]),
        };
        let loaded = match Self::load_config_fresh() {
            Ok(c) => c,
            Err(e) => {
                return CallToolResult::error(vec![ContentBlock::text(format!(
                    "Config error: {e}"
                ))]);
            }
        };
        let state = crate::state::StateDir::from_config(&loaded.config);
        if let Err(e) = state.ensure() {
            return CallToolResult::error(vec![ContentBlock::text(format!(
                "Failed to create state dir: {e}"
            ))]);
        }
        ensure_daemons_alive(&state, &loaded.config).await;
        let registry = crate::task::registry::TaskRegistry::new(&state);

        // Normalize to dispatch rows: single-task or batch items.
        struct Row {
            prompt: String,
            cwd: String,
            session_id: Option<String>,
            reasoning_effort: Option<String>,
            extensions: Option<Vec<String>>,
            skills: Option<Vec<String>>,
            test_command: Option<String>,
            timeout_ms: Option<u64>,
        }
        let rows: Vec<Row> = match &params.tasks {
            Some(tasks) => tasks
                .iter()
                .map(|item| Row {
                    prompt: item.prompt.clone(),
                    cwd: item.cwd.clone().unwrap_or_default(),
                    session_id: item.session_id.clone(),
                    reasoning_effort: item.reasoning_effort.clone(),
                    extensions: item.extensions.clone(),
                    skills: item.skills.clone(),
                    test_command: item.test_command.clone(),
                    timeout_ms: item.timeout_ms,
                })
                .collect(),
            None => vec![Row {
                prompt: params.prompt.clone().unwrap_or_default(),
                cwd: params.cwd.clone().unwrap_or_default(),
                session_id: params.session_id.clone(),
                reasoning_effort: params.reasoning_effort.clone(),
                extensions: params.extensions.clone(),
                skills: params.skills.clone(),
                test_command: params.test_command.clone(),
                timeout_ms: params.timeout_ms,
            }],
        };

        let mut dispatched: Vec<(String, String)> = Vec::with_capacity(rows.len());
        for row in rows {
            // Defensive re-validation at the dispatch boundary: `parse_coworker_args`
            // already validates, but never mint a ledger directory from an
            // unchecked user-supplied id on this path either.
            if let Some(session_id) = &row.session_id
                && let Err(reason) = crate::tools::delegate::validate_session_id(session_id)
            {
                return CallToolResult::error(vec![ContentBlock::text(format!(
                    "Error: invalid 'session_id' '{session_id}': {reason}"
                ))]);
            }
            let session_id = row
                .session_id
                .unwrap_or_else(generate_default_session_id);
            let task_id = match registry.create(&row.prompt, &row.cwd, &session_id).await {
                Ok(id) => id,
                Err(e) => {
                    return CallToolResult::error(vec![ContentBlock::text(format!(
                        "Failed to register task: {e}"
                    ))]);
                }
            };
            let baseline = match crate::tools::delegate::capture_child_baseline(
                std::path::Path::new(&row.cwd),
            )
            .await
            {
                Ok(b) => b,
                Err(e) => {
                    let msg = format!(
                        "Failed to capture pre-dispatch baseline for task '{task_id}': {e}"
                    );
                    let logger = events::EventLogger::new(&state, &session_id);
                    worker::fail_task_with_final_event(&registry, &logger, &task_id, &msg).await;
                    return CallToolResult::error(vec![ContentBlock::text(msg)]);
                }
            };
            if let Err(e) =
                crate::tools::delegate::stamp_task_launch(&registry, &task_id, &baseline).await
            {
                let msg = format!(
                    "Failed to record launch metadata for task '{task_id}': {e}"
                );
                let logger = events::EventLogger::new(&state, &session_id);
                worker::fail_task_with_final_event(&registry, &logger, &task_id, &msg).await;
                return CallToolResult::error(vec![ContentBlock::text(msg)]);
            }
            let spec = worker::JobSpec {
                task_id: task_id.clone(),
                prompt: row.prompt,
                cwd: row.cwd,
                session_id: session_id.clone(),
                reasoning_effort: row.reasoning_effort,
                extensions: row.extensions,
                skills: row.skills,
                test_command: row.test_command,
                timeout_ms: row.timeout_ms,
                overrides: Default::default(),
            };
            // Spawn-and-detach immediately: no blocking wait on the worker.
            let _child = worker::spawn_in_process_worker(spec, baseline.clone());
            dispatched.push((task_id, session_id));
        }

        if !daemons_disabled() {
            let active_status =
                crate::task::wait::active_status_port(&state, loaded.config.ports.status);
            if !crate::task::wait::probe_status_port_for_state(&state, active_status).await
                && (active_status == loaded.config.ports.status
                    || !crate::task::wait::probe_status_port_for_state(
                        &state,
                        loaded.config.ports.status,
                    )
                    .await)
            {
                crate::task::wait::ensure_status_server(&state, loaded.config.ports.status).await;
            }
        }
        let status_port = crate::task::wait::active_status_port(&state, loaded.config.ports.status);
        let slots = live_slots_text(
            &state,
            &registry,
            loaded.config.max_concurrent_tasks as usize,
        )
        .await;
        let text = format_dispatch_ack(&dispatched, &slots, status_port);
        CallToolResult::success(vec![ContentBlock::text(text)])
    }

    async fn handle_task(&self, args: Option<Value>) -> CallToolResult {
        let params: TaskParams = match args {
            Some(v) => match serde_json::from_value(v) {
                Ok(p) => p,
                Err(e) => {
                    return CallToolResult::error(vec![ContentBlock::text(format!(
                        "Invalid task arguments: {e}"
                    ))]);
                }
            },
            None => {
                return CallToolResult::error(vec![ContentBlock::text(
                    "Missing arguments for task tool",
                )]);
            }
        };

        let loaded = match Self::load_config_fresh() {
            Ok(c) => c,
            Err(e) => {
                return CallToolResult::error(vec![ContentBlock::text(format!(
                    "Config error: {e}"
                ))]);
            }
        };
        let state = StateDir::from_config(&loaded.config);
        let _ = state.ensure();
        let registry = crate::task::registry::TaskRegistry::new(&state);
        let gate = TaskGate::new(&state, loaded.config.max_concurrent_tasks as usize);

        match params.action.as_str() {
            "list" => {
                let tasks = registry.list().await;
                let limit = clamp_task_list_limit(params.limit.unwrap_or(TASK_LIST_LIMIT_DEFAULT));
                let slots = live_slots_text(
                    &state,
                    &registry,
                    loaded.config.max_concurrent_tasks as usize,
                )
                .await;
                CallToolResult::success(vec![ContentBlock::text(format_task_list_with_slots(
                    &tasks, limit, Some(&slots),
                ))])
            }
            "cancel_all" => {
                let _ = gate.reap_slots();
                let tasks = registry.list().await;
                let mut count = 0;
                for t in tasks {
                    if !t.status.is_terminal() {
                        // In-process workers are aborted through the
                        // registry; foreign-pid tasks are never signalled
                        // (a shared Windows/WSL state dir can carry a pid
                        // from another namespace, and the local process
                        // wearing that number is an unrelated innocent).
                        if t.pid == Some(std::process::id()) {
                            worker::abort_in_process_worker(&t.id);
                        } else {
                            kill_task_tree_if_local(t.pid, t.pid_scope.as_deref());
                        }
                        // Idempotent cancel: never errors on a task whose
                        // worker reached a different terminal state first.
                        if let Ok(rec) = registry
                            .cancel(&t.id, Some("Cancelled by request.".into()))
                            .await
                        {
                            append_cancelled_tombstone(&state, &rec.id, &rec.session_id);
                        }
                        count += 1;
                    }
                }
                // Abort any remaining in-process workers with no live record.
                worker::abort_all_in_process_workers();
                // Reap any stale slots left behind by killed workers.
                let _ = gate.reap_slots();
                worker::refresh_telemetry_stats(&state).await;
                CallToolResult::success(vec![ContentBlock::text(format!(
                    "Cancelled {count} active/queued task(s)."
                ))])
            }
            "status" => {
                let task_id = match params.task_id {
                    Some(ref id) => id,
                    None => {
                        return CallToolResult::error(vec![ContentBlock::text(
                            "Error: 'task_id' parameter is required for status.",
                        )]);
                    }
                };
                let rec = match registry.get(task_id).await {
                    Some(r) => r,
                    None => {
                        return CallToolResult::error(vec![ContentBlock::text(format!(
                            "Task '{task_id}' not found."
                        ))]);
                    }
                };
                let status_port =
                    crate::task::wait::active_status_port(&state, loaded.config.ports.status);
                let slots = live_slots_text(
                    &state,
                    &registry,
                    loaded.config.max_concurrent_tasks as usize,
                )
                .await;
                let text = status_text_with_slots(&state, status_port, &rec, Some(&slots)).await;
                CallToolResult::success(vec![ContentBlock::text(text)])
            }
            "cancel" | "kill" => {
                let _ = gate.reap_slots();
                let task_id = match params.task_id {
                    Some(ref id) => id,
                    None => {
                        return CallToolResult::error(vec![ContentBlock::text(
                            "Error: 'task_id' parameter is required for cancel.",
                        )]);
                    }
                };
                let rec = match registry.get(task_id).await {
                    Some(r) => r,
                    None => {
                        return CallToolResult::error(vec![ContentBlock::text(format!(
                            "Task '{task_id}' not found."
                        ))]);
                    }
                };
                // An in-process worker is aborted through the registry; a
                // foreign-scope pid is never signalled (see cancel_all).
                if rec.pid == Some(std::process::id()) {
                    worker::abort_in_process_worker(task_id);
                } else {
                    kill_task_tree_if_local(rec.pid, rec.pid_scope.as_deref());
                }
                // Idempotent cancel: stamps terminal `cancelled` + `ended_at`
                // on the disk mirror (what the Trace UI reads) even if the
                // worker races to a different terminal state concurrently, and
                // a repeat cancel is a no-op rather than an AlreadyTerminal
                // error the UI would surface as a stuck live session.
                if let Ok(rec) = registry
                    .cancel(task_id, Some("Cancelled by request.".into()))
                    .await
                {
                    append_cancelled_tombstone(&state, &rec.id, &rec.session_id);
                }
                // Reap any stale slot left behind by the killed worker.
                let _ = gate.reap_slots();
                worker::refresh_telemetry_stats(&state).await;
                CallToolResult::success(vec![ContentBlock::text(format!(
                    "Task '{task_id}' cancelled."
                ))])
            }
            "stats" => {
                // The rollup walks every session ledger directory; keep the
                // Tokio reactor threads free while it does.
                let stats_root = state.root().to_path_buf();
                let stats = tokio::task::spawn_blocking(move || {
                    crate::telemetry::rollup::derive_stats(&stats_root, &Default::default())
                })
                .await
                .unwrap_or_default();
                let text = format!(
                    "# Castor Telemetry Stats\n\
                     - total_prompt_tokens: {}\n\
                     - total_completion_tokens: {}\n\
                     - total_reasoning_tokens: {}\n\
                     - total_cached_tokens: {}\n\
                     - live_sessions: {}\n\
                     - historical_sessions: {}\n\
                     - total_turns: {}\n\
                     - total_tasks_completed: {}\n\
                     - total_tasks_salvaged: {}\n\
                     - total_tasks_rejected_decomposition: {}\n\
                     - total_tasks_failed: {}\n\
                     - total_tasks_cancelled: {}\n\
                     - total_task_execution_ms: {}\n\
                     - total_tool_calls: {}\n\
                     - total_tool_errors: {}\n\
                     - total_tasks: {}\n\
                     - total_task_statuses: {}\n\
                     - estimated_cost_saved_usd: {:.2}\n\
                     - net_savings_usd: {:.2}\n\
                     - benchmark_model: {}\n\
                     - avg_decode_tps: {}\n\
                     - prefill_tps: {}\n",
                    stats.total_prompt_tokens,
                    stats.total_completion_tokens,
                    stats.total_reasoning_tokens,
                    stats.total_cached_tokens,
                    stats.live_sessions,
                    stats.historical_sessions,
                    stats.total_turns,
                    stats.total_tasks_completed,
                    stats.total_tasks_salvaged,
                    stats.total_tasks_rejected_decomposition,
                    stats.total_tasks_failed,
                    stats.total_tasks_cancelled,
                    stats.total_task_execution_ms,
                    stats.total_tool_calls,
                    stats.total_tool_errors,
                    stats.task_statuses.values().sum::<u64>(),
                    serde_json::to_string(&stats.task_statuses).unwrap_or_default(),
                    stats.estimated_cost_saved_usd,
                    stats.net_savings_usd,
                    stats.benchmark_model,
                    stats
                        .avg_decode_tps
                        .map(|v| format!("{v:.1}"))
                        .unwrap_or_else(|| "unavailable".into()),
                    stats
                        .prefill_tps
                        .map(|v| format!("{v:.1}"))
                        .unwrap_or_else(|| "unavailable".into())
                );
                CallToolResult::success(vec![ContentBlock::text(text)])
            }
            other => CallToolResult::error(vec![ContentBlock::text(format!(
                "Unknown action '{other}' for {}_task.",
                self.prefix
            ))]),
        }
    }

    async fn handle_server(&self, args: Option<Value>) -> CallToolResult {
        let params: ServerParams = match args {
            Some(v) => match serde_json::from_value(v) {
                Ok(p) => p,
                Err(e) => {
                    return CallToolResult::error(vec![ContentBlock::text(format!(
                        "Invalid server arguments: {e}"
                    ))]);
                }
            },
            None => {
                return CallToolResult::error(vec![ContentBlock::text(
                    "Missing arguments for server tool",
                )]);
            }
        };

        let state_dir = std::env::var("CASTOR_STATE_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| crate::config::default_state_dir());
        let loaded = match Self::load_config_fresh() {
            Ok(c) => c,
            Err(e) => {
                // Name the file the failure came from: a shared Windows/WSL
                // `~/.castor/config.json` edited from either side is the
                // usual suspect, and the bare error hides which one.
                return CallToolResult::error(vec![ContentBlock::text(format!(
                    "Config error (state dir {}): {e}",
                    state_dir.display()
                ))]);
            }
        };
        let state = crate::state::StateDir::from_config(&loaded.config);
        // Surface state-dir bring-up failures: a read-only or
        // cross-boundary-symlinked state dir makes every later step fail
        // opaquely, so report it here instead of discarding the error.
        if let Err(e) = state.ensure() {
            return CallToolResult::error(vec![ContentBlock::text(format!(
                "State dir error at {}: {e}",
                state.root().display()
            ))]);
        }

        let force = params.force.unwrap_or(false);
        match params.action.as_str() {
            "status" | "start" | "stop" | "restart" => {
                match crate::cli::run_server(&params.action, &loaded.config, &state, force).await {
                    Ok((text, ok)) => {
                        if ok {
                            CallToolResult::success(vec![ContentBlock::text(text)])
                        } else {
                            CallToolResult::error(vec![ContentBlock::text(text)])
                        }
                    }
                    Err(msg) => CallToolResult::error(vec![ContentBlock::text(msg)]),
                }
            }
            "profiles" => {
                let profiles = crate::cli::profiles_report(&loaded.config);
                if profiles.is_empty() {
                    CallToolResult::success(vec![ContentBlock::text("no profiles configured")])
                } else {
                    let text = profiles
                        .iter()
                        .map(|p| {
                            format!(
                                "{} {} model={} max_context={} max_slots={} description={} launch={}",
                                p.name,
                                if p.active { "(active)" } else { "" },
                                p.model.as_deref().unwrap_or("<unset>"),
                                p.max_context.map_or("<unset>".to_string(), |v| v.to_string()),
                                p.max_slots.map_or("<unset>".to_string(), |v| v.to_string()),
                                p.description.as_deref().unwrap_or("<unset>"),
                                p.launch_command.as_deref().unwrap_or("<unset>")
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    CallToolResult::success(vec![ContentBlock::text(text)])
                }
            }
            "switch_profile" => {
                let Some(profile) = params.profile.clone() else {
                    return CallToolResult::error(vec![ContentBlock::text(
                        "Error: 'profile' is required for switch_profile.",
                    )]);
                };
                match crate::cli::switch_profile_and_restart(&profile, &loaded.config, &state, force)
                    .await
                {
                    Ok(text) => CallToolResult::success(vec![ContentBlock::text(text)]),
                    Err(msg) => CallToolResult::error(vec![ContentBlock::text(msg)]),
                }
            }
            "set_concurrency" => {
                let Some(n) = params.max_concurrent_tasks else {
                    return CallToolResult::error(vec![ContentBlock::text(
                        "Error: 'max_concurrent_tasks' is required for set_concurrency.",
                    )]);
                };
                match crate::cli::set_concurrency_live(n as u32, &loaded.config, &state).await {
                    Ok(snapshot) => {
                        // `reset_aimd` inside `set_concurrency_live` already
                        // wakes queued waiters; wake again explicitly so a
                        // capacity raise admits queued tasks even if that
                        // reset path changes, instead of stranding them
                        // until a holder releases a slot.
                        crate::task::semaphore::wake_queued_slots();
                        CallToolResult::success(vec![ContentBlock::text(
                            crate::cli::render_concurrency_snapshot(&snapshot),
                        )])
                    }
                    Err(msg) => CallToolResult::error(vec![ContentBlock::text(msg)]),
                }
            }
            other => CallToolResult::error(vec![ContentBlock::text(format!(
                "Unknown action '{other}' for {}_server. Expected one of: {}.",
                self.prefix,
                SERVER_ACTIONS.join(", ")
            ))]),
        }
    }
}

/// Kill a task's worker process tree unless its pid belongs to this process
/// or a foreign OS/pid namespace. A state dir shared across the
/// Windows/WSL boundary can carry a record whose `pid` names a process on
/// the *other* OS: probing or signalling it here would hit an unrelated
/// local process wearing the same number (or fail outright). `None` scopes
/// are legacy records, assumed local. A pid equal to this process is a
/// no-op: in-process workers are cancelled through the abort registry in
/// [`crate::mcp::worker`], never by killing the MCP server itself.
fn kill_task_tree_if_local(pid: Option<u32>, scope: Option<&str>) {
    if let Some(pid) = pid
        && pid != std::process::id()
        && crate::platform::pid_scope_is_local(scope)
    {
        crate::platform::kill_process_tree(pid);
    }
}

/// Close a cancelled task's session ledger with a terminal `final` tombstone
/// so Trace UI and `castor stats` never see a cancelled session left open.
///
/// Creates the ledger when none exists. Idempotent per task: the tombstone is
/// appended unless the ledger already carries a `final` event for this exact
/// `taskId` *anywhere* (full scan via the shared
/// `worker::ledger_has_final_for_task`, not just the last event: a `final`
/// buried under a later event must still suppress a duplicate, while a
/// trailing `final` belonging to another task must not).
pub(crate) fn append_cancelled_tombstone(state: &StateDir, task_id: &str, session_id: &str) {
    if let Err(reason) = crate::tools::delegate::validate_session_id(session_id) {
        tracing::warn!(
            task_id = %task_id,
            session_id = %session_id,
            "refusing to append cancelled tombstone for invalid session_id: {reason}"
        );
        return;
    }
    let logger = events::EventLogger::new(state, session_id);
    if crate::mcp::worker::ledger_has_final_for_task(&logger, task_id) {
        return;
    }
    events::append_final_event(state, session_id, task_id, "cancelled", "Cancelled by request");
}

impl ServerHandler for CastorMcpServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(
                rmcp::model::Implementation::new("castor", crate::CASTOR_VERSION)
                    .with_description("Castor: Rust MCP toolchain"),
            )
            .with_instructions(crate::contracts::cloud::SERVER_INSTRUCTIONS)
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, rmcp::ErrorData> {
        let mut result = ListToolsResult::with_all_items(self.tools());
        result.ttl_ms = Some(300_000);
        result.cache_scope = Some(CacheScope::Public);
        Ok(result)
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, rmcp::ErrorData> {
        let name = request.name.as_ref();
        let args_val = request.arguments.map(Value::Object);

        let result = match name {
            n if n == self.tool_name(TOOL_COWORKER) => self.handle_coworker(args_val).await,
            n if n == self.tool_name(TOOL_TASK) => self.handle_task(args_val).await,
            n if n == self.tool_name(TOOL_SERVER) => self.handle_server(args_val).await,
            _ => {
                return Err(rmcp::ErrorData::method_not_found::<
                    rmcp::model::CallToolRequestMethod,
                >());
            }
        };

        Ok(CallToolResponse::from(result))
    }
}

/// Serve the MCP server over stdio.
///
/// stdout carries JSON-RPC frames; all logging goes to stderr.
pub async fn serve(prefix: &str) -> Result<(), Box<dyn std::error::Error>> {
    eprintln!("[castor-mcp] serving over stdio (prefix={prefix})");
    let (stdin, stdout) = stdio();
    let server = CastorMcpServer::new(prefix);
    let running = serve_server(server, (stdin, stdout)).await?;
    running.waiting().await?;
    eprintln!("[castor-mcp] stdio closed; shutting down");
    Ok(())
}

fn daemons_disabled() -> bool {
    std::env::var("CASTOR_DISABLE_DAEMONS").as_deref() == Ok("1")
}

/// Ensure the status server (`:18021`) is alive before dispatching or
/// returning wait instructions. Uses a fast HTTP probe when it is already
/// healthy and self-heals the daemon if down.
async fn ensure_daemons_alive(state: &StateDir, config: &crate::config::Config) {
    if daemons_disabled() {
        return;
    }
    let active = crate::task::wait::active_status_port(state, config.ports.status);
    let ok = crate::task::wait::probe_status_port_for_state(state, active).await
        || (active != config.ports.status
            && crate::task::wait::probe_status_port_for_state(state, config.ports.status).await);
    if !ok {
        crate::task::wait::ensure_status_server(state, config.ports.status).await;
    }
}

/// Build the user-facing long-poll wait command for a dispatched task,
/// paired with `castor wait <id>` as the CLI fallback when HTTP is
/// unreachable. The binary is `curl.exe` on Windows and bare `curl` on
/// POSIX (matched to the host platform, no cross-environment bridging).
///
/// It embeds an explicit `?timeout_s=3600` (1 hour). Without it the status
/// server falls back to its 30 s default and returns
/// `{status:"executing", timed_out:true}` with HTTP 200 (curl exits 0) while
/// the task is still running — a false "done" signal that makes callers
/// believe the task finished early.
pub fn wait_command(status_port: u16, task_id: &str) -> String {
    crate::tools::delegate::wait_command(status_port, task_id)
}

/// The last `tail_bytes` of a ledger's decoded bytes: the compressed form
/// streams through `zstd::Decoder` (decompressing is inherently sequential,
/// so the tail window is decoded whole), the plain form seeks straight to
/// the tail.
fn ledger_tail(path: &std::path::Path, tail_bytes: u64) -> Option<Vec<u8>> {
    use std::io::Read;
    let compressed = path.extension().and_then(|e| e.to_str()) == Some("zst");
    if compressed {
        let file = std::fs::File::open(path).ok()?;
        let mut decoder = zstd::Decoder::new(file).ok()?;
        let mut buf = Vec::new();
        decoder.read_to_end(&mut buf).ok()?;
        let start = buf.len().saturating_sub(tail_bytes as usize);
        Some(buf[start..].to_vec())
    } else {
        use std::io::{Seek, SeekFrom};
        let mut file = std::fs::File::open(path).ok()?;
        let _ = file.seek(SeekFrom::End(-(tail_bytes as i64)));
        let mut buf = Vec::with_capacity(tail_bytes as usize);
        file.read_to_end(&mut buf).ok()?;
        Some(buf)
    }
}

/// Render the canonical `[task] id=... status=...` block for a task record:
/// terminal states print their recorded reason (or a canned one), while
/// queued/executing tasks get the live turn status plus the HTTP wait
/// command. Shared by the `status` action arm so the sync-window path and
/// the status path can never drift apart. Completed records go through the
/// exact same Ground-Truth Receipt path (`format_receipt_text`) as the sync
/// `castor_coworker` completion and the HTTP long-poll wait endpoint, so
/// `## Workspace Diff` and `## Commands Executed` never drop on any terminal
/// read.
async fn status_text_with_slots(
    state: &crate::state::StateDir,
    status_port: u16,
    rec: &crate::task::registry::TaskRecord,
    slots: Option<&str>,
) -> String {
    let header = format!(
        "[task] id={} status={} last_prompt_tokens={} queue_reason={}",
        rec.id,
        rec.status,
        rec.last_prompt_tokens
            .map_or_else(|| "-".to_string(), |v| v.to_string()),
        rec.queue_reason.as_deref().unwrap_or("-")
    );
    use crate::task::registry::TaskStatus;
    match rec.status {
        TaskStatus::Completed | TaskStatus::CompletedWithSalvage => {
            // Single shared renderer used by worker/wait/batch: persisted
            // receipts render verbatim (no fabricated "Task completed." when
            // output is absent); legacy records recompute baseline/commands.
            let text = receipt::render_task_output(state, rec).unwrap_or_default();
            let mut out = format!("{header}\n{text}");
            if let Some(slots) = slots {
                out.push_str(&format!("\n{slots}"));
            }
            out
        }
        TaskStatus::Failed | TaskStatus::RejectedDecomposition => {
            let mut out = format!("{header}\nReason: {}", rec.reason.as_deref().unwrap_or("Unknown failure."));
            if let Some(output) = receipt::render_task_output(state, rec)
                .filter(|s| !s.trim().is_empty())
            {
                out.push_str("\n\n");
                out.push_str(&output);
            }
            if let Some(slots) = slots {
                out.push_str(&format!("\n{slots}"));
            }
            out
        }
        TaskStatus::Cancelled => {
            let mut out = header.to_string();
            if let Some(reason) = rec.reason.as_deref().filter(|r| !r.is_empty()) {
                out.push_str(&format!("\nReason: {reason}"));
            }
            if let Some(output) = receipt::render_task_output(state, rec)
                .filter(|s| !s.trim().is_empty())
            {
                out.push_str("\n\n");
                out.push_str(&output);
            }
            if let Some(slots) = slots {
                out.push_str(&format!("\n{slots}"));
            }
            out
        }
        TaskStatus::Queued | TaskStatus::Executing => {
            let wait = wait_command(status_port, &rec.id);
            let mut text = header;
            if let Some(slots) = slots {
                text.push_str(&format!("\n{slots}"));
            }
            if let Some(live) = format_live_turn_status(state, rec) {
                text.push('\n');
                text.push_str(&live);
            }
            text.push_str(&format!("\nWait: {wait}"));
            text
        }
    }
}

/// Build a live status line for an active (queued/executing) task from its
/// session event ledger: elapsed seconds since dispatch, the latest turn
/// number, the most recent dispatch's token metrics, and the last tool that
/// ran.
///
/// Returns `None` when the session ledger is absent or has no `dispatch`
/// event yet (e.g. a freshly-queued task that has not started a turn) so
/// callers can simply omit the line.
///
/// Ground truth: the ledger (`crate::runner`) writes `dispatch` events
/// (carrying `turn` + `metrics{prompt_tokens, cached_tokens, ttft_ms,
/// tokens_per_sec, reasoning_tokens}` and an embedded `tool_calls[]`) and
/// `tool_result` events (carrying a `name`) — those are the only event
/// shapes read here.
pub fn format_live_turn_status(
    state: &StateDir,
    rec: &crate::task::registry::TaskRecord,
) -> Option<String> {
    let now_ms = crate::platform::now_epoch_ms();
    let start_ms = rec.started_at.unwrap_or(rec.created_at);
    let elapsed_s = now_ms.saturating_sub(start_ms) / 1000;

    if let Err(reason) = crate::tools::delegate::validate_session_id(&rec.session_id) {
        tracing::warn!(
            task_id = %rec.id,
            session_id = %rec.session_id,
            "refusing to read session ledger for invalid session_id: {reason}"
        );
        return None;
    }
    let dir = state.sessions().join(&rec.session_id);
    let path = events::session_ledger_path(&dir)?;
    // For huge session ledgers, read only the last 64 KiB of the decoded
    // stream so polling `status` is O(1) with respect to total file size: the
    // most recent `dispatch` and `tool_result` events (which is all a live
    // status line needs) always live near the tail of an append-only JSONL
    // ledger, plain or compressed.
    const TAIL_BYTES: u64 = 64 * 1024;
    let raw = match std::fs::metadata(&path) {
        Ok(meta) if meta.len() > TAIL_BYTES => {
            let tail = ledger_tail(&path, TAIL_BYTES)?;
            let mut text = String::from_utf8_lossy(&tail).into_owned();
            // Discard the (possibly partial) first line: the read started
            // mid-stream, and a truncated line would fail JSON parse anyway.
            // Dropping it up to the first '\n' keeps the remaining lines whole.
            match text.find('\n') {
                Some(pos) => text = text[pos + 1..].to_string(),
                None => text.clear(), // the whole tail was a single partial line
            }
            text
        }
        Ok(_) => events::read_session_ledger(&dir)?,
        Err(_) => return None,
    };

    let mut turn: Option<u64> = None;
    let mut prompt_tokens: Option<u64> = None;
    let mut cached_tokens: Option<u64> = None;
    let mut ttft_ms: Option<u64> = None;
    let mut tokens_per_sec: Option<f64> = None;
    let mut last_tool: Option<String> = None;

    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        match val.get("type").and_then(|v| v.as_str()) {
            Some("dispatch") => {
                if let Some(t) = val.get("turn").and_then(|v| v.as_u64()) {
                    turn = Some(t);
                }
                let m = val.get("metrics").unwrap_or(&Value::Null);
                if let Some(p) = m.get("prompt_tokens").and_then(|v| v.as_u64()) {
                    prompt_tokens = Some(p);
                }
                if let Some(c) = m.get("cached_tokens").and_then(|v| v.as_u64()) {
                    cached_tokens = Some(c);
                }
                if let Some(t) = m
                    .get("ttft_ms")
                    .and_then(|v| v.as_f64())
                    .filter(|v| v.is_finite() && *v >= 0.0)
                {
                    // The ledger writer emits fractional f64
                    // (e.g. 916.5416); `as_u64()` returns None for non-integral
                    // floats, which made live status print `ttft_ms=-` on every
                    // real turn. Accept both int and float shapes.
                    ttft_ms = Some(t.round() as u64);
                }
                if let Some(x) = m.get("tokens_per_sec").and_then(|v| v.as_f64()) {
                    tokens_per_sec = Some(x);
                }
                // Fallback: a dispatch also embeds the tool calls it
                // requested, so the last one is the running tool when a
                // tool_result for it has not been logged yet.
                if let Some(n) = val
                    .get("tool_calls")
                    .and_then(|v| v.as_array())
                    .and_then(|a| a.last())
                    .and_then(|o| o.get("name"))
                    .and_then(|v| v.as_str())
                {
                    last_tool = Some(n.to_string());
                }
            }
            Some("tool_result") => {
                if let Some(n) = val.get("name").and_then(|v| v.as_str()) {
                    last_tool = Some(n.to_string());
                }
            }
            _ => {}
        }
    }

    let turn = turn?;
    let pt = prompt_tokens
        .map(|n| n.to_string())
        .unwrap_or_else(|| "-".into());
    let ct = cached_tokens
        .map(|n| n.to_string())
        .unwrap_or_else(|| "-".into());
    let cache_hit = match (prompt_tokens, cached_tokens) {
        (Some(p), Some(c)) if p > 0 => format!(" cache_hit={:.1}%", (c as f64 / p as f64) * 100.0),
        _ => String::new(),
    };
    let ttft = ttft_ms.map(|n| n.to_string()).unwrap_or_else(|| "-".into());
    let tps = tokens_per_sec
        .map(|x| format!("{x:.1}"))
        .unwrap_or_else(|| "-".into());
    let lt = last_tool.unwrap_or_else(|| "-".into());
    Some(format!(
        "Live: elapsed={elapsed_s}s turn={turn} prompt_tokens={pt} cached_tokens={ct}{cache_hit} ttft_ms={ttft} tok_per_s={tps} last_tool={lt}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // ------------------------------------------------------------------
    // Long-poll wait command: must embed an explicit `?timeout_s=3600`
    // (otherwise the status server's 30 s default yields a premature
    // `{status:"executing", timed_out:true}` 200 response).
    // ------------------------------------------------------------------

    // ------------------------------------------------------------------
    // Per-dispatch reasoning_effort tier validation — fail fast on values
    // the served template would 400 on, accept the known set (and absence).
    // ------------------------------------------------------------------

    /// A completed task's full final report (`output`) is returned intact
    /// by `status_text`, taking precedence over the short `reason` line so
    /// a >sync-window task never truncates its answer.
    #[tokio::test]
    async fn status_text_returns_full_output_for_completed_tasks() {
        let rec = crate::task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: "task_full".into(),
            status: crate::task::registry::TaskStatus::Completed,
            reason: Some("short reason".into()),
            output: Some("the full multi-paragraph final report".into()),
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "s".into(),
            parent_task_id: None,
            lineage: Vec::new(),
            depth: 0,
            role: None,
            pid: None,
            pid_scope: None,
            heartbeat: 0,
            last_prompt_tokens: None,
            queue_reason: None,
            created_at: 0,
            started_at: None,
            ended_at: None,
            baseline: None,
            receipt: None,
        };
        // `status_text` only touches the record for terminal statuses; a
        // throwaway state dir is never read.
        let dir = std::env::temp_dir().join("castor_status_text_test");
        let _ = std::fs::remove_dir_all(&dir);
        let state = crate::state::StateDir::new(dir);
        let text = status_text_with_slots(&state, 18021, &rec, None).await;
        assert!(
            text.contains("the full multi-paragraph final report"),
            "got: {text}"
        );
        assert!(
            !text.contains("short reason"),
            "output must win over reason: {text}"
        );
        // With no `output`, the reason line remains the fallback.
        let mut no_output = rec.clone();
        no_output.output = None;
        let text2 = status_text_with_slots(&state, 18021, &no_output, None).await;
        assert!(text2.contains("short reason"), "got: {text2}");
    }

    #[tokio::test]
    async fn status_text_sanitizes_failed_and_rejected_output() {
        use crate::task::registry::TaskStatus;
        let dir = tempfile::tempdir().unwrap();
        let state = crate::state::StateDir::new(dir.path());
        for status in [
            TaskStatus::Failed,
            TaskStatus::RejectedDecomposition,
            TaskStatus::Cancelled,
        ] {
            let rec = crate::task::registry::TaskRecord {
                evidence: Default::default(),
                serving_context: None,
                id: "task_sanitize".into(),
                status,
                reason: Some("boom".into()),
                output: Some(
                    "visible report\n<thinking>secret plans</thinking>\nstill visible \
                     <reasoning>hidden</reasoning>"
                        .into(),
                ),
                prompt: "p".into(),
                cwd: dir.path().to_string_lossy().into_owned(),
                session_id: "s".into(),
                parent_task_id: None,
                lineage: Vec::new(),
                depth: 0,
                role: None,
                pid: None,
                pid_scope: None,
                heartbeat: 0,
                last_prompt_tokens: None,
                queue_reason: None,
                created_at: 0,
                started_at: None,
                ended_at: None,
                baseline: None,
                receipt: None,
            };
            let text = status_text_with_slots(&state, 18021, &rec, None).await;
            assert!(text.contains("visible report"), "{text}");
            assert!(text.contains("still visible"), "{text}");
            assert!(!text.contains("secret plans"), "{text}");
            assert!(!text.contains("hidden"), "{text}");
            assert!(!text.contains("<thinking>"), "{text}");
        }
    }

    #[test]
    fn validate_reasoning_effort_accepts_known_tiers_and_absence() {
        for tier in ["xhigh", "high", "medium", "low", "  high  ", "  xhigh  "] {
            assert!(
                validate_reasoning_effort(Some(tier)).is_ok(),
                "tier {tier:?} must be accepted (whitespace trimmed)"
            );
        }
        assert!(validate_reasoning_effort(None).is_ok());
        assert!(validate_reasoning_effort(Some("")).is_ok());
        assert!(validate_reasoning_effort(Some("   ")).is_ok());
    }

    #[test]
    fn validate_reasoning_effort_rejects_wrong_case() {
        // The served template's valid set is lowercase; an uppercase tier
        // would 400 mid-run, so fail fast at dispatch.
        for tier in ["XHIGH", "High", "Medium", "LOW"] {
            let msg = validate_reasoning_effort(Some(tier)).unwrap_err();
            assert!(msg.contains(tier), "error must name the bad value: {msg}");
        }
    }

    #[test]
    fn validate_reasoning_effort_rejects_invalid_tiers_with_clear_error() {
        for tier in ["bogus", "off", "none", "minimal", "max", "xhigh2"] {
            let msg = validate_reasoning_effort(Some(tier)).unwrap_err(); // must reject
            assert!(msg.contains(tier), "error must name the bad value: {msg}");
            assert!(
                msg.contains("xhigh")
                    && msg.contains("high")
                    && msg.contains("medium")
                    && msg.contains("low"),
                "error must name the valid set: {msg}"
            );
        }
    }

    #[test]
    fn coworker_schema_lists_effort_tier_in_description() {
        // The JSON schema is generated from the field's doc comment; the
        // doc comment must keep advertising the valid tier set so MCP
        // clients can self-validate before dispatch.
        let server = CastorMcpServer::new(DEFAULT_TOOL_PREFIX);
        let coworker = server
            .tools()
            .into_iter()
            .find(|t| t.name.as_ref() == "castor_coworker")
            .expect("coworker tool present");
        let schema = coworker.input_schema.as_ref();
        let props = schema
            .get("properties")
            .and_then(|v| v.get("reasoning_effort"))
            .expect("reasoning_effort must be in the input schema properties");
        let field_desc = props
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        assert!(
            field_desc.contains("xhigh")
                && field_desc.contains("high")
                && field_desc.contains("medium")
                && field_desc.contains("low"),
            "the field description must advertise the valid tier set: {field_desc}"
        );
    }

    // ------------------------------------------------------------------
    // Dispatch surface: cwd validation, session-id uniqueness, timeout
    // clamping, and explicit action enums on the task/server schemas.
    // ------------------------------------------------------------------

    #[test]
    fn validate_cwd_dir_rejects_missing_paths_and_files() {
        let dir = tempfile::tempdir().unwrap();
        assert!(validate_cwd_dir(dir.path().to_str().unwrap()).is_ok());

        let missing = dir.path().join("does_not_exist");
        let err = validate_cwd_dir(missing.to_str().unwrap()).unwrap_err();
        assert!(err.contains("does not exist"), "clear error: {err}");

        let file = dir.path().join("a_file.txt");
        std::fs::write(&file, "x").unwrap();
        let err = validate_cwd_dir(file.to_str().unwrap()).unwrap_err();
        assert!(err.contains("not a directory"), "clear error: {err}");

        // The empty-cwd guard still fires earlier in `parse_coworker_args`,
        // but a blank path must never pass validation either.
        assert!(validate_cwd_dir("").is_err());
    }

    #[test]
    fn default_session_ids_are_collision_resistant() {
        // Even dispatches "in the same millisecond" get distinct ids: the
        // monotonic/atomic sequence suffix differs.
        let a = generate_default_session_id();
        let b = generate_default_session_id();
        assert_ne!(a, b, "back-to-back default session ids must differ");
        assert!(
            a.starts_with("castor_session_") && b.starts_with("castor_session_"),
            "ids keep the castor_session_ prefix: {a}, {b}"
        );
        // Format: castor_session_{ms}_{pid}_{seq}_{nonce} — the pid and
        // nonce segments keep ids distinct across concurrent processes
        // minting in the same millisecond with the same starting seq.
        for id in [&a, &b] {
            let parts: Vec<&str> = id.split('_').collect();
            assert_eq!(parts.len(), 6, "unexpected id shape: {id}");
            assert!(parts[2].parse::<u64>().is_ok(), "ms slot: {id}");
            assert_eq!(parts[3], std::process::id().to_string(), "pid slot: {id}");
            assert!(parts[4].parse::<u64>().is_ok(), "seq slot: {id}");
            assert_eq!(parts[5].len(), 16, "nonce slot: {id}");
            assert!(
                parts[5].chars().all(|c| c.is_ascii_hexdigit()),
                "nonce slot must be hex: {id}"
            );
            assert!(
                crate::tools::delegate::validate_session_id(id).is_ok(),
                "generated id must pass the strict validator: {id}"
            );
        }
    }

    #[test]
    fn parse_coworker_args_rejects_unsafe_session_ids() {
        let dir = std::env::temp_dir().to_string_lossy().into_owned();
        let bad_ids = [
            "",
            ".",
            "..",
            "../escape",
            "a/b",
            "a\\b",
            "/absolute",
            "C:\\abs",
            "C:drive",
            "\\\\server\\share",
            "bad id",
            "bad\nid",
            "bad\u{0}id",
            "CON",
            "con.txt",
            "COM1",
            "lpt9.log",
            "x",
        ];
        // Single dispatch: every unsafe id is rejected and named.
        for bad in bad_ids.iter().take(17) {
            let err = CastorMcpServer::parse_coworker_args(Some(json!({
                "prompt": "x", "cwd": dir, "session_id": bad,
            }))).unwrap_err();
            assert!(err.contains("session_id"), "error for '{bad}' must name session_id: {err}");
        }
        // Over-long single id.
        let too_long = "x".repeat(crate::tools::delegate::MAX_SESSION_ID_BYTES + 1);
        let err = CastorMcpServer::parse_coworker_args(Some(json!({
            "prompt": "x", "cwd": dir, "session_id": too_long,
        }))).unwrap_err();
        assert!(err.contains("session_id"), "{err}");
        // Batch item: the offending index is reported.
        let err = CastorMcpServer::parse_coworker_args(Some(json!({
            "cwd": dir,
            "tasks": [{"prompt": "x"}, {"prompt": "y", "session_id": "../escape"}],
        }))).unwrap_err();
        assert!(err.contains("tasks[1]") && err.contains("session_id"), "{err}");
        // Batch item with a reserved name is rejected too.
        let err = CastorMcpServer::parse_coworker_args(Some(json!({
            "cwd": dir,
            "tasks": [{"prompt": "x", "session_id": "NUL"}],
        }))).unwrap_err();
        assert!(err.contains("tasks[0]") && err.contains("session_id"), "{err}");
        // Valid ids still parse on both shapes.
        assert!(CastorMcpServer::parse_coworker_args(Some(json!({
            "prompt": "x", "cwd": dir, "session_id": "sess_ok-1.2",
        }))).is_ok());
        assert!(CastorMcpServer::parse_coworker_args(Some(json!({
            "cwd": dir, "tasks": [{"prompt": "x", "session_id": "s1"}],
        }))).is_ok());
    }

    #[test]
    fn timeout_ms_clamps_into_safe_bounds() {
        assert_eq!(clamp_timeout_ms(0), TIMEOUT_MS_MIN);
        assert_eq!(clamp_timeout_ms(1), TIMEOUT_MS_MIN);
        assert_eq!(clamp_timeout_ms(9_999), TIMEOUT_MS_MIN);
        assert_eq!(clamp_timeout_ms(10_000), 10_000);
        assert_eq!(clamp_timeout_ms(600_000), 600_000);
        assert_eq!(clamp_timeout_ms(3_600_000), 3_600_000);
        assert_eq!(clamp_timeout_ms(3_600_001), TIMEOUT_MS_MAX);
        assert_eq!(clamp_timeout_ms(u64::MAX), TIMEOUT_MS_MAX);
    }

    #[test]
    fn task_list_limit_clamps_into_safe_bounds() {
        assert_eq!(clamp_task_list_limit(0), TASK_LIST_LIMIT_MIN);
        assert_eq!(clamp_task_list_limit(1), 1);
        assert_eq!(clamp_task_list_limit(50), 50);
        assert_eq!(clamp_task_list_limit(100), 100);
        assert_eq!(clamp_task_list_limit(101), TASK_LIST_LIMIT_MAX);
        assert_eq!(clamp_task_list_limit(usize::MAX), TASK_LIST_LIMIT_MAX);
    }

    fn seed_list_record(
        id: &str,
        status: crate::task::registry::TaskStatus,
        created_at: u64,
    ) -> crate::task::registry::TaskRecord {
        crate::task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: id.into(),
            status,
            reason: None,
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: format!("sess_{id}"),
            parent_task_id: None,
            lineage: Vec::new(),
            depth: 0,
            role: None,
            pid: None,
            pid_scope: None,
            heartbeat: 0,
            last_prompt_tokens: None,
            queue_reason: None,
            created_at,
            started_at: None,
            ended_at: None,
            baseline: None,
            receipt: None,
        }
    }

    /// True when the rendered table carries a row for `id` (the id appears
    /// in the ID column, delimited by spaces — a substring match would also
    /// hit longer ids like `term_29` inside `term_2`).
    fn has_row(out: &str, id: &str) -> bool {
        out.lines().any(|line| line.split(" | ").nth(1) == Some(id))
    }

    /// `list` bounds its response: every active task plus the `limit`
    /// newest terminal tasks, an accurate footer when older terminal tasks
    /// are hidden, and an explicit `limit` honored within the clamp bounds.
    #[test]
    fn task_list_bounds_terminal_window_and_reports_footer() {
        use crate::task::registry::TaskStatus;
        // 2 active + 30 terminal records, created in ascending order so the
        // newest terminal task is `term_29`.
        let mut tasks: Vec<_> = vec![
            seed_list_record("act_queued", TaskStatus::Queued, 1_000),
            seed_list_record("act_exec", TaskStatus::Executing, 1_001),
        ];
        tasks.extend((0..30).map(|i| {
            seed_list_record(
                &format!("term_{i}"),
                if i % 2 == 0 {
                    TaskStatus::Completed
                } else {
                    TaskStatus::Failed
                },
                2_000 + i as u64,
            )
        }));

        // Default window: both active tasks + the 10 newest terminal tasks.
        let out = format_task_list_with_slots(&tasks, TASK_LIST_LIMIT_DEFAULT, None);
        // Header, separator, and rows all have exactly 5 columns.
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines[0].split(" | ").count(), 5, "{}", lines[0]);
        assert_eq!(lines[1], "---|---|---|---|---");
        assert_eq!(
            lines[1].split('|').count(),
            5,
            "separator must have 5 columns"
        );
        assert_eq!(lines[2].split(" | ").count(), 5, "{}", lines[2]);
        let rows: Vec<&str> = out.lines().skip(2).take(12).collect();
        assert_eq!(rows.len(), 12, "expected 12 task rows, got: {out}");
        assert!(
            has_row(&out, "act_queued") && has_row(&out, "act_exec"),
            "both active tasks lead the table: {out}"
        );
        assert!(
            has_row(&out, "term_29") && has_row(&out, "term_20"),
            "the 10 newest terminal tasks must show: {out}"
        );
        assert!(
            !has_row(&out, "term_19"),
            "older terminal tasks must be cut: {out}"
        );
        assert!(
            out.contains("(showing 10 of 30 terminal tasks; pass limit=K for more)"),
            "footer must report the hidden window: {out}"
        );

        // Explicit limit: respected within the bounds.
        let out = format_task_list_with_slots(&tasks, 25, None);
        assert!(
            has_row(&out, "term_5") && has_row(&out, "term_29"),
            "limit=25 must show the 25 newest: {out}"
        );
        assert!(!has_row(&out, "term_4"), "limit=25 must cut term_4: {out}");
        assert!(
            out.contains("(showing 25 of 30 terminal tasks; pass limit=K for more)"),
            "footer tracks the explicit limit: {out}"
        );

        // A limit at or above the terminal count: every row, no footer.
        let out = format_task_list_with_slots(&tasks, 30, None);
        assert!(
            has_row(&out, "term_0"),
            "limit=30 must reach the oldest terminal task: {out}"
        );
        assert!(
            !out.contains("pass limit=K"),
            "no footer when nothing is hidden: {out}"
        );

        // Clamp bounds on the window parameter itself.
        assert_eq!(clamp_task_list_limit(0), 1);
        assert_eq!(clamp_task_list_limit(usize::MAX), 100);
        let out = format_task_list_with_slots(&tasks, clamp_task_list_limit(0), None);
        assert!(
            out.contains("(showing 1 of 30 terminal tasks; pass limit=K for more)"),
            "limit=0 clamps up to 1: {out}"
        );
        assert!(
            !has_row(&out, "term_28"),
            "the clamped window shows only the newest terminal task: {out}"
        );

        // Degenerate surfaces: empty registry and an all-active registry.
        assert_eq!(
            format_task_list_with_slots(&[], TASK_LIST_LIMIT_DEFAULT, None),
            "No tasks found."
        );
        let active_only = vec![seed_list_record("a", TaskStatus::Queued, 5)];
        let out = format_task_list_with_slots(&active_only, TASK_LIST_LIMIT_DEFAULT, None);
        assert!(
            out.contains("a") && !out.contains("terminal tasks"),
            "active-only table carries no footer: {out}"
        );
    }

    #[test]
    fn task_and_server_schemas_expose_explicit_action_enums() {
        let server = CastorMcpServer::new(DEFAULT_TOOL_PREFIX);
        let tools = server.tools();

        // schemars emits `#[schemars(with)]` enums as `$ref` + `$defs` with
        // oneOf consts; the enum values live in `$defs.<Name>.oneOf[*].const`
        // and the property carries the `$ref`.
        let resolve_const_enum =
            |schema: &serde_json::Map<String, Value>, prop: &str| -> Option<Vec<String>> {
                let prop_def = schema.get("properties")?.get(prop)?;
                let ref_name = prop_def
                    .get("$ref")?
                    .as_str()?
                    .trim_start_matches("#/$defs/");
                let one_of = schema
                    .get("$defs")?
                    .get(ref_name)?
                    .get("oneOf")?
                    .as_array()?;
                Some(
                    one_of
                        .iter()
                        .filter_map(|v| v.get("const")?.as_str())
                        .map(str::to_lowercase)
                        .collect(),
                )
            };

        let task_schema = tools[1].input_schema.as_ref();
        let task_enum = resolve_const_enum(task_schema, "action")
            .expect("task action must carry an explicit enum");
        let mut expected = TASK_ACTIONS.map(str::to_string);
        expected.sort();
        let mut got = task_enum.clone();
        got.sort();
        assert_eq!(got, expected, "task action enum mismatch: {task_enum:?}");

        let server_schema = tools[2].input_schema.as_ref();
        let server_enum = resolve_const_enum(server_schema, "action")
            .expect("server action must carry an explicit enum");
        let mut expected = SERVER_ACTIONS.map(str::to_string);
        expected.sort();
        let mut got = server_enum.clone();
        got.sort();
        assert_eq!(
            got, expected,
            "server action enum mismatch: {server_enum:?}"
        );
    }

    #[test]
    fn wait_command_embeds_explicit_long_poll_timeout() {
        let cmd = wait_command(8788, "task_abc123");

        assert!(
            cmd.contains("http://127.0.0.1:8788/task/task_abc123/wait"),
            "wait command must hit the status wait endpoint: {cmd}"
        );
        assert!(
            cmd.contains("?timeout_s=3600"),
            "wait command must pass an explicit ?timeout_s=3600 (1 h) so a \
             still-running task is not misreported as done via the 30 s default: {cmd}"
        );
        assert!(
            cmd.contains("--retry 10")
                && cmd.contains("--retry-connrefused")
                && cmd.contains("--retry-all-errors")
                && cmd.contains("--keepalive-time 30"),
            "wait command must retry all errors and send keepalive probes: {cmd}"
        );
        // The binary matches the host platform: `curl.exe` on Windows,
        // bare `curl` on POSIX.
        if cfg!(windows) {
            assert!(cmd.starts_with("curl.exe"), "{cmd}");
        } else {
            assert!(cmd.starts_with("curl "), "{cmd}");
        }
    }

    // ------------------------------------------------------------------
    // In-process: tools/list parity vs manifest constants
    // ------------------------------------------------------------------

    #[tokio::test]
    async fn list_tools_matches_manifest_constants() {
        let server = CastorMcpServer::new(DEFAULT_TOOL_PREFIX);
        let tools = server.tools();

        assert_eq!(tools.len(), 3);
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_ref()).collect();
        let expected: Vec<String> = TOOL_BASE_NAMES
            .iter()
            .map(|b| format!("{DEFAULT_TOOL_PREFIX}_{b}"))
            .collect();
        assert_eq!(names, expected, "tool names must match manifest constants");

        for t in &tools {
            assert!(
                t.description.as_ref().is_some_and(|d| !d.is_empty()),
                "tool {} must have a description",
                t.name
            );
            let schema = t.input_schema.as_ref();
            assert!(
                schema.get("type").is_some(),
                "tool {} must have an input schema with a type",
                t.name
            );
        }

        let coworker = &tools[0];
        let schema = coworker.input_schema.as_ref();
        let required = schema.get("required").and_then(|v| v.as_array()).map(|a| {
            a.iter()
                .map(|v| v.as_str().unwrap_or(""))
                .collect::<Vec<_>>()
        });
        // prompt/cwd are required only in single-task mode (schema-optional
        // when `tasks` is non-empty); the batch field must be present.
        let props = schema.get("properties").expect("coworker properties");
        assert!(props.get("tasks").is_some(), "coworker schema must expose `tasks`");
        assert!(
            props.get("read_only").is_none(),
            "coworker schema must not expose `read_only`"
        );
        assert!(
            required.as_ref().is_none_or(|r| !r.contains(&"prompt") && !r.contains(&"cwd")),
            "prompt/cwd must be schema-optional for batch mode, got {required:?}"
        );

        let task = &tools[1];
        let schema = task.input_schema.as_ref();
        let required = schema.get("required").and_then(|v| v.as_array()).map(|a| {
            a.iter()
                .map(|v| v.as_str().unwrap_or(""))
                .collect::<Vec<_>>()
        });
        assert!(
            required.as_deref() == Some(&["action"]),
            "task schema must require `action`, got {required:?}"
        );

        let server_tool = &tools[2];
        let schema = server_tool.input_schema.as_ref();
        let required = schema.get("required").and_then(|v| v.as_array()).map(|a| {
            a.iter()
                .map(|v| v.as_str().unwrap_or(""))
                .collect::<Vec<_>>()
        });
        assert!(
            required.as_deref() == Some(&["action"]),
            "server schema must require `action`, got {required:?}"
        );
    }

    #[test]
    fn format_live_turn_status_surfaces_turn_tokens_ttft_tps_and_last_tool() {
        use std::io::Write;

        let dir = std::env::temp_dir().join(format!(
            "castor_live_status_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);

        let session_id = "sess_live_1";
        let session_dir = state.sessions().join(session_id);
        std::fs::create_dir_all(&session_dir).unwrap();
        let events = session_dir.join("events.jsonl");

        // Two dispatch turns (only the last metrics must win) plus tool
        // results; the last tool that ran must be surfaced.
        let mut f = std::fs::File::create(&events).unwrap();
        writeln!(
            f,
            r#"{{"type":"dispatch","turn":1,"metrics":{{"prompt_tokens":100,"cached_tokens":20,"ttft_ms":400,"tokens_per_sec":12.5,"reasoning_tokens":7}}}}"#
        )
        .unwrap();
        writeln!(f, r#"{{"type":"tool_result","turn":2,"name":"read_file"}}"#).unwrap();
        writeln!(
            f,
            r#"{{"type":"dispatch","turn":3,"metrics":{{"prompt_tokens":250,"cached_tokens":180,"ttft_ms":95.4,"tokens_per_sec":42.0,"reasoning_tokens":33}}}}"#
        )
        .unwrap();
        writeln!(f, r#"{{"type":"tool_result","turn":4,"name":"bash"}}"#).unwrap();
        f.flush().unwrap();
        drop(f);

        let rec = crate::task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: "task_live_1".into(),
            status: crate::task::registry::TaskStatus::Executing,
            reason: None,
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: session_id.into(),
            parent_task_id: None,
            lineage: Vec::new(),
            depth: 0,
            role: None,
            pid: None,
            heartbeat: 0,
            last_prompt_tokens: None,
            queue_reason: None,
            pid_scope: None,
            created_at: 0,
            started_at: Some(0),
            ended_at: None,
            baseline: None,
            receipt: None,
        };

        let line = format_live_turn_status(&state, &rec).expect("live status line");
        assert!(line.starts_with("Live: "), "line: {line}");
        assert!(line.contains("elapsed="), "line: {line}");
        // Latest dispatch wins (turn 3, prompt 250, cached 180, ttft 95).
        assert!(line.contains("turn=3 "), "line: {line}");
        assert!(line.contains("prompt_tokens=250"), "line: {line}");
        assert!(line.contains("cached_tokens=180"), "line: {line}");
        assert!(line.contains("cache_hit=72.0%"), "line: {line}");
        assert!(line.contains("ttft_ms=95"), "line: {line}");
        assert!(line.contains("tok_per_s=42.0"), "line: {line}");
        // Latest tool_result name wins.
        assert!(line.contains("last_tool=bash"), "line: {line}");

        // No ledger → None (omitted from the status response).
        let ghost = StateDir::new(dir.join("ghost"));
        let ghost_rec = crate::task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            session_id: "does_not_exist".into(),
            ..rec.clone()
        };
        assert!(format_live_turn_status(&ghost, &ghost_rec).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Seed a task record whose pid belongs to a foreign OS/pid namespace and
    /// whose pid (1) would look ALIVE to a local probe. A scope-blind kill
    /// path would `kill_process_tree(1)`; the scope guard must skip it while
    /// still cancelling the record. Returns the task id.
    fn seed_foreign_scope_task(state: &crate::state::StateDir, id: &str) {
        let dir = state.tasks();
        std::fs::create_dir_all(&dir).unwrap();
        let rec = serde_json::json!({
            "id": id,
            "status": "executing",
            "prompt": "foreign worker",
            "cwd": "/tmp",
            "session_id": "sf",
            "pid": 1,
            "pid_scope": "foreign-os-scope",
            "heartbeat": crate::platform::now_epoch_ms(),
            "created_at": crate::platform::now_epoch_ms(),
            "started_at": crate::platform::now_epoch_ms(),
        });
        std::fs::write(dir.join(format!("{id}.json")), rec.to_string()).unwrap();
    }

    #[test]
    fn kill_task_tree_if_local_skips_foreign_scopes() {
        // The guard both MCP kill paths go through: a foreign scope must
        // never reach kill_process_tree. Pid 1 is the tripwire — a
        // scope-blind call would taskkill/SIGKILL it.
        assert!(!crate::platform::pid_scope_is_local(Some("foreign-os")));
        assert!(crate::platform::pid_scope_is_local(Some(
            crate::platform::host_scope()
        )));
        // Legacy unscoped records are assumed local (documented contract).
        assert!(crate::platform::pid_scope_is_local(None));
        // Inert foreign call: must not panic or signal anything.
        kill_task_tree_if_local(Some(1), Some("foreign-os"));
    }

    #[test]
    fn kill_task_tree_if_local_never_signals_this_process() {
        // A task record stamped with this process's pid names an in-process
        // worker: cancellation goes through the abort registry, and the
        // kill path must be a safe no-op (signalling our own pid would take
        // down the MCP server). Local scope makes this the dangerous case.
        kill_task_tree_if_local(
            Some(std::process::id()),
            Some(crate::platform::host_scope()),
        );
        kill_task_tree_if_local(Some(std::process::id()), None);
    }

    #[tokio::test]
    async fn seeded_foreign_scope_task_is_skipped_by_reaper_and_cancelled() {
        // End-to-end at the data layer the MCP handlers act on: a seeded
        // foreign-scope executing record is left alone by the scope-aware
        // disk reaper (the foreign pid is never probed), and the registry
        // cancel path terminalizes it without touching the pid.
        let guard = crate::platform::TempDirGuard::new("castor-mcp-foreign-data");
        let state = crate::state::StateDir::new(guard.path().to_path_buf());
        state.ensure().unwrap();
        seed_foreign_scope_task(&state, "task_foreign_data_1");
        let reg = crate::task::registry::TaskRegistry::new(&state);

        let _ = reg.reap_orphans_disk().await;
        let rec = reg.get("task_foreign_data_1").await.unwrap();
        assert_eq!(rec.status, crate::task::registry::TaskStatus::Executing);
        assert_eq!(rec.pid_scope.as_deref(), Some("foreign-os-scope"));

        let _ = reg
            .cancel("task_foreign_data_1", Some("Cancelled by request.".into()))
            .await;
        let rec = reg.get("task_foreign_data_1").await.unwrap();
        assert_eq!(rec.status, crate::task::registry::TaskStatus::Cancelled);
    }

    // ------------------------------------------------------------------
    // Handler-surface tests: argument validation, task actions, server
    // actions, and the live-turn status renderer's edge cases.
    // ------------------------------------------------------------------

    /// `parse_coworker_args` validation surface: missing arguments, an
    /// invalid-JSON shape, an empty prompt, a bad reasoning tier, and a
    /// missing cwd are all typed errors; a valid minimal dispatch clamps
    /// `timeout_ms` into the safe bounds.
    #[test]
    fn parse_coworker_args_validation_surface() {
        // Missing arguments entirely.
        let err = CastorMcpServer::parse_coworker_args(None).unwrap_err();
        assert!(err.contains("Missing arguments"), "{err}");

        // Wrong shape (not an object).
        let err = CastorMcpServer::parse_coworker_args(Some(json!("nope"))).unwrap_err();
        assert!(err.contains("Invalid coworker arguments"), "{err}");

        // Empty prompt.
        let err =
            CastorMcpServer::parse_coworker_args(Some(json!({"prompt": "  ", "cwd": "/tmp"})))
                .unwrap_err();
        assert!(err.contains("Prompt cannot be empty"), "{err}");

        // Bad reasoning tier.
        let err = CastorMcpServer::parse_coworker_args(Some(json!({
            "prompt": "do the thing",
            "cwd": "/tmp",
            "reasoning_effort": "MAX",
        })))
        .unwrap_err();
        assert!(
            err.contains("reasoning_effort") || err.contains("tier"),
            "{err}"
        );

        // Missing / non-directory cwd.
        let err = CastorMcpServer::parse_coworker_args(Some(json!({"prompt": "x", "cwd": ""})))
            .unwrap_err();
        assert!(!err.is_empty());

        // Valid dispatch: timeout clamps into the safe bounds.
        let params = CastorMcpServer::parse_coworker_args(Some(json!({
            "prompt": "do the thing",
            "cwd": std::env::temp_dir().to_string_lossy(),
            "timeout_ms": 1,
        })))
        .expect("valid dispatch must parse");
        assert!(
            params.timeout_ms.unwrap() >= 10_000,
            "timeout must clamp up"
        );
    }

    #[test]
    fn parse_coworker_args_batch() {
        let dir = std::env::temp_dir().to_string_lossy().into_owned();
        // Batch without top-level prompt/cwd: item cwd used, timeout clamped.
        let params = CastorMcpServer::parse_coworker_args(Some(json!({
            "tasks": [
                {"prompt": "inspect a", "cwd": dir},
                {"prompt": "inspect b", "cwd": dir, "timeout_ms": 1}
            ]
        }))).expect("batch must parse");
        let tasks = params.tasks.as_ref().unwrap();
        assert_eq!(tasks.len(), 2);
        assert_eq!(tasks[1].timeout_ms, Some(TIMEOUT_MS_MIN));
        // Item cwd falls back to top-level cwd.
        let params = CastorMcpServer::parse_coworker_args(Some(json!({
            "cwd": dir,
            "tasks": [{"prompt": "x"}]
        }))).expect("cwd fallback must parse");
        assert_eq!(params.tasks.as_ref().unwrap()[0].cwd.as_deref(), Some(dir.as_str()));
        // Empty and oversized batches are clear errors.
        let err = CastorMcpServer::parse_coworker_args(Some(json!({"tasks": []}))).unwrap_err();
        assert!(err.contains("1..=8"), "{err}");
        let nine: Vec<_> = (0..9).map(|i| json!({"prompt": format!("t{i}"), "cwd": dir})).collect();
        let err = CastorMcpServer::parse_coworker_args(Some(json!({"tasks": nine}))).unwrap_err();
        assert!(err.contains("maximum is 8"), "{err}");
        // Item without any cwd is a clear error; bad item tier names the index.
        let err = CastorMcpServer::parse_coworker_args(Some(json!({"tasks": [{"prompt": "x"}]}))).unwrap_err();
        assert!(err.contains("tasks[0]"), "{err}");
        let err = CastorMcpServer::parse_coworker_args(Some(json!({"tasks": [{"prompt": "x", "cwd": dir, "reasoning_effort": "MAX"}]}))).unwrap_err();
        assert!(err.contains("tasks[0]") && err.contains("MAX"), "{err}");
        // Single dispatch missing prompt/cwd is a clear error.
        let err = CastorMcpServer::parse_coworker_args(Some(json!({"cwd": dir}))).unwrap_err();
        assert!(err.contains("'prompt' is required"), "{err}");
        let err = CastorMcpServer::parse_coworker_args(Some(json!({"prompt": "x"}))).unwrap_err();
        assert!(err.contains("'cwd' is required"), "{err}");
        // Single dispatch parses.
        let params = CastorMcpServer::parse_coworker_args(Some(json!({"prompt": "x", "cwd": dir})))
            .unwrap();
        assert_eq!(params.prompt.as_deref(), Some("x"));
    }

    #[test]
    fn parse_coworker_args_rejects_verification_contradiction() {
        let dir = std::env::temp_dir().to_string_lossy().into_owned();
        for (prompt, cmd) in [
            ("Fix it. Do not run `cargo test`.", "cargo test"),
            ("Fix it without running tests.", "pytest -q"),
            ("Fix it. No tests.", "npm test"),
            ("Fix it and do not test.", "go test ./..."),
        ] {
            let err = CastorMcpServer::parse_coworker_args(Some(json!({
                "prompt": prompt,
                "cwd": dir,
                "test_command": cmd,
            })))
            .unwrap_err();
            assert!(err.contains("contradicts"), "{err}");
            assert!(err.contains(cmd), "error must name command: {err}");
        }
        // Batch item reports its index.
        let err = CastorMcpServer::parse_coworker_args(Some(json!({
            "tasks": [{
                "prompt": "Fix it. Do not run tests.",
                "cwd": dir,
                "test_command": "pytest",
            }]
        })))
        .unwrap_err();
        assert!(err.contains("tasks[0]"), "{err}");
        // Prompt-required command without test_command is also linted.
        let err = CastorMcpServer::parse_coworker_args(Some(json!({
            "prompt": "You must run `cargo test` before finishing. Do not run cargo test.",
            "cwd": dir,
        })))
        .unwrap_err();
        assert!(err.contains("contradicts"), "{err}");

        // Normal prompts and an ordinary test_command remain unaffected.
        for (prompt, cmd) in [
            ("Fix it and run cargo test.", "cargo test"),
            ("Do not modify docs; run `pytest -q`.", "pytest -q"),
            ("Do not run `cargo fmt`; run `cargo test`.", "cargo test"),
        ] {
            CastorMcpServer::parse_coworker_args(Some(json!({
                "prompt": prompt,
                "cwd": dir,
                "test_command": cmd,
            })))
            .expect("normal prompt must parse");
        }
    }

    #[test]
    fn parse_coworker_args_rejects_legacy_read_only() {
        let dir = std::env::temp_dir().to_string_lossy().into_owned();
        // Single dispatch: `read_only` is rejected for any value.
        for value in [json!(true), json!(false), json!("yes")] {
            let err = CastorMcpServer::parse_coworker_args(Some(json!({
                "prompt": "x",
                "cwd": dir,
                "read_only": value,
            })))
            .unwrap_err();
            assert!(err.contains("read_only"), "{err}");
            assert!(err.contains("no longer supported"), "{err}");
        }
        // Batch top-level `read_only` is rejected.
        let err = CastorMcpServer::parse_coworker_args(Some(json!({
            "tasks": [{"prompt": "x", "cwd": dir}],
            "read_only": true,
        })))
        .unwrap_err();
        assert!(err.contains("read_only"), "{err}");
        assert!(err.contains("no longer supported"), "{err}");
        // Batch item `read_only` is rejected and names the offending index.
        let err = CastorMcpServer::parse_coworker_args(Some(json!({
            "tasks": [
                {"prompt": "x", "cwd": dir},
                {"prompt": "y", "cwd": dir, "read_only": true},
            ],
        })))
        .unwrap_err();
        assert!(err.contains("tasks[1]"), "{err}");
        assert!(err.contains("read_only"), "{err}");
        assert!(err.contains("no longer supported"), "{err}");

        // All other optional parameters still parse.
        let params = CastorMcpServer::parse_coworker_args(Some(json!({
            "prompt": "x",
            "cwd": dir,
            "session_id": "sess_ok",
            "reasoning_effort": "low",
            "timeout_ms": 1,
            "extensions": ["ext"],
            "skills": ["skill"],
            "test_command": "cargo test",
        })))
        .expect("valid dispatch must still parse");
        assert_eq!(params.session_id.as_deref(), Some("sess_ok"));
        assert_eq!(params.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(params.test_command.as_deref(), Some("cargo test"));
        assert_eq!(params.timeout_ms, Some(TIMEOUT_MS_MIN));
        let batch = CastorMcpServer::parse_coworker_args(Some(json!({
            "cwd": dir,
            "tasks": [{"prompt": "x", "session_id": "s1"}],
        })))
        .expect("valid batch must still parse");
        assert_eq!(
            batch.tasks.unwrap()[0].session_id.as_deref(),
            Some("s1")
        );
    }

    #[test]
    fn dispatch_ack_and_slots_are_compact() {
        assert_eq!(format_slots(1, 4, 4), "slots: 1/4 (free: 3, cap: 4)");
        assert_eq!(format_slots(4, 2, 4), "slots: 4/2 (free: 0, cap: 4)");
        let ack = format_dispatch_ack(&[("task_a".into(), "sess_a".into())], "slots: 0/4 (free: 4, cap: 4)", 18021);
        assert!(ack.contains("task=task_a") && ack.contains("session=sess_a") && ack.contains("status=queued"));
        assert!(ack.contains("slots: 0/4 (free: 4, cap: 4)"));
        assert!(ack.contains("/task/task_a/wait?timeout_s=3600"));
        assert_eq!(ack.matches("task_a").count(), 2, "id appears once in ack body and once in wait URL: {ack}");
        let ack = format_dispatch_ack(
            &[("task_a".into(), "sess_a".into()), ("task_b".into(), "sess_b".into())],
            "slots: 0/4 (free: 4, cap: 4)",
            18021,
        );
        assert!(ack.contains("tasks=task_a:sess_a,task_b:sess_b"), "{ack}");
        assert!(ack.contains("/tasks/wait?ids=task_a,task_b&mode=any&timeout_s=3600"), "{ack}");
        assert!(!ack.contains("/task/task_a/wait"), "batch must use /tasks/wait only: {ack}");
        assert_eq!(batch_wait_command(9000, &["x".into(), "y".into()]).matches("/tasks/wait").count(), 1);
    }

    #[test]
    fn server_actions_include_new_capabilities() {
        assert_eq!(SERVER_ACTIONS, ["status", "start", "stop", "restart", "profiles", "switch_profile", "set_concurrency"]);
        let params: ServerParams = serde_json::from_value(json!({
            "action": "switch_profile", "profile": "dev", "max_concurrent_tasks": 3, "force": true
        })).unwrap();
        assert_eq!(params.profile.as_deref(), Some("dev"));
        assert_eq!(params.max_concurrent_tasks, Some(3));
        let _ = ServerActionKind::SwitchProfile;
        let _ = ServerActionKind::SetConcurrency;
    }

    #[tokio::test]
    async fn handle_server_new_actions_require_params() {
        let server = CastorMcpServer::new(DEFAULT_TOOL_PREFIX);
        let res = server.handle_server(Some(json!({"action": "switch_profile"}))).await;
        assert_eq!(res.is_error, Some(true));
        assert!(res.content[0].as_text().unwrap().text.contains("'profile' is required"));
        let res = server.handle_server(Some(json!({"action": "set_concurrency"}))).await;
        assert_eq!(res.is_error, Some(true));
        assert!(res.content[0].as_text().unwrap().text.contains("'max_concurrent_tasks' is required"));
    }

    /// `handle_task` argument-validation and action surface: missing
    /// arguments, invalid arguments, an unknown action, and the per-action
    /// `task_id` requirement all fail fast with a typed error.
    #[tokio::test]
    async fn handle_task_argument_and_action_errors() {
        let server = CastorMcpServer::new(DEFAULT_TOOL_PREFIX);

        // Missing arguments.
        let res = server.handle_task(None).await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("Missing arguments"), "{text}");

        // Invalid arguments (wrong sh        // Invalid arguments (wrong shape).
        let res = server.handle_task(Some(json!("nope"))).await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("Invalid task arguments"), "{text}");

        // Unknown action.
        let res = server
            .handle_task(Some(json!({"action": "teleport"})))
            .await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("Unknown action"), "{text}");
        assert!(text.contains("teleport"), "{text}");

        // The retired blocking `wait` action is rejected as unknown; waiting
        // is HTTP long-poll only.
        let res = server
            .handle_task(Some(json!({"action": "wait", "task_id": "task_x"})))
            .await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("Unknown action"), "{text}");

        // `status` without a task_id.
        let res = server.handle_task(Some(json!({"action": "status"}))).await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("task_id"), "{text}");

        // `cancel` without a task_id.
        let res = server.handle_task(Some(json!({"action": "cancel"}))).await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("task_id"), "{text}");

        // `kill` shares the cancel arm: same task_id requirement.
        let res = server.handle_task(Some(json!({"action": "kill"}))).await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("task_id"), "{text}");
    }

    /// A cancelled task's session ledger ends with a clean `final` tombstone:
    /// Trace UI and `castor stats` never see a cancelled session left open.
    /// The tombstone is appended exactly once even when the cancel path runs
    /// twice, and a session that already wrote its own `final` event keeps it.
    #[tokio::test]
    async fn cancel_tombstone_closes_the_session_ledger() {
        let dir = std::env::temp_dir().join(format!(
            "castor_tombstone_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);
        state.ensure().unwrap();

        // A session with a live ledger and no terminal event: the cancel path
        // must append the tombstone.
        let logger = events::EventLogger::new(&state, "sess_tomb");
        logger
            .append(json!({"type": "dispatch", "turn": 1}))
            .unwrap();
        append_cancelled_tombstone(&state, "task_tomb", "sess_tomb");
        let events = logger.read_all();
        let finals: Vec<_> = events.iter().filter(|e| e["type"] == "final").collect();
        assert_eq!(finals.len(), 1, "exactly one final tombstone: {events:?}");
        assert_eq!(finals[0]["status"], "cancelled");
        assert_eq!(finals[0]["taskId"], "task_tomb");
        assert_eq!(finals[0]["reason"], "Cancelled by request");

        // A second cancel is a no-op: the ledger already ends with `final`.
        append_cancelled_tombstone(&state, "task_tomb", "sess_tomb");
        let all = logger.read_all();
        let finals: Vec<_> = all.iter().filter(|e| e["type"] == "final").collect();
        assert_eq!(
            finals.len(),
            1,
            "repeat cancel must not duplicate: {finals:?}"
        );

        // A session whose worker already wrote its own `final` for THIS task
        // keeps it untouched.
        let logger2 = events::EventLogger::new(&state, "sess_done");
        logger2
            .append(json!({"type": "final", "status": "completed", "taskId": "task_done"}))
            .unwrap();
        append_cancelled_tombstone(&state, "task_done", "sess_done");
        let events2 = logger2.read_all();
        assert_eq!(events2.len(), 1, "existing final must survive: {events2:?}");
        assert_eq!(events2[0]["status"], "completed");

        // A reused session whose trailing `final` belongs to ANOTHER task must
        // not be treated as this cancelled task's final: append one with this
        // task's taskId.
        let logger3 = events::EventLogger::new(&state, "sess_reused");
        logger3
            .append(json!({"type": "final", "status": "completed", "taskId": "task_other"}))
            .unwrap();
        append_cancelled_tombstone(&state, "task_reused", "sess_reused");
        let events3 = logger3.read_all();
        let finals3: Vec<_> = events3.iter().filter(|e| e["type"] == "final").collect();
        assert_eq!(
            finals3.len(),
            2,
            "reused session must get a final for the cancelled task: {events3:?}"
        );
        assert_eq!(finals3[1]["status"], "cancelled");
        assert_eq!(finals3[1]["taskId"], "task_reused");
        // Repeat for the same task is now a no-op.
        append_cancelled_tombstone(&state, "task_reused", "sess_reused");
        assert_eq!(
            logger3
                .read_all()
                .iter()
                .filter(|e| e["type"] == "final")
                .count(),
            2
        );

        // A session with no ledger gets one created with the cancelled final.
        append_cancelled_tombstone(&state, "task_ghost", "sess_ghost");
        let ghost = events::EventLogger::new(&state, "sess_ghost").read_all();
        assert_eq!(ghost.len(), 1, "tombstone must create the ledger: {ghost:?}");
        assert_eq!(ghost[0]["type"], "final");
        assert_eq!(ghost[0]["status"], "cancelled");
        assert_eq!(ghost[0]["taskId"], "task_ghost");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn cancel_action_refreshes_telemetry_stats_json() {
        let _lock = crate::config::ENV_LOCK.lock().await;
        let dir = std::env::temp_dir().join(format!(
            "castor_cancel_stats_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);
        state.ensure().unwrap();
        let registry = crate::task::registry::TaskRegistry::new(&state);
        let task_id = registry
            .create("cancel me", dir.to_str().unwrap(), "sess_cancel_stats")
            .await
            .unwrap();
        let prev = std::env::var_os("CASTOR_STATE_DIR");
        // SAFETY: ENV_LOCK serializes env mutation across the test suite.
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
        let server = CastorMcpServer::new(DEFAULT_TOOL_PREFIX);
        let res = server
            .handle_task(Some(json!({"action": "cancel", "task_id": task_id})))
            .await;
        match prev {
            Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
            None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
        }
        assert_eq!(res.is_error, Some(false), "{res:?}");
        let stats_path = state.root().join("telemetry/stats.json");
        assert!(
            stats_path.exists(),
            "cancel must refresh telemetry/stats.json"
        );
        let stats: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&stats_path).unwrap()).unwrap();
        assert_eq!(stats["total_tasks_cancelled"], 1, "{stats}");
        assert_eq!(stats["total_tasks_completed"], 0, "{stats}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn status_text_includes_live_block_for_queued_task() {
        let dir = std::env::temp_dir().join(format!(
            "castor_status_live_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);
        let sess = state.sessions().join("sess_live");
        std::fs::create_dir_all(&sess).unwrap();
        std::fs::write(
            sess.join("events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":3,\"metrics\":{\"prompt_tokens\":1200,\"cached_tokens\":800}}\n",
        )
        .unwrap();

        let rec = crate::task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: "task_live".into(),
            status: crate::task::registry::TaskStatus::Queued,
            reason: None,
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "sess_live".into(),
            parent_task_id: None,
            lineage: Vec::new(),
            depth: 0,
            role: None,
            pid: None,
            pid_scope: None,
            heartbeat: 0,
            last_prompt_tokens: None,
            queue_reason: None,
            created_at: crate::platform::now_epoch_ms(),
            started_at: None,
            ended_at: None,
            baseline: None,
            receipt: None,
        };
        let text = status_text_with_slots(&state, 18021, &rec, None).await;
        assert!(text.contains("status=queued"), "{text}");
        assert!(text.contains("turn=3"), "{text}");
        assert!(text.contains("prompt_tokens=1200"), "{text}");
        assert!(
            text.contains("/task/task_live/wait?timeout_s=3600"),
            "{text}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `format_live_turn_status` on a ledger larger than the 64 KiB tail
    /// window: the reader seeks to the tail, drops the possibly-partial
    /// first line, and still resolves the latest dispatch metrics.
    #[test]
    fn format_live_turn_status_reads_tail_of_large_ledger() {
        let dir = std::env::temp_dir().join(format!(
            "castor_live_tail_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);
        let rec = crate::task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: "task_tail".into(),
            status: crate::task::registry::TaskStatus::Executing,
            reason: None,
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "sess_tail".into(),
            parent_task_id: None,
            lineage: Vec::new(),
            depth: 0,
            role: None,
            pid: None,
            pid_scope: None,
            heartbeat: 0,
            last_prompt_tokens: None,
            queue_reason: None,
            created_at: crate::platform::now_epoch_ms(),
            started_at: Some(crate::platform::now_epoch_ms()),
            ended_at: None,
            baseline: None,
            receipt: None,
        };

        let sess = state.sessions().join("sess_tail");
        std::fs::create_dir_all(&sess).unwrap();
        let events = sess.join("events.jsonl");

        // Pad well past the 64 KiB tail window with filler events, then a
        // final dispatch carrying the metrics the status line must surface.
        let mut ledger = String::new();
        let filler = "{\"type\":\"filler\",\"pad\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}\n";
        while ledger.len() < 70 * 1024 {
            ledger.push_str(filler);
        }
        ledger.push_str(
            "{\"type\":\"dispatch\",\"turn\":9,\"metrics\":{\"prompt_tokens\":4321,\"cached_tokens\":0,\"ttft_ms\":12.4,\"tokens_per_sec\":55.5},\"tool_calls\":[{\"name\":\"bash\"}]}\n",
        );
        std::fs::write(&events, ledger).unwrap();

        let line = format_live_turn_status(&state, &rec)
            .expect("tail-window ledger must yield a status line");
        assert!(line.contains("turn=9"), "{line}");
        assert!(line.contains("prompt_tokens=4321"), "{line}");
        assert!(line.contains("ttft_ms=12"), "{line}");
        assert!(line.contains("tok_per_s=55.5"), "{line}");
        assert!(line.contains("last_tool=bash"), "{line}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An archived (zstd-only) session still powers the live status line:
    /// the tail reader decodes the compressed ledger transparently.
    #[test]
    fn format_live_turn_status_reads_archived_ledger() {
        let dir = std::env::temp_dir().join(format!(
            "castor_live_zst_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);
        let rec = crate::task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: "task_zst".into(),
            status: crate::task::registry::TaskStatus::Executing,
            reason: None,
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "sess_zst".into(),
            parent_task_id: None,
            lineage: Vec::new(),
            depth: 0,
            role: None,
            pid: None,
            pid_scope: None,
            heartbeat: 0,
            last_prompt_tokens: None,
            queue_reason: None,
            created_at: crate::platform::now_epoch_ms(),
            started_at: Some(crate::platform::now_epoch_ms()),
            ended_at: None,
            baseline: None,
            receipt: None,
        };
        let sess = state.sessions().join("sess_zst");
        std::fs::create_dir_all(&sess).unwrap();
        let nl = 0x0Au8 as char;
        let mut body = String::from(
            "{\"type\":\"filler\",\"pad\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}",
        );
        body.push(nl);
        let filler = "{\"type\":\"filler\",\"pad\":\"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\"}";
        while body.len() < 70 * 1024 {
            body.push_str(filler);
            body.push(nl);
        }
        body.push_str(
            "{\"type\":\"dispatch\",\"turn\":4,\"metrics\":{\"prompt_tokens\":777,\"cached_tokens\":0}}"
        );
        body.push(nl);
        let mut enc = zstd::Encoder::new(Vec::new(), 3).unwrap();
        use std::io::Write;
        enc.write_all(body.as_bytes()).unwrap();
        std::fs::write(sess.join("events.jsonl.zst"), enc.finish().unwrap()).unwrap();

        let line = format_live_turn_status(&state, &rec)
            .expect("compressed ledger must yield a status line");
        assert!(line.contains("turn=4"), "{line}");
        assert!(line.contains("prompt_tokens=777"), "{line}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The compressed tail path: a ledger whose compressed size exceeds the
    /// 64 KiB window still decodes and resolves the latest dispatch metrics.
    #[test]
    fn format_live_turn_status_reads_large_archived_ledger() {
        let dir = std::env::temp_dir().join(format!(
            "castor_live_zst_tail_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);
        let rec = crate::task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: "task_zst_tail".into(),
            status: crate::task::registry::TaskStatus::Executing,
            reason: None,
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "sess_zst_tail".into(),
            parent_task_id: None,
            lineage: Vec::new(),
            depth: 0,
            role: None,
            pid: None,
            pid_scope: None,
            heartbeat: 0,
            last_prompt_tokens: None,
            queue_reason: None,
            created_at: crate::platform::now_epoch_ms(),
            started_at: Some(crate::platform::now_epoch_ms()),
            ended_at: None,
            baseline: None,
            receipt: None,
        };
        let sess = state.sessions().join("sess_zst_tail");
        std::fs::create_dir_all(&sess).unwrap();
        // Randomly-padded JSONL filler keeps every line parseable while
        // making the compressed form incompressible enough to exceed the
        // 64 KiB tail window on disk.
        let mut ledger = String::new();
        let mut seed: u32 = 0x9e3779b9;
        while ledger.len() < 400 * 1024 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ledger.push_str("{\"type\":\"filler\",\"pad\":\"");
            for _ in 0..32 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ledger.push(char::from(b'a' + (seed % 26) as u8));
            }
            ledger.push_str("}\n");
        }
        let dispatch = b"{\"type\":\"dispatch\",\"turn\":7,\"metrics\":{\"prompt_tokens\":31415,\"cached_tokens\":0}}\n";
        ledger.push_str(std::str::from_utf8(dispatch).unwrap());
        let mut enc = zstd::Encoder::new(Vec::new(), 3).unwrap();
        use std::io::Write;
        enc.write_all(ledger.as_bytes()).unwrap();
        let compressed = enc.finish().unwrap();
        assert!(
            compressed.len() > 64 * 1024,
            "fixture must exceed the tail window: {}",
            compressed.len()
        );
        std::fs::write(sess.join("events.jsonl.zst"), compressed).unwrap();

        let line = format_live_turn_status(&state, &rec)
            .expect("large compressed ledger must yield a status line");
        assert!(line.contains("turn=7"), "{line}");
        assert!(line.contains("prompt_tokens=31415"), "{line}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `format_live_turn_status` surfaces the `tool_result` ledger event as
    /// the running tool (the real event shape the runner emits).
    #[test]
    fn format_live_turn_status_surfaces_tool_result_event() {
        let dir = std::env::temp_dir().join(format!(
            "castor_live_tr_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);
        let rec = crate::task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: "task_tr".into(),
            status: crate::task::registry::TaskStatus::Executing,
            reason: None,
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "sess_tr".into(),
            parent_task_id: None,
            lineage: Vec::new(),
            depth: 0,
            role: None,
            pid: None,
            pid_scope: None,
            heartbeat: 0,
            last_prompt_tokens: None,
            queue_reason: None,
            created_at: crate::platform::now_epoch_ms(),
            started_at: Some(crate::platform::now_epoch_ms()),
            ended_at: None,
            baseline: None,
            receipt: None,
        };
        let sess = state.sessions().join("sess_tr");
        std::fs::create_dir_all(&sess).unwrap();
        std::fs::write(
            sess.join("events.jsonl"),
            "{\"type\":\"dispatch\",\"turn\":1}\n{\"type\":\"tool_result\",\"name\":\"read_file\"}\n",
        )
        .unwrap();
        let line = format_live_turn_status(&state, &rec).expect("must yield a line");
        assert!(line.contains("last_tool=read_file"), "{line}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// path. The state-dir / config-load failure branches are exercised by
    /// the stdio-level tests; here we pin the pure validation surface.
    #[tokio::test]
    async fn handle_server_argument_errors() {
        let server = CastorMcpServer::new(DEFAULT_TOOL_PREFIX);

        // Missing arguments.
        let res = server.handle_server(None).await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("Missing arguments"), "{text}");

        // Invalid arguments (wrong shape).
        let res = server.handle_server(Some(json!("nope"))).await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("Invalid server arguments"), "{text}");

        // Unknown action: `run_server` returns a typed error string.
        let res = server
            .handle_server(Some(json!({"action": "reboot"})))
            .await;
        assert_eq!(res.is_error, Some(true));
        let text = res.content[0].as_text().unwrap().text.clone();
        assert!(text.contains("Unknown action") && text.contains("reboot"), "{text}");
    }

    /// `format_live_turn_status` edge cases: an empty ledger yields `None`,
    /// malformed JSONL lines are skipped without failing, a dispatch with no
    /// metrics renders `-` placeholders, and a `tool_result` event updates
    /// the last-tool field.
    #[test]
    fn format_live_turn_status_edge_cases() {
        let dir = std::env::temp_dir().join(format!(
            "castor_live_edge_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);
        let rec = crate::task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: "task_edge".into(),
            status: crate::task::registry::TaskStatus::Executing,
            reason: None,
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "sess_edge".into(),
            parent_task_id: None,
            lineage: Vec::new(),
            depth: 0,
            role: None,
            pid: None,
            pid_scope: None,
            heartbeat: 0,
            last_prompt_tokens: None,
            queue_reason: None,
            created_at: crate::platform::now_epoch_ms(),
            started_at: Some(crate::platform::now_epoch_ms()),
            ended_at: None,
            baseline: None,
            receipt: None,
        };

        // No ledger at all → None.
        assert!(format_live_turn_status(&state, &rec).is_none());

        let sess = state.sessions().join("sess_edge");
        std::fs::create_dir_all(&sess).unwrap();
        let events = sess.join("events.jsonl");

        // Empty file → None (no dispatch ever seen).
        std::fs::write(&events, "").unwrap();
        assert!(format_live_turn_status(&state, &rec).is_none());

        // Malformed lines are skipped; a bare dispatch (no metrics) renders
        // `-` placeholders; the `tool_result` event updates last_tool.
        std::fs::write(
            &events,
            "{ not json\n\n{\"type\":\"dispatch\",\"turn\":2}\n{\"type\":\"tool_result\",\"name\":\"bash\"}\n",
        )
        .unwrap();
        let line = format_live_turn_status(&state, &rec).expect("dispatch must yield a line");
        assert!(line.contains("turn=2"), "{line}");
        assert!(line.contains("prompt_tokens=-"), "{line}");
        assert!(line.contains("cached_tokens=-"), "{line}");
        assert!(!line.contains("cache_hit="), "{line}");
        assert!(line.contains("ttft_ms=-"), "{line}");
        assert!(line.contains("tok_per_s=-"), "{line}");
        assert!(line.contains("last_tool=bash"), "{line}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `status_text` renders every terminal and live status shape: the
    /// failed/rejected reason line, the cancelled one-liner, and the queued
    /// live block with the wait command.
    #[tokio::test]
    async fn status_text_renders_every_status_shape() {
        let dir = std::env::temp_dir().join(format!(
            "castor_status_shapes_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = StateDir::new(&dir);

        let base = || crate::task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: "task_shape".into(),
            status: crate::task::registry::TaskStatus::Queued,
            reason: None,
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "sess_shape".into(),
            parent_task_id: None,
            lineage: Vec::new(),
            depth: 0,
            role: None,
            pid: None,
            pid_scope: None,
            heartbeat: 0,
            last_prompt_tokens: None,
            queue_reason: None,
            created_at: crate::platform::now_epoch_ms(),
            started_at: None,
            ended_at: None,
            baseline: None,
            receipt: None,
        };

        // Failed with a reason.
        let mut rec = base();
        rec.status = crate::task::registry::TaskStatus::Failed;
        rec.reason = Some("boom".into());
        let text = status_text_with_slots(&state, 18021, &rec, None).await;
        assert!(text.contains("status=failed"), "{text}");
        assert!(text.contains("boom"), "{text}");

        // Failed without a reason: the canned fallback.
        let mut rec = base();
        rec.status = crate::task::registry::TaskStatus::Failed;
        let text = status_text_with_slots(&state, 18021, &rec, None).await;
        assert!(text.contains("Unknown failure"), "{text}");

        // Rejected decomposition.
        let mut rec = base();
        rec.status = crate::task::registry::TaskStatus::RejectedDecomposition;
        rec.reason = Some("gate".into());
        let text = status_text_with_slots(&state, 18021, &rec, None).await;
        assert!(text.contains("status=rejected_decomposition"), "{text}");

        // Cancelled: the one-liner.
        let mut rec = base();
        rec.status = crate::task::registry::TaskStatus::Cancelled;
        let text = status_text_with_slots(&state, 18021, &rec, None).await;
        assert!(text.contains("[task] id=task_shape status=cancelled"), "{text}");

        // Queued: the live block with the wait command.
        let rec = base();
        let text = status_text_with_slots(&state, 18021, &rec, None).await;
        assert!(text.contains("status=queued"), "{text}");
        assert!(
            text.contains("/task/task_shape/wait?timeout_s=3600"),
            "{text}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
