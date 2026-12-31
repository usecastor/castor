//! Castor CLI commands, arguments parser, and execution handlers.

use clap::{Parser, Subcommand};

use crate::config;
use crate::engine;
#[cfg(feature = "mcp")]
use crate::mcp;
#[cfg(feature = "mcp")]
use crate::runner;
use crate::state;
use crate::task;
use crate::telemetry;

#[derive(Parser)]
#[command(name = "castor", version, about = "Castor: Rust MCP toolchain")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Run the MCP server (default subcommand)
    Mcp,
    /// Run one headless agent task and print the result
    Run(RunArgs),
    /// Run the status / long-poll HTTP server (singleton)
    Status {
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
        /// Override the listen port
        #[arg(long)]
        port: Option<u16>,
    },
    /// Wait for background tasks to complete (long-poll HTTP with disk fallback)
    Wait {
        /// Task IDs to wait for (one or more)
        #[arg(required = true, num_args = 1..)]
        ids: Vec<String>,
        /// Wait mode: "all" (default) waits for every task; "any" wakes
        /// as soon as one task is terminal
        #[arg(long, default_value = "all", value_parser = ["all", "any"])]
        mode: String,
        /// Maximum wait time in seconds (default: 3600)
        #[arg(long, default_value = "3600")]
        timeout_s: u64,
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
        /// Override the status server port
        #[arg(long)]
        port: Option<u16>,
    },
    /// Run the interactive Castor Trace visualizer web server
    Trace {
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
        /// Override the listen port (default: 18022)
        #[arg(long)]
        port: Option<u16>,
    },
    /// Manage the engine (status | start | stop | restart | profiles | profile)
    Server {
        #[command(subcommand)]
        action: ServerAction,
    },
    /// Inspect or modify configuration
    Config(ConfigArgs),
    /// Install / register the Castor MCP server with a client
    Install {
        /// Target client: claude, antigravity, or all
        #[arg(long, default_value = "all")]
        client: String,
    },
    /// Audit the canonical LLM contract registry (Cloud- and Local-facing)
    Contracts {
        /// Filter by audience: cloud, local, or all
        #[arg(long, default_value = "all")]
        audience: String,
        /// Output format: summary, full, json, markdown, or html
        #[arg(long, default_value = "summary")]
        format: String,
        /// Write the rendered output to a file instead of stdout
        #[arg(long)]
        out: Option<String>,
        /// Drift-verification gate: exit non-zero when the canonical
        /// contract docs drift from the registry
        #[arg(long)]
        check: bool,
    },
    /// Archive idle session ledgers as verified zstd blobs
    /// (removing empty session dirs along the way)
    Gc {
        /// Archive ledgers idle for more than N days (default: config)
        #[arg(long)]
        days: Option<u32>,
        /// zstd compression level 1..=22 (default: config)
        #[arg(long)]
        level: Option<i32>,
        /// Report what would be archived without writing or deleting
        #[arg(long)]
        dry_run: bool,
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
    },
    /// View telemetry and operational statistics
    Stats {
        /// Print machine-readable JSON
        #[arg(short, long)]
        json: bool,
        /// Restrict stats to events within a duration of now
        /// (e.g. `24h`, `7d`, `120m`)
        #[arg(short, long, value_name = "DURATION")]
        since: Option<String>,
        /// Break down the stats by UTC day (`YYYY-MM-DD`)
        #[arg(short = 'd', long)]
        by_day: bool,
        /// Disable colored output
        #[arg(long)]
        no_color: bool,
        /// Surface the Hall of Fame extremes section
        #[arg(long)]
        extremes: bool,
        /// Report only ledgers still on disk (exclude historical baseline)
        #[arg(long)]
        live_only: bool,
        /// Re-derive with the cache disabled and fail on any drift
        #[arg(long)]
        verify: bool,
    },
    /// Inspect or update the concurrency cap (config cap, engine slots, cwnd)
    Concurrency {
        /// New `max_concurrent_tasks` cap (>= 1); omit to inspect only
        n: Option<u32>,
        /// Print machine-readable JSON
        #[arg(long)]
        json: bool,
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
    },
    /// Inspect or control tasks
    Tasks {
        #[command(subcommand)]
        action: TasksAction,
    },
    /// One-shot health check of engine, status server, profile, and state
    Doctor {
        /// Print machine-readable JSON
        #[arg(long)]
        json: bool,
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
    },
    /// (test helper) hold a task slot for a few seconds
    #[command(name = "__sem_child", hide = true)]
    __SemChild {
        /// State dir root
        state_dir: String,
        /// Task id to bind to the lease
        task_id: String,
        /// Maximum slots (default 1)
        #[arg(long, default_value = "1")]
        max_slots: usize,
        /// Hold duration in seconds (default 3)
        #[arg(long, default_value = "3")]
        hold_secs: u64,
    },
}

#[derive(Debug, clap::Args)]
pub struct RunArgs {
    /// Task prompt. `-` (or omitting it with piped stdin) reads the prompt
    /// from stdin.
    pub prompt: Option<String>,
    /// Read the prompt from this file instead of the command line
    #[arg(long)]
    pub prompt_file: Option<String>,
    /// Working directory for the task (default: current directory)
    #[arg(long)]
    pub cwd: Option<String>,
    /// Engine model id (default: config/engine-detected)
    #[arg(long)]
    pub model: Option<String>,
    /// OpenAI-compatible base URL (default: config)
    #[arg(long)]
    pub base_url: Option<String>,
    /// API key for the base URL (default: config)
    #[arg(long)]
    pub api_key: Option<String>,
    /// Disable the DGI decomposition gate for this run (in-memory only)
    #[arg(long)]
    pub no_dgi: bool,
    /// Reasoning effort tier for the run (default: the configured session
    /// tier, `high`; `none` sends no override)
    #[arg(long, value_parser = ["none", "low", "medium", "high", "xhigh"])]
    pub reasoning_effort: Option<String>,
    /// Required verification command for the run: injected into the worker's
    /// prompt, enforced by the post-edit verification latch, and recorded in
    /// the task evidence
    #[arg(long)]
    pub test_command: Option<String>,
    /// Wall-clock timeout for the whole run, in seconds
    #[arg(long)]
    pub timeout_secs: Option<u64>,
    /// Sandbox level for tool execution this run
    #[arg(long, value_parser = ["strict", "standard", "permissive"])]
    pub sandbox: Option<String>,
    /// Run against a throwaway state dir (removed on exit): zero `TaskGate`
    /// contention with the host daemon and zero leftover state on disk.
    #[arg(long)]
    pub ephemeral: bool,
    /// Output format: plain final text, or one JSON ledger-summary object
    #[arg(long, value_parser = ["text", "json"], default_value = "text")]
    pub format: String,
}

#[derive(Debug, clap::Args)]
pub struct ConfigArgs {
    /// Print the effective config as JSON (secrets redacted, with provenance)
    #[arg(long)]
    pub json: bool,
    #[command(subcommand)]
    pub action: Option<ConfigAction>,
}

#[derive(Debug, clap::Subcommand)]
pub enum ConfigAction {
    /// Print one key's effective value, provenance, and env override
    Get { key: String },
    /// Write one key into <state_dir>/config.json (validated, atomic)
    Set { key: String, value: String },
    /// Remove one key from <state_dir>/config.json
    Unset { key: String },
}

#[derive(Debug, clap::Subcommand)]
#[allow(clippy::large_enum_variant)]
pub enum ServerAction {
    /// Engine health, active model, slots, and AIMD snapshot
    Status {
        /// Print machine-readable JSON
        #[arg(long)]
        json: bool,
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
    },
    /// Boot the engine (already-healthy is a success)
    Start {
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
    },
    /// Stop the engine, refusing while tasks are active unless --force
    Stop {
        /// Stop even when a task is queued or executing
        #[arg(long)]
        force: bool,
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
    },
    /// Stop cleanly, then boot and wait for health
    Restart {
        /// Stop even when a task is queued or executing
        #[arg(long)]
        force: bool,
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
    },
    /// List all configured profiles
    Profiles {
        /// Print machine-readable JSON
        #[arg(long)]
        json: bool,
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
    },
    /// Switch to a named profile, or `set` / `remove` one
    Profile {
        /// Profile name to switch to (omitted when using set/remove)
        name: Option<String>,
        /// Switch even when a task is queued or executing
        #[arg(long)]
        force: bool,
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
        #[command(subcommand)]
        action: Option<ProfileAction>,
    },
}

#[derive(Debug, clap::Subcommand)]
pub enum ProfileAction {
    /// Create or update a profile from the given fields
    Set {
        name: String,
        /// Launch command for this profile
        #[arg(long)]
        launch: Option<String>,
        /// Stop command for this profile
        #[arg(long)]
        stop: Option<String>,
        /// Model id for this profile
        #[arg(long)]
        model: Option<String>,
        /// Context window for this profile
        #[arg(long)]
        max_context: Option<u64>,
        /// Slot capacity for this profile
        #[arg(long)]
        max_slots: Option<usize>,
        /// Base URL for this profile
        #[arg(long)]
        base_url: Option<String>,
        /// Human-readable description
        #[arg(long)]
        description: Option<String>,
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
    },
    /// Delete a profile (clears `active_profile` when it named this one)
    Remove {
        name: String,
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
    },
}

#[derive(Debug, clap::Subcommand)]
pub enum TasksAction {
    /// List tasks, newest first (terminal window bounded by --limit)
    List {
        /// Maximum terminal tasks to show (default 10)
        #[arg(long, default_value_t = 10)]
        limit: usize,
        /// Print machine-readable JSON
        #[arg(long)]
        json: bool,
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
    },
    /// Show one task by id
    Status {
        id: String,
        /// Print machine-readable JSON
        #[arg(long)]
        json: bool,
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
    },
    /// Cancel one task by id
    Cancel {
        id: String,
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
    },
    /// Cancel every queued or executing task
    CancelAll {
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
    },
    /// Kill a task's worker tree and cancel it
    Kill {
        id: String,
        /// Override the state dir root
        #[arg(long)]
        state_dir: Option<String>,
    },
}

/// Current wall-clock time as epoch milliseconds.
fn now_epoch_ms() -> u64 {
    crate::platform::now_epoch_ms()
}

/// Resolve the headless-run prompt: the positional argument, `--prompt-file`,
/// or stdin when the prompt is `-`/omitted and stdin is piped.
#[cfg(feature = "mcp")]
fn resolve_run_prompt(args: &RunArgs) -> Result<String, String> {
    if let Some(path) = &args.prompt_file {
        return std::fs::read_to_string(path).map_err(|e| format!("--prompt-file {path}: {e}"));
    }
    match args.prompt.as_deref() {
        Some(p) if p != "-" => Ok(p.to_string()),
        _ => {
            use std::io::{IsTerminal, Read};
            if std::io::stdin().is_terminal() {
                return Err(
                    "no prompt: pass it as an argument, use --prompt-file, or pipe it on stdin"
                        .to_string(),
                );
            }
            let mut buf = String::new();
            std::io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| format!("reading stdin prompt: {e}"))?;
            Ok(buf)
        }
    }
}

/// A throwaway state dir for one `castor run --ephemeral` dispatch.
///
/// `CASTOR_STATE_DIR` is pinned to a fresh temp dir for the lifetime of the
/// guard, so every state-derived path in the process (task registry, session
/// ledger, `TaskGate` slot files, telemetry) lands inside it: the run never
/// contends with a host daemon's gate and leaves nothing behind on exit.
#[cfg(feature = "mcp")]
pub(crate) struct EphemeralState {
    dir: tempfile::TempDir,
    previous: Option<std::ffi::OsString>,
}

#[cfg(feature = "mcp")]
impl EphemeralState {
    /// Create the temp state dir and point `CASTOR_STATE_DIR` at it.
    ///
    /// # Safety (caller)
    /// Must not race other env mutations; `castor run` is a single-dispatch
    /// CLI process, so nothing else reads the environment here.
    pub(crate) fn new() -> Result<Self, std::io::Error> {
        let dir = tempfile::tempdir().map_err(std::io::Error::other)?;
        let previous = std::env::var_os("CASTOR_STATE_DIR");
        // SAFETY: single-threaded CLI entry point; no concurrent env reader.
        unsafe { std::env::set_var("CASTOR_STATE_DIR", dir.path()) };
        Ok(Self { dir, previous })
    }

    /// The temp state dir root.
    pub(crate) fn path(&self) -> &std::path::Path {
        self.dir.path()
    }
}

#[cfg(feature = "mcp")]
impl Drop for EphemeralState {
    fn drop(&mut self) {
        // SAFETY: the guard outlives every state consumer in the process.
        unsafe {
            match &self.previous {
                Some(v) => std::env::set_var("CASTOR_STATE_DIR", v),
                None => std::env::remove_var("CASTOR_STATE_DIR"),
            }
        }
    }
}

/// Cancel this run's task record when the process exits without reaching a
/// terminal state (a killed CLI, a panic, or an early return). A record left
/// `queued`/`executing` after its owner died is a ghost in the Trace UI, so
/// the reaper must find it terminal, not pending.
#[cfg(feature = "mcp")]
struct CancelOnExit {
    state: state::StateDir,
    task_id: String,
}

#[cfg(feature = "mcp")]
impl CancelOnExit {
    /// Arm the guard, then run `f`. On any path that leaves the task record
    /// non-terminal, cancel it with `reason`.
    async fn guard_and_run<F, Fut>(
        state: &state::StateDir,
        task_id: &str,
        reason: &'static str,
        f: F,
    ) -> Fut::Output
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future,
    {
        let guard = CancelOnExit {
            state: state.clone(),
            task_id: task_id.to_string(),
        };
        let out = f().await;
        guard.settle(reason).await;
        out
    }

    /// Idempotent: cancel the run's task and any still-active or queued
    /// descendants while they are non-terminal.
    async fn settle(&self, reason: &'static str) {
        cancel_run_lineage(&self.state, &self.task_id, reason).await;
    }
}

#[cfg(feature = "mcp")]
impl Drop for CancelOnExit {
    fn drop(&mut self) {
        // Best-effort synchronous cancel for the paths `settle` cannot cover
        // (panic unwinding, process abort): a stale `queued` record with a
        // dead pid is reaped by `TaskRegistry::reap_orphans_disk`, but closing
        // it here keeps the Trace UI honest immediately.
        let state = self.state.clone();
        let task_id = self.task_id.clone();
        std::thread::spawn(move || {
            let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            else {
                return;
            };
            rt.block_on(cancel_run_lineage(
                &state,
                &task_id,
                "client exited before the task finished",
            ));
        })
        .join()
        .ok();
    }
}

/// Poll cadence while draining a run's descendant lineage.
#[cfg(feature = "mcp")]
const DESCENDANT_POLL_MS: u64 = 25;

/// How long a terminal descendant without its own `final` event is given to
/// let its worker's terminal writer land before the CLI closes the ledger.
#[cfg(feature = "mcp")]
const FINAL_EVENT_SETTLE_MS: u64 = 250;

/// Whether the descendant's session ledger already carries a `final` event
/// tagging its exact task id.
#[cfg(feature = "mcp")]
fn has_final_event(state: &state::StateDir, rec: &task::registry::TaskRecord) -> bool {
    runner::events::EventLogger::new(state, &rec.session_id)
        .read_all()
        .iter()
        .any(|ev| {
            ev.get("type").and_then(serde_json::Value::as_str) == Some("final")
                && ev.get("taskId").and_then(serde_json::Value::as_str) == Some(rec.id.as_str())
        })
}

/// Append the terminal `final` event for a record that already reached a
/// terminal state.
#[cfg(feature = "mcp")]
fn append_terminal_event(state: &state::StateDir, rec: &task::registry::TaskRecord) {
    runner::events::append_final_event(
        state,
        &rec.session_id,
        &rec.id,
        &rec.status.to_string(),
        rec.reason.as_deref().unwrap_or(""),
    );
}

/// Wait until every descendant of `root_task_id` (any depth, including queued
/// and newly spawned) is terminal and has its `taskId`-bearing `final` event.
/// In-process workers share this process's Tokio runtime and the same
/// `TaskGate`, so a child queued behind the parent's slot proceeds as soon as
/// the parent releases it; the CLI must stay alive until the lineage settles.
#[cfg(feature = "mcp")]
async fn drain_run_descendants(state: &state::StateDir, root_task_id: &str) {
    let registry = task::registry::TaskRegistry::new(state);
    loop {
        let descendants = registry.descendants_of(root_task_id).await;
        if descendants.iter().any(|r| !r.status.is_terminal()) {
            tokio::time::sleep(std::time::Duration::from_millis(DESCENDANT_POLL_MS)).await;
            continue;
        }
        let mut waiting_on_final = false;
        for rec in &descendants {
            if has_final_event(state, rec) {
                continue;
            }
            let settled = rec
                .ended_at
                .is_none_or(|at| now_epoch_ms().saturating_sub(at) >= FINAL_EVENT_SETTLE_MS);
            if settled {
                append_terminal_event(state, rec);
            } else {
                waiting_on_final = true;
            }
        }
        if !waiting_on_final {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(DESCENDANT_POLL_MS)).await;
    }
}

/// Transition `root_task_id` and every still-active or queued descendant to a
/// terminal state with a `taskId`-bearing final ledger event, aborting any
/// in-process worker. Used by the CLI's Ctrl+C and abnormal-exit paths so no
/// orphaned task or open session ledger survives process shutdown.
#[cfg(feature = "mcp")]
async fn cancel_run_lineage(state: &state::StateDir, root_task_id: &str, reason: &str) {
    let registry = task::registry::TaskRegistry::new(state);
    loop {
        let mut pending = registry.descendants_of(root_task_id).await;
        if let Some(root) = registry.get(root_task_id).await {
            pending.push(root);
        }
        pending.retain(|rec| !rec.status.is_terminal());
        if pending.is_empty() {
            return;
        }
        for rec in pending {
            // Cancel the record before aborting the worker so its drop guard
            // sees a terminal state and never resurrects or double-transitions it.
            let outcome = registry.cancel(&rec.id, Some(reason.to_string())).await;
            mcp::worker::abort_in_process_worker(&rec.id);
            if let Ok(terminal) = outcome
                && !has_final_event(state, &terminal)
            {
                append_terminal_event(state, &terminal);
            }
        }
    }
}

/// Build the job spec for a headless run: config overrides from the CLI
/// flags, prompt resolution, and task registration.
#[cfg(feature = "mcp")]
async fn build_run_spec(args: &RunArgs) -> Result<(state::StateDir, mcp::worker::JobSpec), String> {
    let prompt = resolve_run_prompt(args)?;
    if prompt.trim().is_empty() {
        return Err("the prompt is empty".to_string());
    }
    crate::task::preflight::lint_verification_contract(&prompt, args.test_command.as_deref())
        .map_err(|e| format!("prompt preflight: {e}"))?;
    let cwd = match &args.cwd {
        Some(c) => crate::platform::to_host_path(c),
        None => std::env::current_dir().map_err(|e| format!("current dir: {e}"))?,
    };
    if !cwd.is_dir() {
        return Err(format!("cwd '{}' is not a directory", cwd.display()));
    }
    if let Some(e) = args.reasoning_effort.as_deref() {
        mcp::validate_reasoning_effort(Some(e)).map_err(|e| format!("--reasoning-effort: {e}"))?;
    }
    let sandbox_level = match args.sandbox.as_deref() {
        Some("strict") => Some(config::SandboxLevel::Strict),
        Some("standard") => Some(config::SandboxLevel::Standard),
        Some("permissive") => Some(config::SandboxLevel::Permissive),
        Some(other) => return Err(format!("--sandbox: unknown level '{other}'")),
        None => None,
    };
    let loaded = config::load().map_err(|e| format!("config: {e}"))?;
    let state = state::StateDir::from_config(&loaded.config);
    state
        .ensure()
        .map_err(|e| format!("state dir {}: {e}", state.root().display()))?;
    let registry = task::registry::TaskRegistry::new(&state);
    let session_id = registry.allocate_session_id().await;
    let task_id = match registry
        .create(&prompt, cwd.display().to_string(), &session_id)
        .await
    {
        Ok(id) => id,
        Err(e) => {
            let _ = std::fs::remove_dir(state.sessions().join(&session_id));
            return Err(format!("task registration: {e}"));
        }
    };
    let overrides = mcp::worker::ConfigOverrides {
        model: args.model.clone(),
        base_url: args.base_url.clone(),
        api_key: args.api_key.clone(),
        dgi_enabled: args.no_dgi.then_some(false),
        sandbox_level,
        reasoning_effort: args.reasoning_effort.clone(),
    };
    let spec = mcp::worker::JobSpec {
        task_id: task_id.clone(),
        prompt: prompt.clone(),
        cwd: cwd.display().to_string(),
        session_id: session_id.clone(),
        reasoning_effort: args.reasoning_effort.clone(),
        extensions: None,
        skills: None,
        test_command: args.test_command.clone(),
        timeout_ms: args.timeout_secs.map(|s| s.saturating_mul(1000)),
        overrides,
    };
    Ok((state, spec))
}

/// Extract the machine-readable run summary from the session ledger plus the
/// task record. Token counts are exact engine-reported sums over the
/// session's `dispatch` events; absent engine metrics are reported as `null`
/// (never estimated).
#[cfg(feature = "mcp")]
fn ledger_summary(
    logger: &runner::events::EventLogger,
    rec: &task::registry::TaskRecord,
    session_id: &str,
    task_id: &str,
    wall_ms: u64,
    boot_ms: Option<u64>,
    runner_error: Option<&str>,
) -> serde_json::Value {
    let mut turns = 0u64;
    let mut prompt_tokens: Option<u64> = None;
    let mut cached_tokens: Option<u64> = None;
    let mut completion_tokens: Option<u64> = None;
    let mut reasoning_tokens: Option<u64> = None;
    let mut tps_sum = 0f64;
    let mut tps_count = 0u64;
    let mut tool_calls = 0u64;
    let mut tool_errors = 0u64;
    let mut final_status: Option<String> = None;
    let mut final_text = String::new();
    let events = logger.read_all();
    let evidence = if rec.evidence.is_empty() {
        crate::task::verification::derive_verification_from_events(&events, None)
    } else {
        rec.evidence.clone()
    };
    for event in &events {
        match event.get("type").and_then(serde_json::Value::as_str) {
            Some("dispatch") => {
                turns += 1;
                let metrics = &event["metrics"];
                let bump = |slot: &mut Option<u64>, key: &str| {
                    if let Some(v) = metrics.get(key).and_then(serde_json::Value::as_u64) {
                        *slot = Some(slot.unwrap_or(0).saturating_add(v));
                    }
                };
                bump(&mut prompt_tokens, "prompt_tokens");
                bump(&mut cached_tokens, "cached_tokens");
                bump(&mut completion_tokens, "completion_tokens");
                bump(&mut reasoning_tokens, "reasoning_tokens");
                if let Some(t) = metrics
                    .get("tokens_per_sec")
                    .and_then(serde_json::Value::as_f64)
                {
                    tps_sum += t;
                    tps_count += 1;
                }
                tool_calls += event
                    .get("tool_calls")
                    .and_then(serde_json::Value::as_array)
                    .map(|a| a.len() as u64)
                    .unwrap_or(0);
            }
            Some("tool_result") => {
                if event
                    .get("is_error")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false)
                {
                    tool_errors += 1;
                }
            }
            Some("final") => {
                final_status = event
                    .get("status")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string);
                final_text = event
                    .get("final_text")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default()
                    .to_string();
            }
            _ => {}
        }
    }
    let exit_code = match rec.status {
        task::registry::TaskStatus::Completed
        | task::registry::TaskStatus::CompletedWithSalvage => 0,
        _ => 1,
    };
    let output = crate::mcp::receipt::render_cli_output(rec, &final_text);
    let error = match &rec.status {
        task::registry::TaskStatus::Completed
        | task::registry::TaskStatus::CompletedWithSalvage => rec.reason.clone(),
        _ => Some(
            rec.reason
                .clone()
                .or_else(|| runner_error.map(str::to_string))
                .unwrap_or_else(|| format!("task ended with status {}", rec.status)),
        ),
    };
    let mut summary = serde_json::json!({
        "session_id": session_id,
        "task_id": task_id,
        "status": rec.status.to_string(),
        "output": output,
        "error": error,
        "wall_ms": wall_ms,
        "boot_ms": boot_ms,
        "turns": turns,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "decode_tps": if tps_count > 0 { Some(tps_sum / tps_count as f64) } else { None },
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "exit_code": exit_code,
        "final_status": final_status,
    });
    evidence.insert_into(&mut summary);
    summary
}

/// Capture the pre-dispatch workspace baseline for a CLI run. Never fails:
/// non-git and missing directories yield the empty baseline so the receipt
/// skips git cleanly.
#[cfg(feature = "mcp")]
async fn capture_run_baseline(cwd: &std::path::Path) -> mcp::receipt::Baseline {
    let cwd = cwd.to_path_buf();
    tokio::task::spawn_blocking(move || mcp::receipt::Baseline::capture(&cwd))
        .await
        .unwrap_or_default()
}

/// Execute one headless `castor run` dispatch and print the result. Returns
/// the process exit code: non-zero when the task failed, errored, was
/// cancelled, or was rejected.
async fn run_headless(args: &RunArgs) -> Result<i32, Box<dyn std::error::Error>> {
    #[cfg(not(feature = "mcp"))]
    {
        let _ = args;
        eprintln!("castor run requires the 'mcp' feature");
        return Ok(2);
    }
    #[cfg(feature = "mcp")]
    run_headless_mcp(args).await
}

#[cfg(feature = "mcp")]
struct HeadlessOutcome {
    exit_code: i32,
    result: Result<String, String>,
    summary: Option<serde_json::Value>,
    task_id: String,
}

/// Run the parent dispatch, then wait for its whole descendant lineage to
/// reach terminal. Ctrl+C at either phase cancels the lineage and returns a
/// non-zero interrupted outcome instead of orphaning queued children.
#[cfg(feature = "mcp")]
async fn run_parent_and_drain(
    state: &state::StateDir,
    spec: &mcp::worker::JobSpec,
    baseline: &mcp::receipt::Baseline,
) -> (Result<String, String>, bool) {
    let ctrl_c = tokio::signal::ctrl_c();
    tokio::pin!(ctrl_c);
    let parent = mcp::worker::run_job(spec, baseline);
    tokio::pin!(parent);
    let mut interrupted = false;
    let parent_result = tokio::select! {
        res = &mut parent => res,
        _ = &mut ctrl_c => {
            interrupted = true;
            cancel_run_lineage(state, &spec.task_id, "Interrupted by Ctrl+C").await;
            Err("interrupted by Ctrl+C".to_string())
        }
    };
    if !interrupted {
        let drain = drain_run_descendants(state, &spec.task_id);
        tokio::pin!(drain);
        tokio::select! {
            _ = &mut drain => {}
            _ = &mut ctrl_c => {
                interrupted = true;
                cancel_run_lineage(state, &spec.task_id, "Interrupted by Ctrl+C").await;
            }
        }
    }
    (parent_result, interrupted)
}

#[cfg(feature = "mcp")]
async fn execute_headless_run(
    args: &RunArgs,
) -> Result<HeadlessOutcome, Box<dyn std::error::Error>> {
    let (state, spec) = build_run_spec(args).await?;
    let session_id = spec.session_id.clone();
    let task_id = spec.task_id.clone();
    let started = std::time::Instant::now();
    let baseline = capture_run_baseline(std::path::Path::new(&spec.cwd)).await;
    // A killed or panicked run must not leave a `queued`/`executing` ghost:
    // the guard cancels the record (and any descendants) if the dispatch never
    // reached a terminal state.
    let (result, interrupted) =
        CancelOnExit::guard_and_run(&state, &task_id, "client run aborted", || async {
            run_parent_and_drain(&state, &spec, &baseline).await
        })
        .await;
    let wall_ms = started.elapsed().as_millis() as u64;
    let registry = task::registry::TaskRegistry::new(&state);
    let rec = registry.get(&task_id).await;
    let logger = runner::events::EventLogger::new(&state, &session_id);
    let boot_ms = logger
        .read_all()
        .iter()
        .rev()
        .find(|e| e.get("type").and_then(serde_json::Value::as_str) == Some("dispatch_boot"))
        .and_then(|e| e.get("total_boot_ms").and_then(serde_json::Value::as_u64));
    let succeeded = result.is_ok();
    let runner_error = result.as_ref().err().map(|e| e.to_string());
    let summary = rec.as_ref().map(|rec| {
        ledger_summary(
            &logger,
            rec,
            &session_id,
            &task_id,
            wall_ms,
            boot_ms,
            runner_error.as_deref(),
        )
    });
    let ok = succeeded
        && rec.as_ref().is_some_and(|r| {
            matches!(
                r.status,
                task::registry::TaskStatus::Completed
                    | task::registry::TaskStatus::CompletedWithSalvage
            )
        });
    Ok(HeadlessOutcome {
        exit_code: if interrupted { 130 } else { i32::from(!ok) },
        result,
        summary,
        task_id,
    })
}

#[cfg(feature = "mcp")]
async fn run_headless_mcp(args: &RunArgs) -> Result<i32, Box<dyn std::error::Error>> {
    // `--ephemeral`: pin `CASTOR_STATE_DIR` to a throwaway temp dir for the
    // whole dispatch. Every state-derived path (task registry, session ledger,
    // `TaskGate` slot files) then lands inside it, so the run never contends
    // with a host daemon's gate and leaves nothing behind when the guard drops.
    let ephemeral = args.ephemeral.then(EphemeralState::new).transpose()?;
    if let Some(e) = &ephemeral {
        eprintln!("castor: ephemeral state dir {}", e.path().display());
    }
    let outcome = execute_headless_run(args).await?;
    match (&args.format[..], &outcome.result) {
        ("json", _) => {
            let summary = outcome
                .summary
                .ok_or_else(|| format!("task record '{}' vanished", outcome.task_id))?;
            println!("{}", serde_json::to_string(&summary)?);
        }
        (_, Ok(text)) => println!("{text}"),
        (_, Err(msg)) => eprintln!("castor: {msg}"),
    }
    Ok(outcome.exit_code)
}

/// Default listen port of the `castor trace` visualizer web server.
const TRACE_PORT: u16 = 18022;

/// Dispatch `castor config`: effective-config rendering, JSON rendering, or
/// one key read/write against `<state_dir>/config.json`.
fn run_config(args: &ConfigArgs) -> Result<(), String> {
    match &args.action {
        None => {
            if args.json {
                let json = config::format_json_effective().map_err(|e| e.to_string())?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json).map_err(|e| e.to_string())?
                );
            } else {
                config::print_effective().map_err(|e| e.to_string())?;
            }
            Ok(())
        }
        Some(ConfigAction::Get { key }) => {
            let (value, source) = config::config_get(key).map_err(|e| e.to_string())?;
            println!("{} = {} [{}]", key, value, source.as_str());
            Ok(())
        }
        Some(ConfigAction::Set { key, value }) => {
            let written = config::config_set(key, value).map_err(|e| e.to_string())?;
            println!("{key} = {written} (written to config.json)");
            Ok(())
        }
        Some(ConfigAction::Unset { key }) => {
            let removed = config::config_unset(key).map_err(|e| e.to_string())?;
            if removed {
                println!("{key} removed from config.json");
            } else {
                println!("{key} was not present in config.json");
            }
            Ok(())
        }
    }
}

/// Run the `server` subcommand against the engine lifecycle.
///
/// `status` runs the canary and returns one honest line: `healthy: model {id}
/// listed` (where `{id}` is the detected model id), `healthy (model endpoint
/// unavailable)` when the engine answers health but no model id can be
/// confirmed, or `unhealthy: {reason}` (the verbatim reason). The model id is
/// resolved dynamically — when `config.model` is `None` or `"auto"` the canary
/// auto-binds to the engine's single served model, so the report names what is
/// actually running (never a stale configured value, and never an `unwrap`
/// panic). `start` boots the engine (an already-healthy engine is a success
/// short-circuit, printed as such). `stop` stops it; without `force` it refuses
/// while a task is queued or actively executing — stopping would kill the
/// worker's engine mid-dispatch. Returns the line to print plus whether the
/// action succeeded (drives the exit code). Errors are returned as a typed
/// message string.
/// Ids of queued or executing tasks (the set that blocks stop/restart).
async fn active_task_ids(state: &state::StateDir) -> Vec<String> {
    task::registry::TaskRegistry::new(state)
        .list()
        .await
        .into_iter()
        .filter(|t| {
            t.status == task::registry::TaskStatus::Executing
                || t.status == task::registry::TaskStatus::Queued
        })
        .map(|t| t.id)
        .collect()
}

/// Refuse a stop/restart while active tasks exist, unless forced.
fn refuse_active_tasks(active: &[String], force: bool, verb: &str) -> Result<(), String> {
    if force || active.is_empty() {
        return Ok(());
    }
    Err(format!(
        "server: refusing to {verb} while {} task(s) are active ({}); re-run with --force to {verb} anyway",
        active.len(),
        active.join(", ")
    ))
}

pub async fn run_server(
    action: &str,
    config: &config::Config,
    state: &state::StateDir,
    force: bool,
) -> Result<(String, bool), String> {
    let lc = engine::EngineLifecycle::new(config, state);
    match action {
        "status" => {
            // Adaptive model resolution: `None` / `"auto"` binds to the
            // engine's single served model; an explicit value is validated
            // against `/v1/models`. `canary_model` returns the *same* detected
            // id the canary validated (never a second, inconsistent probe).
            let healthy = lc.canary().await;
            let line = if healthy {
                match lc.canary_model().await {
                    Some(detected) => format!("healthy: model {detected} listed"),
                    // The engine is healthy (a /health candidate answered)
                    // but the models endpoint could not confirm a model id
                    // (transport error, non-200, or an ambiguous/empty list).
                    // Report that honestly — never fabricate a model name.
                    None => "healthy (model endpoint unavailable)".to_string(),
                }
            } else {
                // Surface the readiness evidence instead of a bare
                // "engine not healthy": which endpoint was probed and what
                // it answered (or why it refused the connection), plus a
                // foreign-platform hint when the configured launch command
                // plainly belongs to the other side of a shared Windows/WSL
                // state dir.
                let mut detail = match lc.readiness().await {
                    Ok(()) => "canary inconsistent with readiness probe".to_string(),
                    Err(e) => e.to_string(),
                };
                // A Windows-authored command is only "foreign" when this
                // host cannot execute it: WSL with cmd.exe interop runs it
                // through `shell_command`, so no hint there.
                if let Some(cmd) = config.effective_launch_command()
                    && crate::platform::wsl_cmd_exe().is_none()
                    && let Some(hint) = engine::foreign_command_hint(cmd)
                {
                    detail.push_str(&format!(
                        "; the configured launch command looks foreign to this host ({hint}) — set a per-OS launch_command_<os> or CASTOR_LAUNCH_COMMAND"
                    ));
                }
                format!("unhealthy: {detail}")
            };
            Ok((line, healthy))
        }
        // The CLI start action manages locally-launched engines: a config
        // carrying BOTH a `launch_command` and a `base_url` is the managed
        // pattern (the engine is launched locally and serves at `base_url`);
        // a base_url alone names an external engine and is refused.
        "start" if config.base_url.is_some() && config.effective_launch_command().is_none() => {
            Err("server: a configured base_url names an external engine; `server start` manages only locally-launched engines".to_string())
        }
        "start" => match lc.boot().await {
            Ok(()) => Ok(("engine booted".to_string(), true)),
            Err(engine::LifecycleError::AlreadyRunning) => {
                Ok(("engine already running".to_string(), true))
            }
            Err(e) => Err(format!("server: {e}")),
        },
        "stop" => {
            refuse_active_tasks(&active_task_ids(state).await, force, "stop")?;
            match lc.stop().await {
                Ok(()) => Ok(("engine stopped".to_string(), true)),
                Err(e) => Err(format!("server: {e}")),
            }
        }
        "restart" => {
            refuse_active_tasks(&active_task_ids(state).await, force, "restart")?;
            if config.base_url.is_some() && config.effective_launch_command().is_none() {
                return Err("server: a configured base_url names an external engine; `server restart` manages only locally-launched engines".to_string());
            }
            // Stop cleanly; an unowned engine is already down, so a
            // "not owned" stop is not a restart failure.
            match lc.stop().await {
                Ok(()) => {}
                Err(e) if e.to_string().contains("engine not owned by castor") => {}
                Err(e) => return Err(format!("server: {e}")),
            }
            match lc.boot().await {
                Ok(()) | Err(engine::LifecycleError::AlreadyRunning) => {
                    // Boot already waited for health; confirm once more.
                    if lc.canary().await {
                        Ok(("engine restarted".to_string(), true))
                    } else {
                        Err("server: engine booted but did not become healthy".to_string())
                    }
                }
                Err(e) => Err(format!("server: {e}")),
            }
        }
        other => Err(format!(
            "server: unknown action '{other}' (expected status, start, stop, or restart)"
        )),
    }
}

/// Load the config for an explicit state dir, pinning `CASTOR_STATE_DIR`
/// to it and reading every other `CASTOR_*` variable from the real env.
pub fn load_for_state(state: &state::StateDir) -> Result<config::LoadedConfig, config::ConfigError> {
    let pinned = state.root().display().to_string();
    config::load_with(move |k| {
        if k == "CASTOR_STATE_DIR" {
            Some(pinned.clone())
        } else {
            std::env::var(k).ok()
        }
    })
}

fn acquire_config_write_lock(state: &state::StateDir) -> Result<state::Locks, String> {
    let locks = state::Locks::from_state(state);
    match locks.acquire("config-write", 10_000) {
        Ok(state::AcquireResult::Acquired) => Ok(locks),
        Ok(state::AcquireResult::HeldBy { pid }) => Err(format!(
            "another config write is in progress (pid {pid})"
        )),
        Err(e) => Err(format!("cannot acquire the config write lock: {e}")),
    }
}

/// One `server status` report, shared by the CLI and (next slice) MCP.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ServerStatusReport {
    pub healthy: bool,
    pub model: Option<String>,
    pub max_ctx: Option<u32>,
    pub max_slots: Option<usize>,
    pub active_seqs: Option<u64>,
    pub vram_free_gb: Option<f64>,
    pub active_profile: Option<String>,
    pub profiles: Vec<String>,
    pub max_concurrent_tasks: u32,
    pub cwnd: usize,
    pub active_kv_tokens: u64,
    pub hard_cap: usize,
    pub effective_cap: usize,
    pub engine_slots: Option<usize>,
    pub base_url: Option<String>,
}

/// Probe engine health, discovered model/slots, and the live AIMD window.
pub async fn server_status_report(
    config: &config::Config,
    state: &state::StateDir,
) -> ServerStatusReport {
    let lc = engine::EngineLifecycle::new(config, state);
    let healthy = lc.canary().await;
    let model = if healthy { lc.canary_model().await } else { None };
    let health = lc.probe_health().await;
    let reported_ctx = lc.effective_max_context().await;
    let max_ctx = health
        .as_ref()
        .and_then(|h| h.max_ctx)
        .or(config.max_context)
        .or(reported_ctx);
    let engine_slots = config.effective_max_slots(health.as_ref().and_then(|h| h.max_slots));
    let snapshot = task::semaphore::aimd_snapshot(
        state,
        config.max_concurrent_tasks as usize,
        engine_slots,
        max_ctx,
    );
    ServerStatusReport {
        healthy,
        model,
        max_ctx,
        max_slots: engine_slots,
        active_seqs: health.as_ref().and_then(|h| h.active_seqs),
        vram_free_gb: health.as_ref().and_then(|h| h.vram_free_gb),
        active_profile: config.active_profile.clone(),
        profiles: config.profiles.keys().cloned().collect(),
        max_concurrent_tasks: config.max_concurrent_tasks,
        cwnd: snapshot.cwnd,
        active_kv_tokens: snapshot.active_kv_tokens,
        hard_cap: snapshot.hard_cap,
        effective_cap: snapshot.effective_cap,
        engine_slots,
        base_url: config.base_url.clone(),
    }
}

pub fn render_server_status_report(report: &ServerStatusReport) -> String {
    let mut out = String::new();
    let first_line = if report.healthy {
        match &report.model {
            Some(m) => format!("healthy: model {m} listed"),
            None => "healthy (model endpoint unavailable)".to_string(),
        }
    } else {
        "unhealthy: engine not responding".to_string()
    };
    out.push_str(&first_line);
    let show = |v: Option<String>| v.unwrap_or_else(|| "unknown".into());
    out.push_str(&format!("\nmax_ctx: {}", show(report.max_ctx.map(|v| v.to_string()))));
    out.push_str(&format!("\nmax_slots: {}", show(report.max_slots.map(|v| v.to_string()))));
    out.push_str(&format!("\nactive_seqs: {}", show(report.active_seqs.map(|v| v.to_string()))));
    out.push_str(&format!("\nvram_free_gb: {}", show(report.vram_free_gb.map(|v| v.to_string()))));
    out.push_str(&format!("\nactive_profile: {}", report.active_profile.as_deref().unwrap_or("<none>")));
    out.push_str(&format!("\nprofiles: {}", report.profiles.join(", ")));
    out.push_str(&format!("\nmax_concurrent_tasks: {}", report.max_concurrent_tasks));
    out.push_str(&format!("\ncwnd: {}", report.cwnd));
    out.push_str(&format!("\nactive_kv_tokens: {}", report.active_kv_tokens));
    out
}

/// One profile row for `server profiles`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ProfileReport {
    pub name: String,
    pub active: bool,
    pub model: Option<String>,
    pub max_context: Option<u64>,
    pub max_slots: Option<usize>,
    pub description: Option<String>,
    pub launch_command: Option<String>,
}

pub fn profiles_report(config: &config::Config) -> Vec<ProfileReport> {
    config
        .profiles
        .iter()
        .map(|(name, p)| ProfileReport {
            name: name.clone(),
            active: config.active_profile.as_deref() == Some(name.as_str()),
            model: p.model.clone(),
            max_context: p.max_context,
            max_slots: p.max_slots,
            description: p.description.clone(),
            launch_command: p.launch_command.clone(),
        })
        .collect()
}

/// Switch the active profile and restart the engine on it. Validates the
/// profile exists, refuses active tasks unless `force`, stops a running
/// engine (already-down is fine), activates under the `config-write` lock,
/// then boots and waits for health. Shared by CLI and MCP.
pub async fn switch_profile_and_restart(
    name: &str,
    config: &config::Config,
    state: &state::StateDir,
    force: bool,
) -> Result<String, String> {
    if !config.profiles.contains_key(name) {
        return Err(format!("server: no such profile: {name}"));
    }
    refuse_active_tasks(&active_task_ids(state).await, force, "switch profile")?;
    let lc = engine::EngineLifecycle::new(config, state);
    if lc.canary().await {
        lc.stop().await.map_err(|e| format!("server: {e}"))?;
    }
    {
        let locks = acquire_config_write_lock(state)?;
        let res = config::activate_profile_in_dir(state.root(), name);
        let _ = locks.release("config-write");
        res.map_err(|e| e.to_string())?;
    }
    let loaded = load_for_state(state).map_err(|e| format!("config: {e}"))?;
    if loaded.config.base_url.is_some() && loaded.config.effective_launch_command().is_none() {
        return Err("server: a configured base_url names an external engine; `server profile` manages only locally-launched engines".to_string());
    }
    let new_lc = engine::EngineLifecycle::new(&loaded.config, state);
    match new_lc.boot().await {
        Ok(()) | Err(engine::LifecycleError::AlreadyRunning) => {}
        Err(e) => return Err(format!("server: {e}")),
    }
    let report = server_status_report(&loaded.config, state).await;
    if report.healthy {
        Ok(format!(
            "profile {name} active; engine restarted: {}",
            report.model.as_deref().unwrap_or("<model unavailable>")
        ))
    } else {
        Err(format!(
            "server: profile {name} activated but engine did not become healthy"
        ))
    }
}

/// Concurrency snapshot for `concurrency` (inspection and update paths).
pub async fn concurrency_report(
    config: &config::Config,
    state: &state::StateDir,
) -> task::semaphore::AimdSnapshot {
    let engine_slots = engine::EngineLifecycle::new(config, state)
        .probe_health()
        .await
        .and_then(|h| h.max_slots);
    let slots = config.effective_max_slots(engine_slots);
    task::semaphore::aimd_snapshot(
        state,
        config.max_concurrent_tasks as usize,
        slots,
        config.max_context,
    )
}

/// Persist a new `max_concurrent_tasks` and reset the AIMD ceiling live.
pub async fn set_concurrency_live(
    n: u32,
    _config: &config::Config,
    state: &state::StateDir,
) -> Result<task::semaphore::AimdSnapshot, String> {
    if n == 0 {
        return Err("concurrency: cap must be >= 1".to_string());
    }
    {
        let locks = acquire_config_write_lock(state)?;
        let res = config::set_max_concurrent_tasks_in_dir(state.root(), n);
        let _ = locks.release("config-write");
        res.map_err(|e| e.to_string())?;
    }
    let loaded = load_for_state(state).map_err(|e| format!("config: {e}"))?;
    let engine_slots = engine::EngineLifecycle::new(&loaded.config, state)
        .probe_health()
        .await
        .and_then(|h| h.max_slots);
    let slots = loaded.config.effective_max_slots(engine_slots);
    let hard_cap = engine::effective_hard_ceiling(n, slots);
    task::semaphore::reset_aimd(state, hard_cap);
    Ok(concurrency_report(&loaded.config, state).await)
}

pub fn render_concurrency_snapshot(s: &task::semaphore::AimdSnapshot) -> String {
    format!(
        "max_concurrent_tasks: {}\ncwnd: {}\nhard_cap: {}\neffective_cap: {}\nengine_slots: {}\nactive_kv_tokens: {}\nactive_tasks: {}",
        s.config_cap,
        s.cwnd,
        s.hard_cap,
        s.effective_cap,
        s.engine_slots.map_or("unknown".into(), |v| v.to_string()),
        s.active_kv_tokens,
        s.active_tasks
    )
}

fn clamp_task_limit(limit: usize) -> usize {
    limit.clamp(1, 100)
}

/// `tasks list`: newest first; active tasks always included, terminal
/// window bounded by `limit`.
pub async fn task_list(state: &state::StateDir, limit: usize) -> Vec<task::registry::TaskRecord> {
    let limit = clamp_task_limit(limit);
    let mut tasks = task::registry::TaskRegistry::new(state).list().await;
    tasks.sort_by_key(|t| std::cmp::Reverse(t.created_at));
    let mut out = Vec::new();
    let mut terminal_seen = 0usize;
    for t in tasks {
        if t.status.is_terminal() {
            if terminal_seen >= limit {
                continue;
            }
            terminal_seen += 1;
        }
        out.push(t);
    }
    out
}

pub async fn task_status(
    state: &state::StateDir,
    id: &str,
) -> Result<task::registry::TaskRecord, String> {
    task::registry::TaskRegistry::new(state)
        .get(id)
        .await
        .ok_or_else(|| format!("tasks: task '{id}' not found"))
}

fn append_tombstone(state: &state::StateDir, rec: &task::registry::TaskRecord) {
    #[cfg(feature = "mcp")]
    crate::mcp::append_cancelled_tombstone(state, &rec.id, &rec.session_id);
    #[cfg(not(feature = "mcp"))]
    let _ = (state, rec);
}

pub async fn task_cancel(
    state: &state::StateDir,
    id: &str,
) -> Result<task::registry::TaskRecord, String> {
    let rec = task::registry::TaskRegistry::new(state)
        .cancel(id, Some("Cancelled by request.".into()))
        .await
        .map_err(|e| e.to_string())?;
    append_tombstone(state, &rec);
    Ok(rec)
}

pub async fn task_kill(
    state: &state::StateDir,
    id: &str,
) -> Result<task::registry::TaskRecord, String> {
    let rec = task_status(state, id).await?;
    if let Some(pid) = rec.pid
        && pid != std::process::id()
        && crate::platform::pid_scope_is_local(rec.pid_scope.as_deref())
    {
        crate::platform::kill_process_tree(pid);
    }
    let rec = task::registry::TaskRegistry::new(state)
        .cancel(id, Some("Cancelled by request.".into()))
        .await
        .map_err(|e| e.to_string())?;
    append_tombstone(state, &rec);
    Ok(rec)
}

pub async fn task_cancel_all(state: &state::StateDir) -> Result<usize, String> {
    let registry = task::registry::TaskRegistry::new(state);
    let mut count = 0usize;
    for t in registry.list().await {
        if !t.status.is_terminal()
            && let Ok(rec) = registry
                .cancel(&t.id, Some("Cancelled by request.".into()))
                .await
        {
            append_tombstone(state, &rec);
            count += 1;
        }
    }
    Ok(count)
}

/// One doctor check.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DoctorCheck {
    pub name: String,
    pub ok: bool,
    pub detail: String,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DoctorReport {
    pub version: String,
    pub binary_path: Option<String>,
    pub config_valid: bool,
    pub engine_healthy: bool,
    pub status_server_up: bool,
    pub status_port: u16,
    pub active_profile: Option<String>,
    pub profiles: Vec<String>,
    pub launch_command: Option<String>,
    pub stop_command: Option<String>,
    pub active_slots: usize,
    pub stale_slots: usize,
    pub active_session_locks: usize,
    pub stale_session_locks: usize,
    pub checks: Vec<DoctorCheck>,
}

fn count_session_locks(state: &state::StateDir) -> (usize, usize) {
    let mut active = 0usize;
    let mut stale = 0usize;
    if let Ok(entries) = std::fs::read_dir(state.locks()) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with("session_") || !name.ends_with(".lock") {
                continue;
            }
            let is_stale = entry
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age.as_millis() > 600_000);
            if is_stale {
                stale += 1;
            } else {
                active += 1;
            }
        }
    }
    (active, stale)
}

fn count_slots(state: &state::StateDir) -> (usize, usize) {
    let mut active = 0usize;
    let mut stale = 0usize;
    if let Ok(entries) = std::fs::read_dir(state.task_slots()) {
        for entry in entries.flatten() {
            if entry.path().extension().is_some_and(|e| e == "json")
                && let Ok(raw) = std::fs::read_to_string(entry.path())
                && let Ok(slot) = serde_json::from_str::<task::semaphore::Slot>(&raw)
            {
                if crate::platform::pid_scope_is_local(slot.pid_scope.as_deref())
                    && crate::platform::pid_alive(slot.tenant)
                {
                    active += 1;
                } else {
                    stale += 1;
                }
            }
        }
    }
    (active, stale)
}

pub async fn doctor_report(
    config: &config::Config,
    state: &state::StateDir,
) -> DoctorReport {
    let engine_healthy = engine::EngineLifecycle::new(config, state).canary().await;
    let status_port = config.ports.status;
    let status_server_up = task::wait::probe_status_port_for_state(state, status_port).await;
    let (active_slots, stale_slots) = count_slots(state);
    let (active_session_locks, stale_session_locks) = count_session_locks(state);
    let binary_path = std::env::current_exe().ok().map(|p| p.display().to_string());
    let mut checks = Vec::new();
    let mut push = |name: &str, ok: bool, detail: String| {
        checks.push(DoctorCheck { name: name.to_string(), ok, detail });
    };
    push("config", true, "config.json parsed".to_string());
    push("engine", engine_healthy, if engine_healthy { "healthy".into() } else { "not responding".into() });
    push("status_server", status_server_up, format!("port {status_port}"));
    push("active_profile", config.active_profile.is_some(), config.active_profile.clone().unwrap_or_else(|| "<none>".into()));
    push("launch_command", config.effective_launch_command().is_some(), config.effective_launch_command().unwrap_or("<unset>").to_string());
    push("stop_command", config.effective_stop_command().is_some(), config.effective_stop_command().unwrap_or("<unset>").to_string());
    push("slot_locks", stale_slots == 0, format!("{active_slots} active, {stale_slots} stale"));
    push("session_locks", stale_session_locks == 0, format!("{active_session_locks} active, {stale_session_locks} stale"));
    push("binary", binary_path.is_some(), binary_path.clone().unwrap_or_else(|| "<unknown>".into()));
    DoctorReport {
        version: crate::CASTOR_VERSION.to_string(),
        binary_path,
        config_valid: true,
        engine_healthy,
        status_server_up,
        status_port,
        active_profile: config.active_profile.clone(),
        profiles: config.profiles.keys().cloned().collect(),
        launch_command: config.effective_launch_command().map(str::to_string),
        stop_command: config.effective_stop_command().map(str::to_string),
        active_slots,
        stale_slots,
        active_session_locks,
        stale_session_locks,
        checks,
    }
}

pub fn render_doctor_report(r: &DoctorReport) -> String {
    let mut out = String::new();
    for c in &r.checks {
        out.push_str(&format!("{}: {} ({})\n", c.name, if c.ok { "ok" } else { "warn" }, c.detail));
    }
    out.push_str(&format!("version: {}\nbinary: {}", r.version, r.binary_path.as_deref().unwrap_or("<unknown>")));
    out
}

/// Default config file location for a client (mirrors the JS reference:
/// Antigravity uses `~/.gemini/config/mcp_config.json`, Claude Code uses
/// `~/.claude.json`).
fn default_config_path(client: &str) -> Result<std::path::PathBuf, String> {
    let home = if cfg!(windows) {
        std::env::var_os("USERPROFILE").map(std::path::PathBuf::from)
    } else {
        std::env::var_os("HOME").map(std::path::PathBuf::from)
    }
    .unwrap_or_else(|| std::path::PathBuf::from("."));
    match client {
        "claude" => Ok(home.join(".claude.json")),
        "antigravity" => Ok(home.join(".gemini").join("config").join("mcp_config.json")),
        other => Err(format!("install: unknown client '{other}'")),
    }
}

/// True when `command` looks like a Windows-side executable path (drive-
/// qualified `C:\...` or an `.exe`), i.e. it cannot run on a POSIX host.
fn looks_like_windows_command(command: &str) -> bool {
    let bytes = command.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        return true;
    }
    command.to_ascii_lowercase().ends_with(".exe")
}

/// True when `command` looks like a POSIX-side executable path (absolute
/// `/...`), i.e. it cannot run on a Windows host.
fn looks_like_posix_command(command: &str) -> bool {
    command.starts_with('/')
}

/// The `castor mcp` server spec merged into the client's config JSON.
///
/// The command points to the current binary executable,
/// ensuring the client registration is fully self-contained.
fn castor_server_spec() -> serde_json::Value {
    let command = std::env::current_exe()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "castor".to_string());
    serde_json::json!({ "command": command, "args": ["mcp"] })
}

/// Merge the Castor MCP registration into a client config file, idempotently.
///
/// Reads the JSON object at `path` (missing file → empty object), sets
/// `mcpServers.castor` to the server spec (existing entry is updated in
/// place, sibling servers and all other top-level keys are preserved), and
/// writes the result back atomically (temp file + rename). A file that
/// exists but fails to parse (or is not a JSON object) is a hard error: the
/// file is left untouched rather than silently overwritten. Returns a
/// one-line summary of what was written.
fn merge_into_config(path: &std::path::Path) -> Result<String, String> {
    let mut cfg = serde_json::Map::new();
    if path.exists() {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("install: cannot read {}: {e}", path.display()))?;
        let trimmed = raw.trim_start_matches('\u{feff}');
        match serde_json::from_str::<serde_json::Value>(trimmed) {
            Ok(serde_json::Value::Object(obj)) => cfg = obj,
            Ok(_) => {
                return Err(format!(
                    "install: {} does not contain a JSON object; the file was left untouched",
                    path.display()
                ));
            }
            Err(e) => {
                return Err(format!(
                    "install: {} failed to parse ({e}); the file was left untouched",
                    path.display()
                ));
            }
        }
    }

    let spec = castor_server_spec();
    let servers = cfg
        .entry("mcpServers")
        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
    if !servers.is_object() {
        *servers = serde_json::Value::Object(serde_json::Map::new());
    }
    let servers = servers.as_object_mut().unwrap();
    // Cross-OS registration warning: client configs (notably
    // `~/.gemini/config/mcp_config.json`) are frequently shared between the
    // Windows host and WSL via symlinks, so an install from one OS silently
    // replaces a binary path the other OS cannot execute. Surface it instead
    // of clobbering quietly.
    if let Some(existing) = servers
        .get("castor")
        .and_then(|v| v.get("command"))
        .and_then(|v| v.as_str())
    {
        let cross_os = if cfg!(windows) {
            looks_like_posix_command(existing)
        } else {
            looks_like_windows_command(existing)
        };
        if cross_os {
            eprintln!(
                "install: WARNING: replacing a cross-OS registration in {}: the existing castor command '{existing}' belongs to the other side of a shared Windows/WSL home and cannot run on this host; re-running install from the other OS will replace it back",
                path.display()
            );
        }
    }
    servers.insert("castor".to_string(), spec);
    let names: Vec<String> = servers.keys().cloned().collect();

    let out = serde_json::to_string_pretty(&serde_json::Value::Object(cfg))
        .map_err(|e| format!("install: cannot serialize config: {e}"))?
        + "\n";

    // Atomic write: the canonical tempfile + fsync + rename helper.
    crate::tools::fs::atomic_write(path, &out)
        .map_err(|e| format!("install: cannot write {}: {e}", path.display()))?;

    Ok(format!(
        "install: merged mcpServers.castor into {} (servers: {})",
        path.display(),
        names.join(", ")
    ))
}

/// Run the `install` subcommand.
///
/// `client` is `claude`, `antigravity`, or `all`. For each target client the
/// `castor mcp` registration entry is merged into that client's config JSON
/// (idempotent: an existing `mcpServers.castor` entry is updated in place,
/// sibling servers and other keys are untouched, the file is written
/// atomically via temp+rename, a missing file is created).
///
/// `config_path_override` replaces the default config path for ALL targets
/// (test hook — no globals). Returns the lines to print, one per target.
pub fn run_install(
    client: &str,
    config_path_override: Option<&std::path::Path>,
) -> Result<String, String> {
    let targets: Vec<&str> = match client {
        "claude" => vec!["claude"],
        "antigravity" => vec!["antigravity"],
        "all" => vec!["antigravity", "claude"],
        other => {
            return Err(format!(
                "install: unknown client '{other}' (expected claude, antigravity, or all)"
            ));
        }
    };

    let mut out = String::new();
    for t in targets {
        let path = match config_path_override {
            Some(p) => p.to_path_buf(),
            None => default_config_path(t)?,
        };
        let line = merge_into_config(&path)?;
        out.push_str(&line);
        out.push('\n');
    }
    Ok(out)
}

/// Run the `contracts` subcommand: render (or drift-check) the canonical
/// contract registry. Pure rendering lives in
/// [`crate::contracts::render`]; this is the IO / exit-code shell.
fn run_contracts(
    audience: &str,
    format: &str,
    out: Option<&str>,
    check: bool,
) -> Result<String, String> {
    if check {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let report = crate::contracts::render::run_check(&root);
        if report.ok() {
            return Ok("contracts check: OK (registry canonical)".to_string());
        }
        let mut msg = String::from("contracts check: DRIFT DETECTED\n");
        for f in &report.failures {
            msg.push_str("  - ");
            msg.push_str(f);
            msg.push('\n');
        }
        return Err(msg);
    }

    // Audience validation: an unknown audience is a typed error, never a
    // panic from the filter kernel.
    if !matches!(audience, "all" | "cloud" | "local") {
        return Err(format!(
            "contracts: unknown audience '{audience}' (expected all, cloud, or local)"
        ));
    }

    let entries =
        crate::contracts::render::filter(&crate::contracts::all_contracts(), Some(audience));
    let rendered = match format {
        "summary" => crate::contracts::render::render_summary(&entries),
        "full" | "markdown" => crate::contracts::render::render_markdown(&entries),
        "json" => crate::contracts::render::render_json(&entries),
        "html" => crate::contracts::render::render_html(&entries),
        other => {
            return Err(format!(
                "contracts: unknown format '{other}' (expected summary, full, json, markdown, or html)"
            ));
        }
    };
    match out {
        Some(path) => {
            std::fs::write(path, rendered)
                .map_err(|e| format!("contracts: cannot write {path}: {e}"))?;
            Ok(format!(
                "contracts: wrote {} contract(s) to {path}",
                entries.len()
            ))
        }
        None => Ok(rendered),
    }
}

/// Run the CLI application from command-line arguments.
/// Load the config and state dir for a `--state-dir` override (or the
/// ambient config when absent), ensuring the state layout exists.
async fn load_state(
    override_dir: &Option<String>,
) -> Result<(config::LoadedConfig, state::StateDir), String> {
    match override_dir {
        Some(dir) => {
            let state = state::StateDir::new(crate::platform::to_host_path(dir));
            state
                .ensure()
                .map_err(|e| format!("state dir {}: {e}", state.root().display()))?;
            let loaded = load_for_state(&state).map_err(|e| format!("config: {e}"))?;
            Ok((loaded, state))
        }
        None => {
            let loaded = config::load().map_err(|e| format!("config: {e}"))?;
            let state = state::StateDir::from_config(&loaded.config);
            state
                .ensure()
                .map_err(|e| format!("state dir {}: {e}", state.root().display()))?;
            Ok((loaded, state))
        }
    }
}

fn exit_err<T>(msg: String) -> T {
    eprintln!("castor: {msg}");
    std::process::exit(1);
}

async fn dispatch_server(action: ServerAction) -> Result<(), Box<dyn std::error::Error>> {
    match action {
        ServerAction::Status { json, state_dir } => {
            let (loaded, state) = load_state(&state_dir).await?;
            let report = server_status_report(&loaded.config, &state).await;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
                );
            } else {
                println!("{}", render_server_status_report(&report));
            }
            if !report.healthy {
                std::process::exit(1);
            }
            Ok(())
        }
        ServerAction::Start { state_dir } => {
            let (loaded, state) = load_state(&state_dir).await?;
            match run_server("start", &loaded.config, &state, false).await {
                Ok((text, _)) => {
                    println!("{text}");
                    Ok(())
                }
                Err(msg) => exit_err(msg),
            }
        }
        ServerAction::Stop { force, state_dir } => {
            let (loaded, state) = load_state(&state_dir).await?;
            match run_server("stop", &loaded.config, &state, force).await {
                Ok((text, _)) => {
                    println!("{text}");
                    Ok(())
                }
                Err(msg) => exit_err(msg),
            }
        }
        ServerAction::Restart { force, state_dir } => {
            let (loaded, state) = load_state(&state_dir).await?;
            match run_server("restart", &loaded.config, &state, force).await {
                Ok((text, _)) => {
                    println!("{text}");
                    Ok(())
                }
                Err(msg) => exit_err(msg),
            }
        }
        ServerAction::Profiles { json, state_dir } => {
            let (loaded, _state) = load_state(&state_dir).await?;
            let profiles = profiles_report(&loaded.config);
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&profiles).map_err(|e| e.to_string())?
                );
            } else if profiles.is_empty() {
                println!("no profiles configured");
            } else {
                for p in &profiles {
                    println!(
                        "{} {} model={} max_context={} max_slots={} description={} launch={}",
                        p.name,
                        if p.active { "(active)" } else { "" },
                        p.model.as_deref().unwrap_or("<unset>"),
                        p.max_context.map_or("<unset>".to_string(), |v| v.to_string()),
                        p.max_slots.map_or("<unset>".to_string(), |v| v.to_string()),
                        p.description.as_deref().unwrap_or("<unset>"),
                        p.launch_command.as_deref().unwrap_or("<unset>")
                    );
                }
            }
            Ok(())
        }
        ServerAction::Profile { name, force, state_dir, action } => {
            match action {
                Some(ProfileAction::Set {
                    name: pname,
                    launch,
                    stop,
                    model,
                    max_context,
                    max_slots,
                    base_url,
                    description,
                    state_dir: set_dir,
                }) => {
                    let (_loaded, state) = load_state(&set_dir).await?;
                    let mut profile = config::EngineProfileConfig::default();
                    if let Ok(existing) = load_for_state(&state)
                        && let Some(prev) = existing.config.profiles.get(&pname)
                    {
                        profile = prev.clone();
                    }
                    if let Some(v) = launch {
                        profile.launch_command = Some(v);
                    }
                    if let Some(v) = stop {
                        profile.stop_command = Some(v);
                    }
                    if let Some(v) = model {
                        profile.model = Some(v);
                    }
                    if let Some(v) = max_context {
                        profile.max_context = Some(v);
                    }
                    if let Some(v) = max_slots {
                        profile.max_slots = Some(v);
                    }
                    if let Some(v) = base_url {
                        profile.base_url = Some(v);
                    }
                    if let Some(v) = description {
                        profile.description = Some(v);
                    }
                    let locks = acquire_config_write_lock(&state)?;
                    let res = config::set_profile_in_dir(state.root(), &pname, profile);
                    let _ = locks.release("config-write");
                    res.map_err(|e| e.to_string())?;
                    println!("profile {pname} set");
                    Ok(())
                }
                Some(ProfileAction::Remove { name: pname, state_dir: rm_dir }) => {
                    let (_loaded, state) = load_state(&rm_dir).await?;
                    let locks = acquire_config_write_lock(&state)?;
                    let res = config::remove_profile_in_dir(state.root(), &pname);
                    let _ = locks.release("config-write");
                    let removed = res.map_err(|e| e.to_string())?;
                    if removed {
                        println!("profile {pname} removed");
                    } else {
                        println!("profile {pname} was not present");
                    }
                    Ok(())
                }
                None => {
                    let Some(pname) = name else {
                        return exit_err(
                            "server profile: expected a profile name, `set <name>`, or `remove <name>`"
                                .to_string(),
                        );
                    };
                    let (loaded, state) = load_state(&state_dir).await?;
                    match switch_profile_and_restart(&pname, &loaded.config, &state, force).await {
                        Ok(text) => {
                            println!("{text}");
                            Ok(())
                        }
                        Err(msg) => exit_err(msg),
                    }
                }
            }
        }
    }
}

async fn dispatch_concurrency(
    n: Option<u32>,
    json: bool,
    state_dir: &Option<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    let (loaded, state) = load_state(state_dir).await?;
    let snapshot = match n {
        Some(value) => match set_concurrency_live(value, &loaded.config, &state).await {
            Ok(s) => s,
            Err(msg) => return exit_err(msg),
        },
        None => concurrency_report(&loaded.config, &state).await,
    };
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&snapshot).map_err(|e| e.to_string())?
        );
    } else {
        println!("{}", render_concurrency_snapshot(&snapshot));
    }
    Ok(())
}

async fn dispatch_tasks(action: TasksAction) -> Result<(), Box<dyn std::error::Error>> {
    match action {
        TasksAction::List { limit, json, state_dir } => {
            let (_loaded, state) = load_state(&state_dir).await?;
            let tasks = task_list(&state, limit).await;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&tasks).map_err(|e| e.to_string())?
                );
            } else if tasks.is_empty() {
                println!("no tasks");
            } else {
                for t in &tasks {
                    println!("{} {} {}", t.id, t.status, t.prompt);
                }
            }
            Ok(())
        }
        TasksAction::Status { id, json, state_dir } => {
            let (_loaded, state) = load_state(&state_dir).await?;
            match task_status(&state, &id).await {
                Ok(rec) => {
                    if json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&rec).map_err(|e| e.to_string())?
                        );
                    } else {
                        println!("{} {}", rec.id, rec.status);
                        if let Some(output) = &rec.output {
                            println!("{output}");
                        }
                    }
                    Ok(())
                }
                Err(msg) => exit_err(msg),
            }
        }
        TasksAction::Cancel { id, state_dir } => {
            let (_loaded, state) = load_state(&state_dir).await?;
            match task_cancel(&state, &id).await {
                Ok(rec) => {
                    println!("Task '{}' cancelled.", rec.id);
                    Ok(())
                }
                Err(msg) => exit_err(msg),
            }
        }
        TasksAction::CancelAll { state_dir } => {
            let (_loaded, state) = load_state(&state_dir).await?;
            match task_cancel_all(&state).await {
                Ok(count) => {
                    println!("Cancelled {count} active/queued task(s).");
                    Ok(())
                }
                Err(msg) => exit_err(msg),
            }
        }
        TasksAction::Kill { id, state_dir } => {
            let (_loaded, state) = load_state(&state_dir).await?;
            match task_kill(&state, &id).await {
                Ok(rec) => {
                    println!("Task '{}' killed and cancelled.", rec.id);
                    Ok(())
                }
                Err(msg) => exit_err(msg),
            }
        }
    }
}

async fn dispatch_doctor(json: bool, state_dir: &Option<String>) -> Result<(), Box<dyn std::error::Error>> {
    let (loaded, state) = load_state(state_dir).await?;
    let report = doctor_report(&loaded.config, &state).await;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!("{}", render_doctor_report(&report));
    }
    Ok(())
}

pub async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    run_with(cli).await
}

/// Run the CLI application with a pre-parsed `Cli` structure.
pub async fn run_with(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    match cli.command.unwrap_or(Command::Mcp) {
        Command::Mcp => {
            let loaded = config::load().map_err(|e| format!("config: {e}"))?;
            let state = state::StateDir::from_config(&loaded.config);
            state
                .ensure()
                .map_err(|e| format!("state dir {}: {e}", state.root().display()))?;
            // Boot reaper (lock-guarded, runs once): reconcile orphans left by a
            // reboot/crash and reclaim stale slots before anything else serves.
            task::wait::boot_reap(&state).await;
            let disable_daemons = match std::env::var("CASTOR_DISABLE_DAEMONS") {
                Ok(v) => {
                    config::parse_bool(&v).map_err(|e| format!("CASTOR_DISABLE_DAEMONS: {e}"))?
                }
                Err(_) => false,
            };
            let supervisor = if disable_daemons {
                None
            } else {
                // Best-effort, non-blocking bring-up of the status server
                // (lock → probe → spawn if down → release). Never blocks serve.
                task::wait::ensure_status_server(&state, loaded.config.ports.status).await;
                let state = state.clone();
                let status_port = loaded.config.ports.status;
                Some(tokio::spawn(async move {
                    let mut ticker = tokio::time::interval(std::time::Duration::from_secs(5));
                    ticker.tick().await; // skip immediate tick
                    loop {
                        ticker.tick().await;
                        let active_status = task::wait::active_status_port(&state, status_port);
                        let status_up =
                            task::wait::probe_status_port_for_state(&state, active_status).await
                                || (active_status != status_port
                                    && task::wait::probe_status_port_for_state(
                                        &state,
                                        status_port,
                                    )
                                    .await);
                        if !status_up {
                            task::wait::ensure_status_server(&state, status_port).await;
                        }
                    }
                }))
            };
            #[cfg(feature = "mcp")]
            let res = mcp::serve(&loaded.config.tool_prefix).await;
            #[cfg(not(feature = "mcp"))]
            let res: Result<(), Box<dyn std::error::Error>> =
                Err("the MCP server requires the `mcp` feature".into());
            if let Some(supervisor) = supervisor {
                supervisor.abort();
            }
            res?;
        }
        Command::Run(args) => {
            let code = run_headless(&args).await?;
            if code != 0 {
                std::process::exit(code);
            }
        }
        Command::Status { state_dir, port } => {
            let loaded = config::load().map_err(|e| format!("config: {e}"))?;
            let state = match state_dir {
                Some(dir) => state::StateDir::new(crate::platform::to_host_path(dir)),
                None => state::StateDir::from_config(&loaded.config),
            };
            state
                .ensure()
                .map_err(|e| format!("state dir {}: {e}", state.root().display()))?;
            let port = port.unwrap_or(loaded.config.ports.status);
            let server = task::wait::StatusServer::new(&state);
            if !server.try_acquire_lock_with_retry(20, 50).await {
                // Another live process holds the singleton lock: exit 0 with a
                // single stderr line (never fight a live keeper).
                eprintln!("status server already running");
                return Ok(());
            }
            let res = server.clone().serve(port).await;
            let _ = std::fs::remove_file(task::wait::status_port_file(&state));
            server.release_lock();
            res?;
        }
        Command::Wait {
            ids,
            mode,
            timeout_s,
            state_dir,
            port,
        } => {
            let loaded = config::load().map_err(|e| format!("config: {e}"))?;
            let state = match state_dir {
                Some(dir) => state::StateDir::new(crate::platform::to_host_path(dir)),
                None => state::StateDir::from_config(&loaded.config),
            };
            state
                .ensure()
                .map_err(|e| format!("state dir {}: {e}", state.root().display()))?;
            // The wait CLI anchors its candidate walk on the
            // operator-configured status port (overridable via `--port`).
            // One id uses the single-task long-poll; multiple ids use the
            // batch endpoint.
            let port = Some(port.unwrap_or(loaded.config.ports.status));
            let body = if ids.len() == 1 {
                task::wait::run_wait_cli(&state, &ids[0], timeout_s, port)
                    .await
            } else {
                task::wait::run_wait_cli_multi(&state, &ids, timeout_s, port, &mode)
                    .await
            }
            .map_err(|e| format!("wait: {e}"))?;
            println!("{body}");
        }
        Command::Trace { state_dir, port } => {
            let loaded = config::load().map_err(|e| format!("config: {e}"))?;
            let state = match state_dir {
                Some(dir) => state::StateDir::new(crate::platform::to_host_path(dir)),
                None => state::StateDir::from_config(&loaded.config),
            };
            state
                .ensure()
                .map_err(|e| format!("state dir {}: {e}", state.root().display()))?;
            let port = port.unwrap_or(TRACE_PORT);
            task::trace::serve_trace(&state, port).await?;
        }
        Command::Server { action } => dispatch_server(action).await?,
        Command::Config(args) => {
            if let Err(e) = run_config(&args) {
                eprintln!("castor: {e}");
                std::process::exit(1);
            }
        }
        Command::Install { client } => match run_install(&client, None) {
            Ok(text) => print!("{text}"),
            Err(msg) => {
                eprintln!("castor: {msg}");
                std::process::exit(1);
            }
        },
        Command::Contracts {
            audience,
            format,
            out,
            check,
        } => match run_contracts(&audience, &format, out.as_deref(), check) {
            Ok(text) => println!("{text}"),
            Err(msg) => {
                eprintln!("castor: {msg}");
                std::process::exit(1);
            }
        },
        Command::Gc {
            days,
            level,
            dry_run,
            state_dir,
        } => {
            let loaded = config::load().map_err(|e| format!("config: {e}"))?;
            let state = match state_dir {
                Some(dir) => state::StateDir::new(crate::platform::to_host_path(dir)),
                None => state::StateDir::from_config(&loaded.config),
            };
            let days = days.unwrap_or(loaded.config.session_archive_after_days);
            let level = level.unwrap_or(loaded.config.session_compression_level);
            let report = crate::runner::events::archive_sessions(&state, days, level, dry_run)
                .map_err(|e| format!("gc: {e}"))?;
            if dry_run {
                println!(
                    "gc dry-run: would compress {} ledger(s), remove {} empty session dir(s)",
                    report.compressed, report.removed_dirs
                );
            } else {
                println!(
                    "gc: compressed {} ledger(s), removed {} empty session dir(s), reclaimed {} bytes",
                    report.compressed, report.removed_dirs, report.bytes_reclaimed
                );
            }
        }
        Command::Stats {
            json,
            since,
            by_day,
            no_color,
            extremes,
            live_only,
            verify,
        } => {
            let loaded = config::load().map_err(|e| format!("config: {e}"))?;
            let state = state::StateDir::from_config(&loaded.config);
            let mut opts = telemetry::StatsOptions {
                by_day,
                extremes,
                live_only,
                ..Default::default()
            };
            if let Some(s) = &since {
                let duration = humantime::parse_duration(s).map_err(|e| {
                    format!(
                        "stats: invalid --since duration '{s}': {e} \
                         (expected a duration like 24h, 7d, 30m)"
                    )
                })?;
                let since_ms = now_epoch_ms() as i128 - duration.as_millis() as i128;
                opts.since_ms = Some(since_ms);
            }
            if verify {
                // The projection cache is an optimization, never an authority.
                // A cached derivation and a cold derivation must agree on every
                // field except the derivation timestamp itself.
                let fresh = telemetry::rollup::derive_stats(
                    state.root(),
                    &telemetry::StatsOptions {
                        no_cache: true,
                        ..opts
                    },
                );
                let cached = telemetry::rollup::derive_stats(state.root(), &opts);
                let mut a = fresh.clone();
                let mut b = cached.clone();
                a.last_updated.clear();
                b.last_updated.clear();
                if a == b {
                    println!(
                        "stats verify: OK ({} turns, {} sessions, {} tasks, ${:.2} list price)",
                        cached.total_turns,
                        cached.live_sessions,
                        cached
                            .task_statuses
                            .values()
                            .sum::<u64>()
                            .saturating_sub(cached.total_tasks_rejected_decomposition),
                        cached.estimated_cost_saved_usd
                    );
                } else {
                    eprintln!("stats verify: MISMATCH between cached and cold derivation");
                    eprintln!(
                        "  turns {} vs {} | prompt {} vs {} | cached {} vs {} | tasks {} vs {}",
                        cached.total_turns,
                        fresh.total_turns,
                        cached.total_prompt_tokens,
                        fresh.total_prompt_tokens,
                        cached.total_cached_tokens,
                        fresh.total_cached_tokens,
                        cached.task_statuses.values().sum::<u64>(),
                        fresh.task_statuses.values().sum::<u64>()
                    );
                    std::process::exit(1);
                }
                return Ok(());
            }
            let stats = telemetry::rollup::derive_stats(state.root(), &opts);
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&stats).map_err(|e| e.to_string())?
                );
            } else {
                use std::io::IsTerminal;
                let use_color = !no_color
                    && std::io::stdout().is_terminal()
                    && std::env::var("NO_COLOR").is_err();
                print!(
                    "{}",
                    telemetry::rollup::format_stats_card_styled(&stats, use_color)
                );
            }
        }
        Command::Concurrency { n, json, state_dir } => {
            dispatch_concurrency(n, json, &state_dir).await?
        }
        Command::Tasks { action } => dispatch_tasks(action).await?,
        Command::Doctor { json, state_dir } => dispatch_doctor(json, &state_dir).await?,
        Command::__SemChild {
            state_dir,
            task_id,
            max_slots,
            hold_secs,
        } => {
            let state = state::StateDir::new(state_dir);
            state
                .ensure()
                .map_err(|e| format!("state dir {}: {e}", state.root().display()))?;
            let gate = task::semaphore::TaskGate::new(&state, max_slots);
            let guard = gate.acquire(&task_id).await.map_err(|e| {
                format!("__sem_child: could not acquire a slot for '{task_id}': {e}")
            })?;
            println!("HELD");
            tokio::time::sleep(std::time::Duration::from_secs(hold_secs)).await;
            guard.release();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_subcommand_is_mcp() {
        let cli = Cli::parse_from(["castor"]);
        assert!(cli.command.is_none());
    }

    #[test]
    fn all_subcommands_parse() {
        for name in [
            "mcp",
            "status",
            "wait",
            "trace",
            "server",
            "config",
            "install",
            "stats",
            "gc",
            "contracts",
            "concurrency",
            "tasks",
            "doctor",
        ] {
            let args: Vec<&str> = match name {
                "server" => vec!["castor", "server", "status"],
                "wait" => vec!["castor", "wait", "some-task-id"],
                "tasks" => vec!["castor", "tasks", "list"],
                "gc" => vec!["castor", "gc", "--days", "3", "--level", "12", "--dry-run"],
                _ => vec!["castor", name],
            };
            let cli = Cli::parse_from(args);
            assert!(cli.command.is_some(), "subcommand {name} should parse");
        }
    }

    #[test]
    fn server_parses_action() {
        let cli = Cli::parse_from(["castor", "server", "start"]);
        assert!(matches!(
            cli.command,
            Some(Command::Server {
                action: ServerAction::Start { state_dir: None }
            })
        ));
        let cli = Cli::parse_from(["castor", "server", "stop", "--force"]);
        assert!(matches!(
            cli.command,
            Some(Command::Server {
                action: ServerAction::Stop { force: true, .. }
            })
        ));
        let cli = Cli::parse_from(["castor", "server", "restart"]);
        assert!(matches!(
            cli.command,
            Some(Command::Server {
                action: ServerAction::Restart { .. }
            })
        ));
        let cli = Cli::parse_from(["castor", "server", "profiles", "--json"]);
        assert!(matches!(
            cli.command,
            Some(Command::Server {
                action: ServerAction::Profiles { json: true, .. }
            })
        ));
        let cli = Cli::parse_from(["castor", "server", "profile", "alpha"]);
        assert!(matches!(
            cli.command,
            Some(Command::Server {
                action: ServerAction::Profile { name: Some(n), force: false, action: None, .. }
            }) if n == "alpha"
        ));
        let cli = Cli::parse_from([
            "castor", "server", "profile", "set", "alpha", "--model", "m1", "--max-context", "4096",
            "--max-slots", "3", "--launch", "go", "--stop", "stop", "--base-url", "http://x/v1",
            "--description", "d",
        ]);
        match cli.command {
            Some(Command::Server {
                action: ServerAction::Profile { action: Some(ProfileAction::Set { name, model, max_context, max_slots, .. }), .. },
            }) => {
                assert_eq!(name, "alpha");
                assert_eq!(model.as_deref(), Some("m1"));
                assert_eq!(max_context, Some(4096));
                assert_eq!(max_slots, Some(3));
            }
            other => panic!("expected profile set, got {other:?}"),
        }
        let cli = Cli::parse_from(["castor", "server", "profile", "remove", "alpha"]);
        assert!(matches!(
            cli.command,
            Some(Command::Server {
                action: ServerAction::Profile { action: Some(ProfileAction::Remove { name, .. }), .. }
            }) if name == "alpha"
        ));
        let cli = Cli::parse_from(["castor", "server", "status", "--json"]);
        assert!(matches!(
            cli.command,
            Some(Command::Server {
                action: ServerAction::Status { json: true, .. }
            })
        ));
    }

    #[test]
    fn tasks_and_doctor_parse() {
        let cli = Cli::parse_from(["castor", "tasks", "list", "--limit", "5", "--json"]);
        assert!(matches!(
            cli.command,
            Some(Command::Tasks { action: TasksAction::List { limit: 5, json: true, .. } })
        ));
        let cli = Cli::parse_from(["castor", "tasks", "status", "t1", "--json"]);
        assert!(matches!(
            cli.command,
            Some(Command::Tasks { action: TasksAction::Status { id, json: true, .. } }) if id == "t1"
        ));
        let cli = Cli::parse_from(["castor", "tasks", "cancel", "t1"]);
        assert!(matches!(
            cli.command,
            Some(Command::Tasks { action: TasksAction::Cancel { id, .. } }) if id == "t1"
        ));
        assert!(matches!(
            Cli::parse_from(["castor", "tasks", "cancel-all"]).command,
            Some(Command::Tasks { action: TasksAction::CancelAll { .. } })
        ));
        assert!(matches!(
            Cli::parse_from(["castor", "tasks", "kill", "t2"]).command,
            Some(Command::Tasks { action: TasksAction::Kill { id, .. } }) if id == "t2"
        ));
        assert!(matches!(
            Cli::parse_from(["castor", "doctor", "--json"]).command,
            Some(Command::Doctor { json: true, .. })
        ));
        assert!(matches!(
            Cli::parse_from(["castor", "concurrency", "4", "--json"]).command,
            Some(Command::Concurrency { n: Some(4), json: true, .. })
        ));
        assert!(matches!(
            Cli::parse_from(["castor", "concurrency"]).command,
            Some(Command::Concurrency { n: None, json: false, .. })
        ));
    }

    #[test]
    fn run_subcommand_parses_full_flag_set() {
        let cli = Cli::parse_from([
            "castor",
            "run",
            "do the thing",
            "--cwd",
            "/tmp",
            "--model",
            "m1",
            "--base-url",
            "http://127.0.0.1:9/v1",
            "--api-key",
            "k",
            "--no-dgi",
            "--reasoning-effort",
            "high",
            "--test-command",
            "cargo test --lib",
            "--timeout-secs",
            "120",
            "--sandbox",
            "strict",
            "--format",
            "json",
            "--ephemeral",
        ]);
        let Some(Command::Run(args)) = cli.command else {
            panic!("run subcommand must parse");
        };
        assert_eq!(args.prompt.as_deref(), Some("do the thing"));
        assert_eq!(args.cwd.as_deref(), Some("/tmp"));
        assert_eq!(args.model.as_deref(), Some("m1"));
        assert_eq!(args.base_url.as_deref(), Some("http://127.0.0.1:9/v1"));
        assert_eq!(args.api_key.as_deref(), Some("k"));
        assert!(args.no_dgi);
        assert_eq!(args.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(args.test_command.as_deref(), Some("cargo test --lib"));
        assert_eq!(args.timeout_secs, Some(120));
        assert_eq!(args.sandbox.as_deref(), Some("strict"));
        assert_eq!(args.format, "json");
        assert!(args.ephemeral);
    }

    #[test]
    fn run_ephemeral_flag_parses_and_defaults_off() {
        // Default: the run uses the host state dir (no flag).
        let cli = Cli::parse_from(["castor", "run", "x"]);
        let Some(Command::Run(args)) = cli.command else {
            panic!("run subcommand must parse");
        };
        assert!(!args.ephemeral);

        // No `--reasoning-effort` flag: the run inherits the configured
        // session tier (default `high`) instead of pinning a CLI value.
        assert_eq!(args.reasoning_effort, None);
        assert_eq!(args.test_command, None);

        let cli = Cli::parse_from(["castor", "run", "--ephemeral", "x"]);
        let Some(Command::Run(args)) = cli.command else {
            panic!("run subcommand must parse");
        };
        assert!(args.ephemeral);
        assert_eq!(args.prompt.as_deref(), Some("x"));
    }

    #[test]
    fn run_reasoning_effort_accepts_xhigh_and_rejects_unknown() {
        let cli = Cli::parse_from(["castor", "run", "--reasoning-effort", "xhigh", "x"]);
        let Some(Command::Run(args)) = cli.command else {
            panic!("run subcommand must parse");
        };
        assert_eq!(args.reasoning_effort.as_deref(), Some("xhigh"));

        assert!(
            Cli::try_parse_from(["castor", "run", "--reasoning-effort", "bogus", "x"]).is_err(),
            "an unknown effort tier must be rejected by the value_parser"
        );
    }

    #[tokio::test]
    #[cfg(feature = "mcp")]
    async fn ephemeral_state_pins_and_restores_the_state_dir_env() {
        use crate::config::ENV_LOCK as SHARED_ENV_LOCK;
        let _lock = SHARED_ENV_LOCK.lock().await;
        let prev = std::env::var_os("CASTOR_STATE_DIR");
        // SAFETY: the lock above serializes every env-mutating test.
        unsafe {
            std::env::remove_var("CASTOR_STATE_DIR");
        }
        let root;
        {
            let ep = super::EphemeralState::new().expect("temp dir must be creatable");
            root = ep.path().to_path_buf();
            assert!(
                root.exists(),
                "the ephemeral state dir must exist on creation"
            );
            // The env pin is what makes every state-derived path land inside it.
            assert_eq!(
                std::env::var_os("CASTOR_STATE_DIR").as_deref(),
                Some(root.as_os_str())
            );
            // A state dir built from the effective config resolves into the
            // temp dir, never the host `~/.castor`.
            let loaded = config::load().expect("config must load");
            assert_eq!(loaded.config.state_dir, root);
        }
        // Drop restored the previous (unset) value.
        assert_eq!(std::env::var_os("CASTOR_STATE_DIR"), None);
        assert!(
            !root.exists(),
            "the ephemeral state dir must be removed on drop"
        );
        // SAFETY: still under the lock.
        unsafe {
            match prev {
                Some(v) => std::env::set_var("CASTOR_STATE_DIR", v),
                None => std::env::remove_var("CASTOR_STATE_DIR"),
            }
        }
    }

    #[tokio::test]
    #[cfg(feature = "mcp")]
    async fn cancel_on_exit_cancels_a_non_terminal_task_record() {
        let (dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(&dir);
        state.ensure().unwrap();
        let registry = task::registry::TaskRegistry::new(&state);
        let id = registry
            .create("p", dir.to_str().unwrap(), "s")
            .await
            .unwrap();
        assert_eq!(
            registry.get(&id).await.unwrap().status,
            task::registry::TaskStatus::Queued
        );

        // The guarded future never reaches a terminal state: the guard must
        // cancel the record on the way out.
        let out =
            super::CancelOnExit::guard_and_run(&state, &id, "test abort", || async { "ran" }).await;
        assert_eq!(out, "ran");
        let rec = registry.get(&id).await.unwrap();
        assert_eq!(rec.status, task::registry::TaskStatus::Cancelled);
        assert_eq!(rec.reason.as_deref(), Some("test abort"));
    }

    #[tokio::test]
    #[cfg(feature = "mcp")]
    async fn cancel_on_exit_leaves_a_terminal_record_untouched() {
        let (dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(&dir);
        state.ensure().unwrap();
        let registry = task::registry::TaskRegistry::new(&state);
        let id = registry
            .create("p", dir.to_str().unwrap(), "s")
            .await
            .unwrap();
        registry
            .transition(&id, task::registry::TaskStatus::Completed, None)
            .await
            .unwrap();

        super::CancelOnExit::guard_and_run(&state, &id, "must not apply", || async {}).await;
        let rec = registry.get(&id).await.unwrap();
        assert_eq!(rec.status, task::registry::TaskStatus::Completed);
        assert_eq!(rec.reason, None);
    }

    #[test]
    fn run_subcommand_defaults_and_rejects_bad_enums() {
        let cli = Cli::parse_from(["castor", "run", "-"]);
        let Some(Command::Run(args)) = cli.command else {
            panic!("run subcommand must parse");
        };
        assert_eq!(args.prompt.as_deref(), Some("-"));
        assert_eq!(args.format, "text");
        assert!(!args.no_dgi);
        assert_eq!(args.timeout_secs, None);
        // Unknown sandbox / format / effort tiers are rejected at parse time.
        assert!(Cli::try_parse_from(["castor", "run", "x", "--sandbox", "loose"]).is_err());
        assert!(Cli::try_parse_from(["castor", "run", "x", "--format", "yaml"]).is_err());
        assert!(
            Cli::try_parse_from(["castor", "run", "x", "--reasoning-effort", "maximum"]).is_err()
        );
    }

    #[test]
    #[cfg(feature = "mcp")]
    fn run_no_dgi_override_disables_the_gate_in_memory() {
        // `--no-dgi` maps to `dgi_enabled: Some(false)` in the override, and
        // applying it flips the gate off without touching anything else.
        let overrides = mcp::worker::ConfigOverrides {
            model: None,
            base_url: None,
            api_key: None,
            dgi_enabled: Some(false),
            sandbox_level: None,
            reasoning_effort: Some("xhigh".to_string()),
        };
        let mut config = config::Config {
            dgi_enabled: true,
            ..config::load_isolated_defaults()
                .expect("defaults load")
                .config
        };
        crate::config::remove_isolated_cfg_dir(&config.state_dir);
        overrides.apply(&mut config);
        assert!(!config.dgi_enabled);
        // The effort override lands on the config tier too.
        assert_eq!(config.reasoning_effort, "xhigh");
        // Without the override nothing changes.
        let mut config2 = config::Config {
            dgi_enabled: true,
            ..config::load_isolated_defaults()
                .expect("defaults load")
                .config
        };
        crate::config::remove_isolated_cfg_dir(&config2.state_dir);
        mcp::worker::ConfigOverrides::default().apply(&mut config2);
        assert!(config2.dgi_enabled);
        // Default overrides keep the configured session tier (`high`).
        assert_eq!(config2.reasoning_effort, "high");
    }

    #[test]
    #[cfg(feature = "mcp")]
    fn ledger_summary_extracts_token_counts_and_exit_code() {
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(&state_dir);
        let logger = runner::events::EventLogger::new(&state, "sess_sum");
        logger
            .append(serde_json::json!({"type": "dispatch", "tool_calls": [{"name": "read_file"}], "metrics": {"prompt_tokens": 100, "cached_tokens": 80, "completion_tokens": 20, "reasoning_tokens": 5, "tokens_per_sec": 300.0}}))
            .unwrap();
        logger
            .append(serde_json::json!({"type": "dispatch", "tool_calls": [{"name": "bash"}, {"name": "bash"}], "metrics": {"prompt_tokens": 50, "completion_tokens": 10, "tokens_per_sec": 100.0}}))
            .unwrap();
        logger
            .append(serde_json::json!({"type": "tool_result", "is_error": true}))
            .unwrap();
        logger
            .append(serde_json::json!({"type": "final", "status": "completed", "final_text": "the answer"}))
            .unwrap();
        let rec = task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: "t1".into(),
            status: task::registry::TaskStatus::Completed,
            reason: None,
            output: Some("the answer".into()),
            prompt: "p".into(),
            cwd: ".".into(),
            session_id: "sess_sum".into(),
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
            #[cfg(feature = "mcp")]
            baseline: None,
            receipt: None,
        };
        let summary = ledger_summary(&logger, &rec, "sess_sum", "t1", 1234, Some(56), None);
        assert_eq!(summary["session_id"], serde_json::json!("sess_sum"));
        assert_eq!(summary["task_id"], serde_json::json!("t1"));
        assert_eq!(summary["status"], serde_json::json!("completed"));
        assert_eq!(summary["output"], serde_json::json!("the answer"));
        assert_eq!(summary["wall_ms"], serde_json::json!(1234));
        assert_eq!(summary["boot_ms"], serde_json::json!(56));
        assert_eq!(summary["turns"], serde_json::json!(2));
        assert_eq!(summary["prompt_tokens"], serde_json::json!(150));
        assert_eq!(summary["cached_tokens"], serde_json::json!(80));
        assert_eq!(summary["completion_tokens"], serde_json::json!(30));
        assert_eq!(summary["reasoning_tokens"], serde_json::json!(5));
        assert_eq!(summary["decode_tps"], serde_json::json!(200.0));
        assert_eq!(summary["tool_calls"], serde_json::json!(3));
        assert_eq!(summary["tool_errors"], serde_json::json!(1));
        assert_eq!(summary["exit_code"], serde_json::json!(0));
        // A failed record exits non-zero.
        let failed = task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            status: task::registry::TaskStatus::Failed,
            output: None,
            ..rec.clone()
        };
        let summary = ledger_summary(&logger, &failed, "sess_sum", "t1", 1, None, None);
        assert_eq!(summary["exit_code"], serde_json::json!(1));
        assert!(summary["boot_ms"].is_null());
        // Clean completed records report `error: null`.
        assert_eq!(
            ledger_summary(&logger, &rec, "sess_sum", "t1", 1, None, None)["error"],
            serde_json::json!(null)
        );
        // A failed record with no reason still carries a non-empty `error`
        // (runner errors or a status fallback) — never a silent "".
        let failed_err = ledger_summary(&logger, &failed, "sess_sum", "t1", 1, None, None);
        assert_eq!(
            failed_err["error"],
            serde_json::json!("task ended with status failed")
        );
        // The task record's terminal reason is surfaced verbatim.
        let failed_with_reason = task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            reason: Some("connection refused".into()),
            ..failed.clone()
        };
        assert_eq!(
            ledger_summary(
                &logger,
                &failed_with_reason,
                "sess_sum",
                "t1",
                1,
                None,
                None
            )["error"],
            serde_json::json!("connection refused")
        );
    }

    #[test]
    #[cfg(feature = "mcp")]
    fn ledger_summary_sanitizes_all_terminal_statuses_and_uses_receipt() {
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(&state_dir);
        let logger = runner::events::EventLogger::new(&state, "sess_san");
        logger
            .append(serde_json::json!({
                "type": "final",
                "status": "completed",
                "final_text": "ledger <thinking>secret</thinking> tail"
            }))
            .unwrap();
        let base = task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: "t_san".into(),
            status: task::registry::TaskStatus::Completed,
            reason: None,
            output: Some(
                "visible report\n<thinking>secret plans</thinking>\nstill visible".into(),
            ),
            prompt: "p".into(),
            cwd: ".".into(),
            session_id: "sess_san".into(),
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
            #[cfg(feature = "mcp")]
            baseline: None,
            receipt: None,
        };
        for status in [
            task::registry::TaskStatus::Completed,
            task::registry::TaskStatus::CompletedWithSalvage,
            task::registry::TaskStatus::Failed,
            task::registry::TaskStatus::RejectedDecomposition,
            task::registry::TaskStatus::Cancelled,
        ] {
            let rec = task::registry::TaskRecord {
                evidence: Default::default(),
                serving_context: None,
                status,
                ..base.clone()
            };
            let summary = ledger_summary(&logger, &rec, "sess_san", "t_san", 1, None, None);
            let output = summary["output"].as_str().expect("output present");
            assert!(output.contains("visible report"), "{output}");
            assert!(output.contains("still visible"), "{output}");
            assert!(!output.contains("secret"), "must sanitize {status}: {output}");
            assert!(!output.contains("<thinking>"), "{output}");
        }
        // A persisted receipt renders through the same shared formatter.
        let with_receipt = task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            receipt: Some(task::registry::TaskReceipt {
                diff: "## Workspace Diff\ncli diff".into(),
                commands: String::new(),
            }),
            ..base.clone()
        };
        let summary = ledger_summary(
            &logger,
            &with_receipt,
            "sess_san",
            "t_san",
            1,
            None,
            None,
        );
        assert!(
            summary["output"]
                .as_str()
                .unwrap()
                .contains("## Workspace Diff\ncli diff"),
            "{summary}"
        );
        // No record output falls back to the ledger final text and is still
        // sanitized for non-completed statuses.
        let cancelled_no_output = task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            status: task::registry::TaskStatus::Cancelled,
            output: None,
            ..base
        };
        let summary = ledger_summary(
            &logger,
            &cancelled_no_output,
            "sess_san",
            "t_san",
            1,
            None,
            None,
        );
        let output = summary["output"].as_str().expect("ledger fallback present");
        assert!(output.contains("ledger"), "{output}");
        assert!(output.contains("tail"), "{output}");
        assert!(!output.contains("secret"), "{output}");
    }

    static CLEAN_TMP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    fn clean_tmp_dir() -> (std::path::PathBuf, crate::platform::TempDirGuard) {
        let n = CLEAN_TMP.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let guard = crate::platform::TempDirGuard::new(&format!("castor-clean-{n}"));
        (guard.path().to_path_buf(), guard)
    }

    // --- run_server behavior tests ------------------------------------------

    /// Mock engine: /v1/models returns 200 listing the given model ids.
    /// Binds to an ephemeral port (never the real engine port).
    async fn start_models_mock(models: Vec<String>) -> u16 {
        let app = axum::Router::new().route(
            "/v1/models",
            axum::routing::get(move || {
                let models = models.clone();
                async move {
                    axum::Json(serde_json::json!({
                        "data": models.iter().map(|id| serde_json::json!({"id": id})).collect::<Vec<_>>()
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        port
    }

    fn server_test_config(state: &state::StateDir, port: u16) -> config::Config {
        config::Config {
            model: Some("test-model".into()),
            base_url: None,
            api_key: None,
            launch_command: None,
            stop_command: None,
            launch_command_windows: None,
            launch_command_linux: None,
            launch_command_macos: None,
            stop_command_windows: None,
            stop_command_linux: None,
            stop_command_macos: None,
            max_context: None,
            max_slots: None,
            reasoning_effort: "high".to_string(),
            ports: config::Ports {
                engine: port,
                status: 0,
            },
            max_concurrent_tasks: 1,
            tool_prefix: String::new(),
            searxng_url: None,
            brave_api_key: None,
            boot_timeout_secs: 180,
            dgi_enabled: true,
            dgi_reject_margin: 1.5,
            dgi_reject_margin_explicit: true,
            dgi_bypass_warm_session: false,
            dgi_reasoning_effort: "low".to_string(),
            dgi_timeout_secs: 30,
            dgi_fail_open: false,
            dgi_require_calibration: false,
            reasoning_open_tag: concat!("<th", "ink>").to_string(),
            reasoning_close_tag: concat!("</th", "ink>").to_string(),
            turn_timeout_secs: 600,
            max_turn_reasoning_tokens: 32768,
            tool_spill_bytes: 16384,
            workspace_skeleton_prefix: true,
            dgi_admit_cache_size: 256,
            bash_timeout_ms: 30_000,
            bash_bg_promote_on_timeout: true,
            bash_bg_finish_nudges: 3,
            ast_gate_mode: config::AstGateMode::SpanWorsening,
            cpg_cache_enabled: true,
            compaction_precompute_lead_tokens: 60_000,
            compaction_tail_share: 0.4,
            web_search_timeout_secs: 10,
            session_archive_after_days: 7,
            session_compression_level: 19,
            extra_body: None,
            sandbox_level: config::SandboxLevel::default(),
            sandbox_allow_network: None,
            sandbox_allow_ssh: None,
            sandbox_extra_read_paths: Vec::new(),
            sandbox_extra_write_paths: Vec::new(),
            sandbox_env_passthrough: Vec::new(),
            sandbox_fail_closed: None,
            active_profile: None,
            profiles: Default::default(),
            state_dir: state.root().to_path_buf(),
        }
    }

    #[tokio::test]
    async fn run_server_status_reports_canary() {
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let _ = state.ensure();

        // Healthy: the mock lists the configured model.
        let port = start_models_mock(vec!["test-model".into()]).await;
        let cfg = server_test_config(&state, port);
        let (line, ok) = run_server("status", &cfg, &state, false).await.unwrap();
        assert_eq!(line, "healthy: model test-model listed");
        assert!(ok, "healthy status must exit 0");

        // Unhealthy: nothing listens on the engine port (offline, ephemeral).
        let cfg2 = server_test_config(&state, 1);
        let (line2, ok2) = run_server("status", &cfg2, &state, false).await.unwrap();
        assert!(line2.starts_with("unhealthy: "), "{line2}");
        assert!(!ok2, "unhealthy status must exit 1");

        // Unknown action is a typed error.
        let err = run_server("reboot", &cfg, &state, false).await.unwrap_err();
        assert!(err.contains("unknown action"), "{err}");

        let _ = std::fs::remove_dir_all(state.root());
    }

    /// A `base_url` with no `launch_command` is a typed refusal at the CLI
    /// boundary: `server start` manages only locally-launched engines.
    #[tokio::test]
    async fn run_server_start_refuses_external_base_url_without_launch_command() {
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let _ = state.ensure();
        let mut cfg = server_test_config(&state, 1);
        cfg.base_url = Some("http://127.0.0.1:1/v1".into());
        let err = run_server("start", &cfg, &state, false).await.unwrap_err();
        assert!(err.contains("external engine"), "{err}");
        assert!(
            !state.root().join("engine.pid").exists(),
            "a refused start must never record engine ownership"
        );
    }

    #[tokio::test]
    async fn server_status_reports_unavailable_endpoint_honestly() {
        // A healthy engine whose models endpoint cannot confirm a model id
        // (404) must report `healthy (model endpoint unavailable)` — never a
        // fabricated model name like `auto`.
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let app = axum::Router::new().route(
            "/health",
            axum::routing::get(|| async { axum::Json(serde_json::json!({"status": "ok"})) }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let mut cfg = server_test_config(&state, port);
        // Pin the base URL to the mock. The configured model is `auto`, so
        // readiness short-circuits on health-ok without a model check, while
        // `canary_model` (which needs the models endpoint to bind) finds no
        // confirmable id — the honest `None` path.
        cfg.base_url = Some(format!("http://127.0.0.1:{port}/v1"));
        cfg.model = Some("auto".into());
        let (line, ok) = run_server("status", &cfg, &state, false).await.unwrap();
        assert!(ok, "health-ok engine must exit 0");
        assert_eq!(line, "healthy (model endpoint unavailable)");

        let _ = std::fs::remove_dir_all(state.root());
    }

    #[tokio::test]
    async fn server_stop_refuses_with_active_task_unless_forced() {
        // With a task actively executing, `stop` (force=false) refuses with a
        // clear error naming the task; force=true proceeds. The engine itself
        // is unowned here (no launch/stop command, nothing to kill), so the
        // forced path exercises the refusal gate only.
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let cfg = server_test_config(&state, 1);

        // Seed an actively executing task record.
        let registry = task::registry::TaskRegistry::new(&state);
        let id = registry
            .create(
                "force-test dispatch",
                "D:/usecastor/castor",
                "castor_force_test",
            )
            .await
            .unwrap();
        let _ = registry
            .update(&id, |t| {
                t.status = task::registry::TaskStatus::Executing;
            })
            .await;

        let err = run_server("stop", &cfg, &state, false).await.unwrap_err();
        assert!(
            err.contains("refusing to stop") && err.contains(&id),
            "expected a clear refusal naming the active task {id}, got: {err}"
        );

        // force=true proceeds past the gate (the stop itself then fails
        // honestly because the engine is unowned — that proves the gate was
        // passed, not the refusal).
        let err2 = run_server("stop", &cfg, &state, true).await.unwrap_err();
        assert!(
            !err2.contains("refusing to stop"),
            "forced stop must bypass the active-task gate, got: {err2}"
        );

        let _ = std::fs::remove_dir_all(state.root());
    }

    /// vLLM-shaped mock: `/v1/models` reports `owned_by: "vllm"` and a
    /// `max_model_len`, so [`engine::lifecycle::EngineLifecycle::profile`]
    /// auto-binds to the single served model.
    async fn start_vllm_status_mock() -> u16 {
        let app = axum::Router::new()
            .route(
                "/v1/models",
                axum::routing::get(|| async {
                    axum::Json(serde_json::json!({
                        "object": "list",
                        "data": [{ "id": "auto-bound-model", "owned_by": "vllm", "max_model_len": 150000 }]
                    }))
                }),
            )
            .route(
                "/version",
                axum::routing::get(|| async { axum::Json(serde_json::json!({"version": "0.31.0"})) }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        port
    }

    #[tokio::test]
    async fn run_server_status_reports_auto_bound_model() {
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let _ = state.ensure();

        let port = start_vllm_status_mock().await;

        // Adaptive model: `model = None` (the Swarm baseline) auto-binds to
        // the engine's single served model; the status reports that id.
        let mut cfg_auto = server_test_config(&state, port);
        cfg_auto.model = None;
        let (line_auto, ok_auto) = run_server("status", &cfg_auto, &state, false)
            .await
            .unwrap();
        assert_eq!(line_auto, "healthy: model auto-bound-model listed");
        assert!(ok_auto, "auto-bound healthy status must exit 0");

        // Adaptive model: `model = "auto"` behaves identically.
        let mut cfg_auto_kw = server_test_config(&state, port);
        cfg_auto_kw.model = Some("auto".into());
        let (line_kw, ok_kw) = run_server("status", &cfg_auto_kw, &state, false)
            .await
            .unwrap();
        assert_eq!(line_kw, "healthy: model auto-bound-model listed");
        assert!(ok_kw, "auto-keyword healthy status must exit 0");

        // `model = None` against an offline engine: the canary fails and the
        // status is the honest canary message (never a panic, never the
        // legacy "no model configured").
        let mut cfg_off = server_test_config(&state, 1);
        cfg_off.model = None;
        let (line_off, ok_off) = run_server("status", &cfg_off, &state, false).await.unwrap();
        assert!(line_off.starts_with("unhealthy: "), "{line_off}");
        assert!(!ok_off, "offline status must exit 1");

        let _ = std::fs::remove_dir_all(state.root());
    }

    // --- run_install behavior tests -----------------------------------------

    static INSTALL_TMP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    fn install_tmp_dir() -> (std::path::PathBuf, crate::platform::TempDirGuard) {
        let n = INSTALL_TMP.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let guard = crate::platform::TempDirGuard::new(&format!("castor-install-{n}"));
        (guard.path().to_path_buf(), guard)
    }

    #[test]
    fn install_creates_entry_in_missing_file() {
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");
        assert!(!cfg.exists());

        let out = run_install("antigravity", Some(&cfg)).expect("install should succeed");
        assert!(out.contains("mcp_config.json"), "{out}");

        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg).unwrap()).unwrap();
        let spec = parsed["mcpServers"]["castor"].clone();
        assert!(
            spec["command"].is_string(),
            "spec must have a command: {spec}"
        );
        assert_eq!(spec["args"], serde_json::json!(["mcp"]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A config file that fails to parse (or is not a JSON object) must be
    /// left untouched with a hard error — never silently overwritten with a
    /// fresh config (the data-loss path).
    #[test]
    fn install_refuses_to_overwrite_unparseable_config() {
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");

        // Unparseable JSON.
        let corrupt = "{ this is not json";
        std::fs::write(&cfg, corrupt).unwrap();
        let err = run_install("antigravity", Some(&cfg)).unwrap_err();
        assert!(err.contains("failed to parse"), "{err}");
        assert!(err.contains("left untouched"), "{err}");
        assert_eq!(
            std::fs::read_to_string(&cfg).unwrap(),
            corrupt,
            "corrupt file must be left byte-identical"
        );

        // Valid JSON that is not an object.
        std::fs::write(&cfg, "[1, 2, 3]").unwrap();
        let err = run_install("antigravity", Some(&cfg)).unwrap_err();
        assert!(err.contains("JSON object"), "{err}");
        assert_eq!(std::fs::read_to_string(&cfg).unwrap(), "[1, 2, 3]");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_is_idempotent() {
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");

        let first = run_install("antigravity", Some(&cfg)).unwrap();
        let bytes1 = std::fs::read(&cfg).unwrap();

        let second = run_install("antigravity", Some(&cfg)).unwrap();
        let bytes2 = std::fs::read(&cfg).unwrap();

        assert_eq!(first, second, "output lines must be identical");
        assert_eq!(bytes1, bytes2, "second install must be byte-identical");

        let parsed: serde_json::Value =
            serde_json::from_str(&String::from_utf8_lossy(&bytes2)).unwrap();
        let servers = parsed["mcpServers"].as_object().unwrap();
        assert_eq!(servers.len(), 1, "no duplicate keys: {servers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_preserves_unrelated_keys() {
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");
        std::fs::write(
            &cfg,
            r#"{"theme":"dark","mcpServers":{"treemap":{"command":"treemap","args":["serve"]}}}"#,
        )
        .unwrap();

        let out = run_install("antigravity", Some(&cfg)).unwrap();
        assert!(
            out.contains("treemap"),
            "sibling server must be listed: {out}"
        );

        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg).unwrap()).unwrap();
        assert_eq!(
            parsed["theme"],
            serde_json::json!("dark"),
            "unrelated key must survive"
        );
        assert_eq!(
            parsed["mcpServers"]["treemap"]["command"],
            serde_json::json!("treemap"),
            "sibling server must survive"
        );
        assert!(parsed["mcpServers"]["castor"]["command"].is_string());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_updates_existing_entry_in_place() {
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");
        std::fs::write(
            &cfg,
            r#"{"mcpServers":{"castor":{"command":"stale","args":["old"]}}}"#,
        )
        .unwrap();

        run_install("claude", Some(&cfg)).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg).unwrap()).unwrap();
        let spec = &parsed["mcpServers"]["castor"];
        assert_ne!(
            spec["command"],
            serde_json::json!("stale"),
            "stale entry must be replaced"
        );
        assert_eq!(spec["args"], serde_json::json!(["mcp"]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cross_os_command_detection() {
        // Windows-shaped commands.
        assert!(looks_like_windows_command(r"C:\LLM\castor.exe"));
        assert!(looks_like_windows_command("d:/tools/castor.exe"));
        assert!(looks_like_windows_command("castor.exe"));
        assert!(!looks_like_windows_command("/usr/local/bin/castor"));
        assert!(!looks_like_windows_command("castor"));
        // POSIX-shaped commands.
        assert!(looks_like_posix_command("/home/x/.castor/bin/castor"));
        assert!(looks_like_posix_command(
            "/mnt/d/usecastor/castor/target/release/castor"
        ));
        assert!(!looks_like_posix_command(r"C:\castor.exe"));
        assert!(!looks_like_posix_command("castor"));
    }

    #[test]
    fn install_replaces_cross_os_registration_and_still_merges() {
        // A registration written by the *other* OS (a shared home): the
        // merge must still succeed and replace it — the warning path is
        // stderr-only and must never fail the install.
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");
        let foreign = if cfg!(windows) {
            r#"{"mcpServers":{"castor":{"command":"/home/foreign_other_user/castor/target/release/castor","args":["mcp"]}}}"#
        } else {
            // Backslashes are escaped (`\\`) so the fixture is valid JSON on
            // every platform: the command value is a Windows path, encoded
            // the way any JSON writer would encode it.
            r#"{"mcpServers":{"castor":{"command":"C:\\Windows\\System32\\not_a_castor.exe","args":["mcp"]}}}"#
        };
        std::fs::write(&cfg, foreign).unwrap();
        run_install("antigravity", Some(&cfg)).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg).unwrap()).unwrap();
        let spec = &parsed["mcpServers"]["castor"];
        assert_eq!(spec["args"], serde_json::json!(["mcp"]));
        let cmd = spec["command"].as_str().unwrap();
        // The foreign registration is replaced by this host's own binary;
        // assert on the foreign path itself (never a host-specific path —
        // test binaries live in many places on every OS).
        assert!(
            !cmd.contains("foreign_other_user") && !cmd.to_lowercase().contains("not_a_castor"),
            "foreign command must be replaced: {cmd}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_rejects_invalid_client() {
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");
        let err = run_install("gemini", Some(&cfg)).unwrap_err();
        assert!(err.contains("unknown client"), "{err}");
        assert!(!cfg.exists(), "no file may be written on a bad client");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_all_writes_both_targets() {
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");
        let out = run_install("all", Some(&cfg)).unwrap();
        // With a single override path both targets write the same file;
        // the summary must mention it twice (one line per target).
        assert_eq!(out.lines().count(), 2, "{out}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- contracts subcommand tests -----------------------------------------

    #[test]
    fn contracts_parses_defaults() {
        let cli = Cli::parse_from(["castor", "contracts"]);
        match cli.command {
            Some(Command::Contracts {
                audience,
                format,
                out,
                check,
            }) => {
                assert_eq!(audience, "all");
                assert_eq!(format, "summary");
                assert!(out.is_none());
                assert!(!check);
            }
            other => panic!("expected Contracts, got {other:?}"),
        }
    }

    #[test]
    fn contracts_check_gate_passes() {
        let out = run_contracts("all", "summary", None, true).expect("drift gate must pass");
        assert!(out.contains("OK"), "{out}");
    }

    #[test]
    fn contracts_rejects_unknown_format_and_audience_paths() {
        let err = run_contracts("all", "yaml", None, false).unwrap_err();
        assert!(err.contains("unknown format"), "{err}");
        // An unknown audience is a typed error from `run_contracts`, never a
        // panic: the CLI validates before the filter kernel is reached.
        let err = run_contracts("bogus", "summary", None, false).unwrap_err();
        assert!(err.contains("unknown audience"), "{err}");
    }

    #[test]
    fn contracts_summary_json_html_render_clean() {
        let summary = run_contracts("all", "summary", None, false).unwrap();
        assert!(summary.contains("cloud.server-instructions"));
        assert!(summary.contains("local.tool.bash"));
        let json = run_contracts("cloud", "json", None, false).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert!(
            parsed
                .as_array()
                .unwrap()
                .iter()
                .all(|e| e["audience"] == "cloud")
        );
        let html = run_contracts("all", "html", None, false).unwrap();
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("cloud.server-instructions"));
    }

    #[test]
    fn contracts_out_writes_file() {
        let (dir, _guard) = install_tmp_dir();
        let out_path = dir.join("contracts.html");
        let summary =
            run_contracts("local", "html", Some(out_path.to_str().unwrap()), false).unwrap();
        assert!(summary.contains("wrote"), "{summary}");
        let html = std::fs::read_to_string(&out_path).unwrap();
        assert!(html.starts_with("<!doctype html>"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn contracts_markdown_alias_renders_markdown() {
        // `markdown` is an alias of `full`: both render the markdown shape.
        let full = run_contracts("all", "full", None, false).unwrap();
        let markdown = run_contracts("all", "markdown", None, false).unwrap();
        assert_eq!(full, markdown);
        assert!(full.contains("cloud.server-instructions"));
    }

    #[tokio::test]
    async fn run_with_wait_prints_terminal_task_body() {
        // `wait` on a task that is already terminal on disk prints the
        // response body and exits 0 without ever contacting a server.
        let (dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(dir.clone());
        state.ensure().unwrap();
        let now = crate::platform::now_epoch_ms();
        let rec = task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: "task_wait_done".into(),
            status: task::registry::TaskStatus::Completed,
            reason: Some("done cleanly".into()),
            output: Some("the full report".into()),
            prompt: "p".into(),
            cwd: ".".into(),
            session_id: "sess_wait".into(),
            parent_task_id: None,
            lineage: Vec::new(),
            depth: 0,
            role: None,
            pid: None,
            pid_scope: None,
            heartbeat: now,
            last_prompt_tokens: None,
            queue_reason: None,
            created_at: now,
            started_at: Some(now),
            ended_at: Some(now),
            #[cfg(feature = "mcp")]
            baseline: None,
            receipt: None,
        };
        std::fs::create_dir_all(state.tasks()).unwrap();
        std::fs::write(
            state.tasks().join("task_wait_done.json"),
            serde_json::to_string_pretty(&rec).unwrap(),
        )
        .unwrap();

        let res = run_with(Cli::parse_from([
            "castor",
            "wait",
            "task_wait_done",
            "--state-dir",
            dir.to_str().unwrap(),
        ]))
        .await;
        assert!(res.is_ok(), "wait on a terminal task must succeed: {res:?}");
    }

    /// Serializes tests that mutate the process environment
    /// (`CASTOR_STATE_DIR` pins): the same lock `config::tests` pins under,
    /// so env-mutating tests in either module can never race each other.
    use crate::config::ENV_LOCK as SHARED_ENV_LOCK;

    #[tokio::test]
    async fn run_with_config_prints_effective_config() {
        // The `config` subcommand renders the effective config; with a
        // pinned (empty) state dir it succeeds from built-in defaults.
        let (dir, _guard) = clean_tmp_dir();
        // Scoped so the std guard drops before any await point; the shared
        // lock still serializes every env-mutating test in the crate.
        {
            let _lock = SHARED_ENV_LOCK.lock().await;
            // SAFETY: the lock above serializes every env-mutating test;
            // no other thread reads the environment concurrently.
            let prev = std::env::var("CASTOR_STATE_DIR").ok();
            unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
            let res = run_with(Cli::parse_from(["castor", "config"])).await;
            match prev {
                Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
                None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
            }
            assert!(res.is_ok(), "config must render from defaults: {res:?}");
        }
    }

    #[test]
    fn concurrency_parses() {
        let cli = Cli::parse_from(["castor", "concurrency"]);
        assert!(matches!(cli.command, Some(Command::Concurrency { .. })));
    }

    #[test]
    fn wait_parses_multi_id_and_mode() {
        let cli = Cli::parse_from(["castor", "wait", "task_a", "task_b", "task_c", "--mode", "any"]);
        match cli.command {
            Some(Command::Wait { ids, mode, timeout_s, .. }) => {
                assert_eq!(ids, vec!["task_a", "task_b", "task_c"]);
                assert_eq!(mode, "any");
                assert_eq!(timeout_s, 3600, "timeout_s must default to 3600");
            }
            other => panic!("expected multi-id wait, got {other:?}"),
        }

        // Single id with the default mode.
        let cli = Cli::parse_from(["castor", "wait", "task_only"]);
        match cli.command {
            Some(Command::Wait { ids, mode, .. }) => {
                assert_eq!(ids, vec!["task_only"]);
                assert_eq!(mode, "all", "mode must default to all");
            }
            other => panic!("expected single-id wait, got {other:?}"),
        }

        // Invalid mode and missing ids are rejected by clap.
        assert!(Cli::try_parse_from(["castor", "wait", "task_a", "--mode", "bogus"]).is_err());
        assert!(Cli::try_parse_from(["castor", "wait"]).is_err());
    }

    #[tokio::test]
    async fn run_with_sem_child_holds_then_releases_slot() {
        // The hidden `__sem_child` helper acquires a slot, prints HELD,
        // holds for the requested duration, then releases it.
        let (dir, _guard) = clean_tmp_dir();
        let res = run_with(Cli::parse_from([
            "castor",
            "__sem_child",
            dir.to_str().unwrap(),
            "task_sem_child_test",
            "--max-slots",
            "1",
            "--hold-secs",
            "1",
        ]))
        .await;
        assert!(res.is_ok(), "sem child must run to completion: {res:?}");
    }

    #[tokio::test]
    async fn run_server_start_without_launch_command_is_typed_error() {
        // `start` with no launch command configured reports the honest
        // `NoLaunchCommand` error instead of inventing a launcher.
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let cfg = server_test_config(&state, 1);
        let err = run_server("start", &cfg, &state, false).await.unwrap_err();
        assert!(err.contains("server: "), "{err}");
        assert!(err.to_lowercase().contains("launch"), "{err}");
    }

    #[tokio::test]
    async fn run_server_start_on_healthy_engine_is_already_running() {
        // `start` against an already-healthy engine short-circuits as a
        // success ("engine already running"), never a boot attempt.
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let port = start_models_mock(vec!["test-model".into()]).await;
        let cfg = server_test_config(&state, port);
        let (line, ok) = run_server("start", &cfg, &state, false).await.unwrap();
        assert_eq!(line, "engine already running");
        assert!(ok);
    }

    #[tokio::test]
    async fn run_server_stop_unowned_engine_reports_not_owned() {
        // `stop` with no stop_command and no engine.pid record refuses to
        // guess: the honest "not owned" error (the canary port is dead here).
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let cfg = server_test_config(&state, 1);
        let err = run_server("stop", &cfg, &state, false).await.unwrap_err();
        assert!(err.contains("server: "), "{err}");
        assert!(
            err.contains("not owned") || err.contains("no stop_command"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn run_server_stop_with_failing_stop_command_surfaces_error() {
        // A configured stop_command that exits non-zero surfaces its
        // failure verbatim (prefixed `server: `), never a silent success.
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let mut cfg = server_test_config(&state, 1);
        if cfg!(windows) {
            cfg.stop_command = Some("cmd /c exit 7".into());
        } else {
            cfg.stop_command = Some("sh -c 'exit 7'".into());
        }
        let err = run_server("stop", &cfg, &state, false).await.unwrap_err();
        assert!(err.contains("server: "), "{err}");
        assert!(err.contains("7") || err.contains("exited"), "{err}");
    }

    #[tokio::test]
    async fn run_with_install_unknown_client_is_typed_error() {
        // The `install` dispatch shape: an unknown client fails fast with
        // the typed error (the arm itself only prints or exits).
        let err = run_install("nope", None).unwrap_err();
        assert!(err.contains("unknown client"), "{err}");
    }

    #[tokio::test]
    async fn run_with_stats_json_renders_empty_state() {
        // `stats --json` on an empty state dir renders the all-zero
        // projection as JSON. The state dir is pinned via the environment
        // (the stats arm reads `config::load()`).
        let (dir, _guard) = clean_tmp_dir();
        // Scoped so the std guard drops before any await point; the shared
        // lock still serializes every env-mutating test in the crate.
        {
            let _lock = SHARED_ENV_LOCK.lock().await;
            // SAFETY: the lock serializes env-mutating tests; no concurrent
            // thread reads the environment while the pin is held.
            let prev = std::env::var("CASTOR_STATE_DIR").ok();
            unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
            let res = run_with(Cli::parse_from(["castor", "stats", "--json", "--no-color"])).await;
            match prev {
                Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
                None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
            }
            assert!(res.is_ok(), "stats --json must run on empty state");
        }
    }

    #[tokio::test]
    async fn run_with_stats_since_filter_parses() {
        // `--since 24h` parses into a `since_ms` bound and still renders.
        let (dir, _guard) = clean_tmp_dir();
        // Scoped so the std guard drops before any await point; the shared
        // lock still serializes every env-mutating test in the crate.
        {
            let _lock = SHARED_ENV_LOCK.lock().await;
            // SAFETY: serialized env mutation, see the sibling test.
            let prev = std::env::var("CASTOR_STATE_DIR").ok();
            unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
            let res = run_with(Cli::parse_from([
                "castor",
                "stats",
                "--json",
                "--since",
                "24h",
                "--no-color",
            ]))
            .await;
            match prev {
                Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
                None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
            }
            assert!(res.is_ok(), "stats --since must run");
        }
    }

    #[tokio::test]
    async fn run_with_stats_since_invalid_is_typed_error() {
        // An unparseable `--since` duration is a typed error, not a panic.
        let (dir, _guard) = clean_tmp_dir();
        // Scoped so the std guard drops before any await point; the shared
        // lock still serializes every env-mutating test in the crate.
        {
            let _lock = SHARED_ENV_LOCK.lock().await;
            // SAFETY: serialized env mutation, see the sibling test.
            let prev = std::env::var("CASTOR_STATE_DIR").ok();
            unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
            let res = run_with(Cli::parse_from([
                "castor",
                "stats",
                "--since",
                "not-a-duration",
            ]))
            .await;
            match prev {
                Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
                None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
            }
            let err = res.unwrap_err().to_string();
            assert!(err.contains("--since"), "{err}");
        }
    }

    #[tokio::test]
    async fn run_with_status_server_singleton_lock_exits_cleanly() {
        // With the singleton lock already held, `status` prints one stderr
        // line and returns Ok(()): it never fights a live keeper.
        let (dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(dir.clone());
        state.ensure().unwrap();
        let holder = task::wait::StatusServer::new(&state);
        assert!(holder.try_acquire_lock(), "test must hold the lock first");

        let res = run_with(Cli::parse_from([
            "castor",
            "status",
            "--state-dir",
            dir.to_str().unwrap(),
            "--port",
            "0",
        ]))
        .await;
        holder.release_lock();
        assert!(res.is_ok(), "locked status must exit cleanly");
    }

    #[test]
    fn default_config_path_maps_clients_to_home_locations() {
        // The home-derived default paths for both known clients (the
        // override-based install tests never exercise this resolution).
        let claude = default_config_path("claude").unwrap();
        assert!(claude.ends_with(".claude.json"), "{}", claude.display());
        let anti = default_config_path("antigravity").unwrap();
        assert!(
            anti.ends_with(
                std::path::Path::new(".gemini")
                    .join("config")
                    .join("mcp_config.json")
            ),
            "{}",
            anti.display()
        );
    }

    #[test]
    fn merge_into_config_replaces_non_object_mcp_servers() {
        // A corrupt `mcpServers` value (not an object) is replaced with a
        // fresh object instead of failing the merge.
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");
        std::fs::write(&cfg, r#"{"mcpServers": "not-an-object", "other": 1}"#).unwrap();
        let out = run_install("antigravity", Some(&cfg)).unwrap();
        assert!(out.contains("mcp_config.json"), "{out}");
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg).unwrap()).unwrap();
        assert!(parsed["mcpServers"]["castor"]["command"].is_string());
        assert_eq!(parsed["other"], serde_json::json!(1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_into_config_tolerates_utf8_bom() {
        // A UTF-8 BOM (common on Windows-authored config files) is stripped
        // before parsing: the merge succeeds instead of failing to parse.
        let (dir, _guard) = install_tmp_dir();
        let cfg = dir.join("mcp_config.json");
        std::fs::write(&cfg, "\u{feff}{\"theme\": \"dark\"}").unwrap();
        let out = run_install("claude", Some(&cfg)).unwrap();
        assert!(out.contains("mcp_config.json"), "{out}");
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg).unwrap()).unwrap();
        assert_eq!(parsed["theme"], serde_json::json!("dark"));
        assert!(parsed["mcpServers"]["castor"]["command"].is_string());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn contracts_out_to_unwritable_path_is_typed_error() {
        // Writing the rendered contracts to a path inside a missing
        // directory fails with the typed `contracts:` prefix.
        let (dir, _guard) = install_tmp_dir();
        let missing = dir.join("no_such_dir").join("contracts.html");
        let err = run_contracts("all", "html", Some(missing.to_str().unwrap()), false).unwrap_err();
        assert!(err.contains("contracts: cannot write"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn run_with_stats_verify_passes_on_consistent_derivation() {
        // `stats --verify` re-derives cold and cached and compares: on an
        // empty state dir both derivations agree, so the verify prints OK.
        let (dir, _guard) = clean_tmp_dir();
        // Scoped so the std guard drops before any await point; the shared
        // lock still serializes every env-mutating test in the crate.
        {
            let _lock = SHARED_ENV_LOCK.lock().await;
            // SAFETY: the lock serializes env-mutating tests; no concurrent
            // thread reads the environment while the pin is held.
            let prev = std::env::var("CASTOR_STATE_DIR").ok();
            unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
            let res = run_with(Cli::parse_from(["castor", "stats", "--verify"])).await;
            match prev {
                Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
                None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
            }
            assert!(res.is_ok(), "stats --verify must pass on empty state");
        }
    }

    #[tokio::test]
    async fn run_with_stats_by_day_and_extremes_render() {
        // The `--by-day` and `--extremes` flags flow into the derivation
        // and still render the card (text mode, color disabled).
        let (dir, _guard) = clean_tmp_dir();
        // Scoped so the std guard drops before any await point; the shared
        // lock still serializes every env-mutating test in the crate.
        {
            let _lock = SHARED_ENV_LOCK.lock().await;
            // SAFETY: serialized env mutation, see the sibling test.
            let prev = std::env::var("CASTOR_STATE_DIR").ok();
            unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
            let res = run_with(Cli::parse_from([
                "castor",
                "stats",
                "--by-day",
                "--extremes",
                "--live-only",
                "--no-color",
            ]))
            .await;
            match prev {
                Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
                None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
            }
            assert!(res.is_ok(), "stats card must render: {res:?}");
        }
    }

    #[tokio::test]
    async fn run_with_wait_without_state_dir_uses_config_default() {
        // `wait` without `--state-dir` resolves the state dir from the
        // config (pinned here via the environment); a terminal task on
        // disk still resolves without any server contact.
        let (dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(dir.clone());
        state.ensure().unwrap();
        let now = crate::platform::now_epoch_ms();
        let rec = task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: "task_wait_default".into(),
            status: task::registry::TaskStatus::Completed,
            reason: Some("done".into()),
            output: None,
            prompt: "p".into(),
            cwd: ".".into(),
            session_id: "sess_wd".into(),
            parent_task_id: None,
            lineage: Vec::new(),
            depth: 0,
            role: None,
            pid: None,
            pid_scope: None,
            heartbeat: now,
            last_prompt_tokens: None,
            queue_reason: None,
            created_at: now,
            started_at: Some(now),
            ended_at: Some(now),
            #[cfg(feature = "mcp")]
            baseline: None,
            receipt: None,
        };
        std::fs::create_dir_all(state.tasks()).unwrap();
        std::fs::write(
            state.tasks().join("task_wait_default.json"),
            serde_json::to_string_pretty(&rec).unwrap(),
        )
        .unwrap();

        // Scoped so the std guard drops before any await point; the shared
        // lock still serializes every env-mutating test in the crate.
        {
            let _lock = SHARED_ENV_LOCK.lock().await;
            // SAFETY: serialized env mutation, see the sibling test.
            let prev = std::env::var("CASTOR_STATE_DIR").ok();
            unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
            let res = run_with(Cli::parse_from([
                "castor",
                "wait",
                "task_wait_default",
                "--timeout-s",
                "1",
            ]))
            .await;
            match prev {
                Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
                None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
            }
            assert!(
                res.is_ok(),
                "wait via config state dir must succeed: {res:?}"
            );
        }
    }

    #[cfg(feature = "mcp")]
    #[tokio::test(flavor = "current_thread")]
    async fn run_with_mcp_arm_is_wired_to_the_stdio_server() {
        // The `mcp` arm is wired to the stdio MCP server, but exercising
        // that arm in-process would call `rmcp::transport::stdio()`: on
        // POSIX that spawns an un-cancellable blocking `read(0, ...)` thread,
        // and dropping the future (e.g. under a timeout) leaves `Runtime::
        // drop` blocked forever on the `spawn_blocking` join handle — the
        // test hangs even on Linux/WSL2 CI. The end-to-end arm wiring is
        // covered out-of-process by `mcp::tests::default_subcommand_is_mcp_server`;
        // here we prove the dispatch contract deterministically:
        //   - `Cli::parse_from(["castor", "mcp"])` selects `Command::Mcp`;
        //   - an unset `command` falls back to the same arm
        //     (`run_with` does `cli.command.unwrap_or(Command::Mcp)`);
        //   - the stdio server itself completes an initialize handshake over
        //     an in-memory duplex pair, with the EOF path deterministic and
        //     process stdin never touched.
        let cli = Cli::parse_from(["castor", "mcp"]);
        assert!(
            matches!(cli.command, Some(Command::Mcp)),
            "`castor mcp` must dispatch to the MCP arm, got: {:?}",
            cli.command
        );
        assert!(
            Cli::parse_from(["castor"]).command.is_none(),
            "no subcommand must fall back to the MCP arm via unwrap_or"
        );

        // Exercise the server over a closed duplex pair: the client half is
        // dropped immediately, so the initialize handshake sees EOF and the
        // serve future terminates deterministically (no process stdin).
        use rmcp::transport::async_rw::AsyncRwTransport;
        let (client_half, server_half) = tokio::io::duplex(64);
        drop(client_half);
        let transport = AsyncRwTransport::<rmcp::RoleServer, _, _>::new_server(
            server_half,
            tokio::io::duplex(64).1,
        );
        let err = rmcp::serve_server(
            mcp::CastorMcpServer::new(mcp::DEFAULT_TOOL_PREFIX),
            transport,
        )
        .await
        .expect_err("a closed duplex half must fail the initialize handshake");
        assert!(
            matches!(
                err,
                rmcp::service::ServerInitializeError::ConnectionClosed(_)
            ),
            "closed duplex half must yield ConnectionClosed, got: {err:?}"
        );
    }

    #[tokio::test]
    async fn server_status_report_and_profiles_report() {
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let _ = state.ensure();
        let port = start_models_mock(vec!["test-model".into()]).await;
        let mut cfg = server_test_config(&state, port);
        cfg.max_concurrent_tasks = 8;
        cfg.profiles.insert(
            "alpha".into(),
            config::EngineProfileConfig {
                model: Some("alpha-model".into()),
                max_context: Some(65_536),
                max_slots: Some(4),
                description: Some("alpha".into()),
                ..Default::default()
            },
        );
        cfg.active_profile = Some("alpha".into());
        let report = server_status_report(&cfg, &state).await;
        assert!(report.healthy, "report: {report:?}");
        assert_eq!(report.model.as_deref(), Some("test-model"));
        assert_eq!(report.active_profile.as_deref(), Some("alpha"));
        assert_eq!(report.profiles, vec!["alpha".to_string()]);
        assert_eq!(report.max_concurrent_tasks, 8);
        // No health endpoint on the mock: slots fall back to the profile.
        assert_eq!(report.max_slots, Some(4));
        let rows = profiles_report(&cfg);
        assert_eq!(rows.len(), 1);
        assert!(rows[0].active);
        assert_eq!(rows[0].model.as_deref(), Some("alpha-model"));
        assert_eq!(rows[0].max_context, Some(65_536));
        assert_eq!(rows[0].max_slots, Some(4));
        let text = render_server_status_report(&report);
        assert!(text.contains("healthy: model test-model listed"), "{text}");
        assert!(text.contains("active_profile: alpha"), "{text}");
    }

    #[tokio::test]
    async fn run_server_restart_refuses_active_and_reports_unowned_boot() {
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let cfg = server_test_config(&state, 1);
        let registry = task::registry::TaskRegistry::new(&state);
        let id = registry.create("restart gate", "cwd", "sess_restart").await.unwrap();
        let _ = registry
            .update(&id, |t| t.status = task::registry::TaskStatus::Executing)
            .await;
        let err = run_server("restart", &cfg, &state, false).await.unwrap_err();
        assert!(err.contains("refusing to restart") && err.contains(&id), "{err}");
        // Forced: stop is tolerated as unowned, then boot fails honestly.
        let err = run_server("restart", &cfg, &state, true).await.unwrap_err();
        assert!(err.contains("server:") && err.to_lowercase().contains("launch"), "{err}");
    }

    #[tokio::test]
    async fn switch_profile_validates_and_refuses_active_tasks() {
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let _ = state.ensure();
        let mut cfg = server_test_config(&state, 1);
        cfg.profiles.insert("alpha".into(), config::EngineProfileConfig::default());
        let err = switch_profile_and_restart("ghost", &cfg, &state, false).await.unwrap_err();
        assert!(err.contains("no such profile"), "{err}");
        let registry = task::registry::TaskRegistry::new(&state);
        let id = registry.create("switch gate", "cwd", "sess_switch").await.unwrap();
        let _ = registry
            .update(&id, |t| t.status = task::registry::TaskStatus::Queued)
            .await;
        let err = switch_profile_and_restart("alpha", &cfg, &state, false).await.unwrap_err();
        assert!(err.contains("refusing") && err.contains(&id), "{err}");
    }

    #[tokio::test]
    async fn profile_set_then_remove_via_run_with() {
        let (dir, _guard) = clean_tmp_dir();
        let dir_s = dir.display().to_string();
        let res = run_with(Cli::parse_from([
            "castor", "server", "profile", "set", "alpha", "--model", "m1", "--max-slots", "3",
            "--description", "d", "--state-dir", &dir_s,
        ]))
        .await;
        assert!(res.is_ok(), "{res:?}");
        let loaded = load_for_state(&state::StateDir::new(dir.clone())).unwrap();
        assert_eq!(loaded.config.profiles["alpha"].model.as_deref(), Some("m1"));
        assert_eq!(loaded.config.profiles["alpha"].max_slots, Some(3));
        let res = run_with(Cli::parse_from([
            "castor", "server", "profile", "remove", "alpha", "--state-dir", &dir_s,
        ]))
        .await;
        assert!(res.is_ok(), "{res:?}");
        assert!(load_for_state(&state::StateDir::new(dir.clone()))
            .unwrap()
            .config
            .profiles
            .is_empty());
    }

    #[tokio::test]
    async fn concurrency_live_set_resets_aimd_and_rejects_zero() {
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let _ = state.ensure();
        // Pin the reload target to a dead engine port so the test never
        // probes a real engine on the default port.
        std::fs::write(
            state.root().join("config.json"),
            r#"{"ports":{"engine":1,"status":1}}"#,
        )
        .unwrap();
        let cfg = server_test_config(&state, 1);
        assert!(set_concurrency_live(0, &cfg, &state).await.is_err());
        let snap = set_concurrency_live(5, &cfg, &state).await.unwrap();
        assert_eq!(snap.config_cap, 5);
        // Unknown engine slots fail safe to a hard cap of 1.
        assert_eq!(snap.hard_cap, 1);
        assert_eq!(
            load_for_state(&state).unwrap().config.max_concurrent_tasks,
            5
        );
        let report = concurrency_report(&server_test_config(&state, 1), &state).await;
        assert!(render_concurrency_snapshot(&report).contains("max_concurrent_tasks: 1"));
    }

    #[tokio::test]
    async fn tasks_shared_functions_list_status_cancel_kill_and_cancel_all() {
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let _ = state.ensure();
        let registry = task::registry::TaskRegistry::new(&state);
        let a = registry.create("first", "cwd", "sess_tasks").await.unwrap();
        let b = registry.create("second", "cwd", "sess_tasks").await.unwrap();
        assert_eq!(task_list(&state, 10).await.len(), 2);
        assert_eq!(task_list(&state, 0).await.len(), 2, "limit clamps to >= 1 terminal");
        assert_eq!(task_status(&state, &a).await.unwrap().id, a);
        assert!(task_status(&state, "missing").await.is_err());
        let cancelled = task_cancel(&state, &a).await.unwrap();
        assert_eq!(cancelled.status, task::registry::TaskStatus::Cancelled);
        let killed = task_kill(&state, &b).await.unwrap();
        assert_eq!(killed.status, task::registry::TaskStatus::Cancelled);
        let c = registry.create("third", "cwd", "sess_tasks").await.unwrap();
        assert_eq!(task_cancel_all(&state).await.unwrap(), 1);
        assert_eq!(task_status(&state, &c).await.unwrap().status, task::registry::TaskStatus::Cancelled);
    }

    fn cli_git(dir: &std::path::Path, args: &[&str]) {
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .output()
            .expect("git available");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn init_cli_git_repo(dir: &std::path::Path) {
        cli_git(dir, &["init", "-q"]);
        cli_git(dir, &["config", "user.email", "t@t"]);
        cli_git(dir, &["config", "user.name", "t"]);
        std::fs::write(dir.join("base.txt"), "base\n").unwrap();
        cli_git(dir, &["add", "base.txt"]);
        cli_git(dir, &["commit", "-qm", "init"]);
    }

    fn mock_cli_tool_response(
        name: &str,
        arguments: &serde_json::Value,
        usage: Option<(u64, u64)>,
        stream: bool,
    ) -> axum::response::Response {
        mock_cli_tool_response_with_id("call_finish", name, arguments, usage, stream)
    }

    fn mock_cli_tool_response_with_id(
        id: &str,
        name: &str,
        arguments: &serde_json::Value,
        usage: Option<(u64, u64)>,
        stream: bool,
    ) -> axum::response::Response {
        use axum::response::IntoResponse;
        let arguments = arguments.to_string();
        if stream {
            use futures_util::{StreamExt, stream};
            let mut finish = serde_json::json!({
                "choices": [{"delta": {}, "finish_reason": "tool_calls"}]
            });
            if let Some((prompt, completion)) = usage {
                finish["usage"] = serde_json::json!({
                    "prompt_tokens": prompt,
                    "completion_tokens": completion
                });
            }
            let frames = [
                serde_json::json!({
                    "choices": [{
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": id,
                                "type": "function",
                                "function": {"name": name, "arguments": arguments}
                            }]
                        }
                    }]
                })
                .to_string(),
                finish.to_string(),
                "[DONE]".to_string(),
            ];
            let chunks: Vec<axum::body::Bytes> = frames
                .iter()
                .map(|f| axum::body::Bytes::from(format!("data: {f}\n\n")))
                .collect();
            axum::body::Body::from_stream(stream::iter(chunks).map(Ok::<_, std::io::Error>))
                .into_response()
        } else {
            let mut payload = serde_json::json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": id,
                            "type": "function",
                            "function": {"name": name, "arguments": arguments}
                        }]
                    },
                    "finish_reason": "tool_calls"
                }]
            });
            if let Some((prompt, completion)) = usage {
                payload["usage"] = serde_json::json!({
                    "prompt_tokens": prompt,
                    "completion_tokens": completion
                });
            }
            axum::Json(payload).into_response()
        }
    }

    fn mock_cli_chat_response(
        summary: &str,
        usage: Option<(u64, u64)>,
        stream: bool,
    ) -> axum::response::Response {
        mock_cli_tool_response("finish", &serde_json::json!({"summary": summary}), usage, stream)
    }

    /// Mock engine driving one delegation: the parent's first turn calls
    /// `delegate`, its post-tool turn finishes, and the child's turn (whose
    /// prompt carries the implementer role instruction) finishes after
    /// `child_delay_ms` so the CLI must actually wait for it.
    #[cfg(feature = "mcp")]
    async fn start_delegation_mock_engine(child_delay_ms: u64) -> String {
        use axum::routing::{get, post};
        let app = axum::Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "object": "list",
                        "data": [{"id": "test-model"}]
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move |axum::Json(body): axum::Json<serde_json::Value>| async move {
                    let raw = body.to_string();
                    let stream = body
                        .get("stream")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                    if raw.contains("Role: implementer") {
                        tokio::time::sleep(std::time::Duration::from_millis(child_delay_ms))
                            .await;
                        mock_cli_chat_response("child done", None, stream)
                    } else if raw.contains("task=task_") {
                        mock_cli_chat_response("parent done", None, stream)
                    } else {
                        mock_cli_tool_response(
                            "delegate",
                            &serde_json::json!({
                                "prompt": "CHILD_TASK_MARKER do the child work",
                                "role": "implementer"
                            }),
                            None,
                            stream,
                        )
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}/v1")
    }

    async fn start_edit_mock_engine(file: std::path::PathBuf, contents: &str) -> String {
        use axum::routing::{get, post};
        let contents = contents.to_string();
        let app = axum::Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "object": "list",
                        "data": [{"id": "test-model"}]
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move |axum::Json(body): axum::Json<serde_json::Value>| {
                    let file = file.clone();
                    let contents = contents.clone();
                    async move {
                        let _ = std::fs::write(&file, contents);
                        let stream = body
                            .get("stream")
                            .and_then(serde_json::Value::as_bool)
                            .unwrap_or(false);
                        mock_cli_chat_response("done", None, stream)
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}/v1")
    }

    /// Mock engine for the required-verification CLI flow: edits a source file,
    /// prematurely calls `finish` (deferred by the latch), runs the exact
    /// verification command via `bash`, then finishes.
    async fn start_test_command_mock_engine(
        test_command: &str,
    ) -> String {
        use axum::routing::{get, post};
        use std::sync::atomic::{AtomicUsize, Ordering};
        let command = test_command.to_string();
        let turn = std::sync::Arc::new(AtomicUsize::new(0));
        let app = axum::Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "object": "list",
                        "data": [{"id": "test-model"}]
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move |axum::Json(body): axum::Json<serde_json::Value>| {
                    let turn = turn.clone();
                    let command = command.clone();
                    async move {
                        let idx = turn.fetch_add(1, Ordering::SeqCst);
                        let stream = body
                            .get("stream")
                            .and_then(serde_json::Value::as_bool)
                            .unwrap_or(false);
                        match idx {
                            0 => mock_cli_tool_response_with_id(
                                "call_tc_edit",
                                "edit_file",
                                &serde_json::json!({
                                    "path": "src/lib.rs",
                                    "old_string": "pub fn value() -> i32 { 1 }",
                                    "new_string": "pub fn value() -> i32 { 2 }"
                                }),
                                None,
                                stream,
                            ),
                            1 => mock_cli_tool_response_with_id(
                                "call_tc_premature_finish",
                                "finish",
                                &serde_json::json!({"summary": "done before verification"}),
                                None,
                                stream,
                            ),
                            2 => mock_cli_tool_response_with_id(
                                "call_tc_bash",
                                "bash",
                                &serde_json::json!({"command": command}),
                                None,
                                stream,
                            ),
                            _ => mock_cli_tool_response_with_id(
                                "call_tc_finish",
                                "finish",
                                &serde_json::json!({"summary": "verified done"}),
                                None,
                                stream,
                            ),
                        }
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}/v1")
    }

    async fn start_parallel_cli_mock_engine(tasks: u64) -> String {
        use axum::routing::{get, post};
        let app = axum::Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "object": "list",
                        "data": [{"id": "test-model"}]
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move |axum::Json(body): axum::Json<serde_json::Value>| async move {
                    let raw = body.to_string();
                    let idx = (0..tasks)
                        .find(|i| raw.contains(&format!("CLI_TASK_MARKER_{i}_END")))
                        .unwrap_or(0);
                    let stream = body
                        .get("stream")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                    mock_cli_chat_response(
                        &format!("report {idx}"),
                        Some((100 + idx, 10 + idx)),
                        stream,
                    )
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}/v1")
    }

    #[tokio::test]
    #[cfg(feature = "mcp")]
    async fn capture_run_baseline_handles_git_nongit_and_missing_dirs() {
        let non_git = tempfile::tempdir().unwrap();
        assert_eq!(
            capture_run_baseline(non_git.path()).await,
            mcp::receipt::Baseline::default()
        );
        let missing = non_git.path().join("missing-dir");
        assert_eq!(
            capture_run_baseline(&missing).await,
            mcp::receipt::Baseline::default()
        );

        let repo = tempfile::tempdir().unwrap();
        init_cli_git_repo(repo.path());
        let baseline = capture_run_baseline(repo.path()).await;
        assert!(baseline.repo, "git repo must be detected");
        assert_eq!(baseline.untracked, Some(Vec::new()));

        std::fs::write(repo.path().join("new.txt"), "new\n").unwrap();
        let baseline = capture_run_baseline(repo.path()).await;
        assert!(baseline.repo);
        assert_eq!(baseline.untracked, Some(vec!["new.txt".to_string()]));
    }

    #[tokio::test]
    #[cfg(feature = "mcp")]
    async fn cli_run_json_receipt_includes_workspace_diff_after_edit() {
        use crate::config::ENV_LOCK;
        let _lock = ENV_LOCK.lock().await;
        let prev_state = std::env::var_os("CASTOR_STATE_DIR");
        let (state_dir, _guard) = clean_tmp_dir();
        state::StateDir::new(&state_dir).ensure().unwrap();

        let workspace = tempfile::tempdir().unwrap();
        init_cli_git_repo(workspace.path());
        let target = workspace.path().join("base.txt");
        let base_url = start_edit_mock_engine(target, "edited by mock engine\n").await;
        std::fs::write(
            state_dir.join("config.json"),
            serde_json::json!({
                "launch_command": null,
                "base_url": base_url,
                "model": "test-model",
                "dgi_enabled": false,
                "ports": {"engine": 0, "status": 0}
            })
            .to_string(),
        )
        .unwrap();

        // SAFETY: ENV_LOCK serializes every test that mutates CASTOR_STATE_DIR.
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &state_dir) };
        let args = RunArgs {
            prompt: Some("edit the file".into()),
            prompt_file: None,
            cwd: Some(workspace.path().to_string_lossy().into_owned()),
            model: Some("test-model".into()),
            base_url: None,
            api_key: None,
            no_dgi: true,
            reasoning_effort: None,
            test_command: None,
            timeout_secs: Some(60),
            sandbox: None,
            ephemeral: false,
            format: "json".into(),
        };
        let outcome = execute_headless_run(&args).await;
        // SAFETY: still under ENV_LOCK.
        unsafe {
            match prev_state {
                Some(v) => std::env::set_var("CASTOR_STATE_DIR", v),
                None => std::env::remove_var("CASTOR_STATE_DIR"),
            }
        }
        let outcome = outcome.expect("headless run must complete");
        assert_eq!(outcome.exit_code, 0, "{:?}", outcome.result);
        let summary = outcome.summary.expect("json summary");
        assert_eq!(summary["exit_code"], serde_json::json!(0), "{summary}");
        let output = summary["output"].as_str().expect("output string");
        assert!(output.contains("## Workspace Diff"), "{output}");
        assert!(output.contains("+edited by mock engine"), "{output}");

        let registry = task::registry::TaskRegistry::new(&state::StateDir::new(&state_dir));
        let rec = registry.get(&outcome.task_id).await.expect("task record");
        assert!(rec.receipt.is_some(), "receipt must be persisted");
        assert_eq!(rec.session_id, summary["session_id"].as_str().unwrap());
    }

    #[tokio::test]
    #[cfg(feature = "mcp")]
    async fn cli_run_build_spec_threads_test_command_and_rejects_contradiction() {
        use crate::config::ENV_LOCK;
        let _lock = ENV_LOCK.lock().await;
        let prev_state = std::env::var_os("CASTOR_STATE_DIR");
        let (state_dir, _guard) = clean_tmp_dir();
        state::StateDir::new(&state_dir).ensure().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let cwd = workspace.path().to_string_lossy().into_owned();

        // SAFETY: ENV_LOCK serializes every test that mutates CASTOR_STATE_DIR.
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &state_dir) };
        let contradictory = build_run_spec(&RunArgs {
            prompt: Some("Fix the bug. Do not run `echo verify-ok`.".into()),
            prompt_file: None,
            cwd: Some(cwd.clone()),
            model: None,
            base_url: None,
            api_key: None,
            no_dgi: true,
            reasoning_effort: None,
            test_command: Some("echo verify-ok".into()),
            timeout_secs: Some(60),
            sandbox: None,
            ephemeral: false,
            format: "json".into(),
        })
        .await;
        let ok = build_run_spec(&RunArgs {
            prompt: Some("Fix the bug".into()),
            prompt_file: None,
            cwd: Some(cwd),
            model: None,
            base_url: None,
            api_key: None,
            no_dgi: true,
            reasoning_effort: None,
            test_command: Some("echo verify-ok".into()),
            timeout_secs: Some(60),
            sandbox: None,
            ephemeral: false,
            format: "json".into(),
        })
        .await;
        // SAFETY: still under ENV_LOCK.
        unsafe {
            match prev_state {
                Some(v) => std::env::set_var("CASTOR_STATE_DIR", v),
                None => std::env::remove_var("CASTOR_STATE_DIR"),
            }
        }

        let err = contradictory.expect_err("contradictory prompt must be rejected");
        assert!(err.contains("prompt preflight"), "{err}");
        assert!(err.contains("contradicts"), "{err}");
        let (_, spec) = ok.expect("valid run spec");
        assert_eq!(spec.test_command.as_deref(), Some("echo verify-ok"));
    }

    #[tokio::test]
    #[cfg(feature = "mcp")]
    async fn cli_run_test_command_flows_through_latch_evidence_and_summary() {
        use crate::config::ENV_LOCK;
        let _lock = ENV_LOCK.lock().await;
        let prev_state = std::env::var_os("CASTOR_STATE_DIR");
        let (state_dir, _guard) = clean_tmp_dir();
        state::StateDir::new(&state_dir).ensure().unwrap();

        let workspace = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(workspace.path().join("src")).unwrap();
        std::fs::write(
            workspace.path().join("src").join("lib.rs"),
            "pub fn value() -> i32 { 1 }\n",
        )
        .unwrap();
        let test_command = "echo verify-ok";
        let base_url = start_test_command_mock_engine(test_command).await;
        std::fs::write(
            state_dir.join("config.json"),
            serde_json::json!({
                "launch_command": null,
                "base_url": base_url,
                "model": "test-model",
                "dgi_enabled": false,
                "ports": {"engine": 0, "status": 0}
            })
            .to_string(),
        )
        .unwrap();

        // SAFETY: ENV_LOCK serializes every test that mutates CASTOR_STATE_DIR.
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &state_dir) };
        let args = RunArgs {
            prompt: Some("update the value".into()),
            prompt_file: None,
            cwd: Some(workspace.path().to_string_lossy().into_owned()),
            model: Some("test-model".into()),
            base_url: None,
            api_key: None,
            no_dgi: true,
            reasoning_effort: None,
            test_command: Some(test_command.into()),
            timeout_secs: Some(60),
            sandbox: None,
            ephemeral: false,
            format: "json".into(),
        };
        let outcome = execute_headless_run(&args).await;
        // SAFETY: still under ENV_LOCK.
        unsafe {
            match prev_state {
                Some(v) => std::env::set_var("CASTOR_STATE_DIR", v),
                None => std::env::remove_var("CASTOR_STATE_DIR"),
            }
        }
        let outcome = outcome.expect("headless run must complete");
        assert_eq!(outcome.exit_code, 0, "{:?}", outcome.result);
        let summary = outcome.summary.expect("json summary");
        assert_eq!(summary["test_command"], serde_json::json!(test_command));
        assert_eq!(summary["test_summary"], serde_json::json!("passed"), "{summary}");
        assert_eq!(summary["verification"], serde_json::json!("verified"), "{summary}");
        assert_eq!(summary["edited_paths"], serde_json::json!(["src/lib.rs"]), "{summary}");
        let commands = summary["commands_run"]
            .as_array()
            .expect("commands_run array");
        assert!(
            commands
                .iter()
                .any(|c| c["command"] == serde_json::json!(test_command) && c["exit_code"] == 0),
            "{summary}"
        );

        let state = state::StateDir::new(&state_dir);
        let session_id = summary["session_id"].as_str().unwrap();
        let events = runner::events::EventLogger::new(&state, session_id).read_all();
        let session_start = events
            .iter()
            .find(|e| e["type"] == "session_start")
            .expect("session_start event");
        assert_eq!(session_start["test_command"], serde_json::json!(test_command));
        let deferred: Vec<_> = events
            .iter()
            .filter(|e| e["type"] == "finish_deferred")
            .collect();
        assert_eq!(deferred.len(), 1, "premature finish must be deferred once: {events:?}");
        assert_eq!(deferred[0]["reason"], serde_json::json!("unverified_code_edit"));
        let final_event = events
            .iter()
            .find(|e| e["type"] == "final")
            .expect("final event");
        assert_eq!(final_event["test_command"], serde_json::json!(test_command));
        assert_eq!(final_event["test_summary"], serde_json::json!("passed"));
        assert_eq!(final_event["verification"], serde_json::json!("verified"));

        let latch_path = state
            .sessions()
            .join(session_id)
            .join("verification_state.json");
        let latch: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&latch_path).unwrap()).unwrap();
        assert_eq!(latch["unverified_code_edit"], serde_json::json!(false));
        assert_eq!(latch["last_verification_failed"], serde_json::json!(false));
        assert_eq!(latch["advisory_sent"], serde_json::json!(true));

        let registry = task::registry::TaskRegistry::new(&state);
        let rec = registry.get(&outcome.task_id).await.expect("task record");
        assert_eq!(rec.evidence.test_command.as_deref(), Some(test_command));
        assert_eq!(rec.evidence.test_summary, "passed");
        assert_eq!(rec.evidence.outcome, "verified");
        assert_eq!(rec.evidence.edited_paths, vec!["src/lib.rs".to_string()]);
    }

    #[tokio::test]
    #[cfg(feature = "mcp")]
    async fn concurrent_cli_runs_get_distinct_sessions_and_per_task_telemetry() {
        use crate::config::ENV_LOCK;
        const TASKS: usize = 6;
        let _lock = ENV_LOCK.lock().await;
        let prev_state = std::env::var_os("CASTOR_STATE_DIR");
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(&state_dir);
        state.ensure().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let base_url = start_parallel_cli_mock_engine(TASKS as u64).await;
        std::fs::write(
            state_dir.join("config.json"),
            serde_json::json!({
                "launch_command": null,
                "base_url": base_url,
                "model": "test-model",
                "dgi_enabled": false,
                "max_concurrent_tasks": TASKS,
                "ports": {"engine": 0, "status": 0}
            })
            .to_string(),
        )
        .unwrap();

        // SAFETY: ENV_LOCK serializes every test that mutates CASTOR_STATE_DIR.
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &state_dir) };
        let handles: Vec<_> = (0..TASKS)
            .map(|i| {
                let cwd = workspace.path().to_string_lossy().into_owned();
                tokio::spawn(async move {
                    let args = RunArgs {
                        prompt: Some(format!("CLI_TASK_MARKER_{i}_END")),
                        prompt_file: None,
                        cwd: Some(cwd),
                        model: Some("test-model".into()),
                        base_url: None,
                        api_key: None,
                        no_dgi: true,
                        reasoning_effort: None,
                        test_command: None,
                        timeout_secs: Some(60),
                        sandbox: None,
                        ephemeral: false,
                        format: "json".into(),
                    };
                    (
                        i,
                        execute_headless_run(&args)
                            .await
                            .map_err(|e| e.to_string()),
                    )
                })
            })
            .collect();
        let mut outcomes = Vec::new();
        for handle in handles {
            outcomes.push(handle.await.expect("join"));
        }
        // SAFETY: still under ENV_LOCK.
        unsafe {
            match prev_state {
                Some(v) => std::env::set_var("CASTOR_STATE_DIR", v),
                None => std::env::remove_var("CASTOR_STATE_DIR"),
            }
        }

        let mut session_ids = std::collections::HashSet::new();
        let mut expected_prompt = 0u64;
        let mut expected_completion = 0u64;
        for (i, res) in outcomes {
            let outcome = res.expect("headless run");
            assert_eq!(outcome.exit_code, 0, "task {i}: {:?}", outcome.result);
            let summary = outcome.summary.expect("summary");
            let session_id = summary["session_id"]
                .as_str()
                .expect("session id")
                .to_string();
            assert!(
                session_ids.insert(session_id.clone()),
                "duplicate session id {session_id}"
            );
            assert_eq!(
                summary["prompt_tokens"],
                serde_json::json!(100 + i as u64),
                "task {i}: {summary}"
            );
            assert_eq!(
                summary["completion_tokens"],
                serde_json::json!(10 + i as u64),
                "task {i}: {summary}"
            );
            let output = summary["output"].as_str().expect("output");
            assert!(
                output.contains(&format!("report {i}")),
                "task {i}: {output}"
            );
            for other in 0..TASKS {
                if other != i {
                    assert!(
                        !output.contains(&format!("report {other}")),
                        "task {i} leaked task {other}: {output}"
                    );
                }
            }
            expected_prompt += 100 + i as u64;
            expected_completion += 10 + i as u64;
        }
        assert_eq!(session_ids.len(), TASKS);
        assert_eq!(
            std::fs::read_dir(state.sessions()).unwrap().count(),
            TASKS,
            "each concurrent CLI run needs its own session ledger"
        );
        let stats = telemetry::rollup::derive_stats(&state_dir, &Default::default());
        assert_eq!(stats.live_sessions, TASKS as u64);
        assert_eq!(stats.total_prompt_tokens, expected_prompt);
        assert_eq!(stats.total_completion_tokens, expected_completion);
    }

    #[tokio::test]
    #[cfg(feature = "mcp")]
    async fn cli_run_drains_delegated_child_before_exit_under_single_slot() {
        use crate::config::ENV_LOCK;
        let _lock = ENV_LOCK.lock().await;
        let prev_state = std::env::var_os("CASTOR_STATE_DIR");
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(&state_dir);
        state.ensure().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let base_url = start_delegation_mock_engine(250).await;
        std::fs::write(
            state_dir.join("config.json"),
            serde_json::json!({
                "launch_command": null,
                "base_url": base_url,
                "model": "test-model",
                "dgi_enabled": false,
                "max_concurrent_tasks": 1,
                "ports": {"engine": 0, "status": 0}
            })
            .to_string(),
        )
        .unwrap();

        // SAFETY: ENV_LOCK serializes every test that mutates CASTOR_STATE_DIR.
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &state_dir) };
        let args = RunArgs {
            prompt: Some("PARENT_TASK_MARKER delegate the child work".into()),
            prompt_file: None,
            cwd: Some(workspace.path().to_string_lossy().into_owned()),
            model: Some("test-model".into()),
            base_url: None,
            api_key: None,
            no_dgi: true,
            reasoning_effort: None,
            test_command: None,
            timeout_secs: Some(60),
            sandbox: None,
            ephemeral: false,
            format: "json".into(),
        };
        let outcome = execute_headless_run(&args).await;
        // SAFETY: still under ENV_LOCK.
        unsafe {
            match prev_state {
                Some(v) => std::env::set_var("CASTOR_STATE_DIR", v),
                None => std::env::remove_var("CASTOR_STATE_DIR"),
            }
        }
        let outcome = outcome.expect("headless run must complete");
        assert_eq!(outcome.exit_code, 0, "{:?}", outcome.result);
        assert!(
            outcome
                .result
                .as_ref()
                .is_ok_and(|text| text.contains("parent done")),
            "{:?}",
            outcome.result
        );

        // Read immediately with no sleep/yield: the child must already be
        // terminal with its final event before execute_headless_run returned.
        let registry = task::registry::TaskRegistry::new(&state);
        let records = registry.list().await;
        let parent = records
            .iter()
            .find(|r| r.id == outcome.task_id)
            .expect("parent record");
        assert_eq!(
            parent.status,
            task::registry::TaskStatus::Completed,
            "{parent:?}"
        );
        let child = records
            .iter()
            .find(|r| r.parent_task_id.as_deref() == Some(outcome.task_id.as_str()))
            .expect("delegated child record");
        assert_eq!(child.depth, 1);
        assert_eq!(
            child.status,
            task::registry::TaskStatus::Completed,
            "child must be terminal before CLI exit: {child:?}"
        );
        assert!(
            child
                .output
                .as_deref()
                .unwrap_or("")
                .contains("child done"),
            "child output: {:?}",
            child.output
        );
        let events = runner::events::EventLogger::new(&state, &child.session_id).read_all();
        let final_ev = events
            .iter()
            .rev()
            .find(|e| e["type"] == "final" && e["taskId"] == child.id)
            .expect("child final event must exist before CLI exit");
        assert_eq!(final_ev["status"], "completed");
        assert_eq!(final_ev["taskId"], child.id);
        let summary = outcome.summary.expect("json summary");
        assert_eq!(summary["exit_code"], serde_json::json!(0));
    }

    #[tokio::test]
    #[cfg(feature = "mcp")]
    async fn drain_waits_for_queued_multi_depth_descendants() {
        let (dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(&dir);
        state.ensure().unwrap();
        let registry = task::registry::TaskRegistry::new(&state);
        let root = registry
            .create("root", dir.to_str().unwrap(), "sess_root_drain")
            .await
            .unwrap();
        let child = registry
            .create_child(&root, "child", dir.to_str().unwrap(), None, None)
            .await
            .unwrap();
        let grandchild = registry
            .create_child(&child, "grandchild", dir.to_str().unwrap(), None, None)
            .await
            .unwrap();

        let bg = registry.clone();
        let child_bg = child.clone();
        let grandchild_bg = grandchild.clone();
        let releaser = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            bg.transition(
                &child_bg,
                task::registry::TaskStatus::Executing,
                None,
            )
            .await
            .unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            bg.transition(
                &grandchild_bg,
                task::registry::TaskStatus::Completed,
                None,
            )
            .await
            .unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            bg.transition(
                &child_bg,
                task::registry::TaskStatus::Completed,
                None,
            )
            .await
            .unwrap();
        });
        drain_run_descendants(&state, &root).await;
        releaser.await.unwrap();

        let descendants = registry.descendants_of(&root).await;
        assert_eq!(descendants.len(), 2, "{descendants:?}");
        assert!(
            descendants.iter().all(|r| r.status.is_terminal()),
            "{descendants:?}"
        );
        assert!(
            descendants
                .iter()
                .all(|r| has_final_event(&state, r)),
            "drain must ensure every descendant final event"
        );
    }

    #[tokio::test]
    #[cfg(feature = "mcp")]
    async fn cancel_lineage_closes_active_and_queued_descendants_with_final_events() {
        let (dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(&dir);
        state.ensure().unwrap();
        let registry = task::registry::TaskRegistry::new(&state);
        let root = registry
            .create("root", dir.to_str().unwrap(), "sess_root_cancel")
            .await
            .unwrap();
        registry
            .transition(&root, task::registry::TaskStatus::Completed, None)
            .await
            .unwrap();
        let child = registry
            .create_child(&root, "child", dir.to_str().unwrap(), None, None)
            .await
            .unwrap();
        registry
            .transition(&child, task::registry::TaskStatus::Executing, None)
            .await
            .unwrap();
        let grandchild = registry
            .create_child(&child, "grandchild", dir.to_str().unwrap(), None, None)
            .await
            .unwrap();

        cancel_run_lineage(&state, &root, "Interrupted by test").await;

        assert_eq!(
            registry.get(&root).await.unwrap().status,
            task::registry::TaskStatus::Completed,
            "an already-terminal root keeps its status"
        );
        for id in [&child, &grandchild] {
            let rec = registry.get(id).await.unwrap();
            assert_eq!(
                rec.status,
                task::registry::TaskStatus::Cancelled,
                "{rec:?}"
            );
            assert_eq!(rec.reason.as_deref(), Some("Interrupted by test"));
            let events = runner::events::EventLogger::new(&state, &rec.session_id).read_all();
            let final_ev = events
                .iter()
                .rev()
                .find(|e| e["type"] == "final" && e["taskId"] == rec.id)
                .expect("cancelled descendant must carry a final event");
            assert_eq!(final_ev["status"], "cancelled");
        }
    }

    #[tokio::test]
    async fn doctor_report_on_empty_state_is_honest() {
        let (state_dir, _guard) = clean_tmp_dir();
        let state = state::StateDir::new(state_dir);
        let _ = state.ensure();
        let cfg = server_test_config(&state, 1);
        let report = doctor_report(&cfg, &state).await;
        assert_eq!(report.version, crate::CASTOR_VERSION);
        assert!(report.binary_path.is_some());
        assert!(report.config_valid);
        assert!(!report.engine_healthy, "nothing listens on the engine port");
        assert_eq!(report.status_port, 0);
        assert!(report.checks.iter().any(|c| c.name == "engine"));
        assert!(report.checks.iter().any(|c| c.name == "status_server"));
        assert!(report.checks.iter().any(|c| c.name == "slot_locks"));
        assert!(report.checks.iter().any(|c| c.name == "session_locks"));
        assert!(report.checks.iter().any(|c| c.name == "binary"));
        let text = render_doctor_report(&report);
        assert!(text.contains("engine:"), "{text}");
        assert!(text.contains("version:"), "{text}");
    }
}
