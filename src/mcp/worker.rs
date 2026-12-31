//! In-process background worker for Castor coworker tasks.
//!
//! Dispatched jobs run as in-process tokio tasks inside the MCP server
//! (spawned by `crate::mcp::handle_coworker`); the process-local registry
//! below maps each live task id to its [`tokio::task::AbortHandle`] so
//! cancel paths can abort a job by id.
//!
//! **Prompt composition (KV prefix stability).** The system prompt is a pure
//! function of the *workspace* (static persona + `[Workspace]` root + the
//! deterministic `[Workspace Skeleton]` + the active-skills index) and is
//! **byte-identical across every prompt and every resumed session** in the same
//! workspace — that is the warm KV prefix that makes resumed continuations
//! cache-hit from token 0. The only variable context (the CPG/PPR
//! retrieved-code block) is built separately and attached to the **user
//! message**, never the system prompt, so a new prompt never perturbs the
//! cached prefix.
//!
//! The worker:
//! 1. Takes a [`JobSpec`] directly (no intermediate serialization).
//! 2. Acquires a [`SessionLease`] and then an execution slot from the FIFO
//!    [`TaskGate`] (sized to the live AIMD `cwnd`), recording `queue_reason`
//!    while waiting — before any DGI or engine-canary probe.
//! 3. Runs the DGI gatekeeper classification; a rejected dispatch fails
//!    fast with the slot released.
//! 4. Transitions the task status to `Executing` in [`TaskRegistry`] and records its PID.
//! 5. Sets up the session [`EventLogger`], indexes relevant skills, and prepares [`CompositeExecutor`].
//! 6. Drives [`crate::runner::run_session`].
//! 7. Mirrors terminal status (`Completed` or `Failed`) to [`TaskRegistry`].
//! 8. Releases the slot (RAII `SlotGuard`) on every exit path.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use serde_json::json;

use crate::config::Config;
use crate::engine::EngineClient;
use crate::runner::events::EventLogger;
use crate::runner::{self, ChatEngine};
use crate::skills;
use crate::state::StateDir;
use crate::task::registry::{TaskRegistry, TaskStatus};
use crate::task::semaphore::{
    GateError, QUEUE_REASON_AIMD_KV_PRESSURE, QUEUE_REASON_SESSION_LEASE, QUEUE_REASON_SLOT_CAP,
    SlotGuard, TaskGate, aimd_on_clean_completion, read_aimd,
};
use crate::task::session_lease::{
    SessionLease, SessionLeaseError, acquire_session_lease,
};
use crate::tools::CompositeExecutor;
use crate::tools::extensions::ExtensionBridge;

use super::receipt;

/// A dispatched job specification, consumed directly by the in-process
/// worker task (no serialization round-trip).
#[derive(Debug, Clone, Default)]
pub struct JobSpec {
    pub task_id: String,
    pub prompt: String,
    pub cwd: String,
    pub session_id: String,
    pub reasoning_effort: Option<String>,
    pub extensions: Option<Vec<String>>,
    pub skills: Option<Vec<String>>,
    pub test_command: Option<String>,
    pub timeout_ms: Option<u64>,
    /// In-memory-only config overrides applied on top of the loaded config
    /// for this dispatch (never written back to user config). `None` fields
    /// keep the loaded value.
    pub overrides: ConfigOverrides,
}

/// In-memory config overrides for a single dispatch.
#[derive(Debug, Clone, Default)]
pub struct ConfigOverrides {
    pub model: Option<String>,
    pub base_url: Option<String>,
    pub api_key: Option<String>,
    pub dgi_enabled: Option<bool>,
    pub sandbox_level: Option<crate::config::SandboxLevel>,
    /// Per-dispatch `reasoning_effort` tier; `None` keeps the configured
    /// session tier (default `high`).
    pub reasoning_effort: Option<String>,
}

impl ConfigOverrides {
    /// Apply every set override onto `config` in place.
    pub fn apply(&self, config: &mut Config) {
        if let Some(m) = &self.model {
            config.model = Some(m.clone());
        }
        if let Some(b) = &self.base_url {
            config.base_url = Some(b.clone());
        }
        if let Some(k) = &self.api_key {
            config.api_key = Some(k.clone());
        }
        if let Some(d) = self.dgi_enabled {
            config.dgi_enabled = d;
        }
        if let Some(s) = self.sandbox_level {
            config.sandbox_level = s;
        }
        if let Some(e) = &self.reasoning_effort {
            config.reasoning_effort = e.clone();
        }
    }
}

/// Per-phase boot timings recorded in the session ledger's `dispatch_boot`
/// event. Each phase is measured independently and the fields sum to
/// `total_boot_ms` (job start to session start).
#[derive(Debug, Default, serde::Serialize)]
pub struct BootTimings {
    /// Engine canary/readiness gate (`ensure_running`), excluding slot wait.
    pub canary_ms: u64,
    /// Wedge-heal round (stop + boot + re-verify); zero when no heal ran.
    pub heal_ms: u64,
    /// DGI gatekeeper probe + verdict.
    pub dgi_ms: u64,
    /// Workspace/skills/system-prompt construction plus user-turn augmentation.
    pub cpg_ms: u64,
    /// Waiting on the FIFO execution-slot gate.
    pub slot_wait_ms: u64,
    /// Sum of all recorded boot phases.
    pub total_boot_ms: u64,
}

impl BootTimings {
    /// Recompute `total_boot_ms` as the exact sum of the independent phases.
    fn recompute_total(&mut self) {
        self.total_boot_ms = self
            .canary_ms
            .saturating_add(self.heal_ms)
            .saturating_add(self.dgi_ms)
            .saturating_add(self.cpg_ms)
            .saturating_add(self.slot_wait_ms);
    }
}

fn now_epoch_ms() -> u64 {
    crate::platform::now_epoch_ms()
}

/// The one process-wide lock serializing every `CASTOR_STATE_DIR` env pin in
/// the test suite: the worker tests below AND the `mcp`/`cli`/`config`
/// env-mutating tests all take THIS mutex (via `config::ENV_LOCK`), so a
/// worker-test pin can never flip the state dir out from under a concurrently
/// running `handle_task` test (or vice versa).
#[cfg(test)]
fn state_dir_env_lock() -> &'static tokio::sync::Mutex<()> {
    &crate::config::ENV_LOCK
}

/// Process-local registry of the in-flight in-process worker tasks, keyed by
/// task id. Cancel paths abort a live worker through this map; every entry
/// is removed when its task finishes.
fn worker_registry() -> &'static Mutex<HashMap<String, tokio::task::AbortHandle>> {
    static REGISTRY: OnceLock<Mutex<HashMap<String, tokio::task::AbortHandle>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Register the abort handle of the currently running worker task under its
/// task id. Call as the first statement of an in-process worker task so
/// cancel paths can abort it by id.
pub fn register_in_process_worker(task_id: &str, handle: tokio::task::AbortHandle) {
    if let Ok(mut map) = worker_registry().lock() {
        map.insert(task_id.to_string(), handle);
    }
}

/// Abort a worker task by id (no-op when no such task is in flight).
pub fn abort_in_process_worker(task_id: &str) {
    let handle = worker_registry()
        .lock()
        .ok()
        .and_then(|mut map| map.remove(task_id));
    if let Some(handle) = handle {
        handle.abort();
    }
}

/// Abort every in-flight worker task and clear the registry (cancel-all
/// paths).
pub fn abort_all_in_process_workers() {
    if let Ok(mut map) = worker_registry().lock() {
        for (_, handle) in map.drain() {
            handle.abort();
        }
    }
}

/// Drop a registry entry without aborting (used when a worker task finishes
/// on its own, so its abort handle never lingers).
pub fn remove_in_process_worker(task_id: &str) {
    if let Ok(mut map) = worker_registry().lock() {
        map.remove(task_id);
    }
}

/// Resolve the wall-clock deadline for a job: `spec.timeout_ms` when set
/// (the caller has already clamped it into safe bounds), else `None` (no
/// ceiling). Pure so the deadline arithmetic is unit-testable.
pub fn resolve_deadline(spec: &JobSpec) -> Option<std::time::Duration> {
    spec.timeout_ms
        .filter(|ms| *ms > 0)
        .map(std::time::Duration::from_millis)
}

/// A held session lease + execution-slot guard acquired before any DGI or
/// engine-canary probe, so queued workers never stampede the engine.
pub struct AcquiredSlot {
    pub lease: SessionLease,
    pub guard: SlotGuard,
    pub gate: TaskGate,
    pub slot_wait_ms: u64,
    /// Keeps the session lease fresh on the worker heartbeat cadence from
    /// acquisition until the slot/lease are dropped.
    lease_refresh: LeaseRefreshGuard,
}

/// Queue reason for a gate wait: AIMD pressure when the live `cwnd` is
/// below the configured cap, otherwise the plain slot cap.
pub fn queue_reason_for_wait(cap: usize, cwnd: usize, active: usize) -> Option<&'static str> {
    if active < cwnd {
        None
    } else if cwnd < cap.max(1) {
        Some(QUEUE_REASON_AIMD_KV_PRESSURE)
    } else {
        Some(QUEUE_REASON_SLOT_CAP)
    }
}

/// Acquire the per-session lease, then a FIFO gate slot sized to the live
/// AIMD `cwnd`, recording `queue_reason` on the task record while waiting.
/// Cancel-aware on both waits: a terminal record aborts without holding.
pub async fn acquire_slot(
    state: &StateDir,
    spec: &JobSpec,
    cap: usize,
) -> Result<AcquiredSlot, String> {
    let registry = TaskRegistry::new(state);
    let cancel = {
        let state = state.clone();
        let task_id = spec.task_id.clone();
        move || {
            std::fs::read_to_string(state.tasks().join(format!("{task_id}.json")))
                .ok()
                .and_then(|raw| serde_json::from_str::<crate::task::registry::TaskRecord>(&raw).ok())
                .is_some_and(|rec| rec.status.is_terminal())
        }
    };
    let lease = match SessionLease::try_acquire(state, &spec.session_id) {
        Ok(Some(lease)) => lease,
        Ok(None) => {
            let _ = registry
                .update(&spec.task_id, |r| {
                    r.queue_reason = Some(QUEUE_REASON_SESSION_LEASE.to_string());
                })
                .await;
            match acquire_session_lease(state, &spec.session_id, Some(&cancel)).await {
                Ok(lease) => lease,
                Err(SessionLeaseError::Cancelled) => {
                    return Err(format!(
                        "Task '{}' was cancelled while waiting for the session lease.",
                        spec.task_id
                    ));
                }
                Err(e) => return Err(format!("session lease for '{}': {e}", spec.session_id)),
            }
        }
        Err(e) => return Err(format!("session lease for '{}': {e}", spec.session_id)),
    };
    let lease_refresh =
        LeaseRefreshGuard::spawn(state.clone(), lease.lock_name().to_string());
    let cap = cap.max(1);
    let cwnd = read_aimd(state, cap).cwnd.max(1);
    let (_, active) = crate::task::registry::scan_active_kv(state);
    if let Some(reason) = queue_reason_for_wait(cap, cwnd, active) {
        let _ = registry
            .update(&spec.task_id, |r| r.queue_reason = Some(reason.to_string()))
            .await;
    }
    // Live-AIMD gate: `cwnd` is only the admission snapshot for the
    // queue-reason stamp above. The gate re-reads the persisted `cwnd`
    // on each wait, so a `set_concurrency` raise wakes this worker and
    // admits it on a newly opened slot instead of leaving it queued
    // until a holder releases slot 0.
    let gate = TaskGate::new_live_aimd(state, cwnd);
    let slot_start = std::time::Instant::now();
    let guard = match gate.acquire(&spec.task_id).await {
        Ok(guard) => guard,
        Err(GateError::TaskTerminal { task_id }) => {
            return Err(format!(
                "Task '{task_id}' was cancelled while waiting for an execution slot."
            ));
        }
    };
    Ok(AcquiredSlot {
        lease,
        guard,
        gate,
        slot_wait_ms: slot_start.elapsed().as_millis() as u64,
        lease_refresh,
    })
}

/// Probe the repository containing `cwd`'s HEAD commit and dirty state
/// without blocking worker launch. `cwd` is the dispatch's explicit working
/// directory and may be a nested subdirectory of a git repo: containment is
/// checked with `rev-parse --is-inside-work-tree` (not a `.git` marker on
/// `cwd` itself), and the dirty check is scoped with `-- .` so changes in
/// unrelated sibling directories do not mark a clean subdir dirty. Returns
/// `(None, None)` when `cwd` is not inside a work tree, or runs
/// `rev-parse HEAD` and `status --porcelain --untracked-files=no -- .`
/// concurrently with a 1500 ms wall-clock budget.
pub async fn probe_git_provenance(cwd: &std::path::Path) -> (Option<String>, Option<bool>) {
    let inside = tokio::process::Command::new("git")
        .arg("-C")
        .arg(cwd)
        .args(["rev-parse", "--is-inside-work-tree"])
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true)
        .output()
        .await;
    match inside {
        Ok(out)
            if out.status.success() && String::from_utf8_lossy(&out.stdout).trim() == "true" => {}
        _ => return (None, None),
    }

    let head_fut = async {
        tokio::process::Command::new("git")
            .arg("-C")
            .arg(cwd)
            .args(["rev-parse", "HEAD"])
            .stdin(std::process::Stdio::null())
            .kill_on_drop(true)
            .output()
            .await
    };
    let status_fut = async {
        tokio::process::Command::new("git")
            .arg("-C")
            .arg(cwd)
            .args(["status", "--porcelain", "--untracked-files=no", "--", "."])
            .stdin(std::process::Stdio::null())
            .kill_on_drop(true)
            .output()
            .await
    };

    let Ok((head_res, status_res)) =
        tokio::time::timeout(std::time::Duration::from_millis(1500), async {
            tokio::join!(head_fut, status_fut)
        })
        .await
    else {
        return (None, None);
    };

    let base_commit = match head_res {
        Ok(out) if out.status.success() => {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if s.is_empty() { None } else { Some(s) }
        }
        _ => None,
    };
    let git_dirty = match status_res {
        Ok(out) if out.status.success() => {
            Some(!String::from_utf8_lossy(&out.stdout).trim().is_empty())
        }
        _ => None,
    };

    (base_commit, git_dirty)
}

/// Build the worker system prompt in strict low-churn → high-churn KV prefix
/// order so the Turn-1 prefix is byte-for-byte stable across sessions in the
/// same workspace:
///   (a) Static persona, invariants, and tool-routing hierarchy (most stable)
///   (b) `[Workspace]` root, then the deterministic `[Workspace Skeleton]`
///   (c) The active-skills index (highest churn — skills can vary per dispatch)
///
/// **Byte-identical, workspace-deterministic.** This is a pure function of the
/// workspace's stable shape and the build — *not* of the dispatch prompt or any
/// per-run context. The CPG/PPR retrieved-code block is **deliberately excluded
/// here**; it attaches to the user message (see
/// [`build_user_turn_augmentation`]) so the system prompt stays a 100%
/// deterministic warm KV prefix that resumed sessions reuse byte-for-byte.
///
/// Thin delegation to the canonical contract builder in
/// [`crate::contracts::local`], the single source of truth for the worker
/// system-prompt bytes; the Local-facing registry entry
/// `local.worker-system-prompt` describes exactly these bytes.
pub fn build_worker_system_prompt(
    workspace_root: &std::path::Path,
    skeleton_enabled: bool,
    skeleton: &str,
    skills_index: &str,
) -> String {
    crate::contracts::local::build_system_prompt(
        workspace_root,
        skeleton_enabled,
        skeleton,
        skills_index,
    )
}

/// Build the **variable** Turn-1 augmentation block attached to the **user
/// message** (never the system prompt), keeping the system prompt a stable
/// KV prefix (see [`build_worker_system_prompt`]).
///
/// The block contains the CPG/PPR retrieved-code context — prompt-specific, so
/// it must never land in the system prompt. It is computed only when the
/// workspace-skeleton prefix is enabled; `build_prompt_retrieved_context`
/// yields an empty string when the `ast` feature is disabled, so this is a
/// single call path regardless of feature configuration.
///
/// Returns an empty string when there is neither CPG context nor a
/// verification command, in which case the caller uses the raw dispatch
/// prompt untouched (preserving the fresh `[system, user]` byte shape for
/// zero-invalidation retries).
///
/// The DGI gatekeeper is strictly binary ADMIT/REJECT and never injects any
/// text into the worker prompt: a rejected dispatch fails fast before the
/// session starts, and an admitted dispatch proceeds with the raw prompt.
///
/// `test_command` (when present) is appended as an explicit required
/// verification contract block — **always on the user turn, never the system
/// prompt**, so the byte-identical warm KV prefix invariant holds.
pub async fn build_user_turn_augmentation(
    workspace_root: &std::path::Path,
    skeleton_enabled: bool,
    prompt: &str,
    test_command: Option<&str>,
    cpg_cache_enabled: bool,
) -> String {
    let mut aug = String::new();

    // CPG/PPR retrieved-code context (prompt-specific). The tree-sitter graph
    // build + PPR walk is CPU-bound synchronous work, so it runs on the
    // blocking pool (`spawn_blocking`) to keep the Tokio reactor threads free.
    if skeleton_enabled {
        let workspace_root = workspace_root.to_path_buf();
        let prompt = prompt.to_string();
        let ctx = tokio::task::spawn_blocking(move || {
            runner::skeleton::build_prompt_retrieved_context(
                &workspace_root,
                &prompt,
                cpg_cache_enabled,
            )
        })
        .await
        .unwrap_or_default();
        if !ctx.is_empty() {
            aug.push_str(&ctx);
        }
    }

    // The dispatch-supplied verification command: an explicit required
    // verification contract on the *user* turn (user-specific, so it must
    // never perturb the system-prompt KV prefix).
    if let Some(cmd) = test_command.map(str::trim).filter(|c| !c.is_empty()) {
        if !aug.is_empty() {
            aug.push('\n');
        }
        aug.push_str(&format!(
            "[Required Verification Command]\nBefore concluding, you MUST run this exact \
             verification command via `bash` and confirm clean output: `{cmd}`\n"
        ));
    }

    aug
}

/// Cadence of the worker heartbeat refresh. The boot reaper reaps an
/// `executing` task whose pid it cannot probe once the heartbeat is 60 s old,
/// so a long turn (or a cross-OS reader that cannot probe the pid at all) must
/// never see a gap anywhere near that.
const HEARTBEAT_MS: u64 = 15_000;

/// Refreshes the task heartbeat until the run ends; aborts on drop so a
/// finished run never keeps writing to a terminal record.
struct HeartbeatGuard(tokio::task::JoinHandle<()>);

impl HeartbeatGuard {
    fn spawn(registry: TaskRegistry, task_id: String) -> Self {
        Self(tokio::spawn(async move {
            let mut ticker = tokio::time::interval(std::time::Duration::from_millis(HEARTBEAT_MS));
            ticker.tick().await; // the immediate first tick is already stamped by the caller
            loop {
                ticker.tick().await;
                let _ = registry
                    .update(&task_id, |r| r.heartbeat = crate::platform::now_epoch_ms())
                    .await;
            }
        }))
    }
}

impl Drop for HeartbeatGuard {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Refreshes the session lease TTL on the worker heartbeat cadence until the
/// run ends; aborts on drop so a finished run releases its lease cleanly.
struct LeaseRefreshGuard(tokio::task::JoinHandle<()>);

impl LeaseRefreshGuard {
    fn spawn(state: StateDir, lock_name: String) -> Self {
        Self::spawn_with(
            state,
            lock_name,
            HEARTBEAT_MS,
            crate::task::session_lease::SESSION_LEASE_TTL_MS,
        )
    }

    fn spawn_with(state: StateDir, lock_name: String, interval_ms: u64, ttl_ms: u64) -> Self {
        Self(tokio::spawn(async move {
            let locks = crate::state::Locks::from_state(&state);
            let mut ticker =
                tokio::time::interval(std::time::Duration::from_millis(interval_ms.max(1)));
            ticker.tick().await; // the lease was just acquired
            loop {
                ticker.tick().await;
                let _ = locks.refresh(&lock_name, ttl_ms);
            }
        }))
    }
}

impl Drop for LeaseRefreshGuard {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Marks the task record terminal exactly once: the first `write` arms the
/// record as terminal, and a drop that still sees the record non-terminal
/// (a panic or an early return past every explicit transition) fails the
/// record with a clean message instead of leaving it stuck in `executing`
/// forever. The registry write happens in a spawned best-effort task because
/// `Drop` cannot await.
struct TerminalTransitionGuard {
    registry: TaskRegistry,
    task_id: String,
    armed: bool,
}

impl TerminalTransitionGuard {
    fn new(registry: TaskRegistry, task_id: String) -> Self {
        Self {
            registry,
            task_id,
            armed: false,
        }
    }

    /// Record a terminal transition and mark the guard disarmed.
    fn write(&mut self) {
        self.armed = true;
    }
}

impl Drop for TerminalTransitionGuard {
    fn drop(&mut self) {
        if self.armed {
            return;
        }
        let registry = self.registry.clone();
        let task_id = self.task_id.clone();
        tokio::spawn(async move {
            let Some(rec) = registry.get(&task_id).await else {
                return;
            };
            if rec.status.is_terminal() {
                return;
            }
            let logger = EventLogger::new(registry.state_dir(), &rec.session_id);
            fail_task_with_final_event(
                &registry,
                &logger,
                &task_id,
                "Worker aborted before completing the task.",
            )
            .await;
        });
    }
}

/// Build a `final` ledger event carrying the dispatching task id.
fn final_event(task_id: &str, status: &str, reason: &str) -> serde_json::Value {
    crate::runner::events::final_event(task_id, status, reason)
}

/// Whether `logger`'s ledger already carries a `final` event for `task_id`
/// (e.g. the MCP cancel handler's tombstone, appended before the worker
/// observed the terminal record). Full scan of the whole ledger, not just
/// the last event: a `final` buried under a later event (e.g. a reused
/// session's `session_start`) still counts. Shared with
/// `crate::mcp::append_cancelled_tombstone` so every caller agrees on
/// whether a task already has its one `final`. Callers that would
/// otherwise append a second `final` for the same task must check this
/// first: a terminal ledger must carry exactly one `final` per task.
pub(crate) fn ledger_has_final_for_task(logger: &EventLogger, task_id: &str) -> bool {
    logger
        .read_all()
        .into_iter()
        .any(|e| {
            e.get("type").and_then(|t| t.as_str()) == Some("final")
                && e.get("taskId").and_then(|t| t.as_str()) == Some(task_id)
        })
}

/// Transition a non-terminal task to `failed` and append a `taskId`-bearing
/// `final` event recording the resulting status. The `final` event is
/// appended only when the transition succeeds: when the record is already
/// terminal (for example cancelled while queued, or a racing failure path
/// already failed it), the terminal status and reason are preserved and no
/// duplicate `final` event is appended. Other transition errors (not
/// found / io) likewise append nothing.
pub(crate) async fn fail_task_with_final_event(
    registry: &TaskRegistry,
    logger: &EventLogger,
    task_id: &str,
    reason: &str,
) {
    let Ok(rec) = registry
        .transition(task_id, TaskStatus::Failed, Some(reason.to_string()))
        .await
    else {
        return;
    };
    let _ = logger.append(final_event(task_id, &rec.status.to_string(), reason));
}

/// Close the ledger of an already-terminal task with exactly one `final`
/// when none exists yet. `fail_task_with_final_event` deliberately emits
/// nothing when the transition fails because the record is already
/// terminal (its own unit test pins that), which would leave a
/// queued-then-cancelled task with 0 finals when the tombstone step
/// never ran. This helper only fills that gap: it appends one `final`
/// carrying the record's preserved terminal status, and only when the
/// full-scan ledger check finds no `final` for the task. Non-terminal
/// or missing records are left to `fail_task_with_final_event`.
async fn ensure_terminal_final_if_missing(
    registry: &TaskRegistry,
    logger: &EventLogger,
    task_id: &str,
    reason: &str,
) {
    if ledger_has_final_for_task(logger, task_id) {
        return;
    }
    let Some(rec) = registry.get(task_id).await else {
        return;
    };
    if !rec.status.is_terminal() {
        return;
    }
    let _ = logger.append(final_event(task_id, &rec.status.to_string(), reason));
}

/// Best-effort refresh of `<state>/telemetry/stats.json` after a terminal
/// transition or cancellation so telemetry stays current.
pub(crate) async fn refresh_telemetry_stats(state: &StateDir) {
    let stats_root = state.root().to_path_buf();
    let _ = tokio::task::spawn_blocking(move || {
        crate::telemetry::rollup::derive_stats(&stats_root, &Default::default())
    })
    .await;
}

/// Execute a job specification as an in-process worker task. The caller must
/// have registered this task's abort handle under its task id
/// (`register_in_process_worker`) BEFORE spawning, so cancel paths can abort
/// it by id from the moment it is in flight. The returned string is the
/// worker's final text with the Ground-Truth Receipt (workspace diff +
/// executed-command ledger) appended for completed tasks.
pub async fn run_job_spec(spec: JobSpec) -> Result<String, String> {
    run_job(&spec, &receipt::Baseline::default()).await
}

/// Spawn a [`JobSpec`] as an in-process worker task. The task's own abort
/// handle is registered under its task id synchronously — before this function
/// returns — so a cancel racing the spawn aborts the task, and the entry is
/// removed by a guard even when the task is aborted mid-flight. The
/// completion value carries the Ground-Truth Receipt.
pub fn spawn_in_process_worker(
    spec: JobSpec,
    baseline: receipt::Baseline,
) -> tokio::task::JoinHandle<Result<String, String>> {
    let task_id = spec.task_id.clone();
    let guard_id = task_id.clone();
    // `spawn` is synchronous: the handle exists before this function returns,
    // so the registry entry is live before any caller can cancel.
    let handle = tokio::spawn(async move {
        struct RemoveOnDrop {
            task_id: String,
        }
        impl Drop for RemoveOnDrop {
            fn drop(&mut self) {
                remove_in_process_worker(&self.task_id);
            }
        }
        let _registry_entry = RemoveOnDrop { task_id: guard_id };
        run_job(&spec, &baseline).await
    });
    register_in_process_worker(&task_id, handle.abort_handle());
    handle
}

/// Base backoff (ms) before retrying a transient engine readiness failure
/// during auto-boot. The schedule doubles per retry, capped at
/// [`AUTO_BOOT_RETRY_MAX_DELAY_MS`].
const AUTO_BOOT_RETRY_BASE_DELAY_MS: u64 = 250;
/// Upper bound (ms) on any single auto-boot retry delay.
const AUTO_BOOT_RETRY_MAX_DELAY_MS: u64 = 1_000;
/// Number of retries (beyond the initial attempt) for transient readiness
/// failures during auto-boot.
const AUTO_BOOT_RETRY_ATTEMPTS: usize = 3;

/// Bounded exponential backoff schedule for auto-boot readiness retries,
/// with deterministic per-task jitter (up to half the delay) so workers
/// dispatched in the same batch do not probe the engine in lockstep.
fn auto_boot_retry_delays(task_id: &str) -> [std::time::Duration; AUTO_BOOT_RETRY_ATTEMPTS] {
    // FNV-1a hash of the task id: stable across runs, distinct across the
    // sibling tasks of a batch.
    let hash = task_id.bytes().fold(1469598103934665603u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(1099511628211)
    });
    let mut delays = [std::time::Duration::ZERO; AUTO_BOOT_RETRY_ATTEMPTS];
    for (attempt, delay) in delays.iter_mut().enumerate() {
        let base = AUTO_BOOT_RETRY_BASE_DELAY_MS
            .saturating_mul(1u64 << attempt.min(16))
            .min(AUTO_BOOT_RETRY_MAX_DELAY_MS);
        let jitter = hash
            .wrapping_add((attempt as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            % (base / 2 + 1);
        *delay = std::time::Duration::from_millis(base + jitter);
    }
    delays
}

/// Only transient readiness failures are retried: a missing launcher, early
/// launcher exit, boot timeout, or stop failure is a real error and must fail
/// fast instead of being multiplied by retries.
fn is_retryable_auto_boot_error(err: &crate::engine::LifecycleError) -> bool {
    matches!(err, crate::engine::LifecycleError::Readiness(_))
}

/// Run the engine auto-boot readiness gate with bounded retries on transient
/// readiness failures. `retry_delays` is the backoff before each retry; the
/// total attempts are `1 + retry_delays.len()`. Non-retryable lifecycle errors
/// return immediately.
async fn ensure_running_with_retry(
    lc: &crate::engine::EngineLifecycle,
    task_id: &str,
    retry_delays: &[std::time::Duration],
) -> Result<(), crate::engine::LifecycleError> {
    let mut retries = 0usize;
    loop {
        match lc.ensure_running().await {
            Ok(()) => return Ok(()),
            Err(e) if is_retryable_auto_boot_error(&e) && retries < retry_delays.len() => {
                let delay = retry_delays[retries];
                tracing::warn!(
                    task_id = %task_id,
                    retry = retries + 1,
                    max_retries = retry_delays.len(),
                    delay_ms = delay.as_millis() as u64,
                    error = %e,
                    "engine auto-boot readiness failed; retrying with backoff"
                );
                tokio::time::sleep(delay).await;
                retries += 1;
            }
            Err(e) => return Err(e),
        }
    }
}

/// Execute a job specification against the real local engine, loading the
/// effective config and state dir for this dispatch (the in-process worker
/// runs inside the MCP server, so there is no spawner-supplied context).
pub async fn run_job(spec: &JobSpec, baseline: &receipt::Baseline) -> Result<String, String> {
    let loaded = match crate::config::load() {
        Ok(loaded) => loaded,
        Err(e) => {
            let err_msg = format!("Config error: {e}");
            let (state_dir, _) = crate::config::resolve_state_dir();
            let state = StateDir::new(state_dir);
            let registry = TaskRegistry::new(&state);
            let logger = EventLogger::new(&state, &spec.session_id);
            fail_task_with_final_event(&registry, &logger, &spec.task_id, &err_msg).await;
            return Err(err_msg);
        }
    };
    let mut config = loaded.config;
    spec.overrides.apply(&mut config);
    let state = StateDir::from_config(&config);
    let registry = TaskRegistry::new(&state);
    let now = now_epoch_ms();
    let _ = registry
        .update(&spec.task_id, |r| {
            r.pid = Some(std::process::id());
            r.pid_scope = Some(crate::platform::host_scope().to_string());
            r.heartbeat = now;
        })
        .await;
    let _heartbeat = HeartbeatGuard::spawn(registry.clone(), spec.task_id.clone());

    // Boot ledger: one `dispatch_boot` event per dispatch with per-phase
    // timings. Created before the engine gate so even a failed boot lands a
    // ledger event explaining the phase reached.
    let boot_logger = EventLogger::new(&state, &spec.session_id);
    let mut boot = BootTimings::default();

    // Acquire the session lease + AIMD-sized slot BEFORE any engine-canary
    // probe, so queued workers never stampede the engine. The guard is held
    // through the DGI and session phases by the core runner below.
    let acquired = match acquire_slot(&state, spec, config.max_concurrent_tasks as usize).await {
        Ok(acquired) => acquired,
        Err(e) => {
            fail_task_with_final_event(&registry, &boot_logger, &spec.task_id, &e).await;
            ensure_terminal_final_if_missing(&registry, &boot_logger, &spec.task_id, &e).await;
            refresh_telemetry_stats(&state).await;
            return Err(e);
        }
    };
    boot.slot_wait_ms = acquired.slot_wait_ms;

    let lc = crate::engine::EngineLifecycle::new(&config, &state);
    let engine_start = std::time::Instant::now();
    let retry_delays = auto_boot_retry_delays(&spec.task_id);
    if let Err(e) = ensure_running_with_retry(&lc, &spec.task_id, &retry_delays).await {
        boot.canary_ms = engine_start.elapsed().as_millis() as u64;
        // Wedge-heal: the engine failed its readiness gate (dead, or wedged
        // behind a health endpoint that cannot serve the configured model).
        // When Castor owns the engine (`engine.pid` present) attempt exactly
        // one serialized stop+boot heal before failing the dispatch; an
        // engine Castor does not own is never touched.
        let owned = state.root().join("engine.pid").exists();
        if owned {
            let heal_start = std::time::Instant::now();
            let heal = async {
                lc.heal().await?;
                lc.ensure_running().await
            };
            match heal.await {
                Ok(()) => boot.heal_ms = heal_start.elapsed().as_millis() as u64,
                Err(heal_err) => {
                    boot.heal_ms = heal_start.elapsed().as_millis() as u64;
                    boot.recompute_total();
                    let _ = boot_logger.append(dispatch_boot_event(
                        &boot,
                        &spec.session_id,
                        &spec.task_id,
                    ));
                    let err_msg =
                        format!("Engine auto-boot failed: {e}; wedge heal failed: {heal_err}");
                    if registry
                        .transition(&spec.task_id, TaskStatus::Failed, Some(err_msg.clone()))
                        .await
                        .is_ok()
                    {
                        let _ = boot_logger.append(json!({
                            "type": "final",
                            "taskId": spec.task_id,
                            "status": "failed",
                            "reason": err_msg,
                        }));
                    }
                    refresh_telemetry_stats(&state).await;
                    return Err(err_msg);
                }
            }
        } else {
            boot.recompute_total();
            let _ = boot_logger.append(dispatch_boot_event(&boot, &spec.session_id, &spec.task_id));
            let err_msg = format!("Engine auto-boot failed: {e}");
            if registry
                .transition(&spec.task_id, TaskStatus::Failed, Some(err_msg.clone()))
                .await
                .is_ok()
            {
                let _ = boot_logger.append(json!({
                    "type": "final",
                    "taskId": spec.task_id,
                    "status": "failed",
                    "reason": err_msg,
                }));
            }
            refresh_telemetry_stats(&state).await;
            return Err(err_msg);
        }
    } else {
        boot.canary_ms = engine_start.elapsed().as_millis() as u64;
    }

    // Resolve the effective configuration dynamically: bind the model id when
    // unpinned and always adopt the profile's effective context window, which
    // caps a configured `max_context` at the engine-reported ceiling.
    let mut effective_config = config.clone();
    let mut discovered_profile: Option<crate::engine::EngineProfile> = None;
    if let Ok(profile) = lc.profile().await {
        if effective_config.model.is_none() {
            effective_config.model = Some(profile.model_id.clone());
        }
        if let Some(max_context) = profile.max_context {
            effective_config.max_context = Some(max_context);
        }
        discovered_profile = Some(profile);
    }

    let engine: Arc<dyn ChatEngine> = match EngineClient::from_config(&effective_config) {
        Ok(eng) => Arc::new(eng),
        Err(e) => {
            let err_msg = e.to_string();
            if registry
                .transition(&spec.task_id, TaskStatus::Failed, Some(err_msg.clone()))
                .await
                .is_ok()
            {
                let _ = boot_logger.append(json!({
                    "type": "final",
                    "taskId": spec.task_id,
                    "status": "failed",
                    "reason": err_msg,
                }));
            }
            refresh_telemetry_stats(&state).await;
            return Err(err_msg);
        }
    };
    run_job_with_engine_core(
        spec,
        &state,
        &effective_config,
        &engine,
        Some(boot),
        discovered_profile,
        baseline,
        acquired,
    )
    .await
}

/// Flatten [`BootTimings`] into the `dispatch_boot` ledger event: identity
/// fields plus every phase timing.
fn dispatch_boot_event(boot: &BootTimings, session_id: &str, task_id: &str) -> serde_json::Value {
    json!({
        "type": "dispatch_boot",
        "sessionId": session_id,
        "taskId": task_id,
        "canary_ms": boot.canary_ms,
        "heal_ms": boot.heal_ms,
        "dgi_ms": boot.dgi_ms,
        "cpg_ms": boot.cpg_ms,
        "slot_wait_ms": boot.slot_wait_ms,
        "total_boot_ms": boot.total_boot_ms,
    })
}

/// Process-wide DGI probe client, cached per `(dgi_timeout_secs,
/// connect_timeout)` pair: connection reuse across probes with no
/// per-probe construction, and a timeout-config change rebuilds the client
/// instead of leaving the old timeouts frozen. Client construction cannot
/// fail (the TLS backend is injected with a guaranteed non-empty root
/// store), so there is no typed-error path here anymore.
async fn dgi_http_client(dgi_timeout_secs: u64) -> reqwest::Client {
    let (_, client) = dgi_http_client_cached(dgi_timeout_secs).await;
    client
}

/// The probe-client cache: keyed on `(dgi_timeout_secs, connect_timeout)`;
/// a config change rebuilds the client, an unchanged config reuses it.
/// Returns the cached key alongside the client so tests can observe which
/// client generation the cache is serving.
async fn dgi_http_client_cached(dgi_timeout_secs: u64) -> (std::time::Duration, reqwest::Client) {
    use std::time::Duration;
    static CLIENT: OnceLock<tokio::sync::Mutex<Option<(Duration, Duration, reqwest::Client)>>> =
        OnceLock::new();
    let cell = CLIENT.get_or_init(|| tokio::sync::Mutex::new(None));
    // Held across the (brief) client construction so concurrent probes never
    // build two clients for the same timeout config.
    let mut guard = cell.lock().await;
    let connect_timeout = Duration::from_millis(150);
    let timeout = Duration::from_secs(dgi_timeout_secs);
    match guard.as_ref() {
        Some((t, c, client)) if *t == timeout && *c == connect_timeout => (*t, client.clone()),
        _ => {
            let client =
                crate::engine::tls::build(|b| b.timeout(timeout).connect_timeout(connect_timeout));
            *guard = Some((timeout, connect_timeout, client.clone()));
            (timeout, client)
        }
    }
}

/// Execute a job specification with a provided [`ChatEngine`] (supports mock engines in tests).
///
/// `boot` carries the engine-phase timings from [`run_job`] (when the job
/// went through the real engine gate); they are folded into the ledger's
/// single `dispatch_boot` event. `None` for direct engine-injection callers.
pub async fn run_job_with_engine(
    spec: &JobSpec,
    state: &StateDir,
    config: &Config,
    engine: &Arc<dyn ChatEngine>,
    boot: Option<BootTimings>,
    baseline: &receipt::Baseline,
) -> Result<String, String> {
    // Direct engine-injection entry: acquire the lease + AIMD-sized slot
    // first (the `run_job` path acquired it before the canary instead), then
    // run the core. The terminal guard only guards the acquisition itself;
    // the core installs its own guard for the session phases.
    let mut terminal_guard = TerminalTransitionGuard::new(
        TaskRegistry::new(state),
        spec.task_id.clone(),
    );
    let acquired = match acquire_slot(state, spec, config.max_concurrent_tasks as usize).await {
        Ok(acquired) => acquired,
        Err(e) => {
            let registry = TaskRegistry::new(state);
            let logger = EventLogger::new(state, &spec.session_id);
            fail_task_with_final_event(&registry, &logger, &spec.task_id, &e).await;
            ensure_terminal_final_if_missing(&registry, &logger, &spec.task_id, &e).await;
            refresh_telemetry_stats(state).await;
            terminal_guard.write();
            return Err(e);
        }
    };
    run_job_with_engine_core(
        spec,
        state,
        config,
        engine,
        boot,
        None,
        baseline,
        acquired,
    )
    .await
}

/// Policy for a DGI calibration failure: a mere missing record (valid registry,
/// no matching record) follows `dgi_require_calibration` (default fail-open);
/// a malformed/invalid registry or invalid explicit margin is always fatal so
/// a broken registry can never silently fail open.
fn dgi_calibration_failure_fails_closed(
    err: &crate::mcp::dgi::CalibrationError,
    strict: bool,
) -> bool {
    strict || !err.is_missing_record()
}

/// Core runner with the slot already acquired. Steps: DGI, prompt build,
/// Executing stamp, executor, session.
#[allow(clippy::too_many_arguments)] // each argument is a distinct worker dependency
pub async fn run_job_with_engine_core(
    spec: &JobSpec,
    state: &StateDir,
    config: &Config,
    engine: &Arc<dyn ChatEngine>,
    boot: Option<BootTimings>,
    engine_profile: Option<crate::engine::EngineProfile>,
    baseline: &receipt::Baseline,
    acquired: AcquiredSlot,
) -> Result<String, String> {
    let registry = TaskRegistry::new(state);
    let mut terminal_guard = TerminalTransitionGuard::new(registry.clone(), spec.task_id.clone());
    let AcquiredSlot {
        lease: _session_lease,
        guard,
        gate,
        slot_wait_ms,
        lease_refresh: _lease_refresh,
    } = acquired;
    if let Err(lint_err) = crate::task::preflight::lint_verification_contract(
        &spec.prompt,
        spec.test_command.as_deref(),
    ) {
        let err_msg = format!("Error: {lint_err}");
        let logger = EventLogger::new(state, &spec.session_id);
        if registry
            .transition(&spec.task_id, TaskStatus::Failed, Some(err_msg.clone()))
            .await
            .is_ok()
        {
            let _ = logger.append(json!({
                "type": "final",
                "taskId": spec.task_id,
                "status": "failed",
                "reason": err_msg,
            }));
        }
        terminal_guard.write();
        refresh_telemetry_stats(state).await;
        return Err(err_msg);
    }
    let max_slots = config.max_concurrent_tasks as usize;
    let max_ctx = config.max_context.unwrap_or(0);
    // Engine phases already elapsed before this call (canary/heal/slot wait),
    // folded into the single `dispatch_boot` ledger event.
    let mut boot = boot.unwrap_or_default();
    boot.slot_wait_ms = slot_wait_ms;

    // 1. DGI gatekeeper. The gate is strictly binary (ADMIT / REJECT): a
    //    rejected or failed probe fails fast with the unadulterated error
    //    (no heuristic fallback), and an admitted dispatch proceeds with the
    //    raw prompt — the DGI injects no advisory text into the worker
    //    prompt.
    //    The EventLogger is created BEFORE the gate so rejected dispatches
    //    and probe errors also land a `dgi` event in the session ledger —
    //    the ledger must explain every terminal state, including gate
    //    rejections.
    let logger = EventLogger::new(state, &spec.session_id);
    let mut dgi_telemetry: Option<crate::mcp::dgi::DgiEvaluation> = None;
    let mut dgi_calibration: Option<crate::mcp::dgi::DgiCalibration> = None;
    let dgi_start = std::time::Instant::now();
    if config.dgi_enabled && config.base_url.is_some() {
        // The DGI cache key, warm-bypass check, and probe all pin the
        // *effective* serving model: the pinned config model when set, else
        // the live engine profile's model id.
        let effective_model = match config.model.clone() {
            Some(m) => Some(m),
            None => crate::engine::EngineLifecycle::new(config, state)
                .profile()
                .await
                .ok()
                .map(|p| p.model_id),
        };
        let dgi = match effective_model {
            // The serving engine exposes no model id, so there is no probe
            // target and no calibration identity can be selected. Use the
            // same missing-calibration policy as an unmatched record:
            // default (`dgi_require_calibration == false`) fails open with a
            // loud warning + `CALIBRATION_MISSING` ledger event, while
            // explicit strict mode fails the dispatch closed.
            // `dgi_fail_open` governs only the logprobs-less decode fallback.
            None => {
                let strict = config.dgi_require_calibration;
                let err_msg =
                    "DgiCalibrationError: no serving model available for the DGI gate"
                        .to_string();
                let _ = logger.append(json!({
                    "type": "dgi",
                    "verdict": "CALIBRATION_MISSING",
                    "policy": if strict { "fail_closed" } else { "fail_open" },
                    "margin": serde_json::Value::Null,
                    "reject_margin": serde_json::Value::Null,
                    "source": "calibration_error",
                    "model": serde_json::Value::Null,
                    "calibration": serde_json::Value::Null,
                    "error": err_msg,
                }));
                if strict {
                    tracing::warn!(
                        session_id = %spec.session_id,
                        "[dgi] no serving model available; rejecting dispatch \
                         (dgi_require_calibration=true)"
                    );
                    if registry
                        .transition(&spec.task_id, TaskStatus::Failed, Some(err_msg.clone()))
                        .await
                        .is_ok()
                    {
                        let _ = logger.append(json!({
                            "type": "final",
                            "taskId": spec.task_id,
                            "status": "failed",
                            "reason": err_msg,
                        }));
                    }
                    terminal_guard.write();
                    refresh_telemetry_stats(state).await;
                    return Err(err_msg);
                }
                tracing::warn!(
                    session_id = %spec.session_id,
                    "[dgi] CALIBRATION MISSING: no serving model available; admitting dispatch \
                     without a calibrated margin (default fail-open; set \
                     dgi_require_calibration=true for strict fail-closed)"
                );
                crate::mcp::dgi::DgiEvaluation {
                    verdict: crate::mcp::dgi::DgiVerdict::Admit,
                    margin: None,
                    source: "missing_model_fail_open",
                }
            }
            Some(model) => {
                // Select the per-model calibration before the warm bypass so
                // an uncalibrated model cannot slip through on a continuation.
                match crate::mcp::dgi::resolve_calibration(config, &model) {
                    Ok(calibration) => {
                        tracing::info!(
                            session_id = %spec.session_id,
                            calibration = %calibration.identity(),
                            "[dgi] calibration selected for effective model"
                        );
                        dgi_calibration = Some(calibration.clone());
                        if crate::mcp::dgi::warm_session_bypass(
                            config,
                            state,
                            &spec.session_id,
                            &model,
                        )
                        .await
                        {
                            tracing::info!(
                                session_id = %spec.session_id,
                                model = %model,
                                calibration = %calibration.identity(),
                                "[dgi] warm-session bypass: admitting without probe"
                            );
                            crate::mcp::dgi::DgiEvaluation {
                                verdict: crate::mcp::dgi::DgiVerdict::Admit,
                                margin: None,
                                source: "warm_session_bypass",
                            }
                        } else {
                            let http = dgi_http_client(config.dgi_timeout_secs).await;
                            match crate::mcp::dgi::evaluate_configured_model_probe_with_margin(
                                config,
                                &model,
                                &spec.prompt,
                                calibration.margin,
                                &http,
                            )
                            .await
                            {
                                Ok(eval) => {
                                    tracing::info!(
                                        session_id = %spec.session_id,
                                        model = %model,
                                        verdict = eval.verdict.code(),
                                        margin = ?eval.margin,
                                        reject_margin = calibration.margin,
                                        calibration = %calibration.identity(),
                                        "[dgi] probe completed"
                                    );
                                    eval
                                }
                                Err(err) => {
                                    let err_msg = format!("DgiProbeError: {err}");
                                    // Terminal-event guarantee: the gate failed the dispatch,
                                    // so the ledger must record why before the task flips to
                                    // Failed.
                                    let _ = logger.append(json!({
                                        "type": "dgi",
                                        "verdict": "PROBE_ERROR",
                                        "margin": serde_json::Value::Null,
                                        "reject_margin": calibration.margin,
                                        "source": "probe_error",
                                        "model": model,
                                        "calibration": calibration.identity_json(),
                                        "error": err,
                                    }));
                                    if registry
                                        .transition(
                                            &spec.task_id,
                                            TaskStatus::Failed,
                                            Some(err_msg.clone()),
                                        )
                                        .await
                                        .is_ok()
                                    {
                                        let _ = logger.append(json!({
                                            "type": "final",
                                            "taskId": spec.task_id,
                                            "status": "failed",
                                            "reason": err_msg,
                                        }));
                                    }
                                    terminal_guard.write();
                                    refresh_telemetry_stats(state).await;
                                    return Err(err_msg);
                                }
                            }
                        }
                    }
                    Err(err) => {
                        let err_msg = format!("DgiCalibrationError: {err}");
                        let strict = config.dgi_require_calibration;
                        let missing_record = err.is_missing_record();
                        let fail_closed = dgi_calibration_failure_fails_closed(&err, strict);
                        let verdict = if missing_record {
                            "CALIBRATION_MISSING"
                        } else {
                            "CALIBRATION_INVALID"
                        };
                        let _ = logger.append(json!({
                            "type": "dgi",
                            "verdict": verdict,
                            "policy": if fail_closed { "fail_closed" } else { "fail_open" },
                            "margin": serde_json::Value::Null,
                            "reject_margin": serde_json::Value::Null,
                            "source": "calibration_error",
                            "model": model,
                            "calibration": serde_json::Value::Null,
                            "error": err_msg,
                        }));
                        if fail_closed {
                            tracing::warn!(
                                session_id = %spec.session_id,
                                model = %model,
                                error = %err,
                                "[dgi] calibration error; rejecting dispatch \
                                 (strict={strict}, missing_record={missing_record})"
                            );
                            if registry
                                .transition(
                                    &spec.task_id,
                                    TaskStatus::Failed,
                                    Some(err_msg.clone()),
                                )
                                .await
                                .is_ok()
                            {
                                let _ = logger.append(json!({
                                    "type": "final",
                                    "taskId": spec.task_id,
                                    "status": "failed",
                                    "reason": err_msg,
                                }));
                            }
                            terminal_guard.write();
                            refresh_telemetry_stats(state).await;
                            return Err(err_msg);
                        }
                        tracing::warn!(
                            session_id = %spec.session_id,
                            model = %model,
                            error = %err,
                            "[dgi] CALIBRATION MISSING: no matching calibration record for model `{model}`; \
                             admitting dispatch without a calibrated margin \
                             (default fail-open; set dgi_require_calibration=true for strict fail-closed)"
                        );
                        crate::mcp::dgi::DgiEvaluation {
                            verdict: crate::mcp::dgi::DgiVerdict::Admit,
                            margin: None,
                            source: "missing_calibration_fail_open",
                        }
                    }
                }
            }
        };

        if let crate::mcp::dgi::DgiVerdict::Ambiguous(reason) = &dgi.verdict {
            let strict = config.dgi_require_calibration;
            let _ = logger.append(json!({
                "type": "dgi",
                "verdict": "AMBIGUOUS",
                "policy": if strict { "fail_closed" } else { "fail_open" },
                "outcome": if strict { "REJECT" } else { "ADMIT" },
                "margin": serde_json::Value::Null,
                "reject_margin": dgi_calibration.as_ref().map(|c| c.margin),
                "source": dgi.source,
                "reason": reason,
                "calibration": dgi_calibration.as_ref().map(|c| c.identity_json()),
            }));
            if strict {
                let ambiguous_msg = format!(
                    "DgiAmbiguousError: DGI probe was inconclusive (one choice side absent from top_logprobs): {reason}"
                );
                tracing::warn!(
                    session_id = %spec.session_id,
                    reason = %reason,
                    "[dgi] AMBIGUOUS probe outcome; rejecting dispatch \
                     (dgi_require_calibration=true strict fail-closed mode)"
                );
                if registry
                    .transition(&spec.task_id, TaskStatus::Failed, Some(ambiguous_msg.clone()))
                    .await
                    .is_ok()
                {
                    let _ = logger.append(json!({
                        "type": "final",
                        "taskId": spec.task_id,
                        "status": "failed",
                        "reason": ambiguous_msg,
                    }));
                }
                terminal_guard.write();
                refresh_telemetry_stats(state).await;
                return Err(ambiguous_msg);
            }
            tracing::warn!(
                session_id = %spec.session_id,
                reason = %reason,
                "[dgi] AMBIGUOUS probe outcome (only one choice side present in top_logprobs); \
                 admitting dispatch under default fail-open policy and NOT counting this as a \
                 calibrated ADMIT. Set dgi_require_calibration=true for strict fail-closed."
            );
        }

        if let crate::mcp::dgi::DgiVerdict::Reject(sigs) = &dgi.verdict {
            let body = sigs
                .iter()
                .map(|s| format!("  - {s}"))
                .collect::<Vec<_>>()
                .join("\n");
            let reject_msg = format!(
                "DecompositionGateRejected: dispatch rejected by model decomposition gatekeeper:\n{body}\n\
                 Decompose into a single-concern slice (one subsystem, one verification gate) and re-dispatch."
            );
            // Terminal-event guarantee: record the gate rejection in the
            // ledger before the task flips to RejectedDecomposition.
            let _ = logger.append(json!({
                "type": "dgi",
                "verdict": "REJECT",
                "margin": dgi.margin,
                "reject_margin": dgi_calibration.as_ref().map(|c| c.margin),
                "source": dgi.source,
                "calibration": dgi_calibration.as_ref().map(|c| c.identity_json()),
            }));
            if registry
                .transition(
                    &spec.task_id,
                    TaskStatus::RejectedDecomposition,
                    Some(reject_msg.clone()),
                )
                .await
                .is_ok()
            {
                let _ = logger.append(json!({
                    "type": "final",
                    "taskId": spec.task_id,
                    "status": "rejected_decomposition",
                    "reason": reject_msg,
                }));
            }
            terminal_guard.write();
            refresh_telemetry_stats(state).await;
            return Err(reject_msg);
        }
        dgi_telemetry = Some(dgi);
    }
    boot.dgi_ms = dgi_start.elapsed().as_millis() as u64;

    // 2. Build the system prompt BEFORE committing to a slot lease, so the
    //    slot's static per-lease token reserve can be computed from the
    //    pre-built prompt's footprint (step 3). This only reads the
    //    filesystem (workspace root, skills, skeleton) — no engine call and
    //    no lease is taken, so it never blocks dispatch.
    let host_raw_path = crate::platform::to_host_path(&spec.cwd);
    // Anchor strictly to the dispatch's explicit cwd: never walk up to a
    // parent `.git`/`Cargo.toml`/`package.json` boundary, which would widen
    // the sandbox roots, the prompt skeleton, and git provenance beyond the
    // caller's stated scope. Operators who want repo-wide access pass the
    // repo root as `cwd` or use `sandbox_extra_read_paths` /
    // `sandbox_extra_write_paths`.
    let workspace_root =
        dunce::canonicalize(&host_raw_path).unwrap_or_else(|_| host_raw_path.clone());

    // Dispatch setup: ensure `<workspace>/.scratch` exists with its
    // self-ignoring `.gitignore` and prune stale Castor-owned scratch entries.
    runner::skeleton::prepare_scratch(&workspace_root);

    // Discover and index skills (the highest-churn part of the prefix).
    let skill_dirs = [
        workspace_root.join(".agents").join("skills"),
        workspace_root.join("skills"),
        state.root().join("skills"),
    ];
    let all_skills = skills::load_skills(&skill_dirs);
    let active_skills: Vec<_> = if let Some(ref req) = spec.skills {
        all_skills
            .into_iter()
            .filter(|s| req.contains(&s.name))
            .collect()
    } else {
        all_skills
    };
    let skills_index = skills::render_index(&active_skills);

    // Build the system prompt in strict low-churn -> high-churn KV prefix
    // order (delegated to the pure [`build_worker_system_prompt`] helper so the
    // ordering is unit-testable). The skeleton is the bare, prompt-agnostic
    // `[Workspace Skeleton]` — a byte-identical, deterministic warm KV prefix
    // that is a pure function of the workspace's stable top-level shape and the
    // build, so it is identical across every prompt and every resumed session.
    // Prompt-specific context (CPG/PPR retrieval) is NOT part of the system
    // prompt; it attaches to the user message below.
    let skeleton = if config.workspace_skeleton_prefix {
        runner::skeleton::build_workspace_skeleton(&workspace_root)
    } else {
        String::new()
    };
    let built_system_prompt = build_worker_system_prompt(
        &workspace_root,
        config.workspace_skeleton_prefix,
        &skeleton,
        &skills_index,
    );
    // Frozen per-session system prompt: reuse the turn-1 bytes persisted for
    // this session on a warm resume (top-level directory / skill edits
    // between dispatches must never invalidate the KV prefix); persist the
    // freshly built prompt only for a new session.
    let system_prompt = match crate::runner::context::load_system_prompt(state, &spec.session_id) {
        Some(frozen) => frozen,
        None => {
            crate::runner::context::save_system_prompt(state, &spec.session_id, &built_system_prompt);
            built_system_prompt
        }
    };

    // Build the variable Turn-1 augmentation (the required-verification-command
    // block). The full-repo CPG/PPR retrieval is NOT part of the default
    // Turn-1 path: the tree-sitter graph build is expensive and the worker's
    // own `search_code` / `read_file` tools retrieve code on demand, so the
    // dispatch stays lean. `build_user_turn_augmentation` keeps the retrieval
    // path available for callers that explicitly opt in.
    let user_aug = build_user_turn_augmentation(
        &workspace_root,
        false,
        &spec.prompt,
        spec.test_command.as_deref(),
        config.cpg_cache_enabled,
    )
    .await;
    // The user message: the raw prompt when there is no augmentation (preserves
    // the fresh `[system, user]` byte shape for zero-invalidation retries), or
    // the raw prompt preceded by the variable context block (with exactly one
    // blank line separating them) otherwise.
    let user_prompt = if user_aug.is_empty() {
        spec.prompt.clone()
    } else {
        let mut s = String::with_capacity(user_aug.len() + spec.prompt.len() + 2);
        s.push_str(&user_aug);
        if !user_aug.ends_with('\n') {
            s.push('\n');
        }
        s.push('\n');
        s.push_str(&spec.prompt);
        s
    };

    // Slot + session lease were acquired before DGI (see `acquire_slot`);
    // fold the prompt-build phase into the boot ledger and stamp Executing.
    boot.cpg_ms = dgi_start.elapsed().as_millis() as u64 - boot.dgi_ms;
    boot.recompute_total();
    let _ = logger.append(dispatch_boot_event(&boot, &spec.session_id, &spec.task_id));

    // 4. Transition status to Executing and stamp worker PID — but never
    //    resurrect a terminal task: a terminal state that lands while this
    //    worker waits for its slot (or during boot) must stay terminal,
    //    whether it is `cancelled`, `failed`, `completed`, or any other
    //    terminal status. If the on-disk record is already terminal,
    //    release the slot just claimed and exit without touching it.
    {
        let now = now_epoch_ms();
        let terminal = registry
            .update(&spec.task_id, |r| {
                if !r.status.is_terminal() {
                    r.status = TaskStatus::Executing;
                    r.pid = Some(std::process::id());
                    r.pid_scope = Some(crate::platform::host_scope().to_string());
                    r.started_at = Some(now);
                    r.heartbeat = now;
                    r.queue_reason = None;
                }
            })
            .await
            .ok()
            .filter(|r| r.status.is_terminal());
        if let Some(rec) = terminal {
            let reason = if rec.status == TaskStatus::Cancelled {
                "Task was cancelled before the worker started.".to_string()
            } else {
                rec.reason.clone().unwrap_or_else(|| {
                    format!(
                        "Task reached terminal state '{}' before the worker started.",
                        rec.status
                    )
                })
            };
            // The terminal handler may already have persisted a `final`
            // for this task; never duplicate it, but close the ledger
            // with exactly one `final` if none exists yet.
            if !ledger_has_final_for_task(&logger, &spec.task_id) {
                let _ = logger.append(final_event(
                    &spec.task_id,
                    &rec.status.to_string(),
                    &reason,
                ));
            }
            terminal_guard.write();
            guard.release();
            let _ = gate.reap_slots();
            refresh_telemetry_stats(state).await;
            return Err(reason);
        }
    }

    // 5. Record session start (with git provenance) on the EventLogger
    //    created before the DGI gate (step 1), so the ledger order is
    //    session_start → dgi → dispatch/tool_result → final.
    // The effective tier: the dispatch-supplied override when present, else
    // the configured session tier (default `high`).
    let effective_effort = spec
        .reasoning_effort
        .clone()
        .or_else(|| Some(config.reasoning_effort.clone()))
        .filter(|e| !e.trim().is_empty());
    let (base_commit, git_dirty) = probe_git_provenance(&workspace_root).await;
    let parent_record = registry.get(&spec.task_id).await;
    let mut session_start = json!({
        "type": "session_start",
        "sessionId": spec.session_id,
        "taskId": spec.task_id,
        "cwd": spec.cwd,
        "prompt": spec.prompt,
        "reasoning_effort": effective_effort,
        "test_command": spec.test_command,
        "base_commit": base_commit,
        "git_dirty": git_dirty,
    });
    if let Some(rec) = parent_record.as_ref()
        && let Some(role) = rec.role
    {
        session_start["role"] = json!(role);
        session_start["depth"] = json!(rec.depth);
    }
    // Engine-serving context is stamped exactly once per session: only when
    // the ledger has no `engine_provenance` key yet, so warm dispatches to
    // the same session never re-record (and never overwrite) the first
    // record. The same first record is mirrored onto the task record so
    // status/wait readers see the exact serving context.
    // Only a non-empty JSON object counts as recorded provenance: a poisoned
    // `engine_provenance: null`, `{}`, or any non-object entry in the ledger
    // must not satisfy the once-per-session check, and must not be mirrored
    // onto the task record. Such an entry is treated as absent so this
    // dispatch records a real object and repairs the session.
    // Scan for the first *non-empty object* provenance entry, skipping any
    // null, empty-object, or non-object entries ahead of it.
    let is_valid_provenance = |v: &serde_json::Value| v.as_object().is_some_and(|m| !m.is_empty());
    let existing_provenance = logger
        .read_all()
        .into_iter()
        .find(|e| e.get("engine_provenance").is_some_and(is_valid_provenance))
        .and_then(|e| e.get("engine_provenance").cloned());
    let ledger_has_provenance = existing_provenance.is_some();
    let serving_context: Option<serde_json::Value> = match existing_provenance {
        Some(recorded) => Some(recorded),
        None => {
            let calibration_identity = dgi_calibration
                .as_ref()
                .map(|c| c.identity_json());
            let provenance = runner::provenance::engine_provenance_from_config_with(
                config,
                engine_profile.as_ref(),
                effective_effort.as_deref(),
                calibration_identity.as_ref(),
                dgi_calibration.as_ref().map(|c| c.margin),
            );
            // Never stamp `Null` or `{}` into the ledger or task record.
            serde_json::to_value(&provenance)
                .ok()
                .filter(is_valid_provenance)
        }
    };
    if !ledger_has_provenance && let Some(ref ctx) = serving_context {
        session_start["engine_provenance"] = ctx.clone();
    }
    let _ = logger.append(session_start);
    if let Some(context_for_record) = serving_context {
        let _ = registry
            .update(&spec.task_id, |r| {
                if r.serving_context.is_none() {
                    r.serving_context = Some(context_for_record);
                }
            })
            .await;
    }
    if let Some(ref dgi) = dgi_telemetry {
        // Ambiguous outcomes already logged their policy-resolved event above;
        // never relabel them as an ordinary ADMIT/REJECT statistic.
        if !dgi.verdict.is_ambiguous() {
            let _ = logger.append(json!({
                "type": "dgi",
                "verdict": dgi.verdict.code(),
                "margin": dgi.margin,
                "reject_margin": dgi_calibration.as_ref().map(|c| c.margin),
                "source": dgi.source,
                "calibration": dgi_calibration.as_ref().map(|c| c.identity_json()),
            }));
        }
    }

    // 6. Initialize optional extensions and composite tool executor. A spawn
    //    failure is not fatal (a single bad extension must never take down the
    //    dispatch), but it is never silent either: the typed error detail is
    //    logged to stderr and recorded in the session ledger as a typed
    //    `extension_error` event so the diagnostics survive in the audit trail.
    let ext_bridge = if let Some(ref exts) = spec.extensions {
        match ExtensionBridge::spawn(exts).await {
            Ok(bridge) => Some(bridge),
            Err(e) => {
                eprintln!(
                    "[extensions] WARNING: dispatch requested {} extension(s) but none \
                     could be started: {e}",
                    exts.len()
                );
                let _ = logger.append(json!({
                    "type": "extension_error",
                    "sessionId": spec.session_id,
                    "taskId": spec.task_id,
                    "requested": exts.len(),
                    "error": e.to_string(),
                }));
                None
            }
        }
    } else {
        None
    };

    // Delegation context: the parent's lineage/depth/session are read from
    // its persisted task record so a child record can extend the chain. The
    // registry enforces the depth bound and ancestor-session cycle rejection;
    // LocalDelegator carries this parent identity into the tool boundary.
    let parent_lineage = parent_record
        .as_ref()
        .map(|r| r.lineage.clone())
        .unwrap_or_default();
    let parent_depth = parent_record.as_ref().map(|r| r.depth).unwrap_or(0);
    let parent_session = parent_record
        .as_ref()
        .map(|r| r.session_id.clone())
        .unwrap_or_else(|| spec.session_id.clone());
    let local_delegator = Arc::new(crate::tools::delegate::LocalDelegator::new(
        state.clone(),
        spec.task_id.clone(),
        workspace_root.clone(),
        workspace_root.clone(),
        parent_lineage,
        parent_depth,
        parent_session,
        config.ports.status,
    ));

    let mut executor = match CompositeExecutor::with_config(
        &workspace_root,
        config.searxng_url.clone(),
        config.brave_api_key.clone(),
        ext_bridge,
    ) {
        Ok(exec) => {
            // Re-baseline the executor against the task's actual working
            // directory (the dispatch cwd, host-path-normalized and canonical
            // through the OS symlink layer by `with_cwd`). This makes the
            // active-task cwd *live* for every dispatch: relative
            // `read_file`/`write_file`/`edit_file`/`list_dir`/`search_code`
            // paths resolve against it and the `bash` child spawns in it,
            // instead of silently falling back to the workspace root. When the
            // dispatch cwd is the workspace root itself (the common case) this
            // is a no-op relative to the prior behavior.
            exec.with_cwd(host_raw_path.clone())
                .with_web_search_timeout(config.web_search_timeout_secs)
                .with_engine_process_target(
                    crate::tools::shell::EngineProcessTarget::from_config_and_state(
                        config, state,
                    ),
                )
                .with_delegator(local_delegator)
        }
        Err(e) => {
            let err_msg = format!("failed to initialize executor: {e}");
            // Terminal event guarantee: only append a `final` / `failed`
            // event when this transition actually wins (never duplicate an
            // already-terminal task's final event).
            if registry
                .transition(&spec.task_id, TaskStatus::Failed, Some(err_msg.clone()))
                .await
                .is_ok()
            {
                let _ = logger.append(json!({
                    "type": "final",
                    "taskId": spec.task_id,
                    "status": "failed",
                    "reason": err_msg.clone(),
                }));
            }
            terminal_guard.write();
            // The RAII guard releases the slot on scope exit; sweep any
            // other stale slot this crash may have left behind.
            let _ = gate.reap_slots();
            refresh_telemetry_stats(state).await;
            return Err(err_msg);
        }
    };

    let tools = executor.tool_schemas();

    // Terminal artifacts (the reasoning-ceiling salvage report) and spilled
    // tool outputs live under the workspace root's `.scratch/`. The
    // per-session reasoning-effort tier (validated at dispatch) is threaded
    // into the runner so every engine call in the session carries it.
    let mut options = runner::SessionOptions::with_state(state.clone())
        .with_reasoning_tags(
            config.reasoning_open_tag.clone(),
            config.reasoning_close_tag.clone(),
        )
        .with_turn_watchdog(config.turn_timeout_secs, config.max_turn_reasoning_tokens);
    options.workspace = Some(workspace_root.clone());
    options.task_id = Some(spec.task_id.clone());
    options.max_concurrent_tasks = max_slots;
    // Effective tier: dispatch override > configured session tier (default
    // `high`); an explicit `none` (or empty) tier disables the override.
    options.reasoning_effort = effective_effort;
    // 0 when unset → the session-history watermark is disabled (zero behavior
    // change for callers that don't configure a context budget).
    options.max_context = max_ctx as usize;
    // Thread the operator-configured spill ceiling so oversized tool outputs
    // are spooled to the scratch dir (keeping the in-conversation footprint
    // bounded and the Turn-1 prefix stable).
    options.tool_spill_bytes = Some(config.tool_spill_bytes);
    // Thread the dispatch-supplied verification command into the post-mutation
    // verification latch: modifying code without running `test_command` keeps
    // the nudge armed and the nudge names the exact command.
    options.test_command = spec.test_command.clone();
    // Finish-guard budget: how many straggler-aware nudges the session may
    // issue before a finish with live background jobs is allowed to land.
    options.bash_bg_finish_nudges = config.bash_bg_finish_nudges;
    // Pre-computed compaction: lead tokens below the compaction watermark
    // that trigger the background prefix summary, and the share of the
    // watermark the retained verbatim tail may occupy.
    options.compaction_precompute_lead_tokens = config.compaction_precompute_lead_tokens;
    options.compaction_tail_share = config.compaction_tail_share;
    // 8. Run session loop. The system prompt is a stable KV prefix; the
    //    (variable) user message carries the CPG/PPR + DGI augmentation, so a
    //    resumed continuation reuses the same system prompt bytes and its
    //    prior conversation KV prefix stays intact.
    //    When a `timeout_ms` is configured it is a hard wall-clock ceiling on
    //    the whole session: on expiry the future is dropped, the task record
    //    flips terminal `Failed` with a clear timeout reason, and the RAII
    //    `SlotGuard` releases the FIFO gate slot on scope exit.
    let session_fut = runner::run_session(
        engine,
        &executor,
        &logger,
        &system_prompt,
        &user_prompt,
        &tools,
        Some(&options),
    );
    let outcome = match resolve_deadline(spec) {
        Some(deadline) => match tokio::time::timeout(deadline, session_fut).await {
            Ok(res) => res,
            Err(_elapsed) => {
                let ms = spec.timeout_ms.unwrap_or(0);
                let reason = format!(
                    "Task exceeded the {ms} ms wall-clock timeout; the session was terminated \
                     and the execution slot released."
                );
                if registry
                    .transition(&spec.task_id, TaskStatus::Failed, Some(reason.clone()))
                    .await
                    .is_ok()
                {
                    let _ = logger.append(json!({
                        "type": "final",
                        "taskId": spec.task_id,
                        "status": "failed",
                        "reason": reason.clone(),
                    }));
                }
                terminal_guard.write();
                // Explicit release: the guard would release on scope exit too,
                // but sweeping now hands the FIFO slot to the next waiter
                // without waiting for worker teardown.
                guard.release();
                let _ = gate.reap_slots();
                refresh_telemetry_stats(state).await;
                return Err(reason);
            }
        },
        _ => session_fut.await,
    };

    // 9. Explicit extension teardown before any early return: the session
    //    future is already settled at this point, so the executor's extension
    //    children are closed gracefully here rather than relying on the
    //    executor's `Drop` (whose synchronous kill path only runs when a
    //    runtime is active).
    executor.shutdown_extensions().await;

    // 10. Transition terminal status and release slot.
    match outcome {
        Ok(session_res) => {
            let terminal_status = if session_res.status == "completed" {
                TaskStatus::Completed
            } else if session_res.status == "reasoning_budget_exhausted" {
                let ws_salvage_path = crate::scratch::safe_scratch_dir(&workspace_root, false)
                    .map(|scratch| scratch.join(format!("salvage_{}.md", spec.session_id)));
                let has_salvage = ws_salvage_path.is_some_and(|p| {
                    p.exists()
                        && std::fs::metadata(&p)
                            .map(|m| m.len() > 0)
                            .unwrap_or(false)
                });
                if has_salvage {
                    TaskStatus::CompletedWithSalvage
                } else {
                    TaskStatus::Failed
                }
            } else {
                TaskStatus::Failed
            };
            let reason =
                if terminal_status == TaskStatus::Failed && session_res.final_text.is_empty() {
                    format!("[Task ended with status: {}]", session_res.status)
                } else {
                    session_res.final_text.clone()
                };
            // Ground-Truth Receipt: workspace diff (only when files changed)
            // + executed-command ledger, rendered once here with the
            // dispatch `test_command` and persisted on the record so every
            // async reader gets the exact completion receipt and historical
            // results stay immutable after later workspace changes.
            let task_receipt = {
                let state_for_diff = state.clone();
                let cwd = spec.cwd.clone();
                let session_id = spec.session_id.clone();
                let test_command = spec.test_command.clone();
                let baseline = baseline.clone();
                tokio::task::spawn_blocking(move || {
                    receipt::build_task_receipt(
                        &state_for_diff,
                        std::path::Path::new(&cwd),
                        &session_id,
                        &baseline,
                        test_command.as_deref(),
                    )
                })
                .await
                .unwrap_or_default()
            };
            // Persist the worker's full final report alongside the short
            // reason line and the rendered receipt sections: async
            // `wait`/`status` readers get the complete response even when the
            // model wrote outside a structured summary field.
            let output = if session_res.final_text.is_empty() {
                None
            } else {
                Some(session_res.final_text.clone())
            };
            let fallback_receipt = task_receipt.clone();
            let receipt_text = match registry
                .transition_with_output_and_receipt(
                    &spec.task_id,
                    terminal_status,
                    Some(reason),
                    output,
                    Some(task_receipt),
                )
                .await
            {
                Ok(rec) => receipt::render_task_output(state, &rec).unwrap_or_default(),
                Err(_) => receipt::format_completion(
                    &session_res.final_text,
                    &fallback_receipt.diff,
                    &fallback_receipt.commands,
                ),
            };
            // AIMD completion hook: clean completions may additively
            // increase `cwnd` when KV pressure is low (cached ratio is not
            // available at this layer, so only pressure-driven decrease
            // can fire here; turn-level hooks carry the cache signal).
            let _ = aimd_on_clean_completion(
                state,
                max_slots,
                config.max_context,
                None,
            );
            terminal_guard.write();
            // The RAII guard releases the slot on scope exit; sweep any
            // other stale slot this worker left behind.
            let _ = gate.reap_slots();
            // Refresh `telemetry/stats.json` from the final session ledger so
            // the stats file stays current after every completed or failed
            // session (best-effort: a write failure never breaks the worker).
            refresh_telemetry_stats(state).await;
            Ok(receipt_text)
        }
        Err(e) => {
            let err_msg = e.to_string();
            // Terminal event guarantee: transition first and only emit a
            // `final` / `failed` event when this worker owns the terminal
            // transition. Written before `derive_stats` so the rollup sees it.
            if registry
                .transition(&spec.task_id, TaskStatus::Failed, Some(err_msg.clone()))
                .await
                .is_ok()
            {
                let mut failed_final = final_event(&spec.task_id, "failed", &err_msg);
                if let Some(ev) = crate::task::verification::derive_verification_evidence(
                    state,
                    &spec.session_id,
                    spec.test_command.as_deref(),
                ) {
                    ev.insert_into(&mut failed_final);
                }
                let _ = logger.append(failed_final);
            }
            terminal_guard.write();
            // The RAII guard releases the slot on scope exit; sweep any
            // other stale slot this worker left behind.
            let _ = gate.reap_slots();
            // Explicit extension teardown before the early return, mirroring
            // the terminal path above.
            executor.shutdown_extensions().await;
            // Refresh `telemetry/stats.json` from the final session ledger so
            // the stats file stays current after every completed or failed
            // session (best-effort: a write failure never breaks the worker).
            refresh_telemetry_stats(state).await;
            Err(err_msg)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Completion, EngineError, Message, Metrics, ToolCall, ToolSchema};
    use crate::tools::FINISH_TOOL_NAME;
    use async_trait::async_trait;
    use std::collections::VecDeque;
    use std::path::PathBuf;

    struct ScriptedEngine {
        responses: tokio::sync::Mutex<VecDeque<Completion>>,
    }

    #[async_trait]
    impl ChatEngine for ScriptedEngine {
        async fn chat(
            &self,
            _messages: &[Message],
            _tools: &[ToolSchema],
            _stream: bool,
            _reasoning_effort: Option<&str>,
        ) -> Result<Completion, EngineError> {
            self.responses
                .lock()
                .await
                .pop_front()
                .ok_or_else(|| EngineError::Malformed("no scripted response".into()))
        }
    }

    fn tmp_state() -> (StateDir, PathBuf, crate::platform::TempDirGuard) {
        let guard = crate::platform::TempDirGuard::new("castor_worker_test");
        let dir = guard.path().to_path_buf();
        let state = StateDir::new(&dir);
        let _ = state.ensure();
        (state, dir, guard)
    }

    /// Pre-spawn failure paths share `fail_task_with_final_event`: the task
    /// becomes `failed` and a `final` event carrying its `taskId` is appended.
    #[tokio::test]
    async fn fail_task_with_final_event_logs_task_id_final_event() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create(
                "pre-spawn failure",
                dir.to_str().unwrap(),
                "sess_prespawn_fail",
            )
            .await
            .unwrap();
        let logger = EventLogger::new(&state, "sess_prespawn_fail");
        fail_task_with_final_event(&registry, &logger, &task_id, "baseline capture failed").await;

        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Failed);
        assert_eq!(rec.reason.as_deref(), Some("baseline capture failed"));
        let events = logger.read_all();
        let final_ev = events
            .iter()
            .rev()
            .find(|e| e["type"] == "final")
            .expect("pre-spawn failure must log a final event");
        assert_eq!(final_ev["taskId"], task_id);
        assert_eq!(final_ev["status"], "failed");
        assert_eq!(final_ev["reason"], "baseline capture failed");

        // An already-terminal task keeps its status and reason, and NO
        // duplicate `final` event is appended: only a successful transition
        // in `fail_task_with_final_event` may emit a final.
        let cancelled = registry
            .create(
                "pre-spawn failure after cancel",
                dir.to_str().unwrap(),
                "sess_prespawn_cancelled",
            )
            .await
            .unwrap();
        registry
            .transition(
                &cancelled,
                TaskStatus::Cancelled,
                Some("Cancelled by request.".into()),
            )
            .await
            .unwrap();
        let logger2 = EventLogger::new(&state, "sess_prespawn_cancelled");
        fail_task_with_final_event(&registry, &logger2, &cancelled, "launch stamp failed").await;
        // A second racing failure must also append nothing.
        fail_task_with_final_event(&registry, &logger2, &cancelled, "launch stamp failed again")
            .await;
        let rec2 = registry.get(&cancelled).await.unwrap();
        assert_eq!(rec2.status, TaskStatus::Cancelled);
        assert_eq!(rec2.reason.as_deref(), Some("Cancelled by request."));
        assert!(
            !logger2
                .read_all()
                .iter()
                .any(|e| e["type"] == "final"),
            "already-terminal task must not get a duplicate final event"
        );
        // The first successful transition above emitted exactly one final.
        assert_eq!(
            events
                .iter()
                .filter(|e| e["type"] == "final")
                .count(),
            1
        );
        // Unknown task: no transition, no final event, no panic.
        let logger3 = EventLogger::new(&state, "sess_missing");
        fail_task_with_final_event(&registry, &logger3, "task_missing", "boom").await;
        assert!(logger3.read_all().is_empty());
    }

    #[test]
    fn zzz_cleanup_isolated_cfg_dirs() {
        crate::config::cleanup_isolated_cfg_dirs();
    }

    /// Built-in defaults with the state dir pinned to the test's temp dir —
    /// never the live user config, so tests stay hermetic regardless of what
    /// `~/.castor/config.json` contains.
    fn default_test_config(dir: &std::path::Path) -> crate::config::Config {
        let loaded =
            crate::config::load_isolated_defaults().expect("builtin default config must load");
        // The isolated-config dir exists only to pin `CASTOR_STATE_DIR` during
        // the load; the config's state_dir is immediately overridden by the
        // test's own guard dir, so drop the isolated dir now instead of
        // relying on an end-of-run drain that races parallel test modules.
        crate::config::remove_isolated_cfg_dir(&loaded.config.state_dir);
        loaded.config.with_state_dir(dir.to_path_buf())
    }

    /// A non-DGI mock-engine config: the DGI gate off AND the engine port
    /// pinned to a dead port (`0`), so even a misconfigured gate can never
    /// probe a live engine on `127.0.0.1:18020`. Every test that exercises
    /// the worker pipeline with a mock engine (not the DGI gate itself)
    /// builds on this so it stays hermetic on dev machines with a live
    /// serving engine.
    fn hermetic_non_dgi_config(dir: &std::path::Path) -> crate::config::Config {
        let mut config = default_test_config(dir);
        config.dgi_enabled = false;
        config.ports.engine = 0;
        config
    }

    /// A scripted completion that ends the session via the explicit `finish`
    /// control-flow tool: the `summary` argument becomes the final report and
    /// the session lands in a single turn (no plain-text turn, which would
    /// otherwise be nudged now that the `finish` tool is advertised).
    fn finish_completion(summary: &str) -> Completion {
        Completion {
            content: String::new(),
            reasoning_content: None,
            tool_calls: vec![ToolCall {
                index: 0,
                id: "finish_1".to_string(),
                name: FINISH_TOOL_NAME.to_string(),
                arguments: format!(r#"{{"summary":{summary:?}}}"#),
            }],
            finish_reason: Some("tool_calls".to_string()),
            metrics: Metrics {
                ttft_ms: None,
                total_ms: 10.0,
                tokens_per_sec: None,
                prompt_tokens: None,
                cached_tokens: None,
                completion_tokens: None,
                reasoning_tokens: None,
                ..Metrics::default()
            },
        }
    }

    /// Minimal OpenAI-compatible mock chat response: a `finish` tool call
    /// carrying `summary`, as SSE when the request asked for streaming and as
    /// a plain JSON completion otherwise.
    fn mock_finish_chat_response(summary: &str, stream: bool) -> axum::response::Response {
        use axum::response::IntoResponse;
        let arguments = json!({"summary": summary}).to_string();
        if stream {
            use futures_util::{StreamExt, stream};
            let frames = [
                json!({
                    "choices": [{
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_finish",
                                "type": "function",
                                "function": {"name": "finish", "arguments": arguments}
                            }]
                        }
                    }]
                })
                .to_string(),
                json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}).to_string(),
                "[DONE]".to_string(),
            ];
            let chunks: Vec<axum::body::Bytes> = frames
                .iter()
                .map(|f| axum::body::Bytes::from(format!("data: {f}\n\n")))
                .collect();
            axum::body::Body::from_stream(stream::iter(chunks).map(Ok::<_, std::io::Error>))
                .into_response()
        } else {
            axum::Json(json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_finish",
                            "type": "function",
                            "function": {"name": "finish", "arguments": arguments}
                        }]
                    },
                    "finish_reason": "tool_calls"
                }]
            }))
            .into_response()
        }
    }

    /// Start a local mock OpenAI-compatible engine on an ephemeral loopback
    /// port: `GET /v1/models` lists `test-model` and
    /// `POST /v1/chat/completions` answers with a `finish` tool call carrying
    /// `summary`. Returns the `base_url` (`http://127.0.0.1:<port>/v1`).
    async fn start_mock_openai_engine(summary: &str) -> String {
        use axum::routing::{get, post};
        let summary = summary.to_string();
        let app = axum::Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    axum::Json(json!({"object": "list", "data": [{"id": "test-model"}]}))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move |axum::Json(body): axum::Json<serde_json::Value>| {
                    let summary = summary.clone();
                    async move {
                        let stream =
                            body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                        mock_finish_chat_response(&summary, stream)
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

    /// A timeout-config change rebuilds the probe client: the cache slot is
    /// keyed on the timeouts, so a changed `dgi_timeout_secs` replaces the
    /// slot with a freshly built client (a frozen client can never be handed
    /// back), while an unchanged config keeps serving the cached client.
    #[tokio::test]
    async fn dgi_http_client_rebuilds_when_timeout_config_changes() {
        let loaded =
            crate::config::load_isolated_defaults().expect("builtin default config must load");
        crate::config::remove_isolated_cfg_dir(&loaded.config.state_dir);
        let mut config = loaded.config;
        config.dgi_timeout_secs = 30;
        let (timeout, _client) = dgi_http_client_cached(config.dgi_timeout_secs).await;
        assert_eq!(timeout, std::time::Duration::from_secs(30));
        // Unchanged config: the cached client is reused.
        let (timeout, _client) = dgi_http_client_cached(config.dgi_timeout_secs).await;
        assert_eq!(timeout, std::time::Duration::from_secs(30));

        // Changed timeout config: the slot is replaced, not frozen.
        config.dgi_timeout_secs = 90;
        let (timeout, _client) = dgi_http_client_cached(config.dgi_timeout_secs).await;
        assert_eq!(timeout, std::time::Duration::from_secs(90));
        let (timeout, _client) = dgi_http_client_cached(config.dgi_timeout_secs).await;
        assert_eq!(timeout, std::time::Duration::from_secs(90));
    }

    /// `total_boot_ms` is the exact sum of the independent phase timings:
    /// slot wait is counted once and DGI/CPG are included.
    #[test]
    fn dispatch_boot_total_sums_each_phase_once() {
        let mut boot = BootTimings {
            canary_ms: 11,
            heal_ms: 7,
            dgi_ms: 13,
            cpg_ms: 5,
            slot_wait_ms: 17,
            total_boot_ms: 0,
        };
        boot.recompute_total();
        assert_eq!(boot.total_boot_ms, 53);
        boot.recompute_total();
        assert_eq!(
            boot.total_boot_ms, 53,
            "recompute must not accumulate across calls"
        );
        let event = dispatch_boot_event(&boot, "sess_boot", "task_boot");
        assert_eq!(event["total_boot_ms"], 53);
        assert_eq!(event["slot_wait_ms"], 17);
        assert_eq!(event["dgi_ms"], 13);
        assert_eq!(event["cpg_ms"], 5);
    }

    /// A long task's lease must stay alive past its original TTL while the
    /// worker heartbeat refresher runs; after it stops the lease is released.
    #[tokio::test]
    async fn lease_refresh_guard_keeps_lease_past_ttl() {
        let (state, _dir, _guard) = tmp_state();
        let state = StateDir::new(state.root());
        state.ensure().unwrap();
        let ttl_ms = 150;
        let lease = SessionLease::try_acquire_with_ttl(&state, "sess_worker_long", ttl_ms)
            .unwrap()
            .unwrap();
        let refresher = LeaseRefreshGuard::spawn_with(
            state.clone(),
            lease.lock_name().to_string(),
            30,
            ttl_ms,
        );
        tokio::time::sleep(std::time::Duration::from_millis(260)).await;
        assert!(
            SessionLease::try_acquire_with_ttl(&state, "sess_worker_long", ttl_ms)
                .unwrap()
                .is_none(),
            "heartbeat lease refresh must keep the session exclusive past the original TTL"
        );
        drop(refresher);
        drop(lease);
        assert!(
            SessionLease::try_acquire_with_ttl(&state, "sess_worker_long", ttl_ms)
                .unwrap()
                .is_some(),
            "lease must release when the worker finishes"
        );
    }

    /// A worker that never writes a terminal transition (a panic path) must
    /// not leave the task record stuck in `executing`: the drop guard fails
    /// the record with a clean message once the worker future is dropped.
    #[tokio::test]
    async fn terminal_guard_fails_a_non_terminal_record_on_drop() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("guard test", dir.to_str().unwrap(), "sess_guard")
            .await
            .unwrap();
        registry
            .transition(&task_id, TaskStatus::Executing, None)
            .await
            .unwrap();

        {
            let guard = TerminalTransitionGuard::new(registry.clone(), task_id.clone());
            // Dropped without any terminal write: simulates a panic exit.
            drop(guard);
        }
        // The guard's recovery runs on a spawned best-effort task; poll the
        // record until the transition lands (bounded, deterministic).
        let mut rec = registry.get(&task_id).await.unwrap();
        for _ in 0..100 {
            if rec.status.is_terminal() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            rec = registry.get(&task_id).await.unwrap();
        }
        assert_eq!(rec.status, TaskStatus::Failed);
        assert_eq!(
            rec.reason.as_deref(),
            Some("Worker aborted before completing the task.")
        );

        // An armed guard (terminal transition already written) changes
        // nothing on drop.
        let task_id2 = registry
            .create("armed guard", dir.to_str().unwrap(), "sess_guard2")
            .await
            .unwrap();
        registry
            .transition(&task_id2, TaskStatus::Executing, None)
            .await
            .unwrap();
        let guard = TerminalTransitionGuard::new(registry.clone(), task_id2.clone());
        registry
            .transition_with_output(
                &task_id2,
                TaskStatus::Completed,
                Some("done".into()),
                Some("the full report".into()),
            )
            .await
            .unwrap();
        drop(guard);
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let rec2 = registry.get(&task_id2).await.unwrap();
        assert_eq!(rec2.status, TaskStatus::Completed);
        // A clean `completed` record keeps the report in `output` alone;
        // `reason` is never duplicated there.
        assert_eq!(rec2.output.as_deref(), Some("the full report"));
        assert_eq!(rec2.reason, None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn run_job_happy_path_transitions_to_completed() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);

        let task_id = registry
            .create("write a test file", dir.to_str().unwrap(), "sess_1")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "write a test file".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_1".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "Task successfully finished.",
            )])),
        };

        let config = hermetic_non_dgi_config(&dir);

        let res = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap();
        assert_eq!(res, "Task successfully finished.");

        // Verify task record is Completed. A clean completion carries the
        // full report in `output` alone — `reason` stays empty so the
        // report is never duplicated on the wire.
        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Completed);
        assert_eq!(rec.output.as_deref(), Some("Task successfully finished."));
        assert_eq!(rec.reason, None);

        // Verify event log was written.
        let logger = EventLogger::new(&state, "sess_1");
        let events = logger.read_all();
        let session_start = events
            .iter()
            .find(|e| e["type"] == "session_start")
            .expect("session_start event present");
        // Unset dispatch effort: the ledger records the *effective* tier —
        // the configured session default (`high`) — so an operator reading
        // the ledger sees exactly what the engine received.
        assert_eq!(
            session_start["reasoning_effort"],
            serde_json::Value::String("high".to_string()),
            "session_start must carry the effective default tier when unset: {session_start}"
        );
        assert!(events.iter().any(|e| e["type"] == "final"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A completed worker persists its rendered receipt on the record. All
    /// async readers render that exact receipt and later workspace edits do
    /// not mutate it.
    #[tokio::test]
    async fn run_job_persists_completion_receipt_immutably() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let workspace = tempfile::tempdir().unwrap();
        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .arg("-C")
                .arg(workspace.path())
                .args(args)
                .output()
                .expect("git available");
            assert!(
                out.status.success(),
                "git {args:?}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        };
        git(&["init", "-q"]);
        git(&["config", "user.email", "t@t"]);
        git(&["config", "user.name", "t"]);
        std::fs::write(workspace.path().join("base.txt"), "base\n").unwrap();
        git(&["add", "base.txt"]);
        git(&["commit", "-qm", "init"]);
        let baseline = receipt::Baseline::capture(workspace.path());
        std::fs::write(workspace.path().join("base.txt"), "task edit\n").unwrap();

        let task_id = registry
            .create("receipt task", workspace.path().to_str().unwrap(), "sess_receipt")
            .await
            .unwrap();
        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "receipt task".into(),
            cwd: workspace.path().to_string_lossy().into_owned(),
            session_id: "sess_receipt".into(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };
        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "final answer",
            )])),
        };
        let config = hermetic_non_dgi_config(&dir);
        let res = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &baseline,
        )
        .await
        .unwrap();
        assert!(res.contains("final answer"), "{res}");
        assert!(res.contains("## Workspace Diff"), "{res}");
        assert!(res.contains("+task edit"), "{res}");

        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Completed);
        assert!(rec.receipt.is_some(), "receipt must be persisted on the record");
        let output = rec.output.as_deref().unwrap();
        assert_eq!(receipt::format_record_receipt(&rec, output), res);

        // Later workspace edits must not leak into the persisted receipt.
        std::fs::write(workspace.path().join("base.txt"), "later edit\n").unwrap();
        std::fs::write(workspace.path().join("later.txt"), "later file\n").unwrap();
        assert_eq!(receipt::format_record_receipt(&rec, output), res);
        assert!(!res.contains("later file"));
    }

    /// Worker, status, single wait, and batch render byte-identical output for
    /// completed records with and without final text - an empty final text is
    /// never replaced with a fabricated "Task completed." when a receipt exists.
    #[tokio::test]
    async fn worker_status_wait_batch_output_parity_including_empty_final_text() {
        for final_text in ["final answer", ""] {
            let (state, dir, _guard) = tmp_state();
            let registry = TaskRegistry::new(&state);
            let workspace = tempfile::tempdir().unwrap();
            let git = |args: &[&str]| {
                let out = std::process::Command::new("git")
                    .arg("-C")
                    .arg(workspace.path())
                    .args(args)
                    .output()
                    .expect("git available");
                assert!(
                    out.status.success(),
                    "git {args:?}: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
            };
            git(&["init", "-q"]);
            git(&["config", "user.email", "t@t"]);
            git(&["config", "user.name", "t"]);
            std::fs::write(workspace.path().join("base.txt"), "base\n").unwrap();
            git(&["add", "base.txt"]);
            git(&["commit", "-qm", "init"]);
            let baseline = receipt::Baseline::capture(workspace.path());
            std::fs::write(workspace.path().join("base.txt"), "task edit\n").unwrap();

            let task_id = registry
                .create("parity task", workspace.path().to_str().unwrap(), "sess_parity")
                .await
                .unwrap();
            let spec = JobSpec {
                task_id: task_id.clone(),
                prompt: "parity task".into(),
                cwd: workspace.path().to_string_lossy().into_owned(),
                session_id: "sess_parity".into(),
                reasoning_effort: None,
                extensions: None,
                skills: None,
                test_command: None,
                timeout_ms: None,
                overrides: Default::default(),
            };
            let engine = ScriptedEngine {
                responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                    final_text,
                )])),
            };
            let config = hermetic_non_dgi_config(&dir);
            let res = run_job_with_engine(
                &spec,
                &state,
                &config,
                &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
                None,
                &baseline,
            )
            .await
            .unwrap();
            assert!(res.contains("## Workspace Diff"), "{res}");
            assert!(res.contains("+task edit"), "{res}");
            if final_text.is_empty() {
                assert!(
                    !res.contains("Task completed."),
                    "empty final text must not be fabricated: {res}"
                );
                assert!(res.starts_with("## Workspace Diff"), "{res}");
            } else {
                assert!(res.starts_with(final_text), "{res}");
            }

            let rec = registry.get(&task_id).await.unwrap();
            assert_eq!(rec.status, TaskStatus::Completed);
            assert!(rec.receipt.is_some(), "receipt must be persisted");
            assert_eq!(
                rec.output.as_deref(),
                (!final_text.is_empty()).then_some(final_text)
            );

            let status = crate::mcp::status_text_with_slots(&state, 18021, &rec, None).await;
            let status_body = status.split_once('\n').map(|(_, b)| b).unwrap_or("");
            assert_eq!(status_body, res, "status must match worker byte-for-byte");
            let wait = crate::task::wait::task_body(&state, &rec);
            assert_eq!(
                wait["output"],
                serde_json::json!(res),
                "single wait must match worker byte-for-byte"
            );
            let batch = crate::task::wait::completed_receipt(&state, &rec);
            assert_eq!(
                batch["output"],
                serde_json::json!(res),
                "batch wait must match worker byte-for-byte"
            );
        }

        // Salvaged status too: status/wait/batch all render the shared
        // renderer identically for both output-present and empty-final cases.
        let (state, dir, _guard) = tmp_state();
        let base = crate::task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: "t_salvage_parity".into(),
            status: TaskStatus::CompletedWithSalvage,
            reason: None,
            output: Some("salvaged report".into()),
            prompt: "p".into(),
            cwd: dir.to_string_lossy().into_owned(),
            session_id: "sess_salvage_parity".into(),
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
            receipt: Some(crate::task::registry::TaskReceipt {
                diff: "## Workspace Diff\nsaved diff".into(),
                commands: "## Commands Executed\nsaved commands".into(),
            }),
        };
        for output in [Some("salvaged report"), None] {
            let mut rec = base.clone();
            rec.output = output.map(str::to_string);
            let expected = receipt::render_task_output(&state, &rec).unwrap();
            assert!(expected.contains("saved diff"), "{expected}");
            assert!(!expected.contains("Task completed."), "{expected}");
            let status = crate::mcp::status_text_with_slots(&state, 18021, &rec, None).await;
            let status_body = status.split_once('\n').map(|(_, b)| b).unwrap_or("");
            assert_eq!(status_body, expected, "salvage status parity");
            assert_eq!(
                crate::task::wait::task_body(&state, &rec)["output"],
                serde_json::json!(expected),
                "salvage wait parity"
            );
            assert_eq!(
                crate::task::wait::completed_receipt(&state, &rec)["output"],
                serde_json::json!(expected),
                "salvage batch parity"
            );
        }
    }

    /// Config-load failure in `run_job` still writes a `taskId`-bearing final
    /// ledger event and flips the record to `failed`.
    #[tokio::test]
    async fn run_job_config_load_failure_logs_task_id_final_event() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("bad config", dir.to_str().unwrap(), "sess_bad_cfg")
            .await
            .unwrap();
        std::fs::write(dir.join("config.json"), "{ not valid json").unwrap();

        let _lock = state_dir_env_lock().lock().await;
        // SAFETY: the lock serializes env mutation; no concurrent test reads
        // the environment while the pin is held.
        let prev = std::env::var("CASTOR_STATE_DIR").ok();
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "bad config".into(),
            cwd: dir.to_string_lossy().into_owned(),
            session_id: "sess_bad_cfg".into(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };
        let res = run_job(&spec, &receipt::Baseline::default()).await;
        match prev {
            Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
            None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
        }
        assert!(res.unwrap_err().contains("Config error"));

        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Failed);
        assert!(rec.reason.as_deref().unwrap_or("").contains("Config error"));
        let events = EventLogger::new(&state, "sess_bad_cfg").read_all();
        let final_ev = events
            .iter()
            .rev()
            .find(|e| e["type"] == "final")
            .expect("final event must be logged");
        assert_eq!(final_ev["taskId"], task_id);
        assert_eq!(final_ev["status"], "failed");
        assert!(
            final_ev["reason"]
                .as_str()
                .unwrap_or("")
                .contains("Config error")
        );
    }

    /// Break the lock directory so `acquire_slot` fails deterministically.
    fn break_locks(state: &StateDir) {
        let _ = std::fs::remove_dir_all(state.locks());
        std::fs::write(state.locks(), "not a directory").unwrap();
    }

    /// Acquire-slot failure in `run_job` logs a `taskId` final event and
    /// transitions the queued record to `failed`.
    #[tokio::test]
    async fn run_job_acquire_slot_failure_logs_task_id_final_event() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("slot fail", dir.to_str().unwrap(), "sess_slot_fail")
            .await
            .unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"launch_command": null, "base_url": "http://127.0.0.1:1/v1", "dgi_enabled": false}"#,
        )
        .unwrap();
        break_locks(&state);

        let _lock = state_dir_env_lock().lock().await;
        // SAFETY: the lock serializes env mutation; no concurrent test reads
        // the environment while the pin is held.
        let prev = std::env::var("CASTOR_STATE_DIR").ok();
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "slot fail".into(),
            cwd: dir.to_string_lossy().into_owned(),
            session_id: "sess_slot_fail".into(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };
        let res = run_job(&spec, &receipt::Baseline::default()).await;
        match prev {
            Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
            None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
        }
        let err = res.unwrap_err();
        assert!(err.contains("session lease"), "{err}");

        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Failed);
        assert_eq!(rec.reason.as_deref(), Some(err.as_str()));
        let events = EventLogger::new(&state, "sess_slot_fail").read_all();
        let final_ev = events
            .iter()
            .rev()
            .find(|e| e["type"] == "final")
            .expect("final event must be logged");
        assert_eq!(final_ev["taskId"], task_id);
        assert_eq!(final_ev["status"], "failed");
        assert!(final_ev["reason"].as_str().unwrap_or("").contains("session lease"));
    }

    /// Acquire-slot failure in `run_job_with_engine` logs a `taskId` final
    /// event and transitions the queued record to `failed`.
    #[tokio::test]
    async fn run_job_with_engine_acquire_slot_failure_logs_task_id_final_event() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("slot fail direct", dir.to_str().unwrap(), "sess_slot_fail_direct")
            .await
            .unwrap();
        break_locks(&state);

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "slot fail direct".into(),
            cwd: dir.to_string_lossy().into_owned(),
            session_id: "sess_slot_fail_direct".into(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };
        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::new()),
        };
        let config = hermetic_non_dgi_config(&dir);
        let err = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap_err();
        assert!(err.contains("session lease"), "{err}");

        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Failed);
        assert_eq!(rec.reason.as_deref(), Some(err.as_str()));
        let events = EventLogger::new(&state, "sess_slot_fail_direct").read_all();
        let final_ev = events
            .iter()
            .rev()
            .find(|e| e["type"] == "final")
            .expect("final event must be logged");
        assert_eq!(final_ev["taskId"], task_id);
        assert_eq!(final_ev["status"], "failed");
    }

    /// Regression: a task cancelled while its worker is still booting (before
    /// the Executing stamp) must NOT be resurrected to `executing` by the
    /// worker. The worker must observe the terminal `cancelled` record, release
    /// its slot, and exit — leaving the record terminal so the Trace UI never
    /// shows it as a live QUEUED/executing session again.
    #[tokio::test]
    async fn run_job_never_resurrects_a_cancelled_task() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);

        let task_id = registry
            .create("cancel race", dir.to_str().unwrap(), "sess_cancel_race")
            .await
            .unwrap();

        // Cancel before the worker ever starts (simulating a cancel that lands
        // during boot / slot wait).
        let rec = registry
            .cancel(&task_id, Some("Cancelled by request.".into()))
            .await
            .unwrap();
        assert_eq!(rec.status, TaskStatus::Cancelled);

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "cancel race".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_cancel_race".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        // A session that would complete instantly if the worker ran at all.
        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "should never run",
            )])),
        };

        let config = hermetic_non_dgi_config(&dir);

        let err = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .expect_err("a cancelled task must not execute");
        assert!(
            err.contains("cancelled"),
            "worker must exit with a cancel explanation, got: {err}"
        );

        // The record must still be terminal `cancelled` with `ended_at` — never
        // resurrected to executing/completed.
        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Cancelled);
        assert!(rec.ended_at.is_some());
        assert_eq!(rec.reason.as_deref(), Some("Cancelled by request."));
        // Never emit a duplicate `final` event for an already-cancelled task.
        let final_event_count = EventLogger::new(&state, "sess_cancel_race")
            .read_all()
            .into_iter()
            .filter(|e| e["type"] == "final")
            .count();
        assert!(
            final_event_count <= 1,
            "cancelled task must not accumulate duplicate final events: {final_event_count}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A model whose calibration record falls below the holdout quality floor
    /// must bypass the DGI probe without making any HTTP call (proven with a
    /// bound local TCP listener asserting zero accepted connections).
    #[tokio::test]
    async fn below_holdout_quality_floor_bypasses_dgi_without_http_call() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hits_bg = Arc::clone(&hits);
        let accept_task = tokio::spawn(async move {
            while let Ok((_stream, _)) = listener.accept().await {
                hits_bg.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        });

        let task_id = registry
            .create("dgi floor bypass", dir.to_str().unwrap(), "sess_dgi_floor")
            .await
            .unwrap();
        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "dgi floor bypass".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_floor".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let mut config = default_test_config(&dir);
        config.dgi_enabled = true;
        config.dgi_require_calibration = false;
        config.dgi_reject_margin = f64::NAN;
        config.base_url = Some(format!("http://{addr}/v1"));
        config.model = Some("muse-glimmer-1.5-30b".to_string());
        config.ports.engine = 0;

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "bypassed cleanly",
            )])),
        };
        let out = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .expect("below-floor model must bypass DGI and complete");
        assert!(out.contains("bypassed cleanly"), "unexpected output: {out}");
        assert_eq!(
            hits.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "below-floor DGI bypass must not make any HTTP call"
        );
        let events = EventLogger::new(&state, "sess_dgi_floor").read_all();
        let dgi_ev = events
            .iter()
            .find(|e| e["type"] == "dgi")
            .expect("dgi bypass event must be recorded");
        assert_eq!(dgi_ev["verdict"], "CALIBRATION_MISSING");
        assert_eq!(dgi_ev["policy"], "fail_open");

        accept_task.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// When a worker session terminates, the telemetry rollup re-derives the
    /// stats and persists `<state_dir>/telemetry/stats.json`, so the stats
    /// file stays current after every completed or failed session.
    #[tokio::test]
    async fn run_job_persists_telemetry_stats_json_on_session_end() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);

        let task_id = registry
            .create("telemetry stats test", dir.to_str().unwrap(), "sess_tel")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "telemetry stats test".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_tel".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "Task successfully finished.",
            )])),
        };

        let config = hermetic_non_dgi_config(&dir);

        let res = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap();
        assert_eq!(res, "Task successfully finished.");

        // The terminal session is projected into `telemetry/stats.json`.
        let stats_path = state.root().join("telemetry/stats.json");
        assert!(
            stats_path.exists(),
            "session termination must persist telemetry/stats.json"
        );
        let stats: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&stats_path).unwrap()).unwrap();
        assert_eq!(stats["live_sessions"], 1);
        assert_eq!(stats["total_tasks_completed"], 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A dispatch carrying a per-session `reasoning_effort` tier records the
    /// tier on the `session_start` event and threads it into
    /// [`runner::SessionOptions`] (which the runner forwards to the engine on
    /// every chat turn).
    #[tokio::test]
    async fn session_start_carries_reasoning_effort() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);

        let task_id = registry
            .create("effort test", dir.to_str().unwrap(), "sess_effort")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "effort test".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_effort".to_string(),
            reasoning_effort: Some("xhigh".to_string()),
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "done at xhigh",
            )])),
        };

        let config = hermetic_non_dgi_config(&dir);

        let res = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap();
        assert_eq!(res, "done at xhigh");

        // The session_start event carries the tier string.
        let logger = EventLogger::new(&state, "sess_effort");
        let events = logger.read_all();
        let session_start = events
            .iter()
            .find(|e| e["type"] == "session_start")
            .expect("session_start event present");
        assert_eq!(
            session_start["reasoning_effort"],
            serde_json::json!("xhigh"),
            "session_start must carry the tier string: {session_start}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn session_start_records_engine_provenance_once_per_session() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("provenance once", dir.to_str().unwrap(), "sess_prov_once")
            .await
            .unwrap();

        let mut spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "p".to_string(),
            cwd: dir.to_string_lossy().to_string(),
            session_id: "sess_prov_once".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion("ok")])),
        };
        let config = hermetic_non_dgi_config(&dir);

        run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap();
        let logger = EventLogger::new(&state, "sess_prov_once");
        let starts: Vec<_> = logger
            .read_all()
            .into_iter()
            .filter(|e| e["type"] == "session_start")
            .collect();
        assert_eq!(starts.len(), 1);
        let prov = &starts[0]["engine_provenance"];
        assert!(
            prov.is_object(),
            "first session_start must carry engine_provenance: {starts:?}"
        );
        assert!(prov.get("base_url").is_some());
        assert!(prov.get("cli_flags").is_some());

        // Warm dispatch to the same session: a *new* task on the same
        // session (the first task is `completed` / terminal and must never
        // be resurrected). `session_start` is emitted again (one per
        // dispatch), but it must NOT carry `engine_provenance` — the
        // ledger already recorded it on the first dispatch.
        spec.task_id = registry
            .create("second turn", dir.to_str().unwrap(), "sess_prov_once")
            .await
            .unwrap();
        spec.prompt = "second turn".to_string();
        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion("ok")])),
        };
        run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap();
        let events = logger.read_all();
        let starts: Vec<_> = events
            .iter()
            .filter(|e| e["type"] == "session_start")
            .collect();
        assert_eq!(starts.len(), 2, "warm dispatch re-emits session_start");
        assert!(
            starts[1].get("engine_provenance").is_none(),
            "warm dispatch session_start must not re-record engine_provenance: {starts:?}"
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| e.get("engine_provenance").is_some())
                .count(),
            1,
            "engine_provenance is recorded exactly once per session"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn session_start_null_provenance_in_ledger_does_not_defeat_once_per_session() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("provenance null repair", dir.to_str().unwrap(), "sess_prov_null")
            .await
            .unwrap();
        // Poison the ledger with a null provenance entry (the pre-fix bug
        // emitted exactly this). It must not count as recorded provenance.
        let logger = EventLogger::new(&state, "sess_prov_null");
        logger
            .append(json!({"type": "session_start", "engine_provenance": null}))
            .unwrap();

        let mut spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "p".to_string(),
            cwd: dir.to_string_lossy().to_string(),
            session_id: "sess_prov_null".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };
        let run_once = |spec: &JobSpec, state: &StateDir, config: &crate::config::Config| {
            let spec = spec.clone();
            let state = state.clone();
            let config = config.clone();
            async move {
                let engine = ScriptedEngine {
                    responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion("ok")])),
                };
                run_job_with_engine(
                    &spec,
                    &state,
                    &config,
                    &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
                    None,
                    &receipt::Baseline::default(),
                )
                .await
            }
        };
        let config = hermetic_non_dgi_config(&dir);
        run_once(&spec, &state, &config).await.unwrap();
        // Warm dispatch: a *new* task on the same session (the first
        // task is terminal and must never be resurrected); the repaired
        // object provenance must now suppress re-recording.
        spec.task_id = registry
            .create("provenance null repair warm", dir.to_str().unwrap(), "sess_prov_null")
            .await
            .unwrap();
        run_once(&spec, &state, &config).await.unwrap();

        let starts: Vec<_> = logger
            .read_all()
            .into_iter()
            .filter(|e| e["type"] == "session_start")
            .collect();
        assert_eq!(starts.len(), 3, "seed + two dispatches: {starts:?}");
        assert!(starts[1]["engine_provenance"].is_object(), "first dispatch must stamp an object provenance, not null: {starts:?}");
        assert!(starts[2].get("engine_provenance").is_none(), "warm dispatch must not re-record provenance after repair: {starts:?}");
        assert_eq!(
            starts
                .iter()
                .filter(|e| e["engine_provenance"].is_object())
                .count(),
            1,
            "exactly one non-null object provenance per session: {starts:?}"
        );
        let rec = registry.get(&task_id).await.unwrap();
        assert!(
            rec.serving_context.as_ref().is_some_and(|v| v.is_object()),
            "mirrored serving_context must be a non-null object: {:?}",
            rec.serving_context
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn session_start_serving_context_is_complete_once_and_visible_on_status() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("serving context", dir.to_str().unwrap(), "sess_ctx_once")
            .await
            .unwrap();
        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "p".to_string(),
            cwd: dir.to_string_lossy().to_string(),
            session_id: "sess_ctx_once".to_string(),
            reasoning_effort: Some("low".to_string()),
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };
        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion("ok")])),
        };
        let mut config = hermetic_non_dgi_config(&dir);
        config.active_profile = Some("custom-profile".to_string());
        config.model = Some("served-alias".to_string());
        config.max_context = Some(32768);
        config.max_slots = Some(4);
        config.launch_command =
            Some("C:\\engines\\engine.exe --api-key sk-super-secret --ctx 32768".to_string());
        config.reasoning_effort = "high".to_string();

        run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap();

        let logger = EventLogger::new(&state, "sess_ctx_once");
        let events = logger.read_all();
        let start = events
            .iter()
            .find(|e| e["type"] == "session_start")
            .expect("session_start present");
        let prov = &start["engine_provenance"];
        assert_eq!(prov["profile_name"], "custom-profile");
        assert_eq!(prov["base_url"], config.base_url.clone().unwrap());
        assert_eq!(prov["model"], "served-alias");
        assert_eq!(prov["served_model"], "served-alias");
        assert_eq!(prov["max_context"], 32768);
        assert_eq!(prov["max_slots"], 4);
        assert_eq!(
            prov["max_concurrent_tasks"],
            config.max_concurrent_tasks as u64
        );
        assert_eq!(prov["reasoning_effort"], "low");
        assert_eq!(prov["castor_version"], crate::CASTOR_VERSION);
        assert!(prov["castor_binary_sha256_prefix"].is_string());
        assert_eq!(prov["dgi_enabled"], false);
        assert!(prov["dgi_calibration"].is_null());
        assert_eq!(
            prov["cli_flags"],
            json!(["--api-key", "[REDACTED]", "--ctx", "32768"])
        );
        let ledger_text = serde_json::to_string(&events).unwrap();
        assert!(
            !ledger_text.contains("sk-super-secret"),
            "api key leaked into ledger: {ledger_text}"
        );

        // Mirrored once onto the task record and its status/wait body.
        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.serving_context.as_ref(), Some(prov));
        let body = crate::task::wait::task_body(&state, &rec);
        assert_eq!(&body["serving_context"], prov);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn run_job_records_engine_reported_build_and_model_in_serving_context() {
        use axum::routing::{get, post};
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let app = axum::Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    axum::Json(json!({
                        "object": "list",
                        "data": [{"id": "engine-reported-model"}]
                    }))
                }),
            )
            .route(
                "/version",
                get(|| async { axum::Json(json!({"version": "1.2.3"})) }),
            )
            .route(
                "/props",
                get(|| async { axum::Json(json!({"max_slots": 2})) }),
            )
            .route(
                "/v1/chat/completions",
                post(|axum::Json(body): axum::Json<serde_json::Value>| async move {
                    let stream = body
                        .get("stream")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    mock_finish_chat_response("ok", stream)
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        std::fs::write(
            dir.join("config.json"),
            json!({
                "base_url": format!("http://{addr}/v1"),
                "dgi_enabled": false,
                "active_profile": "audit-profile",
            })
            .to_string(),
        )
        .unwrap();

        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("engine reported", dir.to_str().unwrap(), "sess_engine_reported")
            .await
            .unwrap();
        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "p".to_string(),
            cwd: dir.to_string_lossy().to_string(),
            session_id: "sess_engine_reported".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };
        let prev = std::env::var("CASTOR_STATE_DIR").ok();
        // SAFETY: held under `state_dir_env_lock`; no concurrent env access.
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
        let result = run_job(&spec, &receipt::Baseline::default()).await;
        match prev {
            Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
            None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
        }
        assert_eq!(result.unwrap(), "ok");

        let logger = EventLogger::new(&state, "sess_engine_reported");
        let events = logger.read_all();
        let prov = &events
            .iter()
            .find(|e| e["type"] == "session_start")
            .expect("session_start present")["engine_provenance"];
        assert_eq!(prov["profile_name"], "audit-profile");
        assert_eq!(prov["engine_reported_model"], "engine-reported-model");
        assert_eq!(prov["served_model"], "engine-reported-model");
        assert_eq!(prov["engine_version"], "1.2.3");
        assert_eq!(prov["max_slots"], 2);

        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.serving_context.as_ref(), Some(prov));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Production delay schedule is bounded, doubles, caps, deterministic,
    /// and staggers sibling tasks dispatched in the same batch.
    #[test]
    fn auto_boot_retry_delays_are_bounded_and_staggered() {
        let a = auto_boot_retry_delays("task_a");
        assert_eq!(a.len(), AUTO_BOOT_RETRY_ATTEMPTS);
        for (attempt, delay) in a.iter().enumerate() {
            let base = AUTO_BOOT_RETRY_BASE_DELAY_MS
                .saturating_mul(1u64 << attempt)
                .min(AUTO_BOOT_RETRY_MAX_DELAY_MS);
            let ms = delay.as_millis() as u64;
            assert!(
                ms >= base && ms <= base + base / 2,
                "attempt {attempt} delay {ms}ms outside [{base}, {}]",
                base + base / 2
            );
        }
        assert_eq!(a, auto_boot_retry_delays("task_a"));
        let batch: std::collections::HashSet<[u64; AUTO_BOOT_RETRY_ATTEMPTS]> =
            ["w2c_split_kinds", "w2c_other_kinds", "w2c_q8_q4_and_quant", "task_a"]
                .into_iter()
                .map(|id| auto_boot_retry_delays(id).map(|d| d.as_millis() as u64))
                .collect();
        assert!(
            batch.len() > 1,
            "sibling task ids must not all share one retry schedule"
        );
    }

    #[test]
    fn only_readiness_failures_are_retryable_for_auto_boot() {
        use crate::engine::LifecycleError;
        assert!(is_retryable_auto_boot_error(&LifecycleError::Readiness(
            "connection refused".into()
        )));
        assert!(!is_retryable_auto_boot_error(
            &LifecycleError::NoLaunchCommand
        ));
        assert!(!is_retryable_auto_boot_error(
            &LifecycleError::LaunchExitedEarly {
                detail: "exited".into()
            }
        ));
        assert!(!is_retryable_auto_boot_error(
            &LifecycleError::BootTimeout {
                secs: 180,
                detail: "timeout".into()
            }
        ));
        assert!(!is_retryable_auto_boot_error(&LifecycleError::Stop(
            "stop failed".into()
        )));
    }

    /// A readiness probe that fails once then succeeds: the auto-boot retry
    /// loop retries with its backoff schedule and returns Ok.
    #[tokio::test]
    async fn auto_boot_readiness_retries_until_engine_is_ready() {
        use axum::response::IntoResponse;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (state, _dir, _guard) = tmp_state();
        let model_hits = Arc::new(AtomicUsize::new(0));
        let model_hits_handler = model_hits.clone();
        let app = axum::Router::new().fallback(move |uri: axum::http::Uri| {
            let model_hits = model_hits_handler.clone();
            async move {
                if uri.path().ends_with("/models") {
                    let n = model_hits.fetch_add(1, Ordering::SeqCst);
                    // Two readiness probes run per unmanaged ensure_running
                    // (canary + readiness), so fail the whole first attempt and
                    // succeed on the second.
                    if n >= 2 {
                        return axum::Json(json!({
                            "data": [{"id": "test-model"}]
                        }))
                        .into_response();
                    }
                }
                (axum::http::StatusCode::SERVICE_UNAVAILABLE, "warming up").into_response()
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut config = hermetic_non_dgi_config(state.root());
        config.base_url = Some(format!("http://{addr}/v1"));
        config.model = Some("test-model".into());
        let lc = crate::engine::EngineLifecycle::new(&config, &state);
        let delays = [
            std::time::Duration::from_millis(10),
            std::time::Duration::from_millis(10),
        ];
        ensure_running_with_retry(&lc, "retry_ok", &delays)
            .await
            .expect("readiness must retry through the warming-up probe");
        assert_eq!(
            model_hits.load(Ordering::SeqCst),
            3,
            "first ensure_running attempt fails (canary + readiness), retry succeeds"
        );
    }

    /// Persistent readiness failure stops after the bounded schedule and
    /// returns the readiness error (no unbounded retry loop).
    #[tokio::test]
    async fn auto_boot_readiness_retries_are_bounded() {
        use axum::response::IntoResponse;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (state, _dir, _guard) = tmp_state();
        let model_hits = Arc::new(AtomicUsize::new(0));
        let model_hits_handler = model_hits.clone();
        let app = axum::Router::new().fallback(move |uri: axum::http::Uri| {
            let model_hits = model_hits_handler.clone();
            async move {
                if uri.path().ends_with("/models") {
                    model_hits.fetch_add(1, Ordering::SeqCst);
                }
                (axum::http::StatusCode::SERVICE_UNAVAILABLE, "down").into_response()
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut config = hermetic_non_dgi_config(state.root());
        config.base_url = Some(format!("http://{addr}/v1"));
        config.model = Some("test-model".into());
        let lc = crate::engine::EngineLifecycle::new(&config, &state);
        let delays = [
            std::time::Duration::from_millis(5),
            std::time::Duration::from_millis(5),
        ];
        let err = ensure_running_with_retry(&lc, "retry_bounded", &delays)
            .await
            .expect_err("persistent readiness failure must surface");
        assert!(
            matches!(err, crate::engine::LifecycleError::Readiness(_)),
            "expected a readiness error, got: {err}"
        );
        assert_eq!(
            model_hits.load(Ordering::SeqCst),
            2 * (delays.len() + 1),
            "two readiness probes per attempt x (initial + bounded retries), then stop"
        );
    }

    #[tokio::test]
    async fn run_job_marks_task_failed_when_auto_boot_fails() {
        let _guard = crate::platform::TempDirGuard::new("test_boot_fail");
        let dir = _guard.path().to_path_buf();
        let state = StateDir::new(&dir);
        state.ensure().unwrap();

        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("failing boot task", "test", "sess_boot_fail")
            .await
            .unwrap();

        // The production `run_job` path loads config from `CASTOR_STATE_DIR`:
        // pin it to this temp dir with a hermetic config (no launch command,
        // an unreachable engine URL) so the boot readiness gate fails fast.
        std::fs::write(
            dir.join("config.json"),
            r#"{"launch_command": null, "base_url": "http://127.0.0.1:1/v1"}"#,
        )
        .unwrap();
        let _lock = state_dir_env_lock().lock().await;
        // SAFETY: the lock serializes env mutation; no concurrent test
        // reads the environment while the pin is held.
        let prev = std::env::var("CASTOR_STATE_DIR").ok();
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "failing boot task".into(),
            cwd: "test".into(),
            session_id: "sess_boot_fail".into(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let res = run_job(&spec, &receipt::Baseline::default()).await;

        match prev {
            Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
            None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
        }

        assert!(res.is_err());
        assert!(res.unwrap_err().contains("Engine auto-boot failed"));

        let rec = registry.get(&task_id).await.expect("task record exists");
        assert_eq!(rec.status, TaskStatus::Failed);
        assert!(rec.reason.unwrap().contains("Engine auto-boot failed"));

        // A failed auto-boot must leave a taskId-bearing final event in the
        // session ledger (never a silent ledger with no terminal event).
        let events = EventLogger::new(&state, "sess_boot_fail").read_all();
        let final_ev = events
            .iter()
            .rev()
            .find(|e| e["type"] == "final")
            .expect("auto-boot failure must append a final event");
        assert_eq!(final_ev["taskId"], task_id);
        assert_eq!(final_ev["status"], "failed");
        assert!(
            final_ev["reason"]
                .as_str()
                .unwrap_or_default()
                .contains("Engine auto-boot failed"),
            "final reason must carry the auto-boot failure: {final_ev}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `abort_in_process_worker` aborts a live in-process task cleanly:
    /// the spawned task parks forever, its abort handle is registered under
    /// the task id, and the abort drops it without ever completing.
    #[tokio::test]
    async fn abort_in_process_worker_aborts_a_live_task() {
        let handle = tokio::spawn(std::future::pending::<()>());
        register_in_process_worker("abort_target", handle.abort_handle());

        abort_in_process_worker("abort_target");

        let join = tokio::time::timeout(std::time::Duration::from_secs(5), handle)
            .await
            .expect("the aborted task must finish promptly")
            .expect_err("an aborted task surfaces as a JoinError");
        assert!(join.is_cancelled());
        // The entry is gone: a second abort is a clean no-op.
        abort_in_process_worker("abort_target");
    }

    /// `abort_all_in_process_workers` aborts every registered worker and
    /// empties the registry; the map is reusable for later dispatches.
    #[tokio::test]
    async fn abort_all_in_process_workers_clears_the_registry() {
        let h1 = tokio::spawn(std::future::pending::<()>());
        let h2 = tokio::spawn(std::future::pending::<()>());
        register_in_process_worker("abort_all_a", h1.abort_handle());
        register_in_process_worker("abort_all_b", h2.abort_handle());

        abort_all_in_process_workers();

        for h in [h1, h2] {
            let join = tokio::time::timeout(std::time::Duration::from_secs(5), h)
                .await
                .expect("both tasks must be aborted")
                .expect_err("an aborted task surfaces as a JoinError");
            assert!(join.is_cancelled());
        }
        assert!(worker_registry().lock().unwrap().is_empty());

        // The registry is reusable: a fresh registration/removal cycle works.
        let h3 = tokio::spawn(std::future::pending::<()>());
        register_in_process_worker("abort_all_c", h3.abort_handle());
        remove_in_process_worker("abort_all_c");
        assert!(worker_registry().lock().unwrap().is_empty());
        h3.abort();
    }

    /// End-to-end in-process dispatch: `spawn_in_process_worker` runs the
    /// job inside this process (no child binary) — the task record reaches a
    /// terminal state and the worker registry drains. A dispatch whose engine
    /// is unreachable fails fast with a typed error, which is exactly the
    /// observable proof that the spec executed in-process.
    #[tokio::test]
    async fn spawn_in_process_worker_completes_without_a_child_process() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("in-process dispatch", dir.to_str().unwrap(), "sess_inproc")
            .await
            .unwrap();

        // Pin the config `run_job` loads: an unreachable engine (closed
        // port, no launch command, DGI off) makes the session fail fast and
        // deterministically.
        std::fs::write(
            dir.join("config.json"),
            r#"{"launch_command": null, "base_url": "http://127.0.0.1:1/v1", "dgi_enabled": false}"#,
        )
        .unwrap();
        let _lock = state_dir_env_lock().lock().await;
        // SAFETY: the lock serializes env mutation; no concurrent test reads
        // the environment while the pin is held.
        let prev = std::env::var("CASTOR_STATE_DIR").ok();
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "in-process dispatch".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_inproc".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: Some(10_000),
            overrides: Default::default(),
        };

        let handle = spawn_in_process_worker(spec, receipt::Baseline::default());
        let res = tokio::time::timeout(std::time::Duration::from_secs(30), handle)
            .await
            .expect("the in-process worker must finish within the test budget");
        let inner = res.expect("the worker task itself must not panic or hang");
        let err = inner.expect_err("an unreachable engine must fail the dispatch");
        assert!(
            err.contains("Engine auto-boot failed"),
            "the failure must name the engine boot gate: {err}"
        );

        match prev {
            Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
            None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
        }

        // The task record is terminal (the worker mirrored the failure) and
        // the registry holds no lingering entry for it.
        let rec = registry.get(&task_id).await.expect("task record exists");
        assert!(
            rec.status.is_terminal(),
            "status must be terminal: {}",
            rec.status
        );
        assert!(worker_registry().lock().unwrap().get(&task_id).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `spawn_in_process_worker` registers the task's abort handle under its
    /// task id before returning, so `abort_in_process_worker` aborts a live
    /// in-flight worker immediately: the task is cancelled mid-run, and its
    /// registry entry is dropped by the task's RAII guard.
    #[tokio::test]
    async fn spawn_in_process_worker_abort_handle_aborts_a_live_worker() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("abort-race", dir.to_str().unwrap(), "sess_abort")
            .await
            .unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"launch_command": null, "base_url": "http://127.0.0.1:1/v1", "dgi_enabled": false}"#,
        )
        .unwrap();
        let _lock = state_dir_env_lock().lock().await;
        // SAFETY: the lock serializes env mutation; no concurrent test reads
        // the environment while the pin is held.
        let prev = std::env::var("CASTOR_STATE_DIR").ok();
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "abort-race".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_abort".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: Some(10_000),
            overrides: Default::default(),
        };

        let handle = spawn_in_process_worker(spec, receipt::Baseline::default());
        // The registration is live the instant `spawn_in_process_worker`
        // returns: cancelling by id aborts the in-flight worker.
        assert!(
            worker_registry().lock().unwrap().contains_key(&task_id),
            "the spawn must register the abort handle before returning"
        );
        abort_in_process_worker(&task_id);
        let join = tokio::time::timeout(std::time::Duration::from_secs(5), handle)
            .await
            .expect("the aborted worker must finish promptly")
            .expect_err("an aborted worker surfaces as a JoinError");
        assert!(join.is_cancelled());
        // The task's RAII guard removed its registry entry on abort.
        assert!(
            worker_registry().lock().unwrap().get(&task_id).is_none(),
            "an aborted worker must not leave a registry entry behind"
        );

        match prev {
            Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
            None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression guard for the KV-prefix ordering invariant: the assembled
    /// worker system prompt MUST place the static persona at byte 0, then the
    /// `[Workspace]` root block, then the deterministic `[Workspace Skeleton]`,
    /// and finally the active-skills index (lowest → highest churn). This is
    /// what keeps the Turn-1 prefix byte-for-byte stable across sessions so the
    /// KV cache hits. Any reordering here silently degrades prefix reuse.
    #[test]
    fn system_prompt_prefix_ordering_is_stable_and_ordered() {
        let root = std::path::PathBuf::from("/work/repo");
        let skeleton = "[Workspace Skeleton]\n- src/\n- Cargo.toml\n- CLAUDE.md\n";

        let skills = vec![
            crate::skills::Skill {
                name: "canary-test-staging".into(),
                description: "Stage changes behind a targeted test file".into(),
                path: std::path::PathBuf::from("/work/repo/skills/canary-test-staging/SKILL.md"),
            },
            crate::skills::Skill {
                name: "hypothesis-generation".into(),
                description: "Structured root-cause hypothesis generation".into(),
                path: std::path::PathBuf::from("/work/repo/skills/hypothesis-generation/SKILL.md"),
            },
        ];
        let skills_index = skills::render_index(&skills);
        let prompt = build_worker_system_prompt(&root, true, skeleton, &skills_index);

        // (a) The static persona is byte-0 and is the FIRST text in the prompt.
        let persona = "You are Castor, an autonomous senior peer engineer";
        assert!(
            prompt.starts_with(persona),
            "persona must be byte 0, got prefix: {prompt:?}"
        );

        // Every section must appear, and each strictly after the last (ordering).
        let workspace = "[Workspace]\nRoot: /work/repo";
        let skeleton_marker = "[Workspace Skeleton]";
        // The skills index block is the `render_index` header (present-state
        // truth is a lowercase, unbracketed "Available skills." line).
        let skills_marker = "Available skills.";

        let p_persona = prompt.find(persona).expect("persona present");
        let p_workspace = prompt.find(workspace).expect("[Workspace] block present");
        let p_skeleton = prompt
            .find(skeleton_marker)
            .expect("[Workspace Skeleton] present");
        let p_skills = prompt.find(skills_marker).expect("skills index present");

        assert_eq!(p_persona, 0, "persona must start at byte 0");
        assert!(
            p_persona < p_workspace,
            "persona must precede [Workspace] (got persona={p_persona}, workspace={p_workspace})"
        );
        assert!(
            p_workspace < p_skeleton,
            "[Workspace] must precede [Workspace Skeleton] (got workspace={p_workspace}, skeleton={p_skeleton})"
        );
        assert!(
            p_skeleton < p_skills,
            "[Workspace Skeleton] must precede the skills index (got skeleton={p_skeleton}, skills={p_skills})"
        );

        // The `[Workspace]` block carries the exact root, and the skeleton
        // header is immediately followed by its deterministic entries.
        assert!(
            prompt.contains("\n\n[Workspace]\nRoot: /work/repo\n[Workspace Skeleton]\n- src/\n- Cargo.toml\n- CLAUDE.md\n"),
            "root and skeleton must be contiguous with a single newline join"
        );

        // The skills index is the terminal block (after the skeleton).
        let skills_suffix = &prompt[p_skills..];
        assert!(
            skills_suffix.contains("- canary-test-staging:")
                && skills_suffix.contains("- hypothesis-generation:"),
            "skills index must list every active skill: {skills_suffix}"
        );
    }

    /// When the workspace-skeleton prefix is disabled, the prompt still opens
    /// with the persona at byte 0, keeps the `[Workspace]` root, and omits the
    /// skeleton block entirely (but still appends the skills index).
    #[test]
    fn system_prompt_without_skeleton_still_ordered() {
        let root = std::path::PathBuf::from("/work/repo");
        let skills_index = skills::render_index(&[crate::skills::Skill {
            name: "hypothesis-generation".into(),
            description: "Structured root-cause hypothesis generation".into(),
            path: std::path::PathBuf::from("/work/repo/skills/hypothesis-generation/SKILL.md"),
        }]);

        // skeleton_enabled=false: even a non-empty skeleton string is ignored.
        let prompt = build_worker_system_prompt(
            &root,
            false,
            "[Workspace Skeleton]\n- src/\n",
            &skills_index,
        );

        assert!(prompt.starts_with("You are Castor, an autonomous senior peer engineer"));
        let p_workspace = prompt
            .find("[Workspace]\nRoot: /work/repo")
            .expect("workspace present");
        let p_skills = prompt
            .find("Available skills.")
            .expect("skills index present");
        assert!(
            p_workspace < p_skills,
            "[Workspace] must precede the skills index when skeleton is disabled"
        );
        assert!(
            !prompt.contains("[Workspace Skeleton]"),
            "skeleton must be omitted when disabled"
        );
    }

    /// The standing `Security & Authority` invariant must be present in the
    /// static (low-churn) persona block: it makes tool denials *binding*,
    /// forbids the `bash`/path bypass, and defines the escalation path to the
    /// caller or operator. This is the normative half of the denial protocol
    /// (the other half is the directive carried by each denial message).
    #[test]
    fn system_prompt_defines_binding_denial_authority() {
        let root = std::path::PathBuf::from("/work/repo");
        let prompt = build_worker_system_prompt(&root, false, "", "");

        assert!(
            prompt.contains("Security & Authority:"),
            "invariant missing: {prompt}"
        );
        for needle in [
            "binding policy decisions",
            "Never route around",
            "`bash`/`cat`/`cp`/`mv`/`tee`",
            "report the constraint",
            "your caller or the operator",
        ] {
            assert!(
                prompt.contains(needle),
                "invariant missing '{needle}': {prompt}"
            );
        }
        // The invariant sits in the static persona block: before [Workspace]
        // (byte-0 persona) and after the tool-routing list.
        let p_inv = prompt
            .find("Security & Authority:")
            .expect("invariant present");
        let p_workspace = prompt.find("[Workspace]").expect("workspace present");
        assert!(
            p_inv < p_workspace,
            "invariant must sit in the static block, before [Workspace]"
        );
    }

    #[tokio::test]
    async fn status_simplification_exhausted_reasoning_marks_task_completed_with_salvage() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("task reasoning fail", dir.to_str().unwrap(), "sess_fail")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "solve task".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_fail".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![
                Completion {
                    content: "".to_string(),
                    reasoning_content: Some("infinite thoughts...".into()),
                    tool_calls: Vec::new(),
                    finish_reason: Some("length".to_string()),
                    metrics: Metrics {
                        ttft_ms: None,
                        total_ms: 10.0,
                        tokens_per_sec: None,
                        prompt_tokens: None,
                        cached_tokens: None,
                        completion_tokens: None,
                        reasoning_tokens: None,
                        ..Metrics::default()
                    },
                },
                Completion {
                    content: "Salvage summary: reasoning ceiling hit".to_string(),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    finish_reason: Some("stop".to_string()),
                    metrics: Metrics {
                        ttft_ms: None,
                        total_ms: 10.0,
                        tokens_per_sec: None,
                        prompt_tokens: None,
                        cached_tokens: None,
                        completion_tokens: None,
                        reasoning_tokens: None,
                        ..Metrics::default()
                    },
                },
            ])),
        };

        let config = hermetic_non_dgi_config(&dir);
        // This test exercises the salvage path, not the gate: the helper
        // already keeps DGI off so the dispatch never probes a live engine.

        let res = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap();
        assert!(res.contains("Salvage summary: reasoning ceiling hit"));

        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::CompletedWithSalvage);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn run_job_with_engine_fails_fast_when_dgi_probe_fails() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi fail fast", dir.to_str().unwrap(), "sess_dgi_fail")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "fix something".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_fail".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        // Bind and drop an ephemeral listener so connection refuses immediately.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut config = hermetic_non_dgi_config(&dir);
        config.base_url = Some(format!("http://127.0.0.1:{closed_port}/v1"));
        config.model = Some("test-model".to_string());
        config.dgi_enabled = true;
        config.dgi_reject_margin_explicit = true;

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::new()),
        };

        let err = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap_err();
        assert!(
            err.starts_with("DgiProbeError:"),
            "expected DgiProbeError fail-fast, got: {err}"
        );

        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Failed);
        assert!(rec.reason.unwrap().starts_with("DgiProbeError:"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A DGI-rejected dispatch must (a) flip the task to
    /// `RejectedDecomposition`, (b) never run the engine, and (c) leave a
    /// `dgi` REJECT event in the session ledger (the EventLogger is created
    /// before the gate precisely so rejections are explainable).
    #[tokio::test]
    async fn run_job_with_engine_rejects_monolith_and_logs_dgi_event() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi reject", dir.to_str().unwrap(), "sess_dgi_reject")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "rewrite everything".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_reject".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        // Stub engine whose probe returns OVERLOADED.
        use axum::Json;
        use axum::Router;
        use axum::routing::post;
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                Json(serde_json::json!({
                    "choices": [{
                        "finish_reason": "length",
                        "message": {"content": "OVER"},
                        "logprobs": {"content": [{
                            "token": "OVER", "logprob": -0.2,
                            "top_logprobs": [
                                {"token": "OVER", "logprob": -0.2},
                                {"token": "AD", "logprob": -3.0}
                            ]
                        }]}
                    }]
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let mut config = hermetic_non_dgi_config(&dir);
        config.base_url = Some(format!("http://{addr}/v1"));
        config.model = Some("test-model".to_string());
        config.dgi_enabled = true;
        config.dgi_reject_margin_explicit = true;

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "should never run",
            )])),
        };

        let err = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .expect_err("a rejected dispatch must fail fast");
        assert!(
            err.starts_with("DecompositionGateRejected:"),
            "expected gate rejection, got: {err}"
        );

        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::RejectedDecomposition);

        // The ledger must carry the gate rejection event.
        let ledger = state
            .sessions()
            .join("sess_dgi_reject")
            .join("events.jsonl");
        let raw = std::fs::read_to_string(&ledger).expect("ledger must exist");
        let dgi_events: Vec<&str> = raw
            .lines()
            .filter(|l| l.contains("\"type\":\"dgi\""))
            .collect();
        assert!(
            !dgi_events.is_empty(),
            "rejected dispatch must log a dgi event, ledger was: {raw}"
        );
        assert!(
            dgi_events[0].contains("REJECT"),
            "dgi event must record REJECT, got: {}",
            dgi_events[0]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// One-sided top_logprobs (ADMIT only, OVERLOADED absent) is an
    /// ambiguous probe outcome. Default policy fails open: the dispatch runs,
    /// the ledger carries a distinct AMBIGUOUS event with null margin, and it
    /// is never recorded as a calibrated ADMIT statistic.
    #[tokio::test]
    async fn dgi_ambiguous_probe_fails_open_by_default() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi ambiguous fail open", dir.to_str().unwrap(), "sess_dgi_amb_fo")
            .await
            .unwrap();
        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "fix something".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_amb_fo".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        use axum::Json;
        use axum::Router;
        use axum::routing::post;
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                Json(serde_json::json!({
                    "choices": [{
                        "finish_reason": "length",
                        "message": {"content": "AD"},
                        "logprobs": {"content": [{
                            "token": "AD", "logprob": -0.1,
                            "top_logprobs": [
                                {"token": "AD", "logprob": -0.1},
                                {"token": "The", "logprob": -4.0}
                            ]
                        }]}
                    }]
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let mut config = hermetic_non_dgi_config(&dir);
        config.base_url = Some(format!("http://{addr}/v1"));
        config.model = Some("test-model".to_string());
        config.dgi_enabled = true;
        config.dgi_reject_margin_explicit = true;
        config.dgi_reject_margin = -1.5;
        config.dgi_require_calibration = false;

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "admitted despite ambiguous probe",
            )])),
        };
        let res = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .expect("default policy must admit an ambiguous probe");
        assert_eq!(res, "admitted despite ambiguous probe");
        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Completed);
        let raw = std::fs::read_to_string(
            state
                .sessions()
                .join("sess_dgi_amb_fo")
                .join("events.jsonl"),
        )
        .expect("ledger must exist");
        assert!(
            raw.contains("\"verdict\":\"AMBIGUOUS\"")
                && raw.contains("\"source\":\"ambiguous_one_sided\"")
                && raw.contains("\"policy\":\"fail_open\"")
                && raw.contains("\"outcome\":\"ADMIT\"")
                && raw.contains("\"margin\":null"),
            "ambiguous fail-open must log a distinct AMBIGUOUS event, ledger was: {raw}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Explicit strict mode (`dgi_require_calibration = true`) fails closed
    /// on an ambiguous probe with `DgiAmbiguousError` and a distinct ledger
    /// event.
    #[tokio::test]
    async fn dgi_ambiguous_probe_fails_closed_in_strict_mode() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi ambiguous fail closed", dir.to_str().unwrap(), "sess_dgi_amb_fc")
            .await
            .unwrap();
        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "fix something".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_amb_fc".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        use axum::Json;
        use axum::Router;
        use axum::routing::post;
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                Json(serde_json::json!({
                    "choices": [{
                        "finish_reason": "length",
                        "message": {"content": "OVER"},
                        "logprobs": {"content": [{
                            "token": "OVER", "logprob": -0.1,
                            "top_logprobs": [
                                {"token": "OVER", "logprob": -0.1},
                                {"token": "The", "logprob": -4.0}
                            ]
                        }]}
                    }]
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let mut config = hermetic_non_dgi_config(&dir);
        config.base_url = Some(format!("http://{addr}/v1"));
        config.model = Some("test-model".to_string());
        config.dgi_enabled = true;
        config.dgi_reject_margin_explicit = true;
        config.dgi_reject_margin = -1.5;
        config.dgi_require_calibration = true;

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::new()),
        };
        let err = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .expect_err("strict mode must fail closed on an ambiguous probe");
        assert!(
            err.starts_with("DgiAmbiguousError:"),
            "expected DgiAmbiguousError, got: {err}"
        );
        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Failed);
        let raw = std::fs::read_to_string(
            state
                .sessions()
                .join("sess_dgi_amb_fc")
                .join("events.jsonl"),
        )
        .expect("ledger must exist");
        assert!(
            raw.contains("\"verdict\":\"AMBIGUOUS\"")
                && raw.contains("\"source\":\"ambiguous_one_sided\"")
                && raw.contains("\"policy\":\"fail_closed\"")
                && raw.contains("\"outcome\":\"REJECT\""),
            "ambiguous strict mode must log a fail_closed AMBIGUOUS event, ledger was: {raw}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A probe error must also land a `dgi` PROBE_ERROR event in the ledger
    /// before the task flips to Failed (terminal-event guarantee).
    #[tokio::test]
    async fn run_job_with_engine_logs_dgi_probe_error_event() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi probe error", dir.to_str().unwrap(), "sess_dgi_perr")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "fix something".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_perr".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        // Bind and drop an ephemeral listener so connection refuses immediately.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut config = hermetic_non_dgi_config(&dir);
        config.base_url = Some(format!("http://127.0.0.1:{closed_port}/v1"));
        config.model = Some("test-model".to_string());
        config.dgi_enabled = true;
        config.dgi_reject_margin_explicit = true;

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::new()),
        };

        let err = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap_err();
        assert!(err.starts_with("DgiProbeError:"), "got: {err}");

        let ledger = state.sessions().join("sess_dgi_perr").join("events.jsonl");
        let raw = std::fs::read_to_string(&ledger).expect("ledger must exist");
        assert!(
            raw.contains("\"type\":\"dgi\"") && raw.contains("PROBE_ERROR"),
            "probe error must log a dgi PROBE_ERROR event, ledger was: {raw}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Default config: no calibration record exists yet for the serving model,
    /// so the gate must NOT reject every dispatch. It fails open with a loud
    /// warning and a CALIBRATION_MISSING ledger event, and the normal job
    /// succeeds. (No hidden margin override / fixture.)
    #[tokio::test]
    async fn default_config_job_succeeds_without_calibration_record() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi default no calibration", dir.to_str().unwrap(), "sess_dgi_default")
            .await
            .unwrap();
        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "fix something".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_default".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        // Built-in defaults only (dgi_enabled=true, dgi_fail_open=false,
        // dgi_require_calibration=false, no explicit margin).
        let mut config = default_test_config(&dir);
        config.base_url = Some("http://127.0.0.1:1/v1".to_string());
        config.model = Some("uncalibrated-test-model".to_string());
        config.dgi_enabled = true;
        assert!(!config.dgi_require_calibration);
        assert!(!config.dgi_reject_margin_explicit);

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "admitted with default fail-open calibration policy",
            )])),
        };
        let res = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .expect("default-config job must succeed when no calibration record exists");
        assert_eq!(res, "admitted with default fail-open calibration policy");
        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Completed);
        let raw = std::fs::read_to_string(
            state
                .sessions()
                .join("sess_dgi_default")
                .join("events.jsonl"),
        )
        .expect("ledger must exist");
        assert!(
            raw.contains("\"verdict\":\"CALIBRATION_MISSING\"")
                && raw.contains("\"source\":\"calibration_error\"")
                && raw.contains("\"policy\":\"fail_open\""),
            "missing calibration default must log a loud fail-open calibration event, ledger was: {raw}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Explicit strict mode (`dgi_require_calibration = true`): without a
    /// matching calibration record and without an explicit margin override,
    /// the gate fails closed with a `DgiCalibrationError` instead of silently
    /// using a default/foreign-model margin, and records the calibration_error
    /// event in the ledger.
    #[tokio::test]
    async fn dgi_missing_calibration_fails_closed_when_required() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi calibration fail closed", dir.to_str().unwrap(), "sess_dgi_cal_fc")
            .await
            .unwrap();
        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "fix something".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_cal_fc".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let mut config = hermetic_non_dgi_config(&dir);
        config.base_url = Some("http://127.0.0.1:1/v1".to_string());
        config.model = Some("uncalibrated-test-model".to_string());
        config.dgi_enabled = true;
        config.dgi_fail_open = false;
        config.dgi_require_calibration = true;
        config.dgi_reject_margin_explicit = false;

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::new()),
        };
        let err = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .unwrap_err();
        assert!(
            err.starts_with("DgiCalibrationError:"),
            "expected DgiCalibrationError fail-fast, got: {err}"
        );
        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Failed);
        let raw = std::fs::read_to_string(
            state
                .sessions()
                .join("sess_dgi_cal_fc")
                .join("events.jsonl"),
        )
        .expect("ledger must exist");
        assert!(
            raw.contains("\"source\":\"calibration_error\""),
            "missing calibration must log a calibration_error event, ledger was: {raw}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// With default `dgi_require_calibration = false` (and even when
    /// `dgi_fail_open = true`), a missing calibration record logs the
    /// calibration_error event but admits the dispatch instead of borrowing
    /// another model's margin or running the probe.
    #[tokio::test]
    async fn dgi_missing_calibration_fails_open_by_default_policy() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi calibration fail open", dir.to_str().unwrap(), "sess_dgi_cal_fo")
            .await
            .unwrap();
        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "fix something".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_cal_fo".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let mut config = hermetic_non_dgi_config(&dir);
        config.base_url = Some("http://127.0.0.1:1/v1".to_string());
        config.model = Some("uncalibrated-test-model".to_string());
        config.dgi_enabled = true;
        config.dgi_fail_open = true;
        config.dgi_reject_margin_explicit = false;

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "admitted without calibration",
            )])),
        };
        let res = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .expect("dgi_fail_open=true must admit when no calibration record matches");
        assert_eq!(res, "admitted without calibration");
        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Completed);
        let raw = std::fs::read_to_string(
            state
                .sessions()
                .join("sess_dgi_cal_fo")
                .join("events.jsonl"),
        )
        .expect("ledger must exist");
        assert!(
            raw.contains("\"source\":\"calibration_error\""),
            "missing calibration fail-open must log a calibration_error event, ledger was: {raw}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `dgi_enabled = false` admits the dispatch without probing: the engine
    /// runs even when the configured endpoint would refuse, and no `dgi`
    /// event is emitted.
    #[tokio::test]
    async fn run_job_with_engine_dgi_disabled_skips_probe() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi disabled", dir.to_str().unwrap(), "sess_dgi_off")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "fix something".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_off".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        // Bind and drop an ephemeral listener: if the gate probed, it would
        // fail; with dgi_enabled=false it must never be contacted.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut config = hermetic_non_dgi_config(&dir);
        config.base_url = Some(format!("http://127.0.0.1:{closed_port}/v1"));
        config.model = Some("test-model".to_string());
        config.dgi_enabled = false;

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "done without probing",
            )])),
        };

        let res = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .expect("dgi_enabled=false must admit without probing");
        assert_eq!(res, "done without probing");

        let ledger = state.sessions().join("sess_dgi_off").join("events.jsonl");
        let raw = std::fs::read_to_string(&ledger).unwrap_or_default();
        assert!(
            !raw.contains("\"type\":\"dgi\""),
            "disabled gate must not emit dgi events, ledger was: {raw}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// With no serving model resolvable (`model = None` and the engine
    /// profile unreachable), the default calibration policy
    /// (`dgi_require_calibration = false`) ADMITS the dispatch with a loud
    /// warning + `CALIBRATION_MISSING` ledger event, even with
    /// `dgi_fail_open = false` (that flag governs only the logprobs-less
    /// decode fallback). Hermetic via `ports.engine = 0`.
    #[tokio::test]
    async fn dgi_missing_model_fails_open_by_default() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi default fail open", dir.to_str().unwrap(), "sess_dgi_fo_default")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "fix something".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_fo_default".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let mut config = default_test_config(&dir);
        config.model = None;
        config.base_url = Some("http://127.0.0.1:1/v1".to_string());
        config.ports.engine = 0;
        config.dgi_enabled = true;
        config.dgi_fail_open = false;
        config.dgi_require_calibration = false;

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "admitted with default missing-model policy",
            )])),
        };

        let res = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .expect("default calibration policy must admit when no serving model resolves");
        assert_eq!(res, "admitted with default missing-model policy");

        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Completed);

        let ledger = state
            .sessions()
            .join("sess_dgi_fo_default")
            .join("events.jsonl");
        let raw = std::fs::read_to_string(&ledger).unwrap_or_default();
        assert!(
            raw.contains("\"type\":\"dgi\"")
                && raw.contains("\"verdict\":\"CALIBRATION_MISSING\"")
                && raw.contains("\"policy\":\"fail_open\"")
                && raw.contains("\"source\":\"calibration_error\""),
            "default missing-model admission must log a loud CALIBRATION_MISSING event, ledger was: {raw}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// With no serving model resolvable and `dgi_fail_open = true`, the
    /// missing-model gate still uses the calibration policy (admits by
    /// default) and logs the `CALIBRATION_MISSING` ledger event.
    #[tokio::test]
    async fn dgi_missing_model_fails_open_when_configured() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi fail open", dir.to_str().unwrap(), "sess_dgi_fo")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "fix something".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_fo".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let mut config = default_test_config(&dir);
        config.model = None;
        config.base_url = Some("http://127.0.0.1:1/v1".to_string());
        config.ports.engine = 0;
        config.dgi_enabled = true;
        config.dgi_fail_open = true;

        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::from(vec![finish_completion(
                "admitted without a serving model",
            )])),
        };

        let res = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .expect("dgi_fail_open=true must admit when no serving model resolves");
        assert_eq!(res, "admitted without a serving model");

        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Completed);

        // The fail-open admission still leaves a `dgi` CALIBRATION_MISSING
        // trace in the ledger: the ungated dispatch must be explainable.
        let ledger = state.sessions().join("sess_dgi_fo").join("events.jsonl");
        let raw = std::fs::read_to_string(&ledger).unwrap_or_default();
        assert!(
            raw.contains("\"type\":\"dgi\"")
                && raw.contains("\"verdict\":\"CALIBRATION_MISSING\"")
                && raw.contains("\"policy\":\"fail_open\""),
            "fail-open admission must log a dgi CALIBRATION_MISSING event, ledger was: {raw}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// With no serving model resolvable and explicit strict mode
    /// (`dgi_require_calibration = true`), the gate fails the dispatch fast
    /// with the unadulterated DGI error and flips the task to Failed — the
    /// engine never runs. Hermetic via `ports.engine = 0`.
    #[tokio::test]
    async fn dgi_missing_model_fails_closed_when_calibration_required() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("dgi fail closed", dir.to_str().unwrap(), "sess_dgi_fc")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "fix something".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_dgi_fc".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };

        let mut config = default_test_config(&dir);
        config.model = None;
        config.base_url = Some("http://127.0.0.1:1/v1".to_string());
        config.ports.engine = 0;
        config.dgi_enabled = true;
        config.dgi_fail_open = false;
        config.dgi_require_calibration = true;

        // Empty script: if the gate ever let the dispatch through, the engine
        // would exhaust its responses - the fail-fast assertion must fire first.
        let engine = ScriptedEngine {
            responses: tokio::sync::Mutex::new(VecDeque::new()),
        };

        let err = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn crate::runner::ChatEngine>),
            None,
            &receipt::Baseline::default(),
        )
        .await
        .expect_err("dgi_require_calibration=true must fail the dispatch");
        assert_eq!(
            err,
            "DgiCalibrationError: no serving model available for the DGI gate"
        );

        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Failed);
        assert!(rec.reason.unwrap().starts_with("DgiCalibrationError:"));

        let ledger = state.sessions().join("sess_dgi_fc").join("events.jsonl");
        let raw = std::fs::read_to_string(&ledger).unwrap_or_default();
        assert!(
            raw.contains("\"type\":\"dgi\"")
                && raw.contains("\"verdict\":\"CALIBRATION_MISSING\"")
                && raw.contains("\"policy\":\"fail_closed\"")
                && raw.contains("\"source\":\"calibration_error\""),
            "fail-closed rejection must log a dgi CALIBRATION_MISSING event, ledger was: {raw}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn calibration_failure_policy_fails_closed_for_invalid_registry_even_default() {
        use crate::mcp::dgi::CalibrationError;
        let missing = CalibrationError::NoMatchingRecord("no record".into());
        assert!(!dgi_calibration_failure_fails_closed(&missing, false));
        assert!(dgi_calibration_failure_fails_closed(&missing, true));
        for hard in [
            CalibrationError::InvalidRegistry("bad registry".into()),
            CalibrationError::InvalidGoldenSet("bad golden".into()),
            CalibrationError::InvalidExplicitMargin("bad margin".into()),
        ] {
            assert!(
                dgi_calibration_failure_fails_closed(&hard, false),
                "{hard:?} must fail closed even under default policy"
            );
        }
    }

    /// The system prompt is a pure function of the workspace's stable shape and
    /// the build — **not** of the dispatch prompt. Two different prompts in the
    /// same workspace must therefore produce **byte-identical** system prompts
    /// (the warm KV prefix that resumed sessions reuse). The prompt-specific
    /// CPG/PPR context must NOT appear in the system prompt; it attaches to the
    /// user message instead.
    #[tokio::test]
    async fn system_prompt_is_byte_identical_across_prompts_and_cpg_goes_to_user_message() {
        let root = std::path::PathBuf::from("/work/repo");
        let skeleton = "[Workspace Skeleton]\n- src/\n- Cargo.toml\n";
        let skills_index = skills::render_index(&[crate::skills::Skill {
            name: "canary-test-staging".into(),
            description: "Stage changes behind a targeted test file".into(),
            path: std::path::PathBuf::from("/work/repo/skills/canary-test-staging/SKILL.md"),
        }]);

        // Two different prompts in the same workspace.
        let prompt_a = "fix the parser in src/ast.rs";
        let prompt_b = "write tests for the graph pagerank module";

        let sys_a = build_worker_system_prompt(&root, true, skeleton, &skills_index);
        let sys_b = build_worker_system_prompt(&root, true, skeleton, &skills_index);
        assert_eq!(
            sys_a, sys_b,
            "byte-identical system prompt is the warm KV prefix invariant"
        );

        // The system prompt is prompt-agnostic: no prompt-specific CPG/PPR
        // context (those land in the user message).
        assert!(
            !sys_a.contains("Retrieved Code Context"),
            "system prompt must NOT carry CPG/PPR retrieved context"
        );
        assert!(
            !sys_a.contains(prompt_a) && !sys_a.contains(prompt_b),
            "system prompt must not embed the dispatch prompt"
        );

        // With no CPG context (skeleton disabled) and no DGI advisory (the gate
        // is strictly binary and injects none), the augmentation is empty, so
        // the caller uses the raw prompt (preserving the fresh `[system, user]`
        // byte shape).
        let empty_aug = build_user_turn_augmentation(&root, false, prompt_a, None, true).await;
        assert!(
            empty_aug.is_empty(),
            "no CPG context and no DGI advisory -> empty augmentation"
        );
    }

    /// With a real workspace and the workspace-skeleton prefix enabled, the
    /// prompt-specific CPG/PPR retrieved-code context is computed and attached
    /// to the **user-message** augmentation (never the system prompt). The
    /// augmentation carries the `[Retrieved Code Context]` block and names the
    /// relevant symbol, but does not embed the raw prompt text (the prompt is
    /// appended after the block by the caller).
    #[cfg(feature = "ast")]
    #[tokio::test]
    async fn user_message_augmentation_carries_cpg_retrieved_context() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(
            src.join("calc.rs"),
            "pub fn calculate_sum(a: i32, b: i32) -> i32 { a + b }\npub fn calculate_product(a: i32, b: i32) -> i32 { a * b }\n",
        )
        .unwrap();

        let prompt = "Need the calculate_sum implementation";
        let aug = build_user_turn_augmentation(tmp.path(), true, prompt, None, true).await;

        assert!(
            !aug.is_empty(),
            "augmentation must carry the CPG/PPR retrieved context for this prompt"
        );
        assert!(
            aug.contains("[Retrieved Code Context]"),
            "the retrieved-code block header must land in the user message: {aug}"
        );
        assert!(
            aug.contains("calculate_sum"),
            "the relevant symbol must be named in the user message: {aug}"
        );
        assert!(
            !aug.contains(prompt),
            "the augmentation is a context prefix; the raw prompt is appended separately"
        );
        let _ = tmp;
    }

    #[tokio::test]
    async fn probe_git_provenance_handles_non_git_clean_and_dirty_repos() {
        let non_git = tempfile::tempdir().unwrap();
        assert_eq!(probe_git_provenance(non_git.path()).await, (None, None));

        let repo = tempfile::tempdir().unwrap();
        let run_git = |args: &[&str]| {
            let status = std::process::Command::new("git")
                .arg("-C")
                .arg(repo.path())
                .args(args)
                .status()
                .expect("git command should run");
            assert!(status.success(), "git {args:?} failed");
        };
        run_git(&["init"]);
        run_git(&["config", "user.email", "castor@example.com"]);
        run_git(&["config", "user.name", "Castor Test"]);
        std::fs::write(repo.path().join("tracked.txt"), "v1\n").unwrap();
        run_git(&["add", "tracked.txt"]);
        run_git(&["commit", "-m", "initial"]);

        // Untracked files do not mark git_dirty (--untracked-files=no).
        std::fs::write(repo.path().join("untracked.txt"), "temp\n").unwrap();
        let (head, dirty) = probe_git_provenance(repo.path()).await;
        assert!(
            head.as_ref()
                .is_some_and(|s| s.len() == 40 && s.chars().all(|c| c.is_ascii_hexdigit())),
            "expected 40-char SHA, got {head:?}"
        );
        assert_eq!(dirty, Some(false));

        // Modifying a tracked file flips git_dirty to Some(true).
        std::fs::write(repo.path().join("tracked.txt"), "v2\n").unwrap();
        let (head2, dirty2) = probe_git_provenance(repo.path()).await;
        assert_eq!(head2, head);
        assert_eq!(dirty2, Some(true));
    }

    /// A nested `cwd` inside a git repo is probed through the repo that
    /// contains it (not a `.git` marker on the subdir itself), and the
    /// dirty check is scoped with `-- .`: a dirty sibling must not mark a
    /// clean subdir dirty, while a change inside the subdir must.
    #[tokio::test]
    async fn probe_git_provenance_from_subdir_scopes_dirty_to_subdir() {
        let repo = tempfile::tempdir().unwrap();
        let root = repo.path();
        let run_git = |dir: &std::path::Path, args: &[&str]| {
            let status = std::process::Command::new("git")
                .arg("-C")
                .arg(dir)
                .args(args)
                .status()
                .expect("git command should run");
            assert!(status.success(), "git {args:?} failed");
        };
        run_git(root, &["init"]);
        run_git(root, &["config", "user.email", "castor@example.com"]);
        run_git(root, &["config", "user.name", "Castor Test"]);
        std::fs::write(root.join("sibling.txt"), "sibling v1\n").unwrap();
        let sub = root.join("a").join("b").join("task1");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("tracked.txt"), "v1\n").unwrap();
        run_git(root, &["add", "sibling.txt", "a/b/task1/tracked.txt"]);
        run_git(root, &["commit", "-m", "initial"]);

        // Dirty only the sibling: the subdir is clean.
        std::fs::write(root.join("sibling.txt"), "sibling v2\n").unwrap();
        let (head, dirty) = probe_git_provenance(&sub).await;
        assert!(
            head.as_ref()
                .is_some_and(|s| s.len() == 40 && s.chars().all(|c| c.is_ascii_hexdigit())),
            "expected 40-char SHA from subdir probe, got {head:?}"
        );
        assert_eq!(
            dirty,
            Some(false),
            "sibling dirt must not mark a clean subdir dirty"
        );

        // An untracked file inside the subdir does not mark dirty either
        // (--untracked-files=no).
        std::fs::write(sub.join("untracked.txt"), "temp\n").unwrap();
        assert_eq!(probe_git_provenance(&sub).await.1, Some(false));

        // Modifying a tracked file inside the subdir flips dirty.
        std::fs::write(sub.join("tracked.txt"), "v2\n").unwrap();
        let (head2, dirty2) = probe_git_provenance(&sub).await;
        assert_eq!(head2, head);
        assert_eq!(dirty2, Some(true));
    }

    /// `test_command` must land in the **user-turn** augmentation as an
    /// explicit required verification contract — never in the system prompt
    /// (the byte-identical KV-prefix invariant).
    #[tokio::test]
    async fn test_command_is_injected_into_user_turn_and_never_the_system_prompt() {
        let root = std::path::PathBuf::from("/work/repo");
        let skeleton = "[Workspace Skeleton]\n- src/\n";
        let sys = build_worker_system_prompt(&root, false, skeleton, "");
        let cmd = "cargo test --lib";
        let aug =
            build_user_turn_augmentation(&root, false, "fix the parser", Some(cmd), true).await;

        assert!(
            aug.contains("[Required Verification Command]"),
            "the verification contract block must be present: {aug}"
        );
        assert!(
            aug.contains(cmd),
            "the augmentation must name the exact test command: {aug}"
        );
        // The KV-prefix invariant: the system prompt is byte-identical and
        // carries no dispatch-specific text.
        assert!(
            !sys.contains(cmd) && !sys.contains("[Required Verification Command]"),
            "the system prompt must NEVER carry the test_command"
        );

        // Whitespace-only commands are ignored (no empty contract block).
        let blank = build_user_turn_augmentation(&root, false, "p", Some("   "), true).await;
        assert!(
            blank.is_empty(),
            "a blank test_command adds nothing: {blank}"
        );
    }

    #[test]
    fn queue_reason_classifies_session_and_gate_waits() {
        assert_eq!(queue_reason_for_wait(4, 4, 3), None);
        assert_eq!(queue_reason_for_wait(4, 4, 4), Some(QUEUE_REASON_SLOT_CAP));
        assert_eq!(queue_reason_for_wait(4, 2, 2), Some(QUEUE_REASON_AIMD_KV_PRESSURE));
        assert_eq!(queue_reason_for_wait(4, 2, 1), None);
    }

    /// A queued worker must wake when `set_concurrency` raises capacity
    /// (here `reset_aimd`, the write `set_concurrency_live` performs)
    /// instead of staying queued until a holder releases a slot: with
    /// `cwnd` 1 -> 5 and slot 0 still held, the queued acquire must be
    /// admitted on a newly opened slot, with no release from the holder.
    #[tokio::test]
    async fn queued_slot_wakes_when_set_concurrency_raises_capacity() {
        let (state, dir, _guard) = tmp_state();
        // Initial capacity 1, as a dispatch-time `max_concurrent_tasks: 1`.
        crate::task::semaphore::reset_aimd(&state, 1);
        let gate = crate::task::semaphore::TaskGate::with_poll_interval_live_aimd(&state, 1, 25);
        let holder = gate.acquire("holder").await.unwrap();
        assert_eq!(holder.index(), 0);

        let queued_gate = gate.clone();
        let queued = tokio::spawn(async move { queued_gate.acquire("queued").await });
        // Let the queued acquire enqueue behind the sole slot.
        tokio::time::sleep(std::time::Duration::from_millis(60)).await;
        assert!(
            !queued.is_finished(),
            "queued task must wait while cwnd is 1 and slot 0 is held"
        );

        // `set_concurrency` raises the cap 1 -> 5 (persisted via
        // `reset_aimd`, as in `cli::set_concurrency_live`).
        crate::task::semaphore::reset_aimd(&state, 5);
        crate::task::semaphore::wake_queued_slots();

        let guard = tokio::time::timeout(std::time::Duration::from_secs(2), queued)
            .await
            .expect("queued task must wake on the capacity raise")
            .expect("queued acquire task must not panic")
            .expect("queued task must acquire without the holder releasing");
        assert_eq!(guard.task_id(), "queued");
        assert_ne!(guard.index(), holder.index(), "queued task takes a newly opened slot");
        drop(guard);
        holder.release();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `resolve_deadline` maps a configured `timeout_ms` to a wall-clock
    /// duration and treats `None` / `0` as "no ceiling".
    #[test]
    fn resolve_deadline_maps_timeout_ms_and_disables_on_zero() {
        let mut spec = JobSpec {
            task_id: "t".into(),
            prompt: "p".into(),
            cwd: ".".into(),
            session_id: "s".into(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };
        assert_eq!(resolve_deadline(&spec), None);
        spec.timeout_ms = Some(0);
        assert_eq!(resolve_deadline(&spec), None);
        spec.timeout_ms = Some(15_000);
        assert_eq!(
            resolve_deadline(&spec),
            Some(std::time::Duration::from_millis(15_000))
        );
    }

    /// A `timeout_ms` deadline that expires mid-session transitions the task
    /// to terminal `Failed` with a clear timeout reason and releases the FIFO
    /// gate slot (the session never completes).
    #[tokio::test]
    async fn run_job_timeout_ms_deadline_fails_task_and_releases_slot() {
        let _lock = state_dir_env_lock().lock().await;
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("slow task", dir.to_str().unwrap(), "sess_timeout")
            .await
            .unwrap();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "slow task".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_timeout".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            // A short wall-clock ceiling: the engine stalls forever, so the
            // deadline fires in milliseconds. `resolve_deadline` carries the
            // value verbatim into the failure reason, which the assertion
            // below pins exactly.
            timeout_ms: Some(200),
            overrides: Default::default(),
        };

        // An engine that never responds: the timeout must fire first.
        struct HangingEngine;
        #[async_trait]
        impl ChatEngine for HangingEngine {
            async fn chat(
                &self,
                _messages: &[Message],
                _tools: &[ToolSchema],
                _stream: bool,
                _effort: Option<&str>,
            ) -> Result<Completion, EngineError> {
                std::future::pending::<()>().await;
                unreachable!()
            }
        }

        let config = hermetic_non_dgi_config(&dir);

        let err = tokio::time::timeout(
            std::time::Duration::from_secs(120),
            run_job_with_engine(
                &spec,
                &state,
                &config,
                &(Arc::new(HangingEngine) as Arc<dyn ChatEngine>),
                None,
                &receipt::Baseline::default(),
            ),
        )
        .await
        .expect("the worker deadline must fire well inside the test budget")
        .expect_err("a timed-out session must fail the dispatch");

        assert!(
            err.contains("wall-clock timeout"),
            "the failure reason must name the timeout, got: {err}"
        );
        let rec = registry.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Failed);
        assert!(
            rec.reason
                .as_deref()
                .is_some_and(|r| r.contains("200") && r.contains("timeout")),
            "the task record must carry a clear timeout reason: {:?}",
            rec.reason
        );

        // The FIFO gate slot is cleanly released: no slot files remain.
        let slots_left = std::fs::read_dir(state.task_slots())
            .map(|rd| rd.count())
            .unwrap_or(0);
        assert_eq!(slots_left, 0, "the timed-out worker must release its slot");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// End-to-end recursive delegation through the worker hook: the parent
    /// worker's `delegate` tool creates a child task with a distinct session and
    /// lineage, queues it behind the parent's single execution slot (same
    /// gate, no extra scheduler), then the child runs once the parent releases
    /// the slot, completes against the mock HTTP engine, and its final event
    /// carries the child taskId.
    #[tokio::test]
    async fn delegation_child_queues_behind_parent_slot_then_runs_and_logs_task_id() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let ws = dir.join("workspace");
        std::fs::create_dir_all(&ws).unwrap();

        let base_url = start_mock_openai_engine("child done").await;

        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string(&json!({
                "launch_command": null,
                "base_url": base_url,
                "model": "test-model",
                "dgi_enabled": false,
                "max_concurrent_tasks": 1,
                "ports": {"engine": 0, "status": 18021}
            }))
            .unwrap(),
        )
        .unwrap();

        let _lock = state_dir_env_lock().lock().await;
        // SAFETY: the lock serializes env mutation; the pin stays held until
        // the spawned child finishes so its `run_job` config load sees it.
        let prev = std::env::var("CASTOR_STATE_DIR").ok();
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };

        let parent_id = registry
            .create("parent task", ws.to_str().unwrap(), "parent_sess")
            .await
            .unwrap();

        struct ParentEngine {
            calls: AtomicUsize,
            reached_delegate_turn: tokio::sync::Notify,
            release_finish: tokio::sync::Notify,
        }
        #[async_trait]
        impl ChatEngine for ParentEngine {
            async fn chat(
                &self,
                _messages: &[Message],
                _tools: &[ToolSchema],
                _stream: bool,
                _effort: Option<&str>,
            ) -> Result<Completion, EngineError> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    Ok(Completion {
                        content: String::new(),
                        reasoning_content: None,
                        tool_calls: vec![ToolCall {
                            index: 0,
                            id: "call_delegate".to_string(),
                            name: "delegate".to_string(),
                            arguments: json!({
                                "prompt": "child does work",
                                "role": "implementer"
                            })
                            .to_string(),
                        }],
                        finish_reason: Some("tool_calls".to_string()),
                        metrics: Metrics::default(),
                    })
                } else {
                    self.reached_delegate_turn.notify_one();
                    self.release_finish.notified().await;
                    Ok(finish_completion("parent done"))
                }
            }
        }

        let parent_engine = Arc::new(ParentEngine {
            calls: AtomicUsize::new(0),
            reached_delegate_turn: tokio::sync::Notify::new(),
            release_finish: tokio::sync::Notify::new(),
        });
        let mut config = hermetic_non_dgi_config(&dir);
        config.base_url = Some(base_url);
        config.model = Some("test-model".to_string());
        config.max_concurrent_tasks = 1;
        config.ports.engine = 0;
        config.dgi_enabled = false;

        let spec = JobSpec {
            task_id: parent_id.clone(),
            prompt: "parent task".to_string(),
            cwd: ws.to_string_lossy().into_owned(),
            session_id: "parent_sess".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };
        let parent_state = state.clone();
        let parent_config = config.clone();
        let engine_dyn: Arc<dyn ChatEngine> = parent_engine.clone();
        let handle = tokio::spawn(async move {
            run_job_with_engine(
                &spec,
                &parent_state,
                &parent_config,
                &engine_dyn,
                None,
                &receipt::Baseline::default(),
            )
            .await
        });

        tokio::time::timeout(
            std::time::Duration::from_secs(20),
            parent_engine.reached_delegate_turn.notified(),
        )
        .await
        .expect("parent must reach the turn after the delegate tool returns");

        // While the parent holds the only slot, the child exists, is queued on
        // the same FIFO gate (`queue_reason=slot_cap`), and holds no slot file.
        let mut child = None;
        for _ in 0..200 {
            let all = registry.list().await;
            if let Some(rec) = all
                .into_iter()
                .find(|r| r.parent_task_id.as_deref() == Some(parent_id.as_str()))
                && rec.queue_reason.as_deref() == Some("slot_cap")
            {
                child = Some(rec);
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        let child = child.expect("child must be queued behind the parent's slot");
        assert_eq!(child.status, TaskStatus::Queued);
        assert_eq!(child.depth, 1);
        assert_eq!(
            child.role,
            Some(crate::task::registry::DelegateRole::Implementer)
        );
        assert_eq!(child.lineage, vec![parent_id.clone()]);
        assert_ne!(child.session_id, "parent_sess");
        assert!(
            child.prompt.contains("Role: implementer")
                && child.prompt.contains("child does work"),
            "child prompt must carry the role instruction: {}",
            child.prompt
        );
        assert_eq!(
            dunce::canonicalize(&child.cwd).unwrap(),
            dunce::canonicalize(&ws).unwrap(),
            "child must share the parent workspace"
        );
        let slot_files = std::fs::read_dir(state.task_slots())
            .map(|rd| rd.count())
            .unwrap_or(0);
        assert_eq!(
            slot_files, 1,
            "only the parent may hold a slot; the child queues on the same gate"
        );

        parent_engine.release_finish.notify_one();
        let parent_res = tokio::time::timeout(std::time::Duration::from_secs(30), handle)
            .await
            .expect("parent must finish")
            .expect("parent join")
            .expect("parent run succeeds");
        assert!(parent_res.contains("parent done"), "{parent_res}");

        // Once the parent releases the slot, the child runs to completion.
        let mut child_rec = child;
        for _ in 0..600 {
            let latest = registry.get(&child_rec.id).await.unwrap();
            child_rec = latest;
            if child_rec.status.is_terminal() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        assert_eq!(
            child_rec.status,
            TaskStatus::Completed,
            "child record: {child_rec:?}"
        );
        assert!(
            child_rec
                .output
                .as_deref()
                .unwrap_or("")
                .contains("child done"),
            "child output: {:?}",
            child_rec.output
        );

        // Child final event carries the child taskId in the child session ledger.
        let events = EventLogger::new(&state, &child_rec.session_id).read_all();
        let final_ev = events
            .iter()
            .rev()
            .find(|e| e["type"] == "final")
            .expect("child final event must be logged");
        assert_eq!(
            final_ev["taskId"], child_rec.id,
            "child final event must carry child taskId"
        );
        assert_eq!(final_ev["status"], "completed");
        let child_start = events
            .iter()
            .find(|e| e["type"] == "session_start")
            .expect("child session_start event");
        assert_eq!(child_start["role"], "implementer");
        assert_eq!(child_start["depth"], 1);
        assert!(
            child_start["prompt"]
                .as_str()
                .unwrap_or("")
                .contains("Role: implementer")
        );

        match prev {
            Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
            None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
        }
    }

    /// Orchestrator-style sequential delegation: spawn an implementer child,
    /// collect its result via the HTTP status server, then spawn a tester child
    /// with `role=tester` in the same workspace on a distinct session. Both
    /// children are full-tool tasks on the same registry and status server.
    #[tokio::test]
    async fn delegation_orchestrator_sequential_implementer_then_tester_via_http_status() {
        use crate::task::registry::DelegateRole;
        use crate::tools::delegate::{DelegateRequest, Delegator, LocalDelegator};

        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let ws = dir.join("workspace");
        std::fs::create_dir_all(&ws).unwrap();
        let canonical_ws = dunce::canonicalize(&ws).unwrap();
        let base_url = start_mock_openai_engine("child done").await;
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string(&json!({
                "launch_command": null,
                "base_url": base_url,
                "model": "test-model",
                "dgi_enabled": false,
                "max_concurrent_tasks": 4,
                "ports": {"engine": 0, "status": 18021}
            }))
            .unwrap(),
        )
        .unwrap();

        let _lock = state_dir_env_lock().lock().await;
        // SAFETY: the lock serializes env mutation; the pin stays held until
        // both spawned children finish so their `run_job` config loads see it.
        let prev = std::env::var("CASTOR_STATE_DIR").ok();
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };

        let status_addr = crate::task::wait::StatusServer::new(&state)
            .serve_ephemeral()
            .await
            .unwrap();
        let parent_id = registry
            .create("orchestrator task", ws.to_str().unwrap(), "orchestrator_sess")
            .await
            .unwrap();
        let delegator = LocalDelegator::new(
            state.clone(),
            parent_id.clone(),
            ws.clone(),
            ws.clone(),
            Vec::new(),
            0,
            "orchestrator_sess",
            status_addr.port(),
        );
        let client = reqwest::Client::new();

        // 1. Spawn the implementer child.
        let implementer = delegator
            .delegate(DelegateRequest {
                prompt: "implement the change".to_string(),
                role: DelegateRole::Implementer,
                cwd: None,
                session_id: None,
            })
            .await
            .expect("implementer delegation should spawn");
        assert_eq!(implementer.role, DelegateRole::Implementer);
        assert!(implementer.wait_url.starts_with(&format!(
            "http://127.0.0.1:{}/task/{}/wait",
            status_addr.port(),
            implementer.task_id
        )));
        let rec_i = registry.get(&implementer.task_id).await.unwrap();
        assert_eq!(rec_i.parent_task_id.as_deref(), Some(parent_id.as_str()));
        assert_eq!(rec_i.role, Some(DelegateRole::Implementer));
        assert_eq!(rec_i.depth, 1);
        assert_eq!(rec_i.lineage, vec![parent_id.clone()]);
        assert_eq!(dunce::canonicalize(&rec_i.cwd).unwrap(), canonical_ws);

        // 2. Wait/collect the implementer through the real HTTP status server.
        let resp = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            client.get(&implementer.wait_url).send(),
        )
        .await
        .expect("implementer wait must return in time")
        .expect("implementer wait request");
        assert!(resp.status().is_success(), "status: {}", resp.status());
        let body: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(body["status"], "completed", "wait body: {body}");
        assert_eq!(body["id"], implementer.task_id);
        assert!(
            body["output"]
                .as_str()
                .unwrap_or("")
                .contains("child done"),
            "wait body: {body}"
        );

        // 3. Spawn the tester child in the same workspace on a distinct session.
        let tester = delegator
            .delegate(DelegateRequest {
                prompt: "verify the change".to_string(),
                role: DelegateRole::Tester,
                cwd: None,
                session_id: None,
            })
            .await
            .expect("tester delegation should spawn");
        assert_eq!(tester.role, DelegateRole::Tester);
        assert_ne!(tester.task_id, implementer.task_id);
        assert_ne!(tester.session_id, implementer.session_id);
        assert_ne!(tester.session_id, "orchestrator_sess");
        let rec_t = registry.get(&tester.task_id).await.unwrap();
        assert_eq!(rec_t.parent_task_id.as_deref(), Some(parent_id.as_str()));
        assert_eq!(rec_t.role, Some(DelegateRole::Tester));
        assert_eq!(rec_t.depth, 1);
        assert_eq!(rec_t.lineage, vec![parent_id.clone()]);
        assert_eq!(rec_t.cwd, rec_i.cwd, "both children share the parent workspace");
        assert_eq!(dunce::canonicalize(&rec_t.cwd).unwrap(), canonical_ws);
        // A tester is full-tool: no read_only flag exists on the child record.
        let rec_t_json = serde_json::to_value(&rec_t).unwrap();
        assert!(rec_t_json.get("read_only").is_none());

        // Wait/collect the tester through the same status server.
        let resp = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            client.get(&tester.wait_url).send(),
        )
        .await
        .expect("tester wait must return in time")
        .expect("tester wait request");
        assert!(resp.status().is_success(), "status: {}", resp.status());
        let body: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(body["status"], "completed", "wait body: {body}");
        assert_eq!(body["id"], tester.task_id);
        assert!(
            body["output"]
                .as_str()
                .unwrap_or("")
                .contains("child done"),
            "wait body: {body}"
        );

        match prev {
            Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
            None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
        }
    }

    fn mock_tool_call_chat_response(
        name: &str,
        arguments: &str,
        stream: bool,
    ) -> axum::response::Response {
        use axum::response::IntoResponse;
        if stream {
            use futures_util::{StreamExt, stream};
            let frames = [
                json!({
                    "choices": [{
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_mock_tool",
                                "type": "function",
                                "function": {"name": name, "arguments": arguments}
                            }]
                        }
                    }]
                })
                .to_string(),
                json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}).to_string(),
                "[DONE]".to_string(),
            ];
            let chunks: Vec<axum::body::Bytes> = frames
                .iter()
                .map(|f| axum::body::Bytes::from(format!("data: {f}\n\n")))
                .collect();
            axum::body::Body::from_stream(stream::iter(chunks).map(Ok::<_, std::io::Error>))
                .into_response()
        } else {
            axum::Json(json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_mock_tool",
                            "type": "function",
                            "function": {"name": name, "arguments": arguments}
                        }]
                    },
                    "finish_reason": "tool_calls"
                }]
            }))
            .into_response()
        }
    }

    /// Mock engine that drives a three-level tree: TOP delegates MID (implementer),
    /// MID delegates LEAF (tester), LEAF finishes.
    async fn start_mock_delegation_tree_engine() -> String {
        use axum::routing::{get, post};
        let app = axum::Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    axum::Json(json!({"object": "list", "data": [{"id": "test-model"}]}))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(|axum::Json(body): axum::Json<serde_json::Value>| async move {
                    let text = body.to_string();
                    let stream =
                        body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                    let already_delegated = text.contains("task=task_");
                    // A second-turn body contains the assistant's own earlier
                    // tool-call arguments (which include the child prompt
                    // marker), so classify by the most specific ancestor first.
                    if text.contains("TOP_TASK_MARKER") {
                        if already_delegated {
                            mock_finish_chat_response("parent done", stream)
                        } else {
                            let args = json!({
                                "prompt": "MID_TASK_MARKER implement the change",
                                "role": "implementer"
                            });
                            mock_tool_call_chat_response(
                                "delegate",
                                &args.to_string(),
                                stream,
                            )
                        }
                    } else if text.contains("MID_TASK_MARKER") {
                        if already_delegated {
                            mock_finish_chat_response("mid done", stream)
                        } else {
                            let args = json!({
                                "prompt": "LEAF_TASK_MARKER verify the change",
                                "role": "tester"
                            });
                            mock_tool_call_chat_response(
                                "delegate",
                                &args.to_string(),
                                stream,
                            )
                        }
                    } else if text.contains("LEAF_TASK_MARKER") {
                        mock_finish_chat_response("leaf done", stream)
                    } else {
                        mock_finish_chat_response("fallback done", stream)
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

    #[tokio::test]
    async fn nested_delegation_depth_two_through_worker_runs_and_carries_role() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let ws = dir.join("workspace");
        std::fs::create_dir_all(&ws).unwrap();
        let ws_str = ws.to_string_lossy().into_owned();
        let base_url = start_mock_delegation_tree_engine().await;
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string(&json!({
                "launch_command": null,
                "base_url": base_url,
                "model": "test-model",
                "dgi_enabled": false,
                "max_concurrent_tasks": 4,
                "ports": {"engine": 0, "status": 19099}
            }))
            .unwrap(),
        )
        .unwrap();

        let _lock = state_dir_env_lock().lock().await;
        let prev_state = std::env::var("CASTOR_STATE_DIR").ok();
        let prev_enabled = std::env::var("CASTOR_DELEGATION_ENABLED").ok();
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
        unsafe { std::env::set_var("CASTOR_DELEGATION_ENABLED", "1") };

        let parent_id = registry
            .create("TOP_TASK_MARKER", ws_str.clone(), "top_sess")
            .await
            .unwrap();
        let spec = JobSpec {
            task_id: parent_id.clone(),
            prompt: "TOP_TASK_MARKER".to_string(),
            cwd: ws_str,
            session_id: "top_sess".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };
        let handle = spawn_in_process_worker(spec, receipt::Baseline::default());

        let mut records = Vec::new();
        for _ in 0..800 {
            records = registry.list().await;
            if records.len() >= 3 && records.iter().all(|r| r.status.is_terminal()) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        let parent_res = tokio::time::timeout(std::time::Duration::from_secs(20), handle)
            .await
            .expect("parent must finish")
            .expect("parent join")
            .expect("parent run succeeds");
        assert!(parent_res.contains("parent done"), "{parent_res}");

        assert_eq!(
            records.len(),
            3,
            "parent + child + grandchild must exist: {records:?}"
        );
        assert!(
            records.iter().all(|r| r.status.is_terminal()),
            "all tasks must be terminal: {records:?}"
        );
        let parent = records.iter().find(|r| r.id == parent_id).unwrap();
        assert_eq!(parent.status, TaskStatus::Completed, "{parent:?}");
        let mid = records
            .iter()
            .find(|r| r.parent_task_id.as_deref() == Some(parent_id.as_str()))
            .expect("depth-1 child");
        assert_eq!(mid.depth, 1);
        assert_eq!(mid.lineage, vec![parent_id.clone()]);
        assert_eq!(
            mid.role,
            Some(crate::task::registry::DelegateRole::Implementer)
        );
        assert!(mid.prompt.contains("Role: implementer"), "{}", mid.prompt);
        assert!(mid.prompt.contains("MID_TASK_MARKER"), "{}", mid.prompt);

        let leaf = records
            .iter()
            .find(|r| r.parent_task_id.as_deref() == Some(mid.id.as_str()))
            .expect("depth-2 grandchild");
        assert_eq!(leaf.depth, 2);
        assert_eq!(leaf.lineage, vec![parent_id.clone(), mid.id.clone()]);
        assert_eq!(
            leaf.role,
            Some(crate::task::registry::DelegateRole::Tester)
        );
        assert!(leaf.prompt.contains("Role: tester"), "{}", leaf.prompt);
        assert!(leaf.prompt.contains("adversarial"), "{}", leaf.prompt);
        assert!(leaf.prompt.contains("LEAF_TASK_MARKER"), "{}", leaf.prompt);
        assert_eq!(leaf.status, TaskStatus::Completed, "{leaf:?}");
        assert!(
            leaf.output.as_deref().unwrap_or("").contains("leaf done"),
            "leaf output: {:?}",
            leaf.output
        );
        assert_ne!(parent.session_id, mid.session_id);
        assert_ne!(mid.session_id, leaf.session_id);
        assert_ne!(parent.session_id, leaf.session_id);

        let leaf_events = EventLogger::new(&state, &leaf.session_id).read_all();
        let leaf_start = leaf_events
            .iter()
            .find(|e| e["type"] == "session_start")
            .expect("leaf session_start");
        assert_eq!(leaf_start["role"], "tester");
        assert_eq!(leaf_start["depth"], 2);
        assert!(
            leaf_start["prompt"]
                .as_str()
                .unwrap_or("")
                .contains("Role: tester")
        );
        let mid_start = EventLogger::new(&state, &mid.session_id)
            .read_all()
            .into_iter()
            .find(|e| e["type"] == "session_start")
            .expect("mid session_start");
        assert_eq!(mid_start["role"], "implementer");
        assert_eq!(mid_start["depth"], 1);

        match prev_state {
            Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
            None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
        }
        match prev_enabled {
            Some(v) => unsafe { std::env::set_var("CASTOR_DELEGATION_ENABLED", v) },
            None => unsafe { std::env::remove_var("CASTOR_DELEGATION_ENABLED") },
        }
    }

    #[tokio::test]
    async fn worker_delegate_wait_url_uses_recorded_non_default_status_port() {
        let (state, dir, _guard) = tmp_state();
        let registry = TaskRegistry::new(&state);
        let ws = dir.join("workspace");
        std::fs::create_dir_all(&ws).unwrap();
        let ws_str = ws.to_string_lossy().into_owned();
        let status_addr = crate::task::wait::StatusServer::new(&state)
            .serve_ephemeral()
            .await
            .unwrap();
        let port_file = crate::task::wait::status_port_file(&state);
        std::fs::create_dir_all(port_file.parent().unwrap()).unwrap();
        std::fs::write(&port_file, status_addr.port().to_string()).unwrap();
        let preferred_status_port = 19099u16;
        assert_ne!(status_addr.port(), preferred_status_port);

        let base_url = start_mock_openai_engine("child done").await;
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string(&json!({
                "launch_command": null,
                "base_url": base_url,
                "model": "test-model",
                "dgi_enabled": false,
                "max_concurrent_tasks": 4,
                "ports": {"engine": 0, "status": preferred_status_port}
            }))
            .unwrap(),
        )
        .unwrap();

        let _lock = state_dir_env_lock().lock().await;
        let prev_state = std::env::var("CASTOR_STATE_DIR").ok();
        let prev_enabled = std::env::var("CASTOR_DELEGATION_ENABLED").ok();
        unsafe { std::env::set_var("CASTOR_STATE_DIR", &dir) };
        unsafe { std::env::set_var("CASTOR_DELEGATION_ENABLED", "1") };

        let parent_id = registry
            .create("top wait url", ws_str.clone(), "parent_wait_sess")
            .await
            .unwrap();

        struct ParentWaitEngine {
            calls: std::sync::atomic::AtomicUsize,
        }
        #[async_trait]
        impl ChatEngine for ParentWaitEngine {
            async fn chat(
                &self,
                _messages: &[Message],
                _tools: &[ToolSchema],
                _stream: bool,
                _effort: Option<&str>,
            ) -> Result<Completion, EngineError> {
                use std::sync::atomic::Ordering;
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    Ok(Completion {
                        content: String::new(),
                        reasoning_content: None,
                        tool_calls: vec![ToolCall {
                            index: 0,
                            id: "call_delegate".to_string(),
                            name: "delegate".to_string(),
                            arguments: json!({
                                "prompt": "child waits on status",
                                "role": "implementer"
                            })
                            .to_string(),
                        }],
                        finish_reason: Some("tool_calls".to_string()),
                        metrics: Metrics::default(),
                    })
                } else {
                    Ok(finish_completion("parent wait done"))
                }
            }
        }

        let mut config = hermetic_non_dgi_config(&dir);
        config.base_url = Some(base_url);
        config.model = Some("test-model".to_string());
        config.max_concurrent_tasks = 4;
        config.ports.engine = 0;
        config.ports.status = preferred_status_port;
        config.dgi_enabled = false;
        let parent_engine = Arc::new(ParentWaitEngine {
            calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let engine_dyn: Arc<dyn ChatEngine> = parent_engine.clone();
        let spec = JobSpec {
            task_id: parent_id.clone(),
            prompt: "top wait url".to_string(),
            cwd: ws_str,
            session_id: "parent_wait_sess".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };
        let res = tokio::time::timeout(
            std::time::Duration::from_secs(20),
            run_job_with_engine(
                &spec,
                &state,
                &config,
                &engine_dyn,
                None,
                &receipt::Baseline::default(),
            ),
        )
        .await
        .expect("parent must finish")
        .expect("parent run succeeds");
        assert!(res.contains("parent wait done"), "{res}");

        let events = EventLogger::new(&state, "parent_wait_sess").read_all();
        let delegate_output = events
            .iter()
            .find(|e| e["type"] == "tool_result" && e["name"] == "delegate")
            .and_then(|e| e["output"].as_str())
            .expect("parent delegate tool_result must be logged");
        let expected_prefix = format!("http://127.0.0.1:{}/task/", status_addr.port());
        assert!(
            delegate_output.contains(&expected_prefix),
            "wait URL must use the recorded non-default port {}: {delegate_output}",
            status_addr.port()
        );
        assert!(
            delegate_output.contains("wait_url:"),
            "{delegate_output}"
        );
        assert!(
            !delegate_output.contains(&format!("127.0.0.1:{preferred_status_port}")),
            "wait URL must not use the directly-injected preferred port: {delegate_output}"
        );

        // Let the spawned child settle before dropping the temp state dir.
        for _ in 0..600 {
            let all = registry.list().await;
            if let Some(child) = all
                .iter()
                .find(|r| r.parent_task_id.as_deref() == Some(parent_id.as_str()))
                && child.status.is_terminal()
            {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }

        match prev_state {
            Some(v) => unsafe { std::env::set_var("CASTOR_STATE_DIR", v) },
            None => unsafe { std::env::remove_var("CASTOR_STATE_DIR") },
        }
        match prev_enabled {
            Some(v) => unsafe { std::env::set_var("CASTOR_DELEGATION_ENABLED", v) },
            None => unsafe { std::env::remove_var("CASTOR_DELEGATION_ENABLED") },
        }
    }
}
