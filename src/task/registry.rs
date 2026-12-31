//! Task registry: in-memory task records with a disk mirror.
//!
//! Core semantics:
//! - A task record is held in an in-memory map behind a `tokio::Mutex`.
//! - Every state transition is mirrored to `<state>/tasks/task_<id>.json`
//!   via write-temp-then-rename (atomic), so a crash mid-write never leaves a
//!   corrupt file.
//! - **Terminal-event idempotence**: a task may reach a terminal state
//!   (completed / failed / cancelled) exactly once; any further terminal
//!   transition is rejected.
//! - **Orphan reaping**: an `executing` task whose worker pid is dead is
//!   transitioned to `failed` with reason `"orphaned worker died"`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, broadcast};

use crate::platform::now_epoch_ms as now_ms;
use crate::state::StateDir;
use crate::task::semaphore::{TaskGate, pid_alive};

/// Task lifecycle status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    Queued,
    Executing,
    Completed,
    CompletedWithSalvage,
    RejectedDecomposition,
    Failed,
    Cancelled,
}

impl TaskStatus {
    /// Terminal states: completed / completed_with_salvage / rejected_decomposition / failed / cancelled.
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            TaskStatus::Completed
                | TaskStatus::CompletedWithSalvage
                | TaskStatus::RejectedDecomposition
                | TaskStatus::Failed
                | TaskStatus::Cancelled
        )
    }
}

impl std::fmt::Display for TaskStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            TaskStatus::Queued => "queued",
            TaskStatus::Executing => "executing",
            TaskStatus::Completed => "completed",
            TaskStatus::CompletedWithSalvage => "completed_with_salvage",
            TaskStatus::RejectedDecomposition => "rejected_decomposition",
            TaskStatus::Failed => "failed",
            TaskStatus::Cancelled => "cancelled",
        };
        f.write_str(s)
    }
}

/// Bounded Ground-Truth Receipt sections rendered when a task completes.
///
/// Persisting the diff and command sections (rather than a duplicate copy of
/// the full final report) keeps records compact while making every terminal
/// reader byte-identical and immune to later workspace/ledger changes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskReceipt {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub diff: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub commands: String,
}

/// Role of a delegated child task: an implementer produces the change, a
/// tester verifies it. Serialized lowercase (`implementer` / `tester`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum DelegateRole {
    #[default]
    Implementer,
    Tester,
}

impl DelegateRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            DelegateRole::Implementer => "implementer",
            DelegateRole::Tester => "tester",
        }
    }

    /// Parse a role string (case-sensitive lowercase wire values).
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "implementer" => Some(DelegateRole::Implementer),
            "tester" => Some(DelegateRole::Tester),
            _ => None,
        }
    }
}

impl std::fmt::Display for DelegateRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A single task record (in-memory and on-disk shape).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskRecord {
    pub id: String,
    pub status: TaskStatus,
    /// Terminal reason: set only for non-completed terminal statuses
    /// (`failed` / `cancelled` / `rejected_decomposition`, or a salvage note
    /// on `completed_with_salvage`). `None` on clean `completed` records so
    /// the full report is never duplicated on the wire. `None` while active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// The worker's full final report (its last assistant message), persisted
    /// on every terminal transition. `reason` may be a short status line or an
    /// error; `output` guarantees the complete response survives for async
    /// `wait`/`status` readers even when the model wrote outside a structured
    /// summary field. `None` while active and on records that predate the
    /// field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    pub prompt: String,
    pub cwd: String,
    pub session_id: String,
    /// Parent task id when this task was created by a `delegate` call.
    /// `None` for top-level tasks and legacy records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_task_id: Option<String>,
    /// Ancestor task ids from root to parent (exclusive of this task).
    /// Empty for top-level tasks and legacy records.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lineage: Vec<String>,
    /// Delegation depth: 0 for top-level tasks, parent.depth + 1 for children.
    #[serde(default)]
    pub depth: u32,
    /// Role of a delegated child (`implementer` / `tester`).
    /// `None` for top-level tasks and legacy records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<DelegateRole>,
    /// Worker pid while executing; `None` until the worker is spawned.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    /// Pid namespace the `pid` belongs to (`platform::host_scope`). `None` on
    /// records written before the stamp existed, which are assumed local.
    ///
    /// A reader whose own scope differs (a Windows worker's pid seen by a WSL
    /// status server over the same state dir) must never call `pid_alive` on
    /// it: the pid is simply absent from that namespace and a liveness probe
    /// would report a healthy worker as dead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid_scope: Option<String>,
    /// Last observed prompt token count for this task (runner turn
    /// telemetry). Summed across `executing` tasks to estimate live KV
    /// pressure. `None` until a turn reports one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_prompt_tokens: Option<u64>,
    /// Why this task is waiting for admission, when queued:
    /// `"session_lease"` | `"aimd_kv_pressure"` | `"slot_cap"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_reason: Option<String>,
    /// Epoch ms of the last heartbeat.
    #[serde(default)]
    pub heartbeat: u64,
    /// Epoch ms.
    pub created_at: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started_at: Option<u64>,
    #[serde(alias = "completed_at", skip_serializing_if = "Option::is_none")]
    pub ended_at: Option<u64>,
    /// Pre-dispatch git baseline snapshot (`repo` flag + baseline untracked
    /// set) captured when the task was dispatched. New records render from
    /// the persisted `receipt`; this field is retained for legacy records
    /// (written before `receipt` existed) so the shared terminal renderer can
    /// recompute their Ground-Truth Receipt from the same baseline the worker
    /// used instead of an empty default.
    #[cfg(feature = "mcp")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<crate::mcp::receipt::Baseline>,
    /// Rendered completion receipt sections persisted at terminal transition.
    /// `None` on active records and on legacy records written before the
    /// field existed; legacy readers fall back to the documented baseline +
    /// session-ledger recomputation (see `mcp::receipt::render_task_output`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt: Option<TaskReceipt>,
    /// Once-per-session engine-serving context captured from the first
    /// `session_start` (profile, launch command, base URL, model, build
    /// identity, calibration, Castor build). Visible through status/wait.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serving_context: Option<serde_json::Value>,
    /// Structured verification evidence derived from the session ledger at
    /// terminal transition (and flattened onto the record JSON as
    /// `edited_paths` / `commands_run` / `test_command` / `test_summary` /
    /// `verification`). Empty on active records and legacy records.
    #[serde(flatten)]
    pub evidence: crate::task::verification::VerificationEvidence,
}

/// Whether `rec` is a descendant of `root_task_id` at any depth.
///
/// A delegated child always records the full ancestor chain (root..parent) in
/// `lineage`, so membership is a lineage check. `parent_task_id` is kept as a
/// fallback for records written before `lineage` existed.
pub fn is_descendant_of(rec: &TaskRecord, root_task_id: &str) -> bool {
    rec.id != root_task_id
        && (rec.lineage.iter().any(|id| id == root_task_id)
            || rec.parent_task_id.as_deref() == Some(root_task_id))
}

/// Errors from registry operations.
#[derive(Debug, thiserror::Error)]
pub enum RegistryError {
    #[error("task '{id}' not found")]
    NotFound { id: String },
    #[error(
        "task '{id}' is already terminal ({status}); exactly one terminal transition is allowed"
    )]
    AlreadyTerminal { id: String, status: TaskStatus },
    #[error("delegation depth {depth} exceeds maximum allowed depth {max_depth}")]
    DepthExceeded { depth: u32, max_depth: u32 },
    #[error(
        "requested session_id '{session_id}' matches an ancestor task's session; a delegated child must use a fresh session id"
    )]
    AncestorSessionCycle { session_id: String },
    #[error("invalid session_id '{session_id}': {reason}")]
    InvalidSessionId { session_id: String, reason: String },
    #[error(
        "ancestor task '{id}' not found while validating delegation lineage; refusing to skip a missing ancestor"
    )]
    MissingAncestor { id: String },
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

impl PartialEq for RegistryError {
    fn eq(&self, other: &Self) -> bool {
        use RegistryError::*;
        match (self, other) {
            (NotFound { id: a }, NotFound { id: b }) => a == b,
            (AlreadyTerminal { id: a, status: sa }, AlreadyTerminal { id: b, status: sb }) => {
                a == b && sa == sb
            }
            (
                DepthExceeded {
                    depth: da,
                    max_depth: ma,
                },
                DepthExceeded {
                    depth: db,
                    max_depth: mb,
                },
            ) => da == db && ma == mb,
            (
                AncestorSessionCycle { session_id: a },
                AncestorSessionCycle { session_id: b },
            ) => a == b,
            (
                InvalidSessionId {
                    session_id: a,
                    reason: ra,
                },
                InvalidSessionId {
                    session_id: b,
                    reason: rb,
                },
            ) => a == b && ra == rb,
            (MissingAncestor { id: a }, MissingAncestor { id: b }) => a == b,
            (Io(_), Io(_)) => true,
            _ => false,
        }
    }
}

/// Outcome of reading a task's disk mirror.
#[derive(Debug)]
pub enum DiskRead {
    /// The task file does not exist.
    NotFound,
    /// The file exists but is corrupt/unparseable (with the parse error).
    Corrupt(String),
    /// A healthy, parsed record.
    Ok(Box<TaskRecord>),
}

/// In-memory task registry with a per-task disk mirror.
///
/// Cheaply cloneable; all clones share the same map.
#[derive(Clone)]
pub struct TaskRegistry {
    state: StateDir,
    inner: Arc<Inner>,
}

static TASK_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Single process-wide session counter shared by top-level dispatch and
/// delegated child generation so the two paths can never mint the same id
/// within one millisecond.
static SESSION_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Per-process entropy seed for session ids, initialised once from the
/// high-resolution clock mixed with the process id. Two processes starting
/// at the same millisecond therefore start from different seeds even before
/// the pid segment is considered.
static SESSION_NONCE_SEED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

/// SplitMix64 finaliser: a bijective integer mixer used to turn a
/// process-unique seed plus a monotonic sequence into a nonce that differs
/// for every distinct sequence value.
fn splitmix64(mut state: u64) -> u64 {
    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn session_nonce_seed() -> u64 {
    *SESSION_NONCE_SEED.get_or_init(|| {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        splitmix64(
            nanos ^ (std::process::id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ 0x243F_6A88_85A3_08D3,
        )
    })
}

/// Generate a collision-resistant session id:
/// `castor_session_{epoch_ms}_{pid}_{seq}_{nonce}` where `seq` is a
/// process-wide monotonic counter shared by every generator, `pid` scopes
/// the id to this process, and `nonce` is a SplitMix64 mix of a per-process
/// entropy seed with `seq` (bijective in `seq`, so ids are distinct even
/// when two concurrent processes mint in the same millisecond with the
/// same starting sequence). The pid + nonce segments make a cross-process
/// collision impossible without also colliding on process, seed, and
/// sequence; `allocate_session_id` still claims the id atomically on disk
/// as a final guard.
pub fn generate_session_id() -> String {
    let seq = SESSION_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let pid = std::process::id();
    let nonce = splitmix64(session_nonce_seed() ^ seq.wrapping_add(0x9E37_79B9_7F4A_7C15));
    format!("castor_session_{}_{pid}_{seq}_{nonce:016x}", now_ms())
}

/// Sanitize session_id or prompt into a clean, concise slug.
fn sanitize_slug(session_id: &str, prompt: &str) -> String {
    let trimmed = session_id.trim();
    let source =
        if !trimmed.is_empty() && !trimmed.starts_with("castor_session_") && trimmed != "default" {
            trimmed.to_string()
        } else {
            let words: Vec<&str> = prompt.split_whitespace().take(3).collect();
            if words.is_empty() {
                "task".to_string()
            } else {
                words.join("_")
            }
        };

    let mut slug = String::new();
    let mut last_was_underscore = true;
    for c in source.chars() {
        if c.is_ascii_alphanumeric() {
            slug.push(c.to_ascii_lowercase());
            last_was_underscore = false;
        } else if !last_was_underscore {
            slug.push('_');
            last_was_underscore = true;
        }
        if slug.len() >= 16 {
            break;
        }
    }
    let res = slug.trim_end_matches('_');
    if res.is_empty() {
        "task".to_string()
    } else {
        res.to_string()
    }
}

/// Synchronous disk scan returning `(active_kv_tokens, active_task_count)`:
/// the sum of `last_prompt_tokens` and the count across `executing` task
/// records under `<state>/tasks`. Used by the AIMD controller, which runs
/// on the sync path; a missing/unparseable record contributes nothing.
pub fn scan_active_kv(state: &StateDir) -> (u64, usize) {
    let mut kv: u64 = 0;
    let mut count: usize = 0;
    if let Ok(entries) = fs::read_dir(state.tasks()) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with("task_") || !name.ends_with(".json") {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(entry.path())
                && let Ok(rec) = serde_json::from_str::<TaskRecord>(&raw)
                && rec.status == TaskStatus::Executing
            {
                count += 1;
                kv = kv.saturating_add(rec.last_prompt_tokens.unwrap_or(0));
            }
        }
    }
    (kv, count)
}

/// Generate a collision-proof task ID:
/// `task_{slug}_{YYYYMMDD_HHMMSS}_{millis:03}_{pid:04x}{seq:04x}`
pub fn generate_task_id(session_id: &str, prompt: &str) -> String {
    let slug = sanitize_slug(session_id, prompt);
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let millis = (now_ms % 1000) as u32;
    let pid = (std::process::id() & 0xffff) as u16;
    let seq = (TASK_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 0xffff) as u16;
    // chrono: one UTC civil-calendar render of the epoch instant.
    let dt = chrono::DateTime::<chrono::Utc>::from_timestamp((now_ms / 1000) as i64, 0)
        .unwrap_or_else(|| {
            chrono::DateTime::<chrono::Utc>::from_timestamp(0, 0)
                .expect("epoch zero is representable")
        });
    format!(
        "task_{slug}_{}_{millis:03}_{pid:04x}{seq:04x}",
        dt.format("%Y%m%d_%H%M%S"),
    )
}

/// A task record plus an optional in-memory cache timestamp. The cache slot
/// is evicted once the record outlives [`TERMINAL_CACHE_TTL_MS`] past its
/// terminal state, so a long-lived process never grows unboundedly.
type CachedTask = (TaskRecord, Option<u64>);

/// Terminal records older than this (ms past their terminal stamp) are
/// evicted from the in-memory map; disk remains the durable mirror.
const TERMINAL_CACHE_TTL_MS: u64 = 24 * 60 * 60 * 1000;

struct Inner {
    tasks: Arc<Mutex<HashMap<String, CachedTask>>>,
    /// Per-task terminal-transition broadcast channels, retained only while a
    /// receiver is subscribed; entries are pruned once the last subscriber
    /// leaves so a long-lived status server never grows unboundedly.
    terminal_txs: Mutex<HashMap<String, broadcast::Sender<u64>>>,
}

impl Inner {
    /// Drop memory-cache entries whose terminal stamp is older than the TTL.
    fn evict_expired_terminal(&self, now: u64) {
        let mut tasks = match self.tasks.try_lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        tasks.retain(|_, (rec, cached_at)| {
            !rec.status.is_terminal()
                || cached_at.is_none_or(|at| now.saturating_sub(at) < TERMINAL_CACHE_TTL_MS)
        });
    }
}

/// Whether two session ids refer to the same session ledger. Session ids are
/// ASCII tokens that name a directory under `state/sessions`; on Windows and
/// other case-insensitive filesystems `Root_Sess` and `root_sess` share one
/// ledger, so comparisons are case-insensitive to keep cycle checks and fresh
/// generation safe on every platform.
fn session_ids_match(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

impl TaskRegistry {
    pub fn new(state: &StateDir) -> Self {
        Self {
            state: state.clone(),
            inner: Arc::new(Inner {
                tasks: Arc::new(Mutex::new(HashMap::new())),
                terminal_txs: Mutex::new(HashMap::new()),
            }),
        }
    }

    pub fn state_dir(&self) -> &StateDir {
        &self.state
    }

    /// Subscribe to a specific task's terminal-transition channel.
    ///
    /// The returned receiver is woken (a value is received) whenever that
    /// task reaches a terminal state. If the task has no channel yet, one is
    /// created on demand. Dropping the last receiver prunes the channel.
    pub async fn subscribe_terminal(&self, id: &str) -> broadcast::Receiver<u64> {
        let mut map = self.inner.terminal_txs.lock().await;
        let tx = map
            .entry(id.to_string())
            .or_insert_with(|| broadcast::channel(8).0);
        tx.subscribe()
    }

    /// Path of the disk mirror for a task id.
    pub fn task_path(&self, id: &str) -> PathBuf {
        self.state.tasks().join(format!("{id}.json"))
    }

    /// Atomically write a record to its disk mirror (shared canonical
    /// `atomic_write`: tempfile + fsync + rename, unique temp name).
    fn save_to_disk(&self, rec: &TaskRecord) -> std::io::Result<()> {
        let dir = self.state.tasks();
        fs::create_dir_all(&dir)?;
        let path = self.task_path(&rec.id);
        let json = serde_json::to_string_pretty(rec)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        crate::tools::fs::atomic_write(&path, &json)
            .map_err(|e| std::io::Error::other(e.to_string()))
    }

    /// Create a new task in the `queued` state and mirror it to disk.
    ///
    /// Returns the unique, collision-proof task id (`task_<slug>_<timestamp>_<rand>`).
    pub async fn create(
        &self,
        prompt: impl Into<String>,
        cwd: impl Into<String>,
        session_id: impl Into<String>,
    ) -> Result<String, RegistryError> {
        let now = now_ms();
        let prompt_str = prompt.into();
        let cwd_str = cwd.into();
        let session_id_str = session_id.into();

        // Defensive validation at the registry boundary: a caller-supplied
        // `session_id` names a directory under `state/sessions`, so reject
        // traversal / separator / drive / reserved / control characters with
        // the same strict validator `create_child` uses, before any id is
        // minted or record persisted. This must not rely on the MCP layer
        // having validated first.
        crate::tools::delegate::validate_session_id(&session_id_str).map_err(|reason| {
            RegistryError::InvalidSessionId {
                session_id: session_id_str.clone(),
                reason,
            }
        })?;

        // Guaranteed collision-proof: generate task ID and ensure disk uniqueness.
        let mut id = generate_task_id(&session_id_str, &prompt_str);
        while self.task_path(&id).exists() {
            id = generate_task_id(&session_id_str, &prompt_str);
        }

        let rec = TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: id.clone(),
            status: TaskStatus::Queued,
            reason: None,
            output: None,
            prompt: prompt_str,
            cwd: cwd_str,
            session_id: session_id_str,
            parent_task_id: None,
            lineage: Vec::new(),
            depth: 0,
            role: None,
            pid: None,
            pid_scope: None,
            last_prompt_tokens: None,
            queue_reason: None,
            heartbeat: now,
            created_at: now,
            started_at: None,
            ended_at: None,
            #[cfg(feature = "mcp")]
            baseline: None,
            receipt: None,
        };
        self.save_to_disk(&rec)?;
        self.inner
            .tasks
            .lock()
            .await
            .insert(id.clone(), (rec, None));
        self.inner.evict_expired_terminal(now);
        Ok(id)
    }

    /// Allocate and reserve a fresh top-level session id.
    ///
    /// Uses the shared process-wide monotonic generator and skips ids
    /// referenced by any existing task, session ledger directory, or live
    /// session lease lock. The candidate's session directory is created
    /// atomically to claim the id across concurrent CLI processes.
    pub async fn allocate_session_id(&self) -> String {
        let _ = fs::create_dir_all(self.state.sessions());
        let used_sessions: HashSet<String> = self
            .list()
            .await
            .into_iter()
            .map(|r| r.session_id)
            .collect();
        loop {
            let candidate = self.pick_fresh_session_id(&used_sessions, generate_session_id);
            match fs::create_dir(self.state.sessions().join(&candidate)) {
                Ok(()) => return candidate,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(_) => return candidate,
            }
        }
    }

    /// Pick a fresh child session id from `next`, skipping any id in
    /// `used_sessions`, any existing session ledger directory, and any live
    /// session lease lock file.
    fn pick_fresh_session_id(
        &self,
        used_sessions: &HashSet<String>,
        mut next: impl FnMut() -> String,
    ) -> String {
        loop {
            let candidate = next();
            if used_sessions
                .iter()
                .any(|session| session_ids_match(session, &candidate))
            {
                continue;
            }
            if self.state.sessions().join(&candidate).exists() {
                continue;
            }
            let lock_name = crate::task::session_lease::lock_name(&candidate);
            if self
                .state
                .locks()
                .join(format!("{lock_name}.lock"))
                .exists()
            {
                continue;
            }
            return candidate;
        }
    }

    /// Create a delegated child task under `parent_task_id`.
    ///
    /// The child always gets a fresh task id and a fresh session id unless the
    /// caller requests one through `session_id`; a requested session equal to
    /// the parent's or any ancestor's session is rejected (a child sharing an
    /// ancestor session would deadlock behind the parent's session lease).
    /// `lineage` records root..parent task ids and `depth` is parent.depth + 1,
    /// bounded by [`crate::tools::delegate::max_delegation_depth`]. The role
    /// defaults to `implementer` when `role` is `None`.
    pub async fn create_child(
        &self,
        parent_task_id: &str,
        prompt: impl Into<String>,
        cwd: impl Into<String>,
        session_id: Option<&str>,
        role: Option<DelegateRole>,
    ) -> Result<String, RegistryError> {
        let parent = self
            .get(parent_task_id)
            .await
            .ok_or_else(|| RegistryError::NotFound {
                id: parent_task_id.to_string(),
            })?;
        let depth = parent.depth.saturating_add(1);
        let max_depth = crate::tools::delegate::max_delegation_depth();
        if depth > max_depth {
            return Err(RegistryError::DepthExceeded { depth, max_depth });
        }
        // Ancestor sessions: the parent and every task id in its lineage.
        // Fail closed when a lineage record is missing: silently skipping it
        // would hide a session cycle behind a missing/evicted ancestor file.
        let mut ancestor_sessions: Vec<String> = vec![parent.session_id.clone()];
        for ancestor_id in &parent.lineage {
            let Some(anc) = self.get(ancestor_id).await else {
                return Err(RegistryError::MissingAncestor {
                    id: ancestor_id.clone(),
                });
            };
            ancestor_sessions.push(anc.session_id);
        }
        let requested = session_id;
        if let Some(sid) = requested {
            crate::tools::delegate::validate_session_id(sid).map_err(|reason| {
                RegistryError::InvalidSessionId {
                    session_id: sid.to_string(),
                    reason,
                }
            })?;
            if ancestor_sessions
                .iter()
                .any(|a| session_ids_match(a, sid))
            {
                return Err(RegistryError::AncestorSessionCycle {
                    session_id: sid.to_string(),
                });
            }
        }
        let session_id_str = match requested {
            Some(sid) => sid.to_string(),
            None => {
                // Fresh session generation must avoid every existing task's
                // session (top-level, sibling, active) as well as existing
                // session ledgers and session lease locks. Retrying through
                // the shared monotonic generator guarantees progress.
                let all_tasks = self.list().await;
                let used_sessions: HashSet<String> = all_tasks
                    .into_iter()
                    .map(|r| r.session_id)
                    .chain(ancestor_sessions.iter().cloned())
                    .collect();
                self.pick_fresh_session_id(&used_sessions, generate_session_id)
            }
        };
        let mut lineage = parent.lineage.clone();
        lineage.push(parent.id.clone());
        let prompt_str = prompt.into();
        let cwd_str = cwd.into();
        let role = Some(role.unwrap_or(DelegateRole::Implementer));
        let now = now_ms();
        let mut id = generate_task_id(&session_id_str, &prompt_str);
        while self.task_path(&id).exists() {
            id = generate_task_id(&session_id_str, &prompt_str);
        }
        let rec = TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: id.clone(),
            status: TaskStatus::Queued,
            reason: None,
            output: None,
            prompt: prompt_str,
            cwd: cwd_str,
            session_id: session_id_str,
            parent_task_id: Some(parent_task_id.to_string()),
            lineage,
            depth,
            role,
            pid: None,
            pid_scope: None,
            last_prompt_tokens: None,
            queue_reason: None,
            heartbeat: now,
            created_at: now,
            started_at: None,
            ended_at: None,
            #[cfg(feature = "mcp")]
            baseline: None,
            receipt: None,
        };
        self.save_to_disk(&rec)?;
        self.inner
            .tasks
            .lock()
            .await
            .insert(id.clone(), (rec, None));
        self.inner.evict_expired_terminal(now);
        Ok(id)
    }

    /// Fetch a task by id (disk mirror first to see cross-process updates, then in-memory).
    pub async fn get(&self, id: &str) -> Option<TaskRecord> {
        if let Ok(raw) = fs::read_to_string(self.task_path(id))
            && let Ok(rec) = serde_json::from_str::<TaskRecord>(&raw)
        {
            self.inner
                .tasks
                .lock()
                .await
                .insert(id.to_string(), (rec.clone(), None));
            return Some(rec);
        }
        self.inner
            .tasks
            .lock()
            .await
            .get(id)
            .map(|(rec, _)| rec.clone())
    }

    /// Read a task's disk mirror, distinguishing the three execution signals:
    /// the file is absent, the file is corrupt/unparseable, or it is healthy.
    ///
    /// This is the seam the status server uses to return HTTP 400 (never 500)
    /// for a malformed disk file.
    pub fn read_disk(&self, id: &str) -> DiskRead {
        let path = self.task_path(id);
        let raw = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return DiskRead::NotFound,
            Err(e) => return DiskRead::Corrupt(e.to_string()),
        };
        match serde_json::from_str::<TaskRecord>(&raw) {
            Ok(rec) => DiskRead::Ok(Box::new(rec)),
            Err(e) => DiskRead::Corrupt(e.to_string()),
        }
    }

    /// List all known tasks (refreshed from disk mirror).
    ///
    /// The directory scan runs on the blocking pool so async worker threads
    /// are never stalled by disk enumeration, and the state mutex is not
    /// held across the scan: records are cached first, the snapshot is then
    /// taken under a brief lock.
    pub async fn list(&self) -> Vec<TaskRecord> {
        let dir = self.state.tasks().clone();
        let tasks = self.inner.tasks.clone();
        tokio::task::spawn_blocking(move || {
            if let Ok(entries) = fs::read_dir(&dir) {
                let mut cached = tasks.blocking_lock();
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if !name.ends_with(".json") || !name.starts_with("task_") {
                        continue;
                    }
                    if let Ok(raw) = fs::read_to_string(entry.path())
                        && let Ok(rec) = serde_json::from_str::<TaskRecord>(&raw)
                    {
                        cached.insert(rec.id.clone(), (rec, None));
                    }
                }
            }
        })
        .await
        .ok();
        let map = self.inner.tasks.lock().await;
        map.values().map(|(rec, _)| rec.clone()).collect()
    }

    /// All known descendants of `root_task_id` (any depth, including queued
    /// and executing), refreshed from the disk mirror.
    pub async fn descendants_of(&self, root_task_id: &str) -> Vec<TaskRecord> {
        self.list()
            .await
            .into_iter()
            .filter(|rec| is_descendant_of(rec, root_task_id))
            .collect()
    }

    /// Record the latest prompt token count on a task (turn telemetry).
    pub async fn record_prompt_tokens(&self, id: &str, tokens: u64) -> Result<TaskRecord, RegistryError> {
        self.update(id, |r| r.last_prompt_tokens = Some(tokens)).await
    }

    /// Live KV-pressure estimate: sum of `last_prompt_tokens` across
    /// currently `executing` tasks (in-memory + disk mirror).
    pub async fn active_kv_tokens(&self) -> u64 {
        self.list()
            .await
            .into_iter()
            .filter(|r| r.status == TaskStatus::Executing)
            .filter_map(|r| r.last_prompt_tokens)
            .sum()
    }

    /// Count of currently `executing` tasks.
    pub async fn active_task_count(&self) -> usize {
        self.list()
            .await
            .into_iter()
            .filter(|r| r.status == TaskStatus::Executing)
            .count()
    }

    /// Apply a mutation to a task and mirror it to disk.
    ///
    /// The closure receives the mutable record; the result is persisted
    /// atomically. Returns the updated record.
    pub async fn update<F>(&self, id: &str, f: F) -> Result<TaskRecord, RegistryError>
    where
        F: FnOnce(&mut TaskRecord),
    {
        let mut map = self.inner.tasks.lock().await;
        if let Ok(raw) = fs::read_to_string(self.task_path(id))
            && let Ok(rec) = serde_json::from_str::<TaskRecord>(&raw)
        {
            map.insert(id.to_string(), (rec, None));
        }
        let (rec, _) = map
            .get_mut(id)
            .ok_or_else(|| RegistryError::NotFound { id: id.to_string() })?;
        f(rec);
        let snapshot = rec.clone();
        // Persist while still holding the state mutex: a concurrent
        // transition must not observe the pre-write state and race the
        // mirror rename (last rename would clobber this write).
        self.save_to_disk(&snapshot)?;
        map.insert(id.to_string(), (snapshot.clone(), None));
        Ok(snapshot)
    }

    /// Transition a task to a new status.
    ///
    /// - Entering `executing` stamps `started_at` (once).
    /// - Entering a terminal state stamps `ended_at` and stores `reason`.
    /// - **Exactly one terminal transition ever**: if the task is already
    ///   terminal, the transition is rejected with [`RegistryError::AlreadyTerminal`].
    ///
    /// The new state is mirrored to disk.
    pub async fn transition(
        &self,
        id: &str,
        new: TaskStatus,
        reason: Option<String>,
    ) -> Result<TaskRecord, RegistryError> {
        let now = now_ms();
        let mut map = self.inner.tasks.lock().await;
        if let Ok(raw) = fs::read_to_string(self.task_path(id))
            && let Ok(rec) = serde_json::from_str::<TaskRecord>(&raw)
        {
            map.insert(id.to_string(), (rec, None));
        }
        let (rec, _) = map
            .get_mut(id)
            .ok_or_else(|| RegistryError::NotFound { id: id.to_string() })?;

        if rec.status.is_terminal() {
            return Err(RegistryError::AlreadyTerminal {
                id: id.to_string(),
                status: rec.status,
            });
        }

        rec.status = new;
        // `reason` is carried only by non-completed terminal statuses: a
        // clean `completed` record keeps the full report in `output` alone,
        // never duplicated as `reason`.
        rec.reason = if new == TaskStatus::Completed {
            None
        } else {
            reason
        };
        // A non-terminal transition never clears a previously recorded
        // `output` (e.g. a salvaged report folded in before a follow-up
        // status stamp); a failed terminal transition keeps any output that
        // was recorded (failed tasks keep their report when available).
        if new.is_terminal() && new != TaskStatus::Failed {
            rec.output = None;
        }
        if new.is_terminal() {
            rec.receipt = None;
            rec.evidence = crate::task::verification::derive_verification_evidence(
                &self.state,
                &rec.session_id,
                None,
            )
            .unwrap_or_default();
        }
        rec.heartbeat = now;
        if new == TaskStatus::Executing && rec.started_at.is_none() {
            rec.started_at = Some(now);
        }
        if new.is_terminal() {
            rec.ended_at = Some(now);
        }
        let snapshot = rec.clone();
        // Persist before releasing the state mutex: a concurrent transition
        // must never race this mirror rename and clobber the terminal state.
        self.save_to_disk(&snapshot)?;
        map.insert(id.to_string(), (snapshot.clone(), Some(now)));
        // Wake any waiters on a terminal transition (per-task broadcast).
        if new.is_terminal() {
            let mut txs = self.inner.terminal_txs.lock().await;
            if let Some(tx) = txs.get(id) {
                let _ = tx.send(now);
            }
            if txs.get(id).is_none_or(|tx| tx.receiver_count() == 0) {
                txs.remove(id);
            }
        }
        self.inner.evict_expired_terminal(now);
        Ok(snapshot)
    }

    /// Terminal transition that also persists the worker's full final report.
    ///
    /// `reason` stays the short human-facing status line; `output` carries the
    /// complete final assistant response so async `wait`/`status` readers
    /// never lose the full reasoning/report when the model wrote outside a
    /// structured summary field. Identical terminal-idempotence and wake
    /// semantics as [`transition`](Self::transition).
    pub async fn transition_with_output(
        &self,
        id: &str,
        new: TaskStatus,
        reason: Option<String>,
        output: Option<String>,
    ) -> Result<TaskRecord, RegistryError> {
        self.transition_with_output_and_receipt(id, new, reason, output, None)
            .await
    }

    /// Terminal transition that persists both the worker's full final report
    /// and its rendered completion receipt sections. Readers render the stored
    /// receipt verbatim so historical results never mutate when the workspace
    /// or session ledger changes later.
    pub async fn transition_with_output_and_receipt(
        &self,
        id: &str,
        new: TaskStatus,
        reason: Option<String>,
        output: Option<String>,
        receipt: Option<TaskReceipt>,
    ) -> Result<TaskRecord, RegistryError> {
        let now = now_ms();
        let mut map = self.inner.tasks.lock().await;
        if let Ok(raw) = fs::read_to_string(self.task_path(id))
            && let Ok(rec) = serde_json::from_str::<TaskRecord>(&raw)
        {
            map.insert(id.to_string(), (rec, None));
        }
        let (rec, _) = map
            .get_mut(id)
            .ok_or_else(|| RegistryError::NotFound { id: id.to_string() })?;

        if rec.status.is_terminal() {
            return Err(RegistryError::AlreadyTerminal {
                id: id.to_string(),
                status: rec.status,
            });
        }

        rec.status = new;
        // `reason` is carried only by non-completed terminal statuses (and
        // salvage notes on `completed_with_salvage`): a clean `completed`
        // record keeps the full report in `output` alone, never duplicated.
        rec.reason = match (new, reason) {
            (TaskStatus::Completed, _) => None,
            (TaskStatus::CompletedWithSalvage, Some(r)) if output.is_none() => Some(r),
            (TaskStatus::CompletedWithSalvage, _) => None,
            (_, r) => r,
        };
        if output.is_some() || new != TaskStatus::Failed {
            rec.output = output;
        }
        if new.is_terminal() {
            rec.receipt = receipt;
            rec.evidence = crate::task::verification::derive_verification_evidence(
                &self.state,
                &rec.session_id,
                None,
            )
            .unwrap_or_default();
        }
        rec.heartbeat = now;
        if new == TaskStatus::Executing && rec.started_at.is_none() {
            rec.started_at = Some(now);
        }
        if new.is_terminal() {
            rec.ended_at = Some(now);
        }
        let snapshot = rec.clone();
        // Persist before releasing the state mutex: a concurrent transition
        // must never race this mirror rename and clobber the terminal state.
        self.save_to_disk(&snapshot)?;
        map.insert(id.to_string(), (snapshot.clone(), Some(now)));
        // Wake any waiters on a terminal transition (per-task broadcast).
        if new.is_terminal() {
            let mut txs = self.inner.terminal_txs.lock().await;
            if let Some(tx) = txs.get(id) {
                let _ = tx.send(now);
            }
            if txs.get(id).is_none_or(|tx| tx.receiver_count() == 0) {
                txs.remove(id);
            }
        }
        self.inner.evict_expired_terminal(now);
        Ok(snapshot)
    }

    /// Reap orphaned tasks: any `executing` task whose worker pid is dead is
    /// transitioned to `failed` with reason `"orphaned worker died"`.
    ///
    /// Returns the number of tasks reaped. Idempotent: a task already
    /// terminal is never touched (terminal-event idempotence).
    pub async fn reap_orphans(&self) -> usize {
        let candidates: Vec<String> = {
            let map = self.inner.tasks.lock().await;
            map.values()
                .filter(|(r, _)| r.status == TaskStatus::Executing)
                .map(|(r, _)| r.id.clone())
                .collect()
        };
        let mut reaped = 0;
        for id in candidates {
            let Some(rec) = self.get(&id).await else {
                continue;
            };
            let Some(pid) = rec.pid else {
                continue;
            };
            // A pid from another OS/pid namespace (shared state dir read from
            // WSL) is not probeable here; never declare it dead.
            if !crate::platform::pid_scope_is_local(rec.pid_scope.as_deref()) {
                continue;
            }
            if pid_alive(pid) {
                continue;
            }
            match self
                .transition(&id, TaskStatus::Failed, Some("orphaned worker died".into()))
                .await
            {
                Ok(rec) => {
                    crate::runner::events::append_final_event(
                        &self.state,
                        &rec.session_id,
                        &rec.id,
                        &rec.status.to_string(),
                        rec.reason.as_deref().unwrap_or("orphaned worker died"),
                    );
                    reaped += 1;
                }
                Err(RegistryError::AlreadyTerminal { .. }) => {}
                Err(e) => {
                    eprintln!("castor: orphan reap failed for {id}: {e}");
                }
            }
        }
        reaped
    }

    /// Reap orphaned tasks from the on-disk mirror, for startup / boot recovery.
    ///
    /// Unlike [`Self::reap_orphans`] — which only sees tasks this process holds in
    /// memory — this scans `<state>/tasks/*.json` directly. That is the seam that
    /// turns a reboot into honest terminal states: a task left `executing` (or
    /// `queued`) by a process that died without running its shutdown path is
    /// reconciled the next time an MCP instance boots and runs this reaper.
    ///
    /// Reap rules (idempotent: an already-terminal record is never touched):
    /// - `executing` with a worker pid that is dead → `failed` /
    ///   `"process terminated / system reboot"`. A *live* pid is always
    ///   respected (never reaped), so a healthy long-running worker is never
    ///   false-positived.
    /// - `executing` with *no* pid but a heartbeat older than 60 s → `failed` /
    ///   `"process terminated / system reboot"` (the worker died before it ever
    ///   stamped its identity; a 60 s grace covers a fresh transition).
    /// - `queued` with a dead owner pid → `cancelled` /
    ///   `"worker never started / process terminated"` immediately: a killed
    ///   CLI process must not leave a permanent `QUEUED` ghost in the Trace UI.
    /// - `queued` with no pid whose `created_at` is older than 5 minutes →
    ///   `cancelled` / `"worker never started / process terminated"`.
    ///
    /// Returns the number of tasks reaped.
    /// Synchronous disk scan reaping orphan task files.
    pub fn reap_orphans_disk_sync(&self) -> usize {
        const STALE_HEARTBEAT_MS: u64 = 60_000; // 60 s
        const STALE_QUEUED_MS: u64 = 5 * 60 * 1000; // 5 min
        let now = now_ms();
        let dir = self.state.tasks();
        let Ok(entries) = fs::read_dir(&dir) else {
            return 0;
        };
        let mut reaped = 0;
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with("task_") || !name.ends_with(".json") {
                continue;
            }
            let Ok(raw) = fs::read_to_string(&path) else {
                continue;
            };
            let Ok(mut rec) = serde_json::from_str::<TaskRecord>(&raw) else {
                continue;
            };
            if rec.status.is_terminal() {
                continue;
            }
            // Whether this scan actually changes the record: only a changed
            // record is persisted and counted (an unchanged live task must not
            // be rewritten on every boot reap).
            let mut changed = false;
            match rec.status {
                TaskStatus::Executing => {
                    let pid = rec.pid;
                    match pid {
                        // No worker identity: only reap once the heartbeat has
                        // gone stale (a freshly transitioned task gets 60 s).
                        None if now.saturating_sub(rec.heartbeat) < STALE_HEARTBEAT_MS => continue,
                        None => {
                            rec.status = TaskStatus::Failed;
                            rec.reason = Some("process terminated / system reboot".into());
                            rec.ended_at = Some(now);
                            changed = true;
                        }
                        // Live worker: never reap (avoids false-positiving a
                        // healthy long-running task).
                        Some(p) if pid_alive(p) => continue,
                        // Cross-OS / PID namespace grace: if the heartbeat is still
                        // fresh, do not reap even if pid_alive is false (e.g. PID
                        // belongs to another namespace or OS boundary).
                        Some(_) if now.saturating_sub(rec.heartbeat) < STALE_HEARTBEAT_MS => {
                            continue;
                        }
                        Some(_) => {
                            rec.status = TaskStatus::Failed;
                            rec.reason = Some("process terminated / system reboot".into());
                            rec.ended_at = Some(now);
                            changed = true;
                        }
                    }
                }
                TaskStatus::Queued => {
                    // Reap rules for a queued record:
                    // - A *live local* owner pid: never reap (the worker may be
                    //   about to claim its slot).
                    // - A *dead local* owner pid: terminal now — a killed CLI
                    //   run must not leave a permanent QUEUED ghost.
                    // - No pid, or a foreign-scope pid that cannot be probed:
                    //   the 5-minute stale-queue grace is the only protection,
                    //   so reap once `created_at` is older than the grace.
                    let local_scope = crate::platform::pid_scope_is_local(rec.pid_scope.as_deref());
                    let dead_local_owner = matches!(
                        rec.pid,
                        Some(p) if local_scope && !pid_alive(p)
                    );
                    let unprobed_owner = rec.pid.is_none() || !local_scope;
                    let stale_queue = now.saturating_sub(rec.created_at) >= STALE_QUEUED_MS;
                    if dead_local_owner || (unprobed_owner && stale_queue) {
                        rec.status = TaskStatus::Cancelled;
                        rec.reason = Some("worker never started / process terminated".into());
                        rec.ended_at = Some(now);
                        changed = true;
                    }
                }
                _ => continue,
            }
            if !changed {
                continue;
            }
            rec.evidence = crate::task::verification::derive_verification_evidence(
                &self.state,
                &rec.session_id,
                None,
            )
            .unwrap_or_default();
            match self.save_to_disk(&rec) {
                Ok(()) => {
                    crate::runner::events::append_final_event(
                        &self.state,
                        &rec.session_id,
                        &rec.id,
                        &rec.status.to_string(),
                        rec.reason.as_deref().unwrap_or(""),
                    );
                    reaped += 1;
                }
                Err(_) => eprintln!("castor: failed to persist reaped task {}", rec.id),
            }
        }
        reaped
    }

    /// Asynchronous wrapper dispatching the blocking filesystem scan to
    /// [`tokio::task::spawn_blocking`] so the Tokio reactor worker threads are
    /// never stalled.
    pub async fn reap_orphans_disk(&self) -> usize {
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.reap_orphans_disk_sync())
            .await
            .unwrap_or(0)
    }

    /// Reap stale **slot** files: delete any `<state>/tasks/slots/slot_N.json`
    /// whose owner pid is dead (including zombies). A live owner's slot is
    /// never reaped. Returns the number of slot files removed. Idempotent.
    pub async fn reap_slots(&self) -> usize {
        let state = self.state.clone();
        tokio::task::spawn_blocking(move || TaskGate::new(&state, 1).reap_slots())
            .await
            .unwrap_or(0)
    }

    /// Cancel a task unconditionally: stamp terminal `cancelled`, set
    /// `ended_at`, persist to the disk mirror, and wake terminal waiters.
    ///
    /// Unlike [`Self::transition`], cancelling is idempotent: a task that is
    /// already `cancelled` returns `Ok` with its current record (a repeat
    /// cancel is a no-op, not an error), and a task that reached a *different*
    /// terminal state first (its worker completed/failed while the cancel was
    /// in flight) keeps that state — the operator request simply no-ops.
    /// Only `NotFound` is an error.
    pub async fn cancel(
        &self,
        id: &str,
        reason: Option<String>,
    ) -> Result<TaskRecord, RegistryError> {
        let now = now_ms();
        let mut map = self.inner.tasks.lock().await;
        // Disk mirror first: the cancelling process is frequently a different
        // process than the worker, so the on-disk record is the truth.
        if let Ok(raw) = fs::read_to_string(self.task_path(id))
            && let Ok(rec) = serde_json::from_str::<TaskRecord>(&raw)
        {
            map.insert(id.to_string(), (rec, None));
        }
        let (rec, _) = map
            .get_mut(id)
            .ok_or_else(|| RegistryError::NotFound { id: id.to_string() })?;

        if rec.status == TaskStatus::Cancelled {
            let snapshot = rec.clone();
            return Ok(snapshot);
        }
        if rec.status.is_terminal() {
            // A different terminal state won the race; keep it untouched.
            let snapshot = rec.clone();
            return Ok(snapshot);
        }

        rec.status = TaskStatus::Cancelled;
        rec.reason = reason;
        rec.heartbeat = now;
        rec.ended_at = Some(now);
        rec.evidence = crate::task::verification::derive_verification_evidence(
            &self.state,
            &rec.session_id,
            None,
        )
        .unwrap_or_default();
        let snapshot = rec.clone();
        // Persist before releasing the state mutex: a concurrent transition
        // must never race this mirror rename and clobber the terminal state.
        self.save_to_disk(&snapshot)?;
        map.insert(id.to_string(), (snapshot.clone(), Some(now)));
        // Wake any waiters on the terminal transition (per-task broadcast).
        let mut txs = self.inner.terminal_txs.lock().await;
        if let Some(tx) = txs.get(id) {
            let _ = tx.send(now);
        }
        if txs.get(id).is_none_or(|tx| tx.receiver_count() == 0) {
            txs.remove(id);
        }
        self.inner.evict_expired_terminal(now);
        Ok(snapshot)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering as Ord};

    static TMP: AtomicUsize = AtomicUsize::new(0);

    fn tmp_state() -> (StateDir, crate::platform::TempDirGuard) {
        let n = TMP.fetch_add(1, Ord::SeqCst);
        let guard = crate::platform::TempDirGuard::new(&format!("castor-reg-{n}"));
        let s = StateDir::new(guard.path().to_path_buf());
        s.ensure().unwrap();
        (s, guard)
    }

    /// A pid that is (almost certainly) dead: spawn a child and wait for it.
    fn dead_pid() -> u32 {
        #[cfg(windows)]
        let mut c = std::process::Command::new("cmd")
            .args(["/c", "exit", "0"])
            .spawn()
            .unwrap();
        #[cfg(not(windows))]
        let mut c = std::process::Command::new("true").spawn().unwrap();
        let pid = c.id();
        let _ = c.wait();
        pid
    }

    #[tokio::test]
    async fn create_get_list_update() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("do the thing", "/tmp", "sess-1").await.unwrap();
        assert!(id.starts_with("task_"));

        let rec = reg.get(&id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Queued);
        assert_eq!(rec.prompt, "do the thing");
        assert_eq!(rec.session_id, "sess-1");

        // Disk mirror exists and round-trips.
        let path = reg.task_path(&id);
        assert!(path.exists());
        assert_eq!(path.file_name().unwrap(), format!("{id}.json").as_str());
        let raw = fs::read_to_string(&path).unwrap();
        let from_disk: TaskRecord = serde_json::from_str(&raw).unwrap();
        assert_eq!(from_disk.id, id);

        // Update.
        let updated = reg
            .update(&id, |r| {
                r.pid = Some(1234);
            })
            .await
            .unwrap();
        assert_eq!(updated.pid, Some(1234));

        // List contains it.
        let all = reg.list().await;
        assert!(all.iter().any(|r| r.id == id));
    }

    #[tokio::test]
    async fn create_rejects_unsafe_session_ids() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        for bad in [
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
            &"x".repeat(crate::tools::delegate::MAX_SESSION_ID_BYTES + 1),
        ] {
            let err = reg.create("p", "/tmp", bad).await.unwrap_err();
            match err {
                RegistryError::InvalidSessionId { reason, .. } => {
                    assert!(!reason.is_empty());
                }
                other => panic!("'{bad}' must be InvalidSessionId, got {other:?}"),
            }
        }
        assert!(reg.list().await.is_empty(), "no rejected task may be persisted");
    }

    #[test]
    fn generate_session_id_includes_pid_and_nonce_and_is_unique() {
        let mut seen = std::collections::HashSet::new();
        for _ in 0..1000 {
            let id = generate_session_id();
            assert!(
                crate::tools::delegate::validate_session_id(&id).is_ok(),
                "generated id must pass the strict validator: {id}"
            );
            let parts: Vec<&str> = id.split('_').collect();
            assert_eq!(
                parts.len(),
                6,
                "castor_session_{{ms}}_{{pid}}_{{seq}}_{{nonce}}: {id}"
            );
            assert!(parts[2].parse::<u64>().is_ok(), "ms slot: {id}");
            assert_eq!(
                parts[3],
                std::process::id().to_string(),
                "pid segment must scope the id to this process: {id}"
            );
            assert!(parts[4].parse::<u64>().is_ok(), "seq slot: {id}");
            let nonce = parts[5];
            assert_eq!(nonce.len(), 16, "nonce must be 16 hex chars: {id}");
            assert!(
                nonce.chars().all(|c| c.is_ascii_hexdigit()),
                "nonce must be hex: {id}"
            );
            assert!(seen.insert(id), "duplicate generated session id");
        }
        assert_eq!(seen.len(), 1000);
    }

    #[tokio::test]
    async fn transition_stamps_times_and_mirrors() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("p", "/tmp", "s").await.unwrap();

        let before = now_ms();
        let rec = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();
        assert_eq!(rec.status, TaskStatus::Executing);
        assert!(rec.started_at.is_some());
        assert!(rec.ended_at.is_none());
        assert!(rec.started_at.unwrap() >= before);

        let rec = reg
            .transition(&id, TaskStatus::Completed, None)
            .await
            .unwrap();
        assert!(rec.ended_at.is_some());

        // Disk mirror reflects the terminal state.
        let raw = fs::read_to_string(reg.task_path(&id)).unwrap();
        let from_disk: TaskRecord = serde_json::from_str(&raw).unwrap();
        assert_eq!(from_disk.status, TaskStatus::Completed);
        assert!(from_disk.ended_at.is_some());
    }

    /// The worker's full final report persists through the disk mirror:
    /// `transition_with_output` stamps `output` alongside `reason`, and a
    /// fresh read of the record (the path an async waiter takes) returns it
    /// intact.
    #[tokio::test]
    async fn transition_with_output_persists_full_report() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("p", "/tmp", "s").await.unwrap();
        let report = "full reasoning and report\nwith multiple lines";
        let rec = reg
            .transition_with_output(
                &id,
                TaskStatus::Completed,
                Some("short reason".to_string()),
                Some(report.to_string()),
            )
            .await
            .unwrap();
        assert_eq!(rec.output.as_deref(), Some(report));
        assert_eq!(
            rec.reason, None,
            "a completed record must not duplicate the report as reason"
        );
        // The serialized record omits `reason` entirely: an async reader
        // never sees the report twice.
        let raw = serde_json::to_string(&rec).unwrap();
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert!(
            v.get("reason").is_none(),
            "completed record JSON must omit reason: {raw}"
        );
        // A fresh registry read (disk mirror first) returns the full output.
        let reg2 = TaskRegistry::new(&state);
        let from_disk = reg2.get(&id).await.unwrap();
        assert_eq!(from_disk.output.as_deref(), Some(report));
    }

    #[tokio::test]
    async fn transition_with_output_and_receipt_persists_receipt_roundtrip() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("p", "/tmp", "s").await.unwrap();
        let receipt = TaskReceipt {
            diff: "## Workspace Diff\nD".into(),
            commands: "## Commands Executed\nC".into(),
        };
        let rec = reg
            .transition_with_output_and_receipt(
                &id,
                TaskStatus::Completed,
                None,
                Some("report".into()),
                Some(receipt.clone()),
            )
            .await
            .unwrap();
        assert_eq!(rec.receipt, Some(receipt.clone()));

        // Fresh registry reads the disk mirror: receipt survives verbatim.
        let reg2 = TaskRegistry::new(&state);
        let from_disk = reg2.get(&id).await.unwrap();
        assert_eq!(from_disk.receipt, Some(receipt));
        assert_eq!(from_disk.output.as_deref(), Some("report"));
    }

    /// A non-terminal transition must never wipe an already-recorded
    /// `output`: only the terminal transition finalizes (and clears) the
    /// field. `transition_with_output` on a terminal status keeps its own
    /// output intact, and a later non-terminal transition cannot erase it.
    #[tokio::test]
    async fn non_terminal_transition_preserves_existing_output() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("p", "/tmp", "s").await.unwrap();

        // Record output on the live record via the with_output path.
        let rec = reg
            .transition_with_output(
                &id,
                TaskStatus::Executing,
                Some("starting".to_string()),
                Some("partial report".to_string()),
            )
            .await
            .unwrap();
        assert_eq!(rec.output.as_deref(), Some("partial report"));

        // A subsequent non-terminal transition keeps the output.
        let rec = reg
            .transition(
                &id,
                TaskStatus::Executing,
                Some("still running".to_string()),
            )
            .await
            .unwrap();
        assert_eq!(
            rec.output.as_deref(),
            Some("partial report"),
            "a non-terminal transition must not clear output"
        );

        // The terminal transition is where the record finalizes; the plain
        // `transition` path clears output only then.
        let rec = reg
            .transition(&id, TaskStatus::Completed, Some("done".to_string()))
            .await
            .unwrap();
        assert_eq!(rec.output, None);

        // And the disk mirror agrees at every step (fresh reader, disk first).
        let reg2 = TaskRegistry::new(&state);
        let from_disk = reg2.get(&id).await.unwrap();
        assert_eq!(from_disk.status, TaskStatus::Completed);
    }

    /// Cancel semantics: a `queued` or `executing` task cancelled by request
    /// must land in terminal `cancelled` with `ended_at` stamped, immediately
    /// visible on the disk mirror (the Trace UI reads disk, not this process's
    /// memory), and a repeat cancel must be an idempotent no-op rather than an
    /// error.
    #[tokio::test]
    async fn cancel_marks_queued_and_executing_tasks_cancelled_immediately() {
        for status in [TaskStatus::Queued, TaskStatus::Executing] {
            let (state, _guard) = tmp_state();
            let reg = TaskRegistry::new(&state);
            let tid = reg.create("p", "/tmp", "s").await.unwrap();
            if status == TaskStatus::Executing {
                let _ = reg
                    .transition(&tid, TaskStatus::Executing, None)
                    .await
                    .unwrap();
            }

            let before = now_ms();
            let rec = reg
                .cancel(&tid, Some("Cancelled by request.".into()))
                .await
                .unwrap();
            assert_eq!(rec.status, TaskStatus::Cancelled, "{status:?} must cancel");
            assert_eq!(rec.reason.as_deref(), Some("Cancelled by request."));
            assert!(
                rec.ended_at.is_some() && rec.ended_at.unwrap() >= before,
                "cancel must stamp ended_at"
            );

            // Disk mirror (what the Trace UI reads) must show terminal
            // cancelled immediately — never a lingering queued/executing card.
            let raw = fs::read_to_string(reg.task_path(&tid)).unwrap();
            let from_disk: TaskRecord = serde_json::from_str(&raw).unwrap();
            assert_eq!(from_disk.status, TaskStatus::Cancelled);
            assert!(from_disk.ended_at.is_some());
            assert!(from_disk.status.is_terminal());

            // Repeat cancel: idempotent no-op, never an error, never a
            // regression back to queued.
            let again = reg.cancel(&tid, None).await.unwrap();
            assert_eq!(again.status, TaskStatus::Cancelled);

            // A different terminal state that won the race is preserved.
            let _ = std::fs::remove_dir_all(state.root());
        }
    }

    /// A cancel racing a worker's own terminal transition must never error out
    /// the MCP handler and never resurrect a terminal task: whichever terminal
    /// state lands first wins, and both operations return `Ok`.
    #[tokio::test]
    async fn cancel_after_worker_terminal_state_is_ok_and_preserves_state() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("p", "/tmp", "s").await.unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();
        // Worker completes while the cancel is in flight.
        let _ = reg
            .transition(&id, TaskStatus::Completed, Some("done".into()))
            .await
            .unwrap();

        let rec = reg.cancel(&id, Some("Cancelled by request.".into())).await;
        assert!(rec.is_ok(), "cancel after terminal must not error");
        let rec = rec.unwrap();
        assert_eq!(rec.status, TaskStatus::Completed);
        assert!(rec.ended_at.is_some());
    }

    #[tokio::test]
    async fn terminal_exactly_once() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("p", "/tmp", "s").await.unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Failed, Some("boom".into()))
            .await
            .unwrap();

        // Second terminal transition is rejected.
        let err = reg
            .transition(&id, TaskStatus::Cancelled, Some("late cancel".into()))
            .await
            .unwrap_err();
        assert_eq!(
            err,
            RegistryError::AlreadyTerminal {
                id: id.clone(),
                status: TaskStatus::Failed
            }
        );

        // And the record is unchanged.
        let rec = reg.get(&id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Failed);
        assert_eq!(rec.reason.as_deref(), Some("boom"));
    }

    #[tokio::test]
    async fn orphan_reap_on_dead_pid() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("p", "/tmp", "s").await.unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();
        let dead = dead_pid();
        let _ = reg.update(&id, |r| r.pid = Some(dead)).await.unwrap();

        let reaped = reg.reap_orphans().await;
        assert_eq!(reaped, 1);
        let rec = reg.get(&id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Failed);
        assert_eq!(rec.reason.as_deref(), Some("orphaned worker died"));
        let events = crate::runner::events::EventLogger::new(&state, "s").read_all();
        let fin = events
            .iter()
            .find(|e| e["type"] == "final")
            .unwrap_or_else(|| panic!("reaper must append a final event: {events:?}"));
        assert_eq!(fin["taskId"], id);
        assert_eq!(fin["status"], "failed");
        assert_eq!(fin["reason"], "orphaned worker died");

        // Idempotent: a second pass reaps nothing.
        assert_eq!(reg.reap_orphans().await, 0);
    }

    #[tokio::test]
    async fn orphan_reap_skips_live_pid() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("p", "/tmp", "s").await.unwrap();
        let _ = reg
            .transition(&id, TaskStatus::Executing, None)
            .await
            .unwrap();
        // Our own pid is alive.
        let _ = reg
            .update(&id, |r| r.pid = Some(std::process::id() as u32))
            .await
            .unwrap();
        assert_eq!(reg.reap_orphans().await, 0);
        assert_eq!(reg.get(&id).await.unwrap().status, TaskStatus::Executing);
    }

    #[tokio::test]
    async fn reap_orphans_disk_skips_pid_alive_for_foreign_scope_queued() {
        // A queued task stamped with a FOREIGN-scope pid (shared Windows/WSL
        // state dir): the reaper must never probe that pid with pid_alive —
        // the probe is meaningless across namespaces. With an old created_at
        // the record is cancelled on the normal stale-queue rule, and the
        // foreign pid never influenced the decision either way.
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let now = now_ms();
        let old = now - 10 * 60_000; // past the 5-minute stale-queue threshold
        let id = generate_task_id("sess_foreign_q", "p");
        write_raw_task(
            &state,
            &id,
            &TaskRecord {
                evidence: Default::default(),
                serving_context: None,
                id: id.clone(),
                status: TaskStatus::Queued,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "sess_foreign_q".into(),
                parent_task_id: None,
                lineage: Vec::new(),
                depth: 0,
                role: None,
                // Pid 1 would read as ALIVE if probed locally; with the
                // foreign scope it must not be probed at all, so the stale
                // rule cancels the record.
                pid: Some(1),
                pid_scope: Some("foreign-os-scope".into()),
                heartbeat: old,
                last_prompt_tokens: None,
                queue_reason: None,
                created_at: old,
                started_at: None,
                ended_at: None,
                #[cfg(feature = "mcp")]
                baseline: None,
                receipt: None,
            },
        );
        assert_eq!(reg.reap_orphans_disk().await, 1);
        let rec = reg.read_disk(&id);
        match rec {
            DiskRead::Ok(r) => {
                assert_eq!(r.status, TaskStatus::Cancelled);
            }
            other => panic!("expected a reaped record, got {other:?}"),
        }
    }

    /// A killed CLI run leaves a `queued` record stamped with a now-dead pid.
    /// The disk reaper must transition it to `cancelled` immediately — a fresh
    /// record with a dead owner must NOT wait out the 5-minute stale-queue
    /// grace, or the Trace UI shows a permanent `QUEUED` ghost.
    #[tokio::test]
    async fn reap_orphans_disk_cancels_fresh_queued_task_with_dead_pid() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = generate_task_id("sess_dead_queued", "p");
        let now = now_ms();
        write_raw_task(
            &state,
            &id,
            &TaskRecord {
                evidence: Default::default(),
                serving_context: None,
                id: id.clone(),
                status: TaskStatus::Queued,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "sess_dead_queued".into(),
                parent_task_id: None,
                lineage: Vec::new(),
                depth: 0,
                role: None,
                pid: Some(dead_pid()),
                pid_scope: Some(crate::platform::host_scope().to_string()),
                heartbeat: now,
                last_prompt_tokens: None,
                queue_reason: None,
                // Freshly created: well inside the 5-minute stale-queue grace.
                created_at: now,
                started_at: None,
                ended_at: None,
                #[cfg(feature = "mcp")]
                baseline: None,
                receipt: None,
            },
        );

        assert_eq!(reg.reap_orphans_disk().await, 1);
        match reg.read_disk(&id) {
            DiskRead::Ok(r) => {
                assert_eq!(r.status, TaskStatus::Cancelled);
                assert_eq!(
                    r.reason.as_deref(),
                    Some("worker never started / process terminated")
                );
                assert!(r.ended_at.is_some());
            }
            other => panic!("expected a reaped record, got {other:?}"),
        }

        // Idempotent: a terminal record is never touched again.
        assert_eq!(reg.reap_orphans_disk().await, 0);
    }

    /// The mirror image: a `queued` record whose owner pid is still alive is
    /// never reaped, even long past the stale-queue grace (the worker may be
    /// about to claim its slot).
    #[tokio::test]
    async fn reap_orphans_disk_keeps_queued_task_with_live_pid() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = generate_task_id("sess_live_queued", "p");
        let now = now_ms();
        write_raw_task(
            &state,
            &id,
            &TaskRecord {
                evidence: Default::default(),
                serving_context: None,
                id: id.clone(),
                status: TaskStatus::Queued,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "sess_live_queued".into(),
                parent_task_id: None,
                lineage: Vec::new(),
                depth: 0,
                role: None,
                pid: Some(std::process::id()),
                pid_scope: Some(crate::platform::host_scope().to_string()),
                heartbeat: now - 10 * 60_000,
                last_prompt_tokens: None,
                queue_reason: None,
                created_at: now - 10 * 60_000,
                started_at: None,
                ended_at: None,
                #[cfg(feature = "mcp")]
                baseline: None,
                receipt: None,
            },
        );
        let n = reg.reap_orphans_disk().await;
        eprintln!("id={id} reaped={n}");
        assert_eq!(n, 0);
        match reg.read_disk(&id) {
            DiskRead::Ok(r) => assert_eq!(r.status, TaskStatus::Queued),
            other => panic!("expected the record untouched, got {other:?}"),
        }
    }

    /// Write a raw task record straight to the disk mirror (bypassing the
    /// registry) so the boot reaper's input can carry arbitrary timestamps /
    /// pids that the live lifecycle would not permit.
    fn write_raw_task(state: &StateDir, id: &str, rec: &TaskRecord) {
        let dir = state.tasks();
        let _ = fs::create_dir_all(&dir);
        let json = serde_json::to_string_pretty(rec).unwrap();
        fs::write(dir.join(format!("{id}.json")), json).unwrap();
    }

    #[tokio::test]
    async fn reap_orphans_disk_reboots_orphans_to_terminal() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let now = now_ms();
        let old = now - 3_600_000; // 1 h ago (well past both the 5 min and 60 s thresholds)
        let dead = dead_pid();

        let a = generate_task_id("sess_a", "p"); // executing, dead pid → failed
        let b = generate_task_id("sess_b", "p"); // queued, old, no pid → cancelled
        let c = generate_task_id("sess_c", "p"); // queued, fresh, no pid → kept
        let d = generate_task_id("sess_d", "p"); // executing, live pid → kept
        let e = generate_task_id("sess_e", "p"); // completed (terminal) → untouched

        write_raw_task(
            &state,
            &a,
            &TaskRecord {
                evidence: Default::default(),
                serving_context: None,
                id: a.clone(),
                status: TaskStatus::Executing,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "a".into(),
                parent_task_id: None,
                lineage: Vec::new(),
                depth: 0,
                role: None,
                pid: Some(dead),
                heartbeat: old,
                last_prompt_tokens: None,
                queue_reason: None,
                pid_scope: None,
                created_at: old,
                started_at: Some(old),
                ended_at: None,
                #[cfg(feature = "mcp")]
                baseline: None,
                receipt: None,
            },
        );
        write_raw_task(
            &state,
            &b,
            &TaskRecord {
                evidence: Default::default(),
                serving_context: None,
                id: b.clone(),
                status: TaskStatus::Queued,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "b".into(),
                parent_task_id: None,
                lineage: Vec::new(),
                depth: 0,
                role: None,
                pid: None,
                heartbeat: old,
                last_prompt_tokens: None,
                queue_reason: None,
                pid_scope: None,
                created_at: old,
                started_at: None,
                ended_at: None,
                #[cfg(feature = "mcp")]
                baseline: None,
                receipt: None,
            },
        );
        write_raw_task(
            &state,
            &c,
            &TaskRecord {
                evidence: Default::default(),
                serving_context: None,
                id: c.clone(),
                status: TaskStatus::Queued,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "c".into(),
                parent_task_id: None,
                lineage: Vec::new(),
                depth: 0,
                role: None,
                pid: None,
                heartbeat: now,
                last_prompt_tokens: None,
                queue_reason: None,
                pid_scope: None,
                created_at: now,
                started_at: None,
                ended_at: None,
                #[cfg(feature = "mcp")]
                baseline: None,
                receipt: None,
            },
        );
        write_raw_task(
            &state,
            &d,
            &TaskRecord {
                evidence: Default::default(),
                serving_context: None,
                id: d.clone(),
                status: TaskStatus::Executing,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "d".into(),
                parent_task_id: None,
                lineage: Vec::new(),
                depth: 0,
                role: None,
                pid: Some(std::process::id() as u32),
                heartbeat: now,
                last_prompt_tokens: None,
                queue_reason: None,
                pid_scope: None,
                created_at: now,
                started_at: Some(now),
                ended_at: None,
                #[cfg(feature = "mcp")]
                baseline: None,
                receipt: None,
            },
        );
        write_raw_task(
            &state,
            &e,
            &TaskRecord {
                evidence: Default::default(),
                serving_context: None,
                id: e.clone(),
                status: TaskStatus::Completed,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "e".into(),
                parent_task_id: None,
                lineage: Vec::new(),
                depth: 0,
                role: None,
                pid: Some(dead),
                heartbeat: old,
                last_prompt_tokens: None,
                queue_reason: None,
                pid_scope: None,
                created_at: old,
                started_at: Some(old),
                ended_at: Some(old),
                #[cfg(feature = "mcp")]
                baseline: None,
                receipt: None,
            },
        );

        // Boot reaper: reaps exactly the two genuine orphans (a, b); leaves c,
        // d, and the terminal e alone.
        assert_eq!(
            reg.reap_orphans_disk().await,
            2,
            "only the two orphans should be reaped"
        );

        let ra = reg.get(&a).await.unwrap();
        assert_eq!(ra.status, TaskStatus::Failed);
        assert_eq!(
            ra.reason.as_deref(),
            Some("process terminated / system reboot")
        );
        assert!(ra.ended_at.is_some());

        let rb = reg.get(&b).await.unwrap();
        assert_eq!(rb.status, TaskStatus::Cancelled);
        assert_eq!(
            rb.reason.as_deref(),
            Some("worker never started / process terminated")
        );
        assert!(rb.ended_at.is_some());

        // Both disk-reaper branches append taskId-bearing final events.
        let ev_a = crate::runner::events::EventLogger::new(&state, "a").read_all();
        assert!(ev_a.iter().any(|e| e["type"] == "final"
            && e["taskId"] == a
            && e["status"] == "failed"
            && e["reason"] == "process terminated / system reboot"), "{ev_a:?}");
        let ev_b = crate::runner::events::EventLogger::new(&state, "b").read_all();
        assert!(ev_b.iter().any(|e| e["type"] == "final"
            && e["taskId"] == b
            && e["status"] == "cancelled"
            && e["reason"] == "worker never started / process terminated"), "{ev_b:?}");

        let rc = reg.get(&c).await.unwrap();
        assert_eq!(rc.status, TaskStatus::Queued);
        assert!(rc.reason.is_none());

        let rd = reg.get(&d).await.unwrap();
        assert_eq!(rd.status, TaskStatus::Executing);
        assert!(rd.reason.is_none());

        let re = reg.get(&e).await.unwrap();
        assert_eq!(re.status, TaskStatus::Completed);

        // Idempotent: a second pass reaps nothing new.
        assert_eq!(
            reg.reap_orphans_disk().await,
            0,
            "a second boot pass must be a no-op"
        );
    }

    #[tokio::test]
    async fn reap_orphans_grace_period_protects_cross_os_executing_task() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let now = now_ms();
        let dead = dead_pid();

        let task_id = generate_task_id("sess_grace", "p");
        // Task has dead pid (simulate cross-OS / foreign namespace where pid_alive == false),
        // but has a FRESH heartbeat (heartbeat = now).
        write_raw_task(
            &state,
            &task_id,
            &TaskRecord {
                evidence: Default::default(),
                serving_context: None,
                id: task_id.clone(),
                status: TaskStatus::Executing,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "grace".into(),
                parent_task_id: None,
                lineage: Vec::new(),
                depth: 0,
                role: None,
                pid: Some(dead),
                heartbeat: now,
                last_prompt_tokens: None,
                queue_reason: None,
                pid_scope: None,
                created_at: now,
                started_at: Some(now),
                ended_at: None,
                #[cfg(feature = "mcp")]
                baseline: None,
                receipt: None,
            },
        );

        // Even though pid_alive is false for `dead`, the fresh heartbeat protects it!
        assert_eq!(reg.reap_orphans_disk().await, 0);
        let rec = reg.get(&task_id).await.unwrap();
        assert_eq!(rec.status, TaskStatus::Executing);

        // Now advance time so heartbeat is stale (> 60s).
        let stale = now - 120_000;
        write_raw_task(
            &state,
            &task_id,
            &TaskRecord {
                evidence: Default::default(),
                serving_context: None,
                id: task_id.clone(),
                status: TaskStatus::Executing,
                reason: None,
                output: None,
                prompt: "p".into(),
                cwd: "/tmp".into(),
                session_id: "grace".into(),
                parent_task_id: None,
                lineage: Vec::new(),
                depth: 0,
                role: None,
                pid: Some(dead),
                heartbeat: stale,
                last_prompt_tokens: None,
                queue_reason: None,
                pid_scope: None,
                created_at: stale,
                started_at: Some(stale),
                ended_at: None,
                #[cfg(feature = "mcp")]
                baseline: None,
                receipt: None,
            },
        );

        // Now that heartbeat is stale AND pid is dead, it is reaped.
        assert_eq!(reg.reap_orphans_disk().await, 1);
        let reaped_rec = reg.get(&task_id).await.unwrap();
        assert_eq!(reaped_rec.status, TaskStatus::Failed);
    }

    #[tokio::test]
    async fn reap_orphans_reaps_legacy_october_queued_task() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let task_id = "task_comment_hygiene_task_and_state_1792868815446";
        let raw = r#"{
  "id": "task_comment_hygiene_task_and_state_1792868815446",
  "session_id": "comment_hygiene_task_and_state",
  "status": "queued",
  "created_at": 1792868815446,
  "started_at": null,
  "completed_at": null,
  "heartbeat": 1792868815446,
  "pid": null,
  "reason": null,
  "prompt": "Audit and rewrite comments/docstrings in src/task/semaphore.rs...",
  "cwd": "D:/LLM_Ecosystem"
}"#;
        let task_file = state.tasks().join(format!("{task_id}.json"));
        std::fs::create_dir_all(state.tasks()).unwrap();
        std::fs::write(&task_file, raw).unwrap();

        let reaped = reg.reap_orphans_disk().await;
        assert_eq!(reaped, 1);
        let rec = reg.get(task_id).await.unwrap();
        assert!(rec.status.is_terminal());
        assert_eq!(
            rec.reason.as_deref(),
            Some("worker never started / process terminated")
        );
        assert!(rec.ended_at.is_some());
    }

    /// The slot reaper reclaims slot files whose owner pid is dead (crashed
    /// workers, zombies); a live owner's slot is never reclaimed.
    #[tokio::test]
    async fn reap_slots_reclaims_dead_owner_slot_files_only() {
        use crate::task::semaphore::{Slot, TaskGate};

        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let gate = TaskGate::new(&state, 4);
        let now = now_ms();
        let me = std::process::id() as u32;
        let dead = dead_pid();

        // Slot 0: owned by a DEAD pid (a crashed worker that never released).
        fs::write(
            gate.slot_path(0),
            serde_json::to_string(&Slot {
                tenant: dead,
                pid_scope: None,
                task_id: "task_ghost_never_created".into(),
                at: now,
            })
            .unwrap(),
        )
        .unwrap();

        // Slot 1: owned by a LIVE pid (ourself) — must be kept.
        fs::write(
            gate.slot_path(1),
            serde_json::to_string(&Slot {
                tenant: me,
                pid_scope: None,
                task_id: "task_live_owner".into(),
                at: now,
            })
            .unwrap(),
        )
        .unwrap();

        assert_eq!(
            reg.reap_slots().await,
            1,
            "only slot 0 (dead owner) should be reclaimed"
        );
        assert!(
            !gate.slot_path(0).exists(),
            "dead-owner slot must be reclaimed"
        );
        assert!(gate.slot_path(1).exists(), "live-owner slot must be kept");

        // Idempotent: a second pass reaps nothing.
        assert_eq!(reg.reap_slots().await, 0);
        let _ = fs::remove_file(gate.slot_path(1));
    }

    #[test]
    fn civil_calendar_date_conversion() {
        // 1970-01-01 00:00:00 UTC
        let dt0 = chrono::DateTime::<chrono::Utc>::from_timestamp(0, 0).unwrap();
        assert_eq!(dt0.format("%Y%m%d_%H%M%S").to_string(), "19700101_000000");

        // Leap year: 1709214645
        let dt1 = chrono::DateTime::<chrono::Utc>::from_timestamp(1709214645, 0).unwrap();
        assert_eq!(dt1.format("%Y%m%d_%H%M%S").to_string(), "20240229_135045");

        // Future epoch seconds: 1791112159
        let dt2 = chrono::DateTime::<chrono::Utc>::from_timestamp(1791112159, 0).unwrap();
        assert_eq!(dt2.format("%Y%m%d_%H%M%S").to_string(), "20261004_110919");
    }

    #[tokio::test]
    async fn task_id_format_and_collision_resistance() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);

        let id = reg
            .create("write question 1", "/tmp", "rm_activity_02")
            .await
            .unwrap();
        assert!(id.starts_with("task_rm_activity_02_"));
        // task_{slug}_{YYYYMMDD_HHMMSS}_{millis:03}_{pid:04x}{seq:04x}
        let parts: Vec<&str> = id.split('_').collect();
        assert!(parts.len() >= 6); // task, rm, activity, 02, date, time, millis, pidseq
        let last = parts.last().unwrap();
        assert_eq!(
            last.len(),
            8,
            "last component should be 8 hex chars (4 pid + 4 seq)"
        );

        // Concurrent generation of 1,000 tasks: guaranteed 0 collisions
        let mut set = std::collections::HashSet::new();
        for _ in 0..1000 {
            let tid = generate_task_id("test_sess", "some prompt");
            assert!(set.insert(tid), "collision detected!");
        }
        assert_eq!(set.len(), 1000);
    }

    /// Terminal-channel pruning bounds long-lived memory: once the last
    /// receiver of a task's channel is gone, the next terminal transition of
    /// any task prunes the dead entry, so the map cannot grow with every task
    /// the status server ever served.
    #[tokio::test]
    async fn terminal_channel_prunes_when_no_receiver_remains() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);

        let id = reg.create("doomed", "/tmp", "s1").await.unwrap();
        let rx = reg.subscribe_terminal(&id).await;
        assert_eq!(
            reg.inner
                .terminal_txs
                .lock()
                .await
                .get(&id)
                .unwrap()
                .receiver_count(),
            1
        );
        drop(rx);

        // A later terminal transition prunes the now-receiverless entry.
        let id2 = reg.create("doomed2", "/tmp", "s2").await.unwrap();

        let _ = reg
            .transition(&id2, TaskStatus::Failed, Some("boom".into()))
            .await;

        let txs = reg.inner.terminal_txs.lock().await;
        assert!(
            !txs.contains_key(&id2),
            "the transitioning task's receiverless channel must be pruned"
        );
        assert!(
            txs.contains_key(&id),
            "another task's live-receiver channel must survive"
        );
    }

    /// Terminal records age out of the in-memory cache: an expired terminal
    /// stamp is evicted on the next registry activity, bounding memory in a
    /// long-lived status server while the disk mirror stays authoritative.
    #[tokio::test]
    async fn terminal_cache_entries_are_evicted_after_ttl() {
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let id = reg.create("old", "/tmp", "s1").await.unwrap();
        reg.transition(&id, TaskStatus::Completed, None)
            .await
            .unwrap();

        // Age the cached stamp past the TTL, then touch the registry.
        let stamp = now_ms().saturating_sub(TERMINAL_CACHE_TTL_MS + 1);
        reg.inner.tasks.lock().await.get_mut(&id).unwrap().1 = Some(stamp);
        let id2 = reg.create("fresh", "/tmp", "s2").await.unwrap();
        assert!(
            !reg.inner.tasks.lock().await.contains_key(&id),
            "expired terminal cache entry must be evicted"
        );
        assert!(reg.inner.tasks.lock().await.contains_key(&id2));

        // The disk mirror is untouched by eviction.
        assert!(matches!(reg.read_disk(&id), DiskRead::Ok(_)));
    }

    /// A legacy task record written before delegation fields existed must
    /// deserialize with serde defaults: no parent, empty lineage, depth 0,
    /// no role.
    #[test]
    fn legacy_record_deserializes_delegation_defaults() {
        let raw = r#"{
  "id": "task_legacy",
  "status": "queued",
  "prompt": "p",
  "cwd": "/tmp",
  "session_id": "legacy_session",
  "heartbeat": 1,
  "created_at": 1
}"#;
        let rec: TaskRecord = serde_json::from_str(raw).unwrap();
        assert_eq!(rec.parent_task_id, None);
        assert!(rec.lineage.is_empty());
        assert_eq!(rec.depth, 0);
        assert_eq!(rec.role, None);
        // Serializing a legacy-shaped record omits the empty/None delegation
        // fields (skip_serializing_if) while depth round-trips as 0.
        let json = serde_json::to_value(&rec).unwrap();
        assert!(json.get("parent_task_id").is_none());
        assert!(json.get("lineage").is_none());
        assert!(json.get("role").is_none());
        assert_eq!(json["depth"], serde_json::json!(0));
    }

    #[tokio::test]
    async fn create_child_persists_lineage_depth_role_and_parent_queries() {
        let _lock = crate::config::ENV_LOCK.lock().await;
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let root = reg.create("root", "/tmp", "root_sess").await.unwrap();
        let root_rec = reg.get(&root).await.unwrap();
        assert_eq!(root_rec.parent_task_id, None);
        assert!(root_rec.lineage.is_empty());
        assert_eq!(root_rec.depth, 0);
        assert_eq!(root_rec.role, None);

        let child = reg
            .create_child(&root, "implement", "/tmp", Some("child_sess"), Some(DelegateRole::Tester))
            .await
            .unwrap();
        let child_rec = reg.get(&child).await.unwrap();
        assert_eq!(child_rec.parent_task_id.as_deref(), Some(root.as_str()));
        assert_eq!(child_rec.lineage, vec![root.clone()]);
        assert_eq!(child_rec.depth, 1);
        assert_eq!(child_rec.role, Some(DelegateRole::Tester));
        assert_eq!(child_rec.session_id, "child_sess");

        // Fresh generated session id when none is requested; role defaults to
        // implementer; lineage extends root..parent.
        let grandchild = reg
            .create_child(&child, "verify", "/tmp", None, None)
            .await
            .unwrap();
        let gc = reg.get(&grandchild).await.unwrap();
        assert_eq!(gc.parent_task_id.as_deref(), Some(child.as_str()));
        assert_eq!(gc.lineage, vec![root.clone(), child.clone()]);
        assert_eq!(gc.depth, 2);
        assert_eq!(gc.role, Some(DelegateRole::Implementer));
        assert!(gc.session_id.starts_with("castor_session_"));
        assert_ne!(gc.session_id, child_rec.session_id);
        assert_ne!(gc.session_id, root_rec.session_id);

        // Disk round-trip through a fresh registry preserves the fields.
        let reg2 = TaskRegistry::new(&state);
        let from_disk = reg2.get(&grandchild).await.unwrap();
        assert_eq!(from_disk.lineage, vec![root.clone(), child.clone()]);
        assert_eq!(from_disk.depth, 2);
        // parent_task_id queries work over the list.
        let all = reg2.list().await;
        let children: Vec<_> = all
            .iter()
            .filter(|r| r.parent_task_id.as_deref() == Some(root.as_str()))
            .collect();
        assert_eq!(children.len(), 1);
        assert_eq!(children[0].id, child);
        let grandchildren: Vec<_> = all
            .iter()
            .filter(|r| r.parent_task_id.as_deref() == Some(child.as_str()))
            .collect();
        assert_eq!(grandchildren.len(), 1);
        assert_eq!(grandchildren[0].id, grandchild);

        // Unknown parent is a clean NotFound error.
        let err = reg
            .create_child("task_missing", "p", "/tmp", None, None)
            .await
            .unwrap_err();
        assert_eq!(
            err,
            RegistryError::NotFound {
                id: "task_missing".to_string()
            }
        );
    }

    #[tokio::test]
    async fn create_child_rejects_depth_beyond_maximum() {
        let _lock = crate::config::ENV_LOCK.lock().await;
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let max = crate::tools::delegate::max_delegation_depth();
        let root = reg.create("root", "/tmp", "root_sess").await.unwrap();
        let mut parent = root;
        for expected_depth in 1..=max {
            let child = reg
                .create_child(&parent, "next", "/tmp", None, None)
                .await
                .unwrap_or_else(|e| {
                    panic!("depth {expected_depth} should be allowed (max {max}): {e}")
                });
            let rec = reg.get(&child).await.unwrap();
            assert_eq!(rec.depth, expected_depth);
            parent = child;
        }
        let err = reg
            .create_child(&parent, "too deep", "/tmp", None, None)
            .await
            .unwrap_err();
        assert_eq!(
            err,
            RegistryError::DepthExceeded {
                depth: max + 1,
                max_depth: max
            }
        );
    }

    #[tokio::test]
    async fn create_child_rejects_ancestor_session_cycles() {
        let _lock = crate::config::ENV_LOCK.lock().await;
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let root = reg.create("root", "/tmp", "root_sess").await.unwrap();
        let child = reg
            .create_child(&root, "child", "/tmp", Some("child_sess"), None)
            .await
            .unwrap();

        // Child sharing its immediate parent's session is rejected.
        let err = reg
            .create_child(&child, "grandchild", "/tmp", Some("child_sess"), None)
            .await
            .unwrap_err();
        assert_eq!(
            err,
            RegistryError::AncestorSessionCycle {
                session_id: "child_sess".to_string()
            }
        );
        // Grandchild sharing the root ancestor's session is rejected too.
        let err = reg
            .create_child(&child, "grandchild", "/tmp", Some("root_sess"), None)
            .await
            .unwrap_err();
        assert_eq!(
            err,
            RegistryError::AncestorSessionCycle {
                session_id: "root_sess".to_string()
            }
        );
        // A fresh non-ancestor session is accepted.
        let ok = reg
            .create_child(&child, "grandchild", "/tmp", Some("fresh_sess"), None)
            .await
            .unwrap();
        assert_eq!(reg.get(&ok).await.unwrap().session_id, "fresh_sess");
    }

    #[tokio::test]
    async fn create_child_rejects_case_variant_ancestor_sessions() {
        let _lock = crate::config::ENV_LOCK.lock().await;
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let root = reg.create("root", "/tmp", "root_sess").await.unwrap();
        let child = reg
            .create_child(&root, "child", "/tmp", Some("child_sess"), None)
            .await
            .unwrap();

        for (parent, variant) in [
            (&child, "CHILD_SESS"),
            (&child, "Child_Sess"),
            (&child, "ROOT_SESS"),
            (&child, "Root_Sess"),
        ] {
            let err = reg
                .create_child(parent, "grandchild", "/tmp", Some(variant), None)
                .await
                .unwrap_err();
            assert_eq!(
                err,
                RegistryError::AncestorSessionCycle {
                    session_id: variant.to_string()
                },
                "case variant '{variant}' must collide with its ancestor session"
            );
        }
        assert_eq!(
            reg.list().await.len(),
            2,
            "no case-variant cycle may be persisted"
        );
    }

    #[tokio::test]
    async fn create_child_rejects_unsafe_session_ids() {
        let _lock = crate::config::ENV_LOCK.lock().await;
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let root = reg.create("root", "/tmp", "root_sess").await.unwrap();
        for bad in [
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
            "CON",
            "con.txt",
            "COM1",
            "lpt9.log",
            &"x".repeat(crate::tools::delegate::MAX_SESSION_ID_BYTES + 1),
        ] {
            let err = reg
                .create_child(&root, "child", "/tmp", Some(bad), None)
                .await
                .unwrap_err();
            match err {
                RegistryError::InvalidSessionId { reason, .. } => {
                    assert!(!reason.is_empty());
                }
                other => panic!("'{bad}' must be InvalidSessionId, got {other:?}"),
            }
        }
        assert_eq!(reg.list().await.len(), 1, "no rejected child may be persisted");
    }

    #[tokio::test]
    async fn create_child_fails_closed_when_an_ancestor_record_is_missing() {
        let _lock = crate::config::ENV_LOCK.lock().await;
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);
        let root = reg.create("root", "/tmp", "root_sess").await.unwrap();
        let child = reg
            .create_child(&root, "child", "/tmp", Some("child_sess"), None)
            .await
            .unwrap();

        // Remove the root's persisted record and use a fresh registry so no
        // in-memory cache can hide the missing ancestor.
        std::fs::remove_file(reg.task_path(&root)).unwrap();
        let fresh = TaskRegistry::new(&state);
        let err = fresh
            .create_child(&child, "grandchild", "/tmp", None, None)
            .await
            .unwrap_err();
        assert_eq!(
            err,
            RegistryError::MissingAncestor { id: root.clone() }
        );
        assert_eq!(fresh.list().await.len(), 1);
    }

    #[tokio::test]
    async fn fresh_session_generation_avoids_existing_ledgers_and_task_sessions() {
        let _lock = crate::config::ENV_LOCK.lock().await;
        let (state, _guard) = tmp_state();
        let reg = TaskRegistry::new(&state);

        // Existing session ledger directory.
        let ledger_sid = "castor_session_existing_ledger";
        std::fs::create_dir_all(state.sessions().join(ledger_sid)).unwrap();
        // Existing session lease lock.
        let leased_sid = "castor_session_leased";
        let lease = crate::task::session_lease::SessionLease::try_acquire(&state, leased_sid)
            .unwrap()
            .expect("lease acquired");
        // Existing top-level task session and sibling child session.
        let top_sid = "castor_session_top";
        let root = reg.create("root", "/tmp", top_sid).await.unwrap();
        let sibling_sid = "castor_session_sibling";
        let sibling = reg
            .create_child(&root, "sibling", "/tmp", Some(sibling_sid), None)
            .await
            .unwrap();
        let sibling_rec = reg.get(&sibling).await.unwrap();

        let mut used: HashSet<String> = reg
            .list()
            .await
            .into_iter()
            .map(|r| r.session_id)
            .collect();
        used.insert(sibling_rec.session_id.clone());
        let mut candidates = vec![
            ledger_sid.to_string(),
            leased_sid.to_string(),
            top_sid.to_string(),
            sibling_sid.to_string(),
            "castor_session_fresh".to_string(),
        ]
        .into_iter();
        let picked = reg.pick_fresh_session_id(&used, || {
            candidates.next().expect("enough candidates")
        });
        assert_eq!(picked, "castor_session_fresh");

        // Default create_child generation also avoids the existing sessions.
        let child = reg
            .create_child(&root, "fresh child", "/tmp", None, None)
            .await
            .unwrap();
        let child_sid = reg.get(&child).await.unwrap().session_id;
        for taken in [
            ledger_sid,
            leased_sid,
            top_sid,
            sibling_sid,
        ] {
            assert_ne!(child_sid, taken);
        }
        // Shared generator: a top-level default session and a child default
        // session never collide in the same process.
        let top2_sid = generate_session_id();
        let child2 = reg
            .create_child(&root, "fresh child 2", "/tmp", None, None)
            .await
            .unwrap();
        let child2_sid = reg.get(&child2).await.unwrap().session_id;
        assert_ne!(top2_sid, child2_sid);
        drop(lease);
    }
}
