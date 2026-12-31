//! Bounded recursive delegation: the `delegate` tool lets a Castor worker spawn
//! a child Castor task in the same workspace.
//!
//! The boundary is the async [`Delegator`] trait so the tool surface stays
//! generic (tests can inject a fake delegator) while the worker installs the
//! concrete [`LocalDelegator`], which mirrors `handle_coworker`: create a child
//! task record through [`crate::task::registry::TaskRegistry::create_child`],
//! capture a receipt baseline, spawn it with
//! [`crate::mcp::worker::spawn_in_process_worker`], and stamp the child's
//! pid/pid_scope/baseline. The child goes through the normal session lease,
//! execution-slot gate, and task registry; there is no separate scheduler.
//!
//! The delegation is bounded structurally:
//! - depth is bounded by [`MAX_DELEGATION_DEPTH`] (overridable through
//!   [`MAX_DELEGATION_DEPTH_ENV`]);
//! - the child's session id must be fresh, never equal to an ancestor's (a
//!   shared session would deadlock behind the ancestor's session lease);
//! - the child's cwd is confined to the parent workspace via canonical-path
//!   containment (defaulting to the parent cwd).
//!
//! There are no token, time, turn, or tool-call caps on the child: its
//! timeout stays unset unless a caller supplies one at the registry/worker
//! layer. The tool itself is non-blocking (spawn-and-detach) and returns the
//! child task id, session id, role, status, and the HTTP wait URL/command for
//! the same status server.

use std::path::{Path, PathBuf};

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::engine::ToolSchema;
use crate::task::registry::DelegateRole;

/// Name of the delegation tool.
pub const TOOL_NAME: &str = "delegate";

/// Structural maximum delegation depth (root task = depth 0, first child =
/// depth 1, ...). Overridable with [`MAX_DELEGATION_DEPTH_ENV`].
pub const MAX_DELEGATION_DEPTH: u32 = 4;

/// Lowest accepted effective delegation depth.
pub const MIN_DELEGATION_DEPTH: u32 = 1;

/// Highest accepted effective delegation depth: an env override is clamped to
/// this ceiling so an accidental huge value can never turn the delegation tree
/// unbounded.
pub const MAX_DELEGATION_DEPTH_CAP: u32 = 16;

/// Environment variable that overrides [`MAX_DELEGATION_DEPTH`] (positive
/// integer clamped into [`MIN_DELEGATION_DEPTH`]..=[`MAX_DELEGATION_DEPTH_CAP`];
/// invalid or zero values fall back to the default).
pub const MAX_DELEGATION_DEPTH_ENV: &str = "CASTOR_MAX_DELEGATION_DEPTH";

/// Environment variable kill-switch for delegation: `0` / `false` / `off` /
/// `no` hides the `delegate` tool and refuses direct calls.
pub const DELEGATION_ENABLED_ENV: &str = "CASTOR_DELEGATION_ENABLED";

/// Maximum prompt bytes accepted by the delegate tool (malformed/oversized
/// input is rejected cleanly rather than handed to a child).
pub const MAX_PROMPT_BYTES: usize = 1_000_000;

/// Maximum cwd bytes accepted by the delegate tool.
pub const MAX_CWD_BYTES: usize = 32_768;

/// Maximum session_id bytes accepted by the delegate tool.
pub const MAX_SESSION_ID_BYTES: usize = 256;

/// Parse a `CASTOR_MAX_DELEGATION_DEPTH` value: a positive integer is
/// clamped into [`MIN_DELEGATION_DEPTH`]..=[`MAX_DELEGATION_DEPTH_CAP`],
/// while missing, zero, negative, overflowing, or non-numeric values fall
/// back safely to [`MAX_DELEGATION_DEPTH`].
pub fn parse_max_delegation_depth(raw: Option<&str>) -> u32 {
    match raw.and_then(|v| v.trim().parse::<u32>().ok()) {
        Some(d) if d >= MIN_DELEGATION_DEPTH => d.clamp(MIN_DELEGATION_DEPTH, MAX_DELEGATION_DEPTH_CAP),
        _ => MAX_DELEGATION_DEPTH,
    }
}

/// Effective maximum delegation depth for this process.
pub fn max_delegation_depth() -> u32 {
    parse_max_delegation_depth(std::env::var(MAX_DELEGATION_DEPTH_ENV).ok().as_deref())
}

/// Parse a `CASTOR_DELEGATION_ENABLED` value. Delegation is on by default;
/// only an explicit falsey token (`0`, `false`, `off`, `no`, case-insensitive)
/// disables it.
pub fn parse_delegation_enabled(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()),
        Some(v) if matches!(v.as_str(), "0" | "false" | "off" | "no")
    )
}

/// Whether delegation is enabled for this process.
pub fn delegation_enabled() -> bool {
    parse_delegation_enabled(std::env::var(DELEGATION_ENABLED_ENV).ok().as_deref())
}

/// Whether `name` matches a Windows reserved device name (`CON`, `PRN`,
/// `AUX`, `NUL`, `COM1`..`COM9`, `LPT1`..`LPT9`), case-insensitively, on any
/// dot-separated stem (e.g. `con.txt`, `COM1.log`, or `foo.CON`).
pub fn is_windows_reserved_device_name(name: &str) -> bool {
    name.split('.').any(|seg| {
        let upper = seg.trim_end().to_ascii_uppercase();
        if matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL") {
            return true;
        }
        let bytes = upper.as_bytes();
        bytes.len() == 4
            && (upper.starts_with("COM") || upper.starts_with("LPT"))
            && matches!(bytes[3], b'1'..=b'9')
    })
}

/// Validate a caller-supplied `session_id` as a path-safe token:
/// `[A-Za-z0-9._-]` only, non-empty, at most [`MAX_SESSION_ID_BYTES`] bytes,
/// never `.`, `..`, leading `.` (`.foo`, `.CON`), trailing `.` or whitespace
/// (`foo.`, `foo..`), never a Windows reserved device name on any
/// dot-separated stem, and never carrying path separators, drive prefixes,
/// UNC roots, whitespace, or control characters (all rejected by the charset).
pub fn validate_session_id(session_id: &str) -> Result<(), String> {
    if session_id.is_empty() {
        return Err("must not be empty".to_string());
    }
    if session_id.len() > MAX_SESSION_ID_BYTES {
        return Err(format!(
            "is too large ({} bytes; maximum {MAX_SESSION_ID_BYTES} bytes)",
            session_id.len()
        ));
    }
    if is_windows_reserved_device_name(session_id) {
        return Err(
            "must not be a Windows reserved device name (CON, PRN, AUX, NUL, COM1-COM9, LPT1-LPT9)"
                .to_string(),
        );
    }
    if session_id == "." || session_id == ".." || session_id.contains("..") {
        return Err("must not be '.' or '..' or contain '..'".to_string());
    }
    if session_id.starts_with('.') {
        return Err("must not start with '.'".to_string());
    }
    if session_id.ends_with('.') || session_id.ends_with(char::is_whitespace) {
        return Err("must not end with '.' or whitespace".to_string());
    }
    if session_id.contains('/') || session_id.contains('\\') {
        return Err("must not contain path separators".to_string());
    }
    if session_id
        .chars()
        .any(|c| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-')))
    {
        return Err(
            "must contain only ASCII letters, digits, '.', '_' or '-' (no drive, UNC, or control characters)"
                .to_string(),
        );
    }
    Ok(())
}

/// Concise role instruction prepended to a delegated child's prompt so the
/// requested role changes the child's behavior (both roles stay full-tool;
/// there is no read-only mode).
pub fn role_instruction(role: DelegateRole) -> &'static str {
    match role {
        DelegateRole::Implementer => {
            "Role: implementer. Implement the requested change in the workspace and verify it \
             with the relevant build/tests before finishing."
        }
        DelegateRole::Tester => {
            "Role: tester. Perform adversarial, independent verification of the requested \
             behavior using tests; do not assume the implementation is correct, exercise edge \
             cases, and report concrete failures with evidence."
        }
    }
}

/// Compose the child task prompt: the role instruction followed by the
/// caller's original task prompt.
pub fn compose_child_prompt(role: DelegateRole, prompt: &str) -> String {
    format!("{}\n\nTask:\n{}", role_instruction(role), prompt)
}

/// A validated request to spawn a child Castor task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelegateRequest {
    /// Task prompt for the child.
    pub prompt: String,
    /// Child role (`implementer` or `tester`, default `implementer`).
    pub role: DelegateRole,
    /// Optional requested cwd (must canonically reside inside the parent
    /// workspace); omitted means the parent cwd.
    pub cwd: Option<String>,
    /// Optional requested session id (must not match any ancestor's session);
    /// omitted means the registry generates a fresh one.
    pub session_id: Option<String>,
}

impl Default for DelegateRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            role: DelegateRole::Implementer,
            cwd: None,
            session_id: None,
        }
    }
}

/// Result of a successful (non-blocking) delegation spawn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelegateResponse {
    pub task_id: String,
    pub session_id: String,
    pub role: DelegateRole,
    /// Initial task status (normally `queued` when the parent holds the slot).
    pub status: String,
    pub depth: u32,
    pub parent_task_id: String,
    pub status_port: u16,
    pub wait_url: String,
    pub wait_command: String,
}

/// Typed delegation failure carrying a clean, user-facing message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelegateError(pub String);

impl DelegateError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl std::fmt::Display for DelegateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DelegateError {}

/// Asynchronous delegation boundary used by [`super::CompositeExecutor`].
#[async_trait]
pub trait Delegator: Send + Sync {
    async fn delegate(&self, request: DelegateRequest) -> Result<DelegateResponse, DelegateError>;

    /// Whether this delegator can currently accept a delegation (e.g. the
    /// process kill-switch is on and the maximum depth has not been reached).
    /// Implementations that cannot vary leave the default `true`.
    fn available(&self) -> bool {
        delegation_enabled()
    }
}

/// The `delegate` tool schema. Advertised only when a delegator is installed on
/// the executor.
pub fn tool_schema() -> ToolSchema {
    ToolSchema {
        name: TOOL_NAME.to_string(),
        description: "Spawn a child Castor task in this workspace and return immediately with its task id, session id, role, status, and HTTP wait URL/command. Use `role: \"implementer\"` for code changes and `role: \"tester\"` for independent verification; the child runs through the normal slot/lease scheduler. Child working directories must stay inside this workspace.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Complete task prompt for the child Castor worker."
                },
                "role": {
                    "type": "string",
                    "enum": ["implementer", "tester"],
                    "description": "Child role: implementer (default) or tester."
                },
                "cwd": {
                    "type": "string",
                    "description": "Optional working directory inside the parent workspace (defaults to the parent cwd)."
                },
                "session_id": {
                    "type": "string",
                    "description": "Optional fresh session id for the child (must not match any ancestor session; omitted generates a fresh one)."
                }
            },
            "required": ["prompt"],
            "additionalProperties": false
        }),
    }
}

/// Parse and validate raw `delegate` tool arguments: object shape, only known
/// keys, required non-empty prompt, lowercase role enum, optional cwd and
/// session_id strings, and clean byte-size bounds.
pub fn parse_delegate_request(args: &Value) -> Result<DelegateRequest, String> {
    let obj = args
        .as_object()
        .ok_or_else(|| "delegate: arguments must be a JSON object".to_string())?;
    const ALLOWED: [&str; 4] = ["prompt", "role", "cwd", "session_id"];
    let mut unknown: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !ALLOWED.contains(k))
        .collect();
    unknown.sort_unstable();
    if !unknown.is_empty() {
        return Err(format!(
            "delegate: unknown parameter(s): {}; accepted parameters: {}",
            unknown.join(", "),
            ALLOWED.join(", ")
        ));
    }

    let prompt = match obj.get("prompt") {
        None | Some(Value::Null) => {
            return Err("delegate: 'prompt' is required and must be a string".to_string());
        }
        Some(v) => v
            .as_str()
            .ok_or_else(|| "delegate: 'prompt' must be a string".to_string())?
            .to_string(),
    };
    if prompt.trim().is_empty() {
        return Err("delegate: 'prompt' must not be empty".to_string());
    }
    if prompt.len() > MAX_PROMPT_BYTES {
        return Err(format!(
            "delegate: 'prompt' is too large ({} bytes; maximum {MAX_PROMPT_BYTES} bytes)",
            prompt.len()
        ));
    }

    let role = match obj.get("role") {
        None | Some(Value::Null) => DelegateRole::Implementer,
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| "delegate: 'role' must be a string".to_string())?;
            DelegateRole::parse(s).ok_or_else(|| {
                format!("delegate: unsupported role '{s}'; expected 'implementer' or 'tester'")
            })?
        }
    };

    let cwd = match obj.get("cwd") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| "delegate: 'cwd' must be a string".to_string())?;
            let s = s.trim();
            if s.is_empty() {
                return Err("delegate: 'cwd' must not be empty when provided".to_string());
            }
            if s.len() > MAX_CWD_BYTES {
                return Err(format!(
                    "delegate: 'cwd' is too large ({} bytes; maximum {MAX_CWD_BYTES} bytes)",
                    s.len()
                ));
            }
            Some(s.to_string())
        }
    };

    let session_id = match obj.get("session_id") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| "delegate: 'session_id' must be a string".to_string())?;
            let s = s.trim();
            if s.is_empty() {
                return Err(
                    "delegate: 'session_id' must not be empty when provided".to_string(),
                );
            }
            validate_session_id(s).map_err(|reason| {
                format!("delegate: invalid 'session_id' '{s}': {reason}")
            })?;
            Some(s.to_string())
        }
    };

    Ok(DelegateRequest {
        prompt,
        role,
        cwd,
        session_id,
    })
}

/// The HTTP wait URL for a child task on the status server at `status_port`.
pub fn wait_url(status_port: u16, task_id: &str) -> String {
    format!("http://127.0.0.1:{status_port}/task/{task_id}/wait?timeout_s=3600")
}

/// The HTTP long-poll curl command for a child task on the status server at
/// `status_port` (same shape as the MCP dispatch ack).
pub fn wait_command(status_port: u16, task_id: &str) -> String {
    let curl = if cfg!(windows) { "curl.exe" } else { "curl" };
    format!(
        "{curl} -fsS --max-time 3600 --retry 10 --retry-delay 2 --retry-connrefused --retry-all-errors --keepalive-time 30 {}",
        wait_url(status_port, task_id)
    )
}

/// Render a delegation response as the text delivered to the parent worker.
/// The wait URL/command lines are omitted cleanly when no live status server
/// could be resolved.
pub fn render_delegate_response(resp: &DelegateResponse) -> String {
    let mut text = format!(
        "task={} session={} role={} status={} depth={} parent={}",
        resp.task_id,
        resp.session_id,
        resp.role,
        resp.status,
        resp.depth,
        resp.parent_task_id
    );
    if !resp.wait_url.is_empty() {
        text.push_str(&format!("\nwait_url: {}", resp.wait_url));
    }
    if !resp.wait_command.is_empty() {
        text.push_str(&format!("\nwait: {}", resp.wait_command));
    }
    text
}

/// Canonical containment check for a child cwd: relative paths resolve
/// against the parent cwd, `..` components are rejected, and the path must
/// exist as a directory and canonically reside inside the parent workspace
/// (so symlink/junction escapes are rejected after canonicalization).
pub fn resolve_child_cwd(
    workspace_root: &Path,
    parent_cwd: &Path,
    requested: Option<&str>,
) -> Result<PathBuf, DelegateError> {
    let ws_canonical = dunce::canonicalize(workspace_root).map_err(|e| {
        DelegateError::new(format!(
            "delegate: workspace root '{}' is not accessible: {e}",
            workspace_root.display()
        ))
    })?;
    let parent_canonical = dunce::canonicalize(parent_cwd).map_err(|e| {
        DelegateError::new(format!(
            "delegate: parent cwd '{}' is not accessible: {e}",
            parent_cwd.display()
        ))
    })?;
    let raw = match requested.map(str::trim).filter(|s| !s.is_empty()) {
        Some(p) => {
            // Reject any `..` component regardless of separator spelling.
            if p.split(['/', '\\']).any(|seg| seg == "..") {
                return Err(DelegateError::new(format!(
                    "delegate: cwd '{p}' must not contain '..' components (escape outside the parent workspace is not allowed)"
                )));
            }
            let requested_path = crate::platform::to_host_path(PathBuf::from(p));
            let is_drive_relative = matches!(
                requested_path.components().next(),
                Some(std::path::Component::Prefix(_))
            ) && !requested_path.is_absolute();
            if is_drive_relative {
                return Err(DelegateError::new(format!(
                    "delegate: cwd '{p}' must not be drive-relative"
                )));
            }
            if requested_path.is_absolute() {
                requested_path
            } else {
                parent_canonical.join(requested_path)
            }
        }
        None => parent_canonical.clone(),
    };
    let canonical = dunce::canonicalize(&raw).map_err(|e| {
        DelegateError::new(format!(
            "delegate: cwd '{}' is not accessible: {e}",
            raw.display()
        ))
    })?;
    if !canonical.is_dir() {
        return Err(DelegateError::new(format!(
            "delegate: cwd '{}' is not a directory",
            canonical.display()
        )));
    }
    if !super::sandbox::path::is_within(&canonical, &ws_canonical) {
        return Err(DelegateError::new(format!(
            "delegate: cwd '{}' is outside the parent workspace '{}'",
            canonical.display(),
            ws_canonical.display()
        )));
    }
    Ok(canonical)
}

/// Capture the pre-dispatch workspace baseline for a child task, propagating a
/// blocking-pool/join failure as a clear [`DelegateError`] instead of silently
/// substituting an empty baseline.
#[cfg(feature = "mcp")]
pub async fn capture_child_baseline(
    cwd: &Path,
) -> Result<crate::mcp::receipt::Baseline, DelegateError> {
    let display = cwd.display().to_string();
    let cwd = cwd.to_path_buf();
    tokio::task::spawn_blocking(move || crate::mcp::receipt::Baseline::capture(&cwd))
        .await
        .map_err(|e| {
            DelegateError::new(format!(
                "baseline capture failed for '{display}': {e}"
            ))
        })
}

/// Mark a freshly created child failed and append its `taskId`-bearing final
/// ledger event. Shared by every pre-spawn delegate failure path so a child
/// can never be left non-terminal without a final event.
#[cfg(feature = "mcp")]
async fn fail_child_with_final_event(
    registry: &crate::task::registry::TaskRegistry,
    state: &crate::state::StateDir,
    task_id: &str,
    session_id: &str,
    reason: &str,
) {
    let logger = crate::runner::events::EventLogger::new(state, session_id);
    crate::mcp::worker::fail_task_with_final_event(registry, &logger, task_id, reason).await;
}

/// Stamp a freshly created task with its worker pid/scope and baseline,
/// propagating any registry persistence failure instead of discarding it.
#[cfg(feature = "mcp")]
pub async fn stamp_task_launch(
    registry: &crate::task::registry::TaskRegistry,
    task_id: &str,
    baseline: &crate::mcp::receipt::Baseline,
) -> Result<(), DelegateError> {
    let pid = std::process::id();
    let scope = crate::platform::host_scope().to_string();
    registry
        .update(task_id, |r| {
            r.pid = Some(pid);
            r.pid_scope = Some(scope.clone());
            r.baseline = Some(baseline.clone());
        })
        .await
        .map(|_| ())
        .map_err(|e| {
            DelegateError::new(format!(
                "failed to record launch metadata for task '{task_id}': {e}"
            ))
        })
}

#[cfg(feature = "mcp")]
async fn probe_wait_port(state: &crate::state::StateDir, preferred: u16) -> Option<u16> {
    let active = crate::task::wait::active_status_port(state, preferred);
    if crate::task::wait::probe_status_port_for_state(state, active).await {
        return Some(active);
    }
    if active != preferred
        && crate::task::wait::probe_status_port_for_state(state, preferred).await
    {
        return Some(preferred);
    }
    None
}

/// Resolve a live status-server port for a delegation's wait URL: honor the
/// recorded non-default port file when it answers for this state dir, probe
/// the configured port, and self-heal via `ensure_status_server` only when
/// running as the real `castor` binary (never from a test harness). Returns
/// `None` when no live server is available so the caller can omit the URL and
/// command cleanly.
#[cfg(feature = "mcp")]
pub async fn resolve_wait_port(state: &crate::state::StateDir, preferred: u16) -> Option<u16> {
    if let Some(port) = probe_wait_port(state, preferred).await {
        return Some(port);
    }
    let daemons_disabled = std::env::var("CASTOR_DISABLE_DAEMONS").as_deref() == Ok("1");
    let is_castor_binary = std::env::current_exe()
        .ok()
        .and_then(|p| p.file_stem().map(|s| s.to_os_string()))
        .is_some_and(|stem| stem.to_string_lossy().eq_ignore_ascii_case("castor"));
    if !daemons_disabled && is_castor_binary {
        crate::task::wait::ensure_status_server(state, preferred).await;
        return probe_wait_port(state, preferred).await;
    }
    None
}

/// Concrete local delegator installed in each worker's [`super::CompositeExecutor`].
///
/// It carries the parent task identity, workspace/cwd, ancestry/depth/session,
/// and the state dir + status port. Spawning mirrors `handle_coworker`: create
/// the child record, capture a receipt baseline, spawn the in-process worker,
/// and stamp pid/pid_scope/baseline.
#[cfg(feature = "mcp")]
pub struct LocalDelegator {
    state: crate::state::StateDir,
    parent_task_id: String,
    workspace_root: PathBuf,
    cwd: PathBuf,
    lineage: Vec<String>,
    depth: u32,
    session_id: String,
    status_port: u16,
}

#[cfg(feature = "mcp")]
impl LocalDelegator {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        state: crate::state::StateDir,
        parent_task_id: impl Into<String>,
        workspace_root: impl Into<PathBuf>,
        cwd: impl Into<PathBuf>,
        lineage: Vec<String>,
        depth: u32,
        session_id: impl Into<String>,
        status_port: u16,
    ) -> Self {
        Self {
            state,
            parent_task_id: parent_task_id.into(),
            workspace_root: workspace_root.into(),
            cwd: cwd.into(),
            lineage,
            depth,
            session_id: session_id.into(),
            status_port,
        }
    }

    pub fn parent_task_id(&self) -> &str {
        &self.parent_task_id
    }

    pub fn lineage(&self) -> &[String] {
        &self.lineage
    }

    pub fn depth(&self) -> u32 {
        self.depth
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn status_port(&self) -> u16 {
        self.status_port
    }
}

#[cfg(feature = "mcp")]
#[async_trait]
impl Delegator for LocalDelegator {
    fn available(&self) -> bool {
        delegation_enabled() && self.depth.saturating_add(1) <= max_delegation_depth()
    }

    async fn delegate(&self, request: DelegateRequest) -> Result<DelegateResponse, DelegateError> {
        if !delegation_enabled() {
            return Err(DelegateError::new(format!(
                "delegate: delegation is disabled ({DELEGATION_ENABLED_ENV})"
            )));
        }
        let max_depth = max_delegation_depth();
        let child_depth = self.depth.saturating_add(1);
        if child_depth > max_depth {
            return Err(DelegateError::new(format!(
                "delegate: delegation depth {child_depth} exceeds maximum allowed depth {max_depth}"
            )));
        }
        if let Some(requested_session) = request.session_id.as_deref() {
            validate_session_id(requested_session).map_err(|reason| {
                DelegateError::new(format!(
                    "delegate: invalid 'session_id' '{requested_session}': {reason}"
                ))
            })?;
        }
        let canonical_cwd = resolve_child_cwd(
            &self.workspace_root,
            &self.cwd,
            request.cwd.as_deref(),
        )?;
        let cwd_str = canonical_cwd.to_string_lossy().into_owned();
        let child_prompt = compose_child_prompt(request.role, &request.prompt);

        let registry = crate::task::registry::TaskRegistry::new(&self.state);
        let task_id = registry
            .create_child(
                &self.parent_task_id,
                child_prompt.clone(),
                cwd_str.clone(),
                request.session_id.as_deref(),
                Some(request.role),
            )
            .await
            .map_err(|e| DelegateError::new(format!("delegate: {e}")))?;
        let rec = match registry.get(&task_id).await {
            Some(rec) => rec,
            None => {
                let msg = format!(
                    "delegate: created child task '{task_id}' could not be read back"
                );
                let session_id = request.session_id.as_deref().unwrap_or(&self.session_id);
                fail_child_with_final_event(
                    &registry, &self.state, &task_id, session_id, &msg,
                )
                .await;
                return Err(DelegateError::new(msg));
            }
        };

        let baseline = match capture_child_baseline(&canonical_cwd).await {
            Ok(b) => b,
            Err(e) => {
                let msg = format!("delegate: {e}");
                fail_child_with_final_event(
                    &registry,
                    &self.state,
                    &task_id,
                    &rec.session_id,
                    &msg,
                )
                .await;
                return Err(DelegateError::new(msg));
            }
        };
        if let Err(e) = stamp_task_launch(&registry, &task_id, &baseline).await {
            let msg = format!("delegate: {e}");
            fail_child_with_final_event(
                &registry,
                &self.state,
                &task_id,
                &rec.session_id,
                &msg,
            )
            .await;
            return Err(DelegateError::new(msg));
        }

        let spec = crate::mcp::worker::JobSpec {
            task_id: task_id.clone(),
            prompt: child_prompt,
            cwd: cwd_str,
            session_id: rec.session_id.clone(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };
        // Spawn-and-detach immediately: no inline wait on the child.
        let _child = crate::mcp::worker::spawn_in_process_worker(spec, baseline.clone());
        let status = registry
            .get(&task_id)
            .await
            .map(|r| r.status.to_string())
            .unwrap_or_else(|| "queued".to_string());
        let resolved_port = resolve_wait_port(&self.state, self.status_port).await;
        let status_port = resolved_port.unwrap_or(0);
        let (url, command) = match resolved_port {
            Some(port) => (wait_url(port, &task_id), wait_command(port, &task_id)),
            None => (String::new(), String::new()),
        };
        Ok(DelegateResponse {
            task_id: task_id.clone(),
            session_id: rec.session_id,
            role: request.role,
            status,
            depth: rec.depth,
            parent_task_id: self.parent_task_id.clone(),
            status_port,
            wait_url: url,
            wait_command: command,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_delegate_request_defaults_and_validates() {
        let req = parse_delegate_request(&json!({"prompt": "do work"})).unwrap();
        assert_eq!(req.prompt, "do work");
        assert_eq!(req.role, DelegateRole::Implementer);
        assert_eq!(req.cwd, None);
        assert_eq!(req.session_id, None);

        let req = parse_delegate_request(&json!({
            "prompt": "verify",
            "role": "tester",
            "cwd": "sub",
            "session_id": "sess-child"
        }))
        .unwrap();
        assert_eq!(req.role, DelegateRole::Tester);
        assert_eq!(req.cwd.as_deref(), Some("sub"));
        assert_eq!(req.session_id.as_deref(), Some("sess-child"));

        for bad in [
            json!({}),
            json!({"prompt": ""}),
            json!({"prompt": "   "}),
            json!({"prompt": 5}),
            json!({"prompt": "p", "role": "reviewer"}),
            json!({"prompt": "p", "role": "Implementer"}),
            json!({"prompt": "p", "cwd": ""}),
            json!({"prompt": "p", "session_id": 1}),
            json!({"prompt": "p", "extra": true}),
            json!([]),
        ] {
            assert!(
                parse_delegate_request(&bad).is_err(),
                "expected rejection for {bad}"
            );
        }
        let huge = json!({"prompt": "x".repeat(MAX_PROMPT_BYTES + 1)});
        let err = parse_delegate_request(&huge).unwrap_err();
        assert!(err.contains("too large"), "{err}");
    }

    #[test]
    fn role_serializes_lowercase_and_parses_strictly() {
        assert_eq!(serde_json::to_string(&DelegateRole::Implementer).unwrap(), "\"implementer\"");
        assert_eq!(serde_json::to_string(&DelegateRole::Tester).unwrap(), "\"tester\"");
        assert_eq!(DelegateRole::parse("implementer"), Some(DelegateRole::Implementer));
        assert_eq!(DelegateRole::parse("tester"), Some(DelegateRole::Tester));
        assert_eq!(DelegateRole::parse("Implementer"), None);
    }

    #[test]
    fn max_delegation_depth_parses_env_override_with_fallback() {
        let _lock = crate::config::ENV_LOCK.blocking_lock();
        assert_eq!(parse_max_delegation_depth(None), MAX_DELEGATION_DEPTH);
        assert_eq!(parse_max_delegation_depth(Some("2")), 2);
        assert_eq!(parse_max_delegation_depth(Some(" 7 ")), 7);
        assert_eq!(parse_max_delegation_depth(Some("1")), MIN_DELEGATION_DEPTH);
        assert_eq!(
            parse_max_delegation_depth(Some("16")),
            MAX_DELEGATION_DEPTH_CAP
        );
        assert_eq!(
            parse_max_delegation_depth(Some("17")),
            MAX_DELEGATION_DEPTH_CAP,
            "oversized values clamp to the cap"
        );
        assert_eq!(
            parse_max_delegation_depth(Some("999999")),
            MAX_DELEGATION_DEPTH_CAP
        );
        assert_eq!(parse_max_delegation_depth(Some("0")), MAX_DELEGATION_DEPTH);
        assert_eq!(parse_max_delegation_depth(Some("-1")), MAX_DELEGATION_DEPTH);
        assert_eq!(parse_max_delegation_depth(Some("abc")), MAX_DELEGATION_DEPTH);
        assert_eq!(
            parse_max_delegation_depth(Some("999999999999999999999999999")),
            MAX_DELEGATION_DEPTH
        );
        assert!(max_delegation_depth() >= 1);
        assert!(max_delegation_depth() <= MAX_DELEGATION_DEPTH_CAP);
    }

    #[test]
    fn delegation_enabled_parses_kill_switch() {
        assert!(parse_delegation_enabled(None));
        assert!(parse_delegation_enabled(Some("1")));
        assert!(parse_delegation_enabled(Some("true")));
        for off in ["0", "false", "FALSE", "off", "no", " 0 "] {
            assert!(
                !parse_delegation_enabled(Some(off)),
                "'{off}' must disable delegation"
            );
        }
    }

    #[cfg(feature = "mcp")]
    #[tokio::test]
    async fn env_override_clamps_depth_and_kill_switch_disables() {
        let _lock = crate::config::ENV_LOCK.lock().await;
        let prev_depth = std::env::var(MAX_DELEGATION_DEPTH_ENV).ok();
        let prev_enabled = std::env::var(DELEGATION_ENABLED_ENV).ok();
        unsafe { std::env::set_var(MAX_DELEGATION_DEPTH_ENV, "999") };
        unsafe { std::env::set_var(DELEGATION_ENABLED_ENV, "0") };
        assert_eq!(max_delegation_depth(), MAX_DELEGATION_DEPTH_CAP);
        assert!(!delegation_enabled());
        unsafe { std::env::set_var(MAX_DELEGATION_DEPTH_ENV, "0") };
        assert_eq!(max_delegation_depth(), MAX_DELEGATION_DEPTH);
        unsafe { std::env::set_var(DELEGATION_ENABLED_ENV, "1") };
        assert!(delegation_enabled());
        match prev_depth {
            Some(v) => unsafe { std::env::set_var(MAX_DELEGATION_DEPTH_ENV, v) },
            None => unsafe { std::env::remove_var(MAX_DELEGATION_DEPTH_ENV) },
        }
        match prev_enabled {
            Some(v) => unsafe { std::env::set_var(DELEGATION_ENABLED_ENV, v) },
            None => unsafe { std::env::remove_var(DELEGATION_ENABLED_ENV) },
        }
    }

    #[test]
    fn validate_session_id_accepts_only_path_safe_tokens() {
        for ok in [
            "child_sess",
            "castor_session_1_0",
            "a.b-c_d",
            "A1",
            "CONSOLE",
            "COM0",
            "COM10",
            "LPT0",
            "AUX_1",
            "nul_file",
        ] {
            assert!(validate_session_id(ok).is_ok(), "'{ok}' must be accepted");
        }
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
        ] {
            assert!(
                validate_session_id(bad).is_err(),
                "'{bad}' must be rejected"
            );
        }
        let too_long = "a".repeat(MAX_SESSION_ID_BYTES + 1);
        assert!(validate_session_id(&too_long).is_err());
    }

    #[test]
    fn validate_session_id_rejects_windows_reserved_device_names() {
        for bad in [
            "CON", "con", "Con.txt", "CON.", "CON.tar.gz", ".CON", "foo.CON", "PRN", "prn.log",
            "AUX", "aux.json", "NUL", "nul.txt", "COM1", "com9", "Com5.log", "LPT1", "lpt9.txt",
        ] {
            let err = validate_session_id(bad).unwrap_err();
            assert!(
                err.contains("reserved device name"),
                "'{bad}' must be rejected as a reserved device name: {err}"
            );
        }
        for bad in [".foo", "foo.", "foo..", "a..b"] {
            assert!(
                validate_session_id(bad).is_err(),
                "'{bad}' must be rejected as an NTFS-aliasing session_id"
            );
        }
        for ok in [
            "CON_1",
            "console",
            "COM0",
            "COM10",
            "LPT0",
            "LPT10",
            "AUXILIARY",
            "null",
        ] {
            assert!(
                validate_session_id(ok).is_ok(),
                "'{ok}' must not be treated as a reserved device name"
            );
        }
    }

    #[test]
    fn parse_delegate_request_rejects_unsafe_session_ids() {
        for bad in [
            "../escape",
            "a/b",
            "a\\b",
            "/absolute",
            "C:\\abs",
            "C:drive",
            "\\\\server\\share",
            "..",
            ".",
            "bad id",
            "bad\nid",
            &"x".repeat(MAX_SESSION_ID_BYTES + 1),
        ] {
            let err = parse_delegate_request(&json!({
                "prompt": "p",
                "session_id": bad
            }))
            .unwrap_err();
            assert!(
                err.contains("session_id"),
                "error for '{bad}' must name session_id: {err}"
            );
        }
    }

    #[test]
    fn role_instruction_is_generic_and_carried_into_child_prompt() {
        let implementer = compose_child_prompt(DelegateRole::Implementer, "add the parser");
        assert!(implementer.contains("Role: implementer"), "{implementer}");
        assert!(implementer.contains("Implement the requested change"), "{implementer}");
        assert!(implementer.contains("add the parser"), "{implementer}");
        let tester = compose_child_prompt(DelegateRole::Tester, "verify the parser");
        assert!(tester.contains("Role: tester"), "{tester}");
        assert!(tester.contains("adversarial"), "{tester}");
        assert!(tester.contains("independent verification"), "{tester}");
        assert!(tester.contains("tests"), "{tester}");
        assert!(tester.contains("verify the parser"), "{tester}");
        assert!(!tester.to_ascii_lowercase().contains("read-only mode"));
    }

    #[test]
    fn render_omits_wait_lines_when_unavailable() {
        let resp = DelegateResponse {
            task_id: "task_child".into(),
            session_id: "sess_child".into(),
            role: DelegateRole::Implementer,
            status: "queued".into(),
            depth: 1,
            parent_task_id: "task_parent".into(),
            status_port: 0,
            wait_url: String::new(),
            wait_command: String::new(),
        };
        let text = render_delegate_response(&resp);
        assert!(text.contains("task=task_child"), "{text}");
        assert!(!text.contains("wait_url:"), "{text}");
        assert!(!text.contains("wait:"), "{text}");
    }

    #[test]
    fn render_response_carries_task_session_role_status_and_wait() {
        let resp = DelegateResponse {
            task_id: "task_child".into(),
            session_id: "castor_session_1".into(),
            role: DelegateRole::Tester,
            status: "queued".into(),
            depth: 1,
            parent_task_id: "task_parent".into(),
            status_port: 18021,
            wait_url: wait_url(18021, "task_child"),
            wait_command: wait_command(18021, "task_child"),
        };
        let text = render_delegate_response(&resp);
        for needle in [
            "task=task_child",
            "session=castor_session_1",
            "role=tester",
            "status=queued",
            "depth=1",
            "parent=task_parent",
            "http://127.0.0.1:18021/task/task_child/wait?timeout_s=3600",
            "wait: ",
        ] {
            assert!(text.contains(needle), "missing '{needle}' in: {text}");
        }
    }

    #[test]
    fn resolve_child_cwd_defaults_to_parent_and_contains_workspace() {
        let ws_guard = crate::platform::TempDirGuard::new("castor_delegate_cwd");
        let ws = ws_guard.path();
        let sub = ws.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        let other_guard = crate::platform::TempDirGuard::new("castor_delegate_other");
        let other = other_guard.path();

        let default = resolve_child_cwd(ws, ws, None).unwrap();
        assert_eq!(default, dunce::canonicalize(ws).unwrap());
        let inside = resolve_child_cwd(ws, ws, Some(sub.to_str().unwrap())).unwrap();
        assert_eq!(inside, dunce::canonicalize(&sub).unwrap());
        let outside = resolve_child_cwd(ws, ws, Some(other.to_str().unwrap())).unwrap_err();
        assert!(outside.0.contains("outside the parent workspace"), "{outside}");
        let missing = resolve_child_cwd(ws, ws, Some(ws.join("missing").to_str().unwrap()))
            .unwrap_err();
        assert!(missing.0.contains("not accessible"), "{missing}");
    }

    fn make_dir_link(link: &Path, target: &Path) -> bool {
        #[cfg(windows)]
        {
            std::process::Command::new("cmd")
                .args(["/C", "mklink", "/J"])
                .arg(link)
                .arg(target)
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(target, link).is_ok()
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = (link, target);
            false
        }
    }

    #[test]
    fn resolve_child_cwd_resolves_relative_and_rejects_parent_dir_and_symlink_escape() {
        let ws_guard = crate::platform::TempDirGuard::new("castor_delegate_rel_ws");
        let ws = ws_guard.path();
        let sub = ws.join("sub");
        let deep = sub.join("deep");
        std::fs::create_dir_all(&deep).unwrap();
        let other_guard = crate::platform::TempDirGuard::new("castor_delegate_rel_other");
        let other = other_guard.path();
        std::fs::create_dir_all(other).unwrap();

        // Relative path resolves against the parent cwd, not the process cwd.
        let inside = resolve_child_cwd(ws, &sub, Some("deep")).unwrap();
        assert_eq!(inside, dunce::canonicalize(&deep).unwrap());
        let inside2 = resolve_child_cwd(ws, ws, Some("sub/deep")).unwrap();
        assert_eq!(inside2, dunce::canonicalize(&deep).unwrap());
        // Omitted cwd defaults to the parent cwd.
        assert_eq!(
            resolve_child_cwd(ws, &sub, None).unwrap(),
            dunce::canonicalize(&sub).unwrap()
        );

        // `..` components are rejected even when they would stay inside.
        for bad in ["..", "../sub", "sub/../sub", "sub\\..\\deep"] {
            let err = resolve_child_cwd(ws, &sub, Some(bad)).unwrap_err();
            assert!(
                err.0.contains("'..' components"),
                "cwd '{bad}' must be rejected: {err}"
            );
        }
        // Escapes through `..` and absolute outside paths are rejected.
        let escape = format!("../../{}", other.file_name().unwrap().to_string_lossy());
        let err = resolve_child_cwd(ws, &sub, Some(&escape)).unwrap_err();
        assert!(err.0.contains("'..' components"), "{err}");
        let err =
            resolve_child_cwd(ws, &sub, Some(other.to_str().unwrap())).unwrap_err();
        assert!(err.0.contains("outside the parent workspace"), "{err}");

        // A junction/symlink inside the workspace pointing outside is rejected
        // after canonicalization.
        let link = ws.join("link_out");
        assert!(
            make_dir_link(&link, other),
            "failed to create symlink/junction fixture at {}",
            link.display()
        );
        let err = resolve_child_cwd(ws, ws, Some("link_out")).unwrap_err();
        assert!(
            err.0.contains("outside the parent workspace"),
            "symlink escape must be rejected: {err}"
        );
    }

    #[cfg(feature = "mcp")]
    #[tokio::test]
    async fn local_delegator_rejects_containment_cycle_and_depth_before_spawn() {
        let _lock = crate::config::ENV_LOCK.lock().await;
        let state_guard = crate::platform::TempDirGuard::new("castor_delegate_local_state");
        let state = crate::state::StateDir::new(state_guard.path().to_path_buf());
        state.ensure().unwrap();
        let ws_guard = crate::platform::TempDirGuard::new("castor_delegate_local_ws");
        let ws = ws_guard.path().to_path_buf();
        let other_guard = crate::platform::TempDirGuard::new("castor_delegate_local_other");
        let other = other_guard.path().to_path_buf();

        let registry = crate::task::registry::TaskRegistry::new(&state);
        let ws_str = ws.to_string_lossy().into_owned();
        let root = registry.create("root", ws_str.clone(), "root_sess").await.unwrap();
        let parent = registry
            .create_child(&root, "parent", ws_str, Some("parent_sess"), None)
            .await
            .unwrap();
        let parent_rec = registry.get(&parent).await.unwrap();
        assert_eq!(parent_rec.depth, 1);

        let make = |depth: u32| {
            LocalDelegator::new(
                state.clone(),
                parent.clone(),
                ws.clone(),
                ws.clone(),
                parent_rec.lineage.clone(),
                depth,
                parent_rec.session_id.clone(),
                18021,
            )
        };

        // Containment: cwd outside the parent workspace is rejected.
        let err = make(1)
            .delegate(DelegateRequest {
                prompt: "escape".into(),
                role: DelegateRole::Implementer,
                cwd: Some(other.to_string_lossy().into_owned()),
                session_id: None,
            })
            .await
            .unwrap_err();
        assert!(err.to_string().contains("outside the parent workspace"), "{err}");

        // Cycle: requested session matching the parent or a root ancestor is rejected.
        for sid in ["parent_sess", "root_sess"] {
            let err = make(1)
                .delegate(DelegateRequest {
                    prompt: "cycle".into(),
                    role: DelegateRole::Implementer,
                    cwd: None,
                    session_id: Some(sid.into()),
                })
                .await
                .unwrap_err();
            assert!(err.to_string().contains("ancestor task's session"), "{err}");
        }

        // Depth: a parent already at the maximum depth cannot delegate further.
        let max = max_delegation_depth();
        let err = make(max)
            .delegate(DelegateRequest {
                prompt: "too deep".into(),
                role: DelegateRole::Tester,
                cwd: None,
                session_id: None,
            })
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("exceeds maximum allowed depth"),
            "{err}"
        );

        // None of the rejected calls created a child record.
        let all = registry.list().await;
        assert_eq!(all.len(), 2, "only root + parent may exist: {all:?}");
    }

    #[cfg(feature = "mcp")]
    #[tokio::test]
    async fn local_delegator_validates_session_id_and_fails_closed_on_missing_ancestor() {
        let _lock = crate::config::ENV_LOCK.lock().await;
        let state_guard = crate::platform::TempDirGuard::new("castor_delegate_missing_state");
        let state = crate::state::StateDir::new(state_guard.path().to_path_buf());
        state.ensure().unwrap();
        let ws_guard = crate::platform::TempDirGuard::new("castor_delegate_missing_ws");
        let ws = ws_guard.path().to_path_buf();
        let ws_str = ws.to_string_lossy().into_owned();

        let registry = crate::task::registry::TaskRegistry::new(&state);
        let root = registry.create("root", ws_str.clone(), "root_sess").await.unwrap();
        let child = registry
            .create_child(&root, "child", ws_str, Some("child_sess"), None)
            .await
            .unwrap();
        let child_rec = registry.get(&child).await.unwrap();
        let delegator = LocalDelegator::new(
            state.clone(),
            child.clone(),
            ws.clone(),
            ws.clone(),
            child_rec.lineage.clone(),
            1,
            child_rec.session_id.clone(),
            18021,
        );

        // Caller-supplied session_id validation applies at the direct
        // LocalDelegator boundary, before any child record is created.
        for bad in ["../escape", "a/b", "a\\b", "C:\\abs", ".."] {
            let err = delegator
                .delegate(DelegateRequest {
                    prompt: "bad sid".into(),
                    role: DelegateRole::Implementer,
                    cwd: None,
                    session_id: Some(bad.into()),
                })
                .await
                .unwrap_err();
            assert!(
                err.to_string().contains("session_id"),
                "'{bad}' must be rejected: {err}"
            );
        }

        // Remove the ancestor's persisted record: the lineage check must fail
        // closed instead of silently skipping the missing ancestor.
        std::fs::remove_file(registry.task_path(&root)).unwrap();
        let fresh_registry = crate::task::registry::TaskRegistry::new(&state);
        let err = delegator
            .delegate(DelegateRequest {
                prompt: "orphan".into(),
                role: DelegateRole::Tester,
                cwd: None,
                session_id: None,
            })
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("ancestor task")
                && err.to_string().contains("not found"),
            "missing ancestor must fail closed: {err}"
        );
        assert_eq!(
            fresh_registry.list().await.len(),
            1,
            "only the original child may remain after fail-closed rejection"
        );
    }

    #[cfg(feature = "mcp")]
    #[tokio::test]
    async fn launch_stamp_failure_is_propagated_and_wait_port_is_optional() {
        let _lock = crate::config::ENV_LOCK.lock().await;
        let state_guard = crate::platform::TempDirGuard::new("castor_delegate_stamp_state");
        let state = crate::state::StateDir::new(state_guard.path().to_path_buf());
        state.ensure().unwrap();
        let ws_guard = crate::platform::TempDirGuard::new("castor_delegate_stamp_ws");
        let ws = ws_guard.path().to_path_buf();
        let baseline = capture_child_baseline(&ws).await.unwrap();
        let registry = crate::task::registry::TaskRegistry::new(&state);
        let err = stamp_task_launch(&registry, "task_missing", &baseline)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("failed to record launch metadata"),
            "{err}"
        );
        // A dead/unreachable status port yields no wait URL rather than a
        // bogus (or test-harness-spawned) server.
        assert_eq!(resolve_wait_port(&state, 1).await, None);
    }

    #[cfg(feature = "mcp")]
    #[tokio::test]
    async fn created_child_readback_failure_marks_failed_with_final_event() {
        let _lock = crate::config::ENV_LOCK.lock().await;
        let state_guard = crate::platform::TempDirGuard::new("castor_delegate_readback_state");
        let state = crate::state::StateDir::new(state_guard.path().to_path_buf());
        state.ensure().unwrap();
        let ws_guard = crate::platform::TempDirGuard::new("castor_delegate_readback_ws");
        let ws = ws_guard.path().to_string_lossy().into_owned();

        let registry = crate::task::registry::TaskRegistry::new(&state);
        let root = registry.create("root", ws.clone(), "root_sess").await.unwrap();
        let child = registry
            .create_child(&root, "child", ws, Some("child_sess"), None)
            .await
            .unwrap();

        let reason = format!("delegate: created child task '{child}' could not be read back");
        fail_child_with_final_event(&registry, &state, &child, "child_sess", &reason).await;

        let rec = registry.get(&child).await.unwrap();
        assert_eq!(rec.status, crate::task::registry::TaskStatus::Failed);
        assert_eq!(rec.reason.as_deref(), Some(reason.as_str()));
        let logger = crate::runner::events::EventLogger::new(&state, "child_sess");
        let events = logger.read_all();
        let final_ev = events
            .iter()
            .rev()
            .find(|e| e["type"] == "final")
            .expect("readback failure must log a final event");
        assert_eq!(final_ev["taskId"], child);
        assert_eq!(final_ev["status"], "failed");
        assert_eq!(final_ev["reason"], reason);
    }
}
