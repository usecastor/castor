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

/// Environment variable that overrides [`MAX_DELEGATION_DEPTH`] (positive
/// integer; invalid or zero values fall back to the default).
pub const MAX_DELEGATION_DEPTH_ENV: &str = "CASTOR_MAX_DELEGATION_DEPTH";

/// Maximum prompt bytes accepted by the delegate tool (malformed/oversized
/// input is rejected cleanly rather than handed to a child).
pub const MAX_PROMPT_BYTES: usize = 1_000_000;

/// Maximum cwd bytes accepted by the delegate tool.
pub const MAX_CWD_BYTES: usize = 32_768;

/// Maximum session_id bytes accepted by the delegate tool.
pub const MAX_SESSION_ID_BYTES: usize = 256;

/// Parse a `CASTOR_MAX_DELEGATION_DEPTH` value: a positive integer overrides
/// the default, anything else (missing, zero, negative, non-numeric) falls
/// back to [`MAX_DELEGATION_DEPTH`].
pub fn parse_max_delegation_depth(raw: Option<&str>) -> u32 {
    raw.and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|d| *d >= 1)
        .unwrap_or(MAX_DELEGATION_DEPTH)
}

/// Effective maximum delegation depth for this process.
pub fn max_delegation_depth() -> u32 {
    parse_max_delegation_depth(std::env::var(MAX_DELEGATION_DEPTH_ENV).ok().as_deref())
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
            if s.len() > MAX_SESSION_ID_BYTES {
                return Err(format!(
                    "delegate: 'session_id' is too large ({} bytes; maximum {MAX_SESSION_ID_BYTES} bytes)",
                    s.len()
                ));
            }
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
pub fn render_delegate_response(resp: &DelegateResponse) -> String {
    format!(
        "task={} session={} role={} status={} depth={} parent={}\nwait_url: {}\nwait: {}",
        resp.task_id,
        resp.session_id,
        resp.role,
        resp.status,
        resp.depth,
        resp.parent_task_id,
        resp.wait_url,
        resp.wait_command
    )
}

/// Canonical containment check for a child cwd: the path must exist as a
/// directory and canonically reside inside the parent workspace.
pub fn resolve_child_cwd(
    workspace_root: &Path,
    parent_cwd: &Path,
    requested: Option<&str>,
) -> Result<PathBuf, DelegateError> {
    let raw = match requested.map(str::trim).filter(|s| !s.is_empty()) {
        Some(p) => crate::platform::to_host_path(PathBuf::from(p)),
        None => parent_cwd.to_path_buf(),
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
    let ws_canonical =
        dunce::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    if !super::sandbox::path::is_within(&canonical, &ws_canonical) {
        return Err(DelegateError::new(format!(
            "delegate: cwd '{}' is outside the parent workspace '{}'",
            canonical.display(),
            ws_canonical.display()
        )));
    }
    Ok(canonical)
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
    async fn delegate(&self, request: DelegateRequest) -> Result<DelegateResponse, DelegateError> {
        let max_depth = max_delegation_depth();
        let child_depth = self.depth.saturating_add(1);
        if child_depth > max_depth {
            return Err(DelegateError::new(format!(
                "delegate: delegation depth {child_depth} exceeds maximum allowed depth {max_depth}"
            )));
        }
        if let Some(requested_session) = request.session_id.as_deref() {
            let mut ancestor_sessions = vec![self.session_id.clone()];
            let registry = crate::task::registry::TaskRegistry::new(&self.state);
            for ancestor_id in &self.lineage {
                if let Some(anc) = registry.get(ancestor_id).await {
                    ancestor_sessions.push(anc.session_id);
                }
            }
            if ancestor_sessions.iter().any(|s| s == requested_session) {
                return Err(DelegateError::new(format!(
                    "delegate: requested session_id '{requested_session}' matches an ancestor task's session; a delegated child must use a fresh session id"
                )));
            }
        }
        let canonical_cwd = resolve_child_cwd(
            &self.workspace_root,
            &self.cwd,
            request.cwd.as_deref(),
        )?;
        let cwd_str = canonical_cwd.to_string_lossy().into_owned();

        let registry = crate::task::registry::TaskRegistry::new(&self.state);
        let task_id = registry
            .create_child(
                &self.parent_task_id,
                request.prompt.clone(),
                cwd_str.clone(),
                request.session_id.as_deref(),
                Some(request.role),
            )
            .await
            .map_err(|e| DelegateError::new(format!("delegate: {e}")))?;
        let rec = registry.get(&task_id).await.ok_or_else(|| {
            DelegateError::new(format!(
                "delegate: created child task '{task_id}' could not be read back"
            ))
        })?;

        let baseline = tokio::task::spawn_blocking({
            let cwd = canonical_cwd.clone();
            move || crate::mcp::receipt::Baseline::capture(&cwd)
        })
        .await
        .unwrap_or_default();

        let spec = crate::mcp::worker::JobSpec {
            task_id: task_id.clone(),
            prompt: request.prompt,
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
        let pid = std::process::id();
        let scope = crate::platform::host_scope().to_string();
        let _ = registry
            .update(&task_id, |r| {
                r.pid = Some(pid);
                r.pid_scope = Some(scope.clone());
                r.baseline = Some(baseline.clone());
            })
            .await;
        let status = registry
            .get(&task_id)
            .await
            .map(|r| r.status.to_string())
            .unwrap_or_else(|| "queued".to_string());
        let status_port = crate::task::wait::active_status_port(&self.state, self.status_port);
        Ok(DelegateResponse {
            task_id: task_id.clone(),
            session_id: rec.session_id,
            role: request.role,
            status,
            depth: rec.depth,
            parent_task_id: self.parent_task_id.clone(),
            status_port,
            wait_url: wait_url(status_port, &task_id),
            wait_command: wait_command(status_port, &task_id),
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
        assert_eq!(parse_max_delegation_depth(None), MAX_DELEGATION_DEPTH);
        assert_eq!(parse_max_delegation_depth(Some("2")), 2);
        assert_eq!(parse_max_delegation_depth(Some(" 7 ")), 7);
        assert_eq!(parse_max_delegation_depth(Some("0")), MAX_DELEGATION_DEPTH);
        assert_eq!(parse_max_delegation_depth(Some("-1")), MAX_DELEGATION_DEPTH);
        assert_eq!(parse_max_delegation_depth(Some("abc")), MAX_DELEGATION_DEPTH);
        assert!(max_delegation_depth() >= 1);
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

    #[cfg(feature = "mcp")]
    #[tokio::test]
    async fn local_delegator_rejects_containment_cycle_and_depth_before_spawn() {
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
}
