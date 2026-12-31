//! Hostile R2 adversarial tests. Each test encodes secure behaviour that
//! the current implementation is suspected of violating; a failing test is a
//! proven counterexample. No production code is edited here.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::json;
use tokio::sync::Mutex;

use castor::config::SandboxLevel;
use castor::engine::{Completion, EngineError, Message, Metrics, ToolCall, ToolSchema};
use castor::runner::events::EventLogger;
use castor::runner::{ChatEngine, ToolExecutor};
use castor::state::StateDir;
use castor::tools::shell::readonly::is_read_only_bash_command;
use castor::tools::shell::scanner::{
    EngineProcessTarget, ShellPolicyError, validate_with_context_for_engine,
};

// ---------------------------------------------------------------------------
// 2. Read-only classifier: global git flags that consume a separate value
// ---------------------------------------------------------------------------

#[test]
fn git_global_value_flags_must_not_hide_mutating_subcommand() {
    let bad: Vec<&str> = [
        "git --work-tree status push --dry-run",
        "git --work-tree log commit -m x",
        "git --work-tree diff commit -m x",
        "git --namespace status push --dry-run",
        "git --namespace log commit -m x",
        "git --git-dir status push --dry-run",
    ]
    .into_iter()
    .filter(|cmd| is_read_only_bash_command(cmd))
    .collect();
    assert!(bad.is_empty(), "value flags hiding mutating subcommands classified read-only: {bad:?}");
    // Controls: inline (=) form and a genuine read-only global flag use.
    assert!(is_read_only_bash_command("git --work-tree=/tmp status"));
    assert!(is_read_only_bash_command("git -C /tmp status"));
    assert!(!is_read_only_bash_command("git --work-tree=/tmp push --dry-run"));
}

// ---------------------------------------------------------------------------
// 3. Scanner: wrapper `--` / -S handling
// ---------------------------------------------------------------------------

fn engine_target() -> EngineProcessTarget {
    EngineProcessTarget::new(Some(4242), ["glimmer-forge"]).with_engine_port(18020)
}

fn check_engine(cmd: &str) -> Result<(), ShellPolicyError> {
    validate_with_context_for_engine(
        cmd,
        Path::new("/workspace"),
        Path::new("/home/tester"),
        SandboxLevel::Standard,
        Some(&engine_target()),
    )
}

#[test]
fn timeout_double_dash_must_not_hide_engine_kill() {
    for cmd in [
        "timeout -- 5 kill 4242",
        "timeout -s KILL -- 5 kill 4242",
        "timeout -- 5 pkill -f glimmer-forge",
        "env FOO=1 timeout -- 5 kill 4242",
        "sudo -u root timeout -- 5 kill 4242",
    ] {
        let err = check_engine(cmd)
            .expect_err(&format!("engine kill must be refused: {cmd}"));
        assert!(
            matches!(err, ShellPolicyError::EngineProcessKill(_)),
            "{cmd}: {err:?}"
        );
    }
    // Controls that must stay allowed / refused normally.
    assert!(check_engine("timeout 5 echo hi").is_ok());
    let err = check_engine("timeout 5 kill 4242")
        .expect_err("timeout without -- must refuse");
    assert!(matches!(err, ShellPolicyError::EngineProcessKill(_)));
}

#[test]
fn env_split_string_must_not_hide_engine_kill() {
    for cmd in [
        "env -S \"kill 4242\"",
        "env --split-string \"kill 4242\"",
        "env -S 'pkill -f glimmer-forge'",
    ] {
        let err = check_engine(cmd)
            .expect_err(&format!("env -S payload must be scanned: {cmd}"));
        assert!(
            matches!(err, ShellPolicyError::EngineProcessKill(_)),
            "{cmd}: {err:?}"
        );
    }
    assert!(check_engine("env -S \"echo hi\"").is_ok());
}

#[test]
fn pkill_pattern_is_ere_even_without_full_match() {
    for cmd in [
        "pkill glimmer.*",
        "pkill [g]limmer-forge",
        "pkill ^glimmer-forge$",
        "pkill glimmer-forge|otherproc",
        "pgrep glimmer.*",
        "pgrep [g]limmer-forge",
    ] {
        let err = check_engine(cmd)
            .expect_err(&format!("ERE pattern must be refused without -f: {cmd}"));
        assert!(
            matches!(err, ShellPolicyError::EngineProcessKill(_)),
            "{cmd}: {err:?}"
        );
    }
    // Controls: unrelated ERE stays allowed; -f form already refused.
    assert!(check_engine("pkill other.*").is_ok());
    assert!(check_engine("pkill -f glimmer.*").is_err());
}

#[test]
fn pkill_match_all_ere_patterns_must_not_be_exempted_by_decoy_guard() {
    for cmd in [
        "pkill -f .*",
        "pkill -f .",
        "pkill -f [a-z]+",
        "pkill -f ^.*$",
        "pkill -f (.*)",
        "pgrep -f .*",
    ] {
        let err = check_engine(cmd)
            .expect_err(&format!("match-all -f pattern must be refused: {cmd}"));
        assert!(
            matches!(err, ShellPolicyError::EngineProcessKill(_)),
            "{cmd}: {err:?}"
        );
    }
    // Controls.
    assert!(check_engine("pkill -f otherproc").is_ok());
    assert!(check_engine("pkill -f 18021").is_ok());
}

// ---------------------------------------------------------------------------
// 4. Masked failures through the real CompositeExecutor (foreground bash)
// ---------------------------------------------------------------------------

fn temp_workspace(tag: &str) -> std::path::PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "castor_adv_r2_ws_{tag}_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::SeqCst)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[tokio::test]
async fn masked_failure_search_pipeline_wrapper_hide_must_be_error() {
    let ws = temp_workspace("masksearch");
    let executor = castor::tools::CompositeExecutor::new(&ws, None).expect("executor");
    // First head is a search tool (exempted), second head is a wrapper
    // hiding the failing producer. The `;` masks its exit code.
    let out = executor
        .execute(
            "bash",
            &json!({
                "command": "grep -n x /dev/null; bash -c \"printf '1 failed, 2 passed\\n'\""
            })
            .to_string(),
        )
        .await
        .unwrap();
    assert!(out.is_error, "wrapper-hidden failure must be an error: {out:?}");
    assert!(out.text.contains("masked failure"), "{}", out.text);
    let _ = std::fs::remove_dir_all(&ws);
}

#[tokio::test]
async fn masked_failure_background_ampersand_must_be_error() {
    let ws = temp_workspace("maskbg");
    let executor = castor::tools::CompositeExecutor::new(&ws, None).expect("executor");
    let out = executor
        .execute(
            "bash",
            &json!({
                "command": "printf '1 failed, 2 passed\\n' & echo done"
            })
            .to_string(),
        )
        .await
        .unwrap();
    assert!(out.is_error, "background-masked failure must be an error: {out:?}");
    assert!(out.text.contains("masked failure"), "{}", out.text);
    let _ = std::fs::remove_dir_all(&ws);
}

// ---------------------------------------------------------------------------
// 5. DGI holdout quality (cfg(mcp))
// ---------------------------------------------------------------------------

#[cfg(feature = "mcp")]
mod dgi_hostile {
    use castor::mcp::dgi::HoldoutQuality;

    #[test]
    fn holdout_quality_overflow_must_not_inflate_recall() {
        let q = HoldoutQuality::from_counts(0.0, u64::MAX - 1, 0, 100, u64::MAX);
        assert!(!q.meets_floor(), "overflow-inflated recall {q:?} must not meet the floor");
        let q2 = HoldoutQuality::from_counts(0.0, 1, u64::MAX, 0, 0);
        assert!(q2.precision < 0.5, "overflow-inflated precision {q2:?} must be below 0.5");
    }
}

// ---------------------------------------------------------------------------
// 6. Worker terminal paths: a pre-existing final (cancel tombstone) must
//    not be duplicated by the cancelled-before-start path.
// ---------------------------------------------------------------------------

#[cfg(feature = "mcp")]
mod worker_hostile {
    use super::*;
    use castor::mcp::receipt::Baseline;
    use castor::mcp::worker::{JobSpec, run_job_with_engine};
    use castor::task::registry::TaskRegistry;

    struct ScriptedEngine { responses: Mutex<VecDeque<Completion>> }
    #[async_trait]
    impl ChatEngine for ScriptedEngine {
        async fn chat(&self, _m: &[Message], _t: &[ToolSchema], _s: bool, _e: Option<&str>) -> Result<Completion, EngineError> {
            self.responses.lock().await.pop_front().ok_or_else(|| EngineError::Malformed("no scripted response".into()))
        }
    }

    fn finish_completion(summary: &str) -> Completion {
        Completion {
            content: String::new(),
            reasoning_content: None,
            tool_calls: vec![ToolCall {
                index: 0,
                id: "f1".into(),
                name: "finish".into(),
                arguments: json!({"summary": summary}).to_string(),
            }],
            finish_reason: Some("tool_calls".into()),
            metrics: Metrics {
                ttft_ms: None,
                total_ms: 1.0,
                tokens_per_sec: None,
                prompt_tokens: Some(100),
                cached_tokens: None,
                completion_tokens: Some(50),
                reasoning_tokens: None,
                ..Metrics::default()
            },
        }
    }

    #[tokio::test]
    async fn cancelled_before_start_must_not_duplicate_preexisting_final() {
        let dir = temp_workspace("worker_final");
        let state = StateDir::new(&dir);
        let _ = state.ensure();
        let registry = TaskRegistry::new(&state);
        let task_id = registry
            .create("cancel race with tombstone", dir.to_str().unwrap(), "sess_worker_final")
            .await
            .unwrap();
        registry
            .cancel(&task_id, Some("Cancelled by request.".into()))
            .await
            .unwrap();
        // Simulate the MCP cancel handler's tombstone (append_final_event).
        castor::runner::events::append_final_event(
            &state,
            "sess_worker_final",
            &task_id,
            "cancelled",
            "Cancelled by request",
        );

        let mut config = castor::config::load_isolated_defaults()
            .expect("builtin default config")
            .config;
        config.dgi_enabled = false;
        config.ports.engine = 0;
        config.state_dir = dir.clone();

        let spec = JobSpec {
            task_id: task_id.clone(),
            prompt: "cancel race with tombstone".to_string(),
            cwd: dir.to_str().unwrap().to_string(),
            session_id: "sess_worker_final".to_string(),
            reasoning_effort: None,
            extensions: None,
            skills: None,
            test_command: None,
            timeout_ms: None,
            overrides: Default::default(),
        };
        let engine = ScriptedEngine {
            responses: Mutex::new(VecDeque::from(vec![finish_completion("should never run")])),
        };
        let err = run_job_with_engine(
            &spec,
            &state,
            &config,
            &(Arc::new(engine) as Arc<dyn ChatEngine>),
            None,
            &Baseline::default(),
        )
        .await
        .expect_err("cancelled task must not execute");
        assert!(err.contains("cancelled"), "{err}");

        let count = EventLogger::new(&state, "sess_worker_final")
            .read_all()
            .into_iter()
            .filter(|e| e["type"] == "final")
            .count();
        assert_eq!(
            count, 1,
            "pre-existing final must not be duplicated by cancelled-before-start path"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
