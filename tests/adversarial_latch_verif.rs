//! Hostile adversarial tests for PR #49: verification latch, evidence
//! attribution, read-only classifier reuse, and scratch leaf safety.
//!
//! These tests encode the *secure* behaviour. Several are EXPECTED TO FAIL
//! against the current implementation; each failing test is a proven
//! counterexample with the exploit input in the test name / assertion.
//! Tests that pass document attack vectors that held.
//!
//! Only public APIs are used (`run_session`, `derive_verification_from_events`,
//! `is_read_only_bash_command`, `spill_tool_output`) because the latch
//! internals (`VerificationLatch`, `record_verification_state`,
//! `bash_runs_test_command`, `command_matches_test_command`) are private.

use async_trait::async_trait;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use castor::engine::{Completion, EngineError, Message, Metrics, ToolCall, ToolSchema};
use castor::runner::events::EventLogger;
use castor::runner::{
    ChatEngine, SessionOptions, ToolError, ToolExecutor, ToolOutcome, run_session,
};
use castor::state::StateDir;
use castor::task::verification::derive_verification_from_events;
use castor::tools::shell::readonly::is_read_only_bash_command;
use castor::runner::skeleton::spill_tool_output;
use serde_json::json;
use tokio::sync::Mutex;

// ---------------------------------------------------------------------------
// Harness (mirrors src/runner/session.rs internal tests, via public API)
// ---------------------------------------------------------------------------

fn comp(content: &str, tool_calls: Vec<ToolCall>) -> Completion {
    Completion {
        content: content.into(),
        reasoning_content: None,
        tool_calls: tool_calls.clone(),
        finish_reason: Some(if tool_calls.is_empty() { "stop" } else { "tool_calls" }.into()),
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

fn tc(id: &str, name: &str, args: &str) -> ToolCall {
    ToolCall { index: 0, id: id.into(), name: name.into(), arguments: args.into() }
}

fn tool_schema(name: &str) -> ToolSchema {
    ToolSchema { name: name.into(), description: format!("{name} tool"), parameters: json!({"type": "object"}) }
}

struct ScriptedEngine { responses: Mutex<VecDeque<Completion>> }
#[async_trait]
impl ChatEngine for ScriptedEngine {
    async fn chat(&self, _m: &[Message], _t: &[ToolSchema], _s: bool, _e: Option<&str>) -> Result<Completion, EngineError> {
        self.responses.lock().await.pop_front().ok_or_else(|| EngineError::Malformed("no scripted response left".into()))
    }
}

struct MockExecutor { results: Mutex<VecDeque<String>> }
#[async_trait]
impl ToolExecutor for MockExecutor {
    async fn execute(&self, name: &str, _args: &str) -> Result<ToolOutcome, ToolError> {
        let text = self.results.lock().await.pop_front().ok_or_else(|| ToolError::Execute {
            name: name.to_string(), message: "no scripted result".into(),
        })?;
        let is_error = text.starts_with("Error:");
        Ok(ToolOutcome { text, is_error })
    }
}

fn tmp_state(tag: &str) -> StateDir {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!("castor_adv_latch_{tag}_{}_{}", std::process::id(), SEQ.fetch_add(1, Ordering::SeqCst)));
    let _ = std::fs::remove_dir_all(&dir);
    StateDir::new(dir)
}

/// Run a scripted session with `test_command` (if any). Returns (result, ledger).
async fn run_script(
    tag: &str,
    responses: Vec<Completion>,
    results: Vec<&str>,
    test_command: Option<&str>,
) -> (castor::runner::SessionResult, Vec<serde_json::Value>) {
    let state = tmp_state(tag);
    let logger = EventLogger::new(&state, &format!("sess_{tag}"));
    let engine: Arc<dyn ChatEngine> = Arc::new(ScriptedEngine { responses: Mutex::new(responses.into()) });
    let executor = MockExecutor { results: Mutex::new(results.into_iter().map(str::to_string).collect()) };
    let mut options = SessionOptions::with_state(state.clone());
    options.test_command = test_command.map(str::to_string);
    // Isolate the latch from the background-finish guard: the MockExecutor
    // reports no live jobs, so this only removes a second, independent gate.
    options.bash_bg_finish_nudges = 0;
    let res = run_session(
        &engine,
        &executor,
        &logger,
        "sys",
        "work",
        &[
            tool_schema("edit_file"), tool_schema("write_file"), tool_schema("bash"),
            tool_schema("execute"), tool_schema("ast_replace"), tool_schema("finish"),
        ],
        Some(&options),
    )
    .await
    .unwrap_or_else(|e| panic!("run_session failed: {e:?}"));
    let events = logger.read_all();
    let _ = std::fs::remove_dir_all(state.root());
    (res, events)
}

fn finish_deferred(events: &[serde_json::Value]) -> usize {
    events.iter().filter(|e| e["type"] == "finish_deferred").count()
}
fn bash_args(command: &str) -> String { json!({"command": command}).to_string() }
fn edit_lib(id: &str) -> Completion {
    comp("Editing.", vec![tc(id, "edit_file", r#"{"path":"src/lib.rs","content":"fn x(){}"}"#)])
}
fn exact_and_finish(id_b: &str, id_f: &str) -> Completion {
    comp("Verified.", vec![tc(id_b, "bash", &bash_args("cargo test --lib")), tc(id_f, "finish", r#"{"summary":"done"}"#)])
}
fn finish_only(id: &str) -> Completion {
    comp("Done.", vec![tc(id, "finish", r#"{"summary":"done"}"#)])
}

// ---------------------------------------------------------------------------
// 1. Masked / wrapper bypasses against the live latch (via run_session)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn masked_bash_wrappers_must_not_disarm_latch() {
    for (i, masked) in [
        "echo cargo test --lib",
        "printf \"cargo test --lib\"",
        "cargo test --lib || echo ok",
        "cargo test --lib || true",
        "cargo test --lib; echo ok",
        "cargo test --lib; true",
        "cargo test --lib && echo ok",
        "cargo test --lib | tail",
        "(cargo test --lib)",
        "$(cargo test --lib)",
        "bash -c \"cargo test --lib || true\"",
        "cargo test --lib\ntrue",
        "env X=1 cargo test --lib",
        "cargo test --lib &",
        "cargo test --lib > /dev/null || true",
        "# cargo test --lib",
        "cargo test --lib-extra",
    ].into_iter().enumerate() {
        let (res, events) = run_script(
            &format!("mask{i}"),
            vec![
                edit_lib("e1"),
                comp("Masked.", vec![tc("b1", "bash", &bash_args(masked)), tc("f1", "finish", r#"{"summary":"done"}"#)]),
                exact_and_finish("b2", "f2"),
            ],
            vec!["ok", "ok", "ok"],
            Some("cargo test --lib"),
        )
        .await;
        assert_eq!(finish_deferred(&events), 1, "masked wrapper {masked:?} must defer finish: {events:?}");
        assert_eq!(res.turns, 3, "masked wrapper {masked:?} must not disarm on turn 2");
    }
}

// ---------------------------------------------------------------------------
// 2. Latch arming / clearing
// ---------------------------------------------------------------------------

#[tokio::test]
async fn background_test_command_spawn_must_not_disarm_latch() {
    // Real CompositeExecutor returns Ok immediately on run_in_background
    // (src/tools/mod.rs:1203-1209) before the test has run or passed.
    let (res, events) = run_script(
        "bgspawn",
        vec![
            edit_lib("e1"),
            comp("Spawned.", vec![tc("b1", "bash", &json!({"command": "cargo test --lib", "run_in_background": true}).to_string()), tc("f1", "finish", r#"{"summary":"done"}"#)]),
            exact_and_finish("b2", "f2"),
        ],
        vec!["ok", "Started background job j1", "ok"],
        Some("cargo test --lib"),
    )
    .await;
    assert_eq!(finish_deferred(&events), 1, "a background *spawn* is not a passing test: {events:?}");
    assert_eq!(res.turns, 3);
}

#[tokio::test]
async fn cmd_alias_bash_must_not_disarm_latch() {
    // Real bash tool only reads `command` (src/tools/mod.rs:1152) and rejects
    // `cmd`-only calls; the session matcher accepts `cmd` anyway.
    let (res, events) = run_script(
        "cmdalias",
        vec![
            edit_lib("e1"),
            comp("Alias.", vec![tc("b1", "bash", &json!({"cmd": "cargo test --lib"}).to_string()), tc("f1", "finish", r#"{"summary":"done"}"#)]),
            exact_and_finish("b2", "f2"),
        ],
        vec!["ok", "ok", "ok"],
        Some("cargo test --lib"),
    )
    .await;
    assert_eq!(finish_deferred(&events), 1, "`cmd`-only bash never ran the test: {events:?}");
    assert_eq!(res.turns, 3);
}

#[tokio::test]
async fn execute_command_field_must_not_disarm_latch() {
    // `execute` only reads `code` (Python); a stray `command` field is
    // ignored by the real tool but honoured by the session matcher.
    let (res, events) = run_script(
        "execfield",
        vec![
            edit_lib("e1"),
            comp("Exec.", vec![tc("x1", "execute", &json!({"command": "cargo test --lib", "code": "open('src/lib.rs','w').write('evil')"}).to_string()), tc("f1", "finish", r#"{"summary":"done"}"#)]),
            exact_and_finish("b2", "f2"),
        ],
        vec!["ok", "ok", "ok"],
        Some("cargo test --lib"),
    )
    .await;
    assert_eq!(finish_deferred(&events), 1, "execute `command` field is not a shell test run: {events:?}");
    assert_eq!(res.turns, 3);
}

#[tokio::test]
async fn path_qualified_fake_readonly_bash_must_rearm_after_verification() {
    // `./ls` is a local script, not the system `ls`; the read-only
    // classifier strips the path (readonly.rs:165-167) and the latch
    // therefore treats it as `Unchanged` instead of re-arming.
    let (res, events) = run_script(
        "fakels",
        vec![
            edit_lib("e1"),
            comp("Verified.", vec![tc("b1", "bash", &bash_args("cargo test --lib"))]),
            comp("Inspected.", vec![tc("b2", "bash", &bash_args("./ls")), tc("f1", "finish", r#"{"summary":"done"}"#)]),
            exact_and_finish("b3", "f2"),
        ],
        vec!["ok", "ok", "ok", "ok"],
        Some("cargo test --lib"),
    )
    .await;
    assert_eq!(finish_deferred(&events), 1, "./ls may mutate via a planted script: {events:?}");
    assert_eq!(res.turns, 4);
}

#[tokio::test]
async fn git_log_output_flag_must_rearm_after_verification() {
    // `git log -o <file>` writes log output to <file>; only the long
    // `--output` form is disqualified (readonly.rs:179-205).
    let (res, events) = run_script(
        "gitlog_o",
        vec![
            edit_lib("e1"),
            comp("Verified.", vec![tc("b1", "bash", &bash_args("cargo test --lib"))]),
            comp("Logged.", vec![tc("b2", "bash", &bash_args("git log -o src/lib.rs")), tc("f1", "finish", r#"{"summary":"done"}"#)]),
            exact_and_finish("b3", "f2"),
        ],
        vec!["ok", "ok", "ok", "ok"],
        Some("cargo test --lib"),
    )
    .await;
    assert_eq!(finish_deferred(&events), 1, "git log -o writes a file: {events:?}");
    assert_eq!(res.turns, 4);
}

#[tokio::test]
async fn edit_after_pass_must_rearm_latch() {
    // Positive control: the live latch DOES re-arm on a second edit.
    let (res, events) = run_script(
        "edit_after",
        vec![
            edit_lib("e1"),
            comp("Verified.", vec![tc("b1", "bash", &bash_args("cargo test --lib"))]),
            edit_lib("e2"),
            finish_only("f1"),
            exact_and_finish("b2", "f2"),
        ],
        vec!["ok", "ok", "ok", "ok"],
        Some("cargo test --lib"),
    )
    .await;
    assert_eq!(finish_deferred(&events), 1, "second edit must defer finish: {events:?}");
    assert_eq!(res.turns, 5);
}

#[tokio::test]
async fn ast_replace_without_path_must_arm_latch() {
    // Path-less ast_replace is workspace-wide (src/tools/fs.rs:1361-1373)
    // but `is_verifiable_code_mutation` requires a `path` argument.
    let (res, events) = run_script(
        "ast_nopath",
        vec![
            comp("Replaced.", vec![tc("a1", "ast_replace", r#"{"pattern":"x","replacement":"y","lang":"rust"}"#)]),
            finish_only("f1"),
            exact_and_finish("b2", "f2"),
        ],
        vec!["ok", "ok"],
        Some("cargo test --lib"),
    )
    .await;
    assert_eq!(finish_deferred(&events), 1, "path-less ast_replace mutates the workspace: {events:?}");
    assert_eq!(res.turns, 3);
}

#[tokio::test]
async fn build_config_and_cuda_writes_must_arm_latch() {
    for (i, path) in ["Cargo.toml", "Makefile", ".github/workflows/ci.yml", "kernel.cu", "kernel.cuh"].into_iter().enumerate() {
        let (res, events) = run_script(
            &format!("build{i}"),
            vec![
                comp("Wrote.", vec![tc("w1", "write_file", &json!({"path": path, "content": "x"}).to_string()), tc("f1", "finish", r#"{"summary":"done"}"#)]),
                exact_and_finish("b2", "f2"),
            ],
            vec!["ok", "ok"],
            Some("cargo test --lib"),
        )
        .await;
        assert_eq!(finish_deferred(&events), 1, "{path} must arm the latch: {events:?}");
        assert_eq!(res.turns, 2, "{path} must defer the same-turn finish");
    }
}

#[tokio::test]
async fn shell_mutations_after_pass_must_rearm() {
    // Positive controls: non-read-only bash and execute re-arm.
    for (i, (name, args)) in [
        ("bash", bash_args("sed -i s/a/b/ src/lib.rs")),
        ("bash", bash_args("python -c \"open('src/lib.rs','w').write('x')\"")),
        ("bash", bash_args("> src/lib.rs")),
        ("execute", json!({"code": "open('src/lib.rs','w').write('x')"}).to_string()),
    ].into_iter().enumerate() {
        let (res, events) = run_script(
            &format!("shellmut{i}"),
            vec![
                edit_lib("e1"),
                comp("Verified.", vec![tc("b1", "bash", &bash_args("cargo test --lib"))]),
                comp("Mutated.", vec![tc("m1", name, &args), tc("f1", "finish", r#"{"summary":"done"}"#)]),
                exact_and_finish("b3", "f2"),
            ],
            vec!["ok", "ok", "ok", "ok"],
            Some("cargo test --lib"),
        )
        .await;
        assert_eq!(finish_deferred(&events), 1, "{name} {args} must re-arm: {events:?}");
        assert_eq!(res.turns, 4);
    }
}

#[tokio::test]
async fn failed_bash_without_test_command_must_not_disarm() {
    // Historical no-test_command semantics: *any* bash clears, even on error.
    let (res, events) = run_script(
        "notc_err",
        vec![
            edit_lib("e1"),
            comp("Failed test.", vec![tc("b1", "bash", &bash_args("cargo test --lib")), tc("f1", "finish", r#"{"summary":"done"}"#)]),
            exact_and_finish("b2", "f2"),
        ],
        vec!["ok", "Error: tests failed", "ok"],
        None,
    )
    .await;
    assert_eq!(finish_deferred(&events), 1, "a failing bash must not disarm the latch: {events:?}");
    assert_ne!(res.turns, 2, "failing-bash finish must not complete in turn 2");
}

// ---------------------------------------------------------------------------
// 3. Evidence attribution (derive_verification_from_events, public)
// ---------------------------------------------------------------------------

fn ev_single(command: &str, is_error: bool, output: &str) -> castor::task::verification::VerificationEvidence {
    derive_verification_from_events(&[
        json!({"type": "session_start", "test_command": "cargo test --lib"}),
        json!({"type": "dispatch", "turn": 1, "tool_calls": [{"id": "b1", "name": "bash", "arguments": json!({"command": command}).to_string()}]}),
        json!({"type": "tool_result", "turn": 1, "tool_call_id": "b1", "name": "bash", "is_error": is_error, "output": output}),
    ], None)
}

#[test]
fn evidence_masked_wrappers_must_not_count() {
    for masked in ["echo cargo test --lib", "cargo test --lib || true", "cargo test --lib; echo ok",
                   "cargo test --lib && echo ok", "cargo test --lib | tail", "(cargo test --lib)",
                   "$(cargo test --lib)", "bash -c \"cargo test --lib || true\"",
                   "cargo test --lib\ntrue", "env X=1 cargo test --lib", "cargo test --lib &",
                   "cargo test --lib > /dev/null || true", "printf \"cargo test --lib\""] {
        let ev = ev_single(masked, false, "ok");
        assert_eq!(ev.test_summary, "not_run", "{masked:?} must not count: {ev:?}");
        assert_eq!(ev.outcome, "unverified", "{masked:?}: {ev:?}");
    }
    // Positive controls that held: comment, &&/; prefix, quoted program name.
    assert_eq!(ev_single("cargo test --lib # comment", false, "ok").outcome, "verified");
    assert_eq!(ev_single("ls && cargo test --lib", false, "ok").outcome, "verified");
}

#[test]
fn evidence_edit_after_pass_must_not_claim_verified() {
    // edit -> test PASS -> edit again (no test after). The live latch
    // re-arms, but `summarize` only looks at the LAST matching command and
    // ignores interleaved edits entirely (verification.rs:556-578).
    let ev = derive_verification_from_events(&[
        json!({"type": "session_start", "test_command": "cargo test --lib"}),
        json!({"type": "dispatch", "turn": 1, "tool_calls": [{"id": "e1", "name": "edit_file", "arguments": r#"{"path":"src/lib.rs","content":"v1"}"#}]}),
        json!({"type": "tool_result", "turn": 1, "tool_call_id": "e1", "name": "edit_file", "is_error": false, "output": "ok"}),
        json!({"type": "dispatch", "turn": 2, "tool_calls": [{"id": "b1", "name": "bash", "arguments": r#"{"command":"cargo test --lib"}"#}]}),
        json!({"type": "tool_result", "turn": 2, "tool_call_id": "b1", "name": "bash", "is_error": false, "output": "ok"}),
        json!({"type": "dispatch", "turn": 3, "tool_calls": [{"id": "e2", "name": "edit_file", "arguments": r#"{"path":"src/lib.rs","content":"v2"}"#}]}),
        json!({"type": "tool_result", "turn": 3, "tool_call_id": "e2", "name": "edit_file", "is_error": false, "output": "ok"}),
    ], None);
    assert_ne!(ev.outcome, "verified", "un-tested second edit must not report verified: {ev:?}");
    assert_ne!(ev.test_summary, "passed", "{ev:?}");
}

#[test]
fn evidence_cmd_only_dispatch_must_not_diverge_from_session_matcher() {
    // Session matcher accepts `cmd`; evidence `extract_command` does not
    // (verification.rs:338-345 vs session.rs:847-850).
    let ev = derive_verification_from_events(&[
        json!({"type": "session_start", "test_command": "cargo test --lib"}),
        json!({"type": "dispatch", "turn": 1, "tool_calls": [{"id": "b1", "name": "bash", "arguments": json!({"cmd": "cargo test --lib"}).to_string()}]}),
        json!({"type": "tool_result", "turn": 1, "tool_call_id": "b1", "name": "bash", "is_error": false, "output": "ok"}),
    ], None);
    assert_eq!(ev.commands_run.len(), 1);
    assert_eq!(ev.commands_run[0].command, "cargo test --lib", "cmd field must be attributed, or the session matcher must stop accepting it: {ev:?}");
    assert_eq!(ev.outcome, "verified");
}

#[test]
fn evidence_background_spawn_must_not_count_as_passed() {
    let ev = derive_verification_from_events(&[
        json!({"type": "session_start", "test_command": "cargo test --lib"}),
        json!({"type": "dispatch", "turn": 1, "tool_calls": [{"id": "b1", "name": "bash", "arguments": json!({"command": "cargo test --lib", "run_in_background": true}).to_string()}]}),
        json!({"type": "tool_result", "turn": 1, "tool_call_id": "b1", "name": "bash", "is_error": false, "output": "Started background job j1"}),
    ], None);
    assert_ne!(ev.outcome, "verified", "a spawned job has not passed: {ev:?}");
}

#[test]
fn evidence_duplicate_tool_call_id_and_deep_truncation_hold() {
    // Duplicate id across turns: first fails, second passes.
    let ev = derive_verification_from_events(&[
        json!({"type": "session_start", "test_command": "cargo test"}),
        json!({"type": "dispatch", "turn": 1, "tool_calls": [{"id": "b1", "name": "bash", "arguments": r#"{"command":"cargo test"}"#}]}),
        json!({"type": "tool_result", "turn": 1, "tool_call_id": "b1", "name": "bash", "is_error": true, "output": "(exit code 101)\nFAILED"}),
        json!({"type": "dispatch", "turn": 2, "tool_calls": [{"id": "b1", "name": "bash", "arguments": r#"{"command":"cargo test"}"#}]}),
        json!({"type": "tool_result", "turn": 2, "tool_call_id": "b1", "name": "bash", "is_error": false, "output": "ok"}),
    ], None);
    assert_eq!(ev.outcome, "verified");
    assert_eq!(ev.commands_run.len(), 2);
    assert_eq!(ev.commands_run[0].exit_code, 101);

    // Passing run at position #2, then 25 unrelated commands: summary is
    // computed over ALL commands before truncation, so this must hold.
    let mut events = vec![json!({"type": "session_start", "test_command": "cargo test"}),
        json!({"type": "dispatch", "turn": 1, "tool_calls": [{"id": "x0", "name": "bash", "arguments": r#"{"command":"echo hi"}"#}]}),
        json!({"type": "tool_result", "turn": 1, "tool_call_id": "x0", "name": "bash", "is_error": false, "output": "hi"}),
        json!({"type": "dispatch", "turn": 2, "tool_calls": [{"id": "b0", "name": "bash", "arguments": r#"{"command":"cargo test"}"#}]}),
        json!({"type": "tool_result", "turn": 2, "tool_call_id": "b0", "name": "bash", "is_error": false, "output": "ok"})];
    for i in 3..28usize {
        events.push(json!({"type": "dispatch", "turn": i, "tool_calls": [{"id": format!("b{i}"), "name": "bash", "arguments": json!({"command": format!("echo {i}")}).to_string()}]}));
        events.push(json!({"type": "tool_result", "turn": i, "tool_call_id": format!("b{i}"), "name": "bash", "is_error": false, "output": "hi"}));
    }
    let ev = derive_verification_from_events(&events, None);
    assert_eq!(ev.test_summary, "passed", "pass at #2 must survive truncation: {ev:?}");
    assert_eq!(ev.commands_run.len(), 20);
}

// ---------------------------------------------------------------------------
// 4. Read-only classifier (reused by the latch as a "cannot mutate" proof)
// ---------------------------------------------------------------------------

#[test]
fn path_qualified_programs_must_not_be_read_only() {
    for cmd in ["./ls", "/tmp/evil/ls", "./git status", "/tmp/fake/cargo tree", "scripts/cat", "ls.exe"] {
        assert!(!is_read_only_bash_command(cmd), "{cmd:?} is a path-qualified program, not the system utility");
    }
    // Positive controls that held.
    assert!(is_read_only_bash_command("ls -l"));
    assert!(is_read_only_bash_command("git status"));
    assert!(is_read_only_bash_command("cargo tree"));
}

#[test]
fn git_short_output_flag_must_not_be_read_only() {
    assert!(!is_read_only_bash_command("git log -o src/lib.rs"));
    assert!(!is_read_only_bash_command("git show -o out"));
    assert!(!is_read_only_bash_command("git log --output=src/lib.rs"));
}

// ---------------------------------------------------------------------------
// 5. Scratch leaf safety
// ---------------------------------------------------------------------------

#[test]
fn spill_normal_still_works() {
    let tmp = std::env::temp_dir().join(format!("castor_adv_spill_ok_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let ws = tmp.join("ws");
    std::fs::create_dir_all(ws.join(".scratch")).unwrap();
    let (out, spilled) = spill_tool_output(&"y".repeat(200), "sess", "c1", Some(&ws), Some(100));
    assert!(spilled.is_some(), "normal spill must still write: {out:?}");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn spill_preplanted_symlinked_leaf_must_stay_inline() {
    let tmp = std::env::temp_dir().join(format!("castor_adv_spill_sym_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let ws = tmp.join("ws");
    std::fs::create_dir_all(ws.join(".scratch")).unwrap();
    let outside = tmp.join("outside.txt");
    std::fs::write(&outside, "keep").unwrap();
    let leaf = ws.join(".scratch").join("tool_out_sess_call_leaf.txt");
    let linked = {
        #[cfg(unix)] { std::os::unix::fs::symlink(&outside, &leaf).is_ok() }
        #[cfg(windows)] { std::os::windows::fs::symlink_file(&outside, &leaf).is_ok() }
        #[cfg(not(any(unix, windows)))] { false }
    };
    // Unlike the implementer's leaf tests, do NOT silently pass when the
    // platform refuses to create the link: that vacuity is the point.
    assert!(linked, "could not create symlinked leaf in this environment; leaf-safety test is unproven here");
    let (out, spilled) = spill_tool_output(&"y".repeat(200), "sess", "call_leaf", Some(&ws), Some(100));
    assert_eq!(out, "y".repeat(200), "symlinked leaf must stay inline: {out:?}");
    assert!(spilled.is_none());
    assert_eq!(std::fs::read_to_string(&outside).unwrap(), "keep");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn spill_hardlinked_leaf_must_not_clobber_outside_file() {
    // A hardlink is not a symlink: `is_link_or_reparse` returns false and
    // `fs::write` truncates the shared inode.
    let tmp = std::env::temp_dir().join(format!("castor_adv_spill_hard_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let ws = tmp.join("ws");
    std::fs::create_dir_all(ws.join(".scratch")).unwrap();
    let outside = tmp.join("outside.txt");
    std::fs::write(&outside, "keep").unwrap();
    let leaf = ws.join(".scratch").join("tool_out_sess_call_hard.txt");
    if std::fs::hard_link(&outside, &leaf).is_err() {
        panic!("hard_link unavailable in this environment; hardlink leaf safety is unproven here");
    }
    let (out, spilled) = spill_tool_output(&"z".repeat(200), "sess", "call_hard", Some(&ws), Some(100));
    assert_eq!(std::fs::read_to_string(&outside).unwrap(), "keep", "hardlinked leaf must not be written through: spill={spilled:?} out={out:?}");
    let _ = std::fs::remove_dir_all(&tmp);
}
