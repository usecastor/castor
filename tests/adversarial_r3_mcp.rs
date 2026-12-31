//! Hostile Round-3 adversarial tests (MCP / DGI / semaphore).
//! Each test encodes secure behaviour suspected of being violated;
//! a failing test is a proven counterexample. No production code edited.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::json;
use tokio::sync::Mutex;

use castor::engine::{Completion, EngineError, Message, Metrics, ToolCall, ToolSchema};
use castor::runner::events::EventLogger;
use castor::runner::ChatEngine;
use castor::state::StateDir;
use castor::task::registry::{TaskRegistry, TaskStatus};
use castor::task::semaphore::{TaskGate, read_aimd, reset_aimd};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn tmp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "castor_adv_r3mcp_{tag}_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::SeqCst)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn tmp_state(tag: &str) -> (StateDir, PathBuf) {
    let dir = tmp_dir(tag);
    let state = StateDir::new(dir.clone());
    state.ensure().unwrap();
    (state, dir)
}

fn slot_files(state: &StateDir) -> usize {
    std::fs::read_dir(state.task_slots()).map(|rd| rd.flatten().count()).unwrap_or(0)
}

fn count_finals_for(state: &StateDir, session: &str, task_id: &str) -> usize {
    EventLogger::new(state, session)
        .read_all()
        .into_iter()
        .filter(|e| e.get("type").and_then(|t| t.as_str()) == Some("final"))
        .filter(|e| e.get("taskId").and_then(|t| t.as_str()) == Some(task_id))
        .count()
}

// ---------------------------------------------------------------------------
// 1. Gate: pre-terminal task must never claim a free slot
// ---------------------------------------------------------------------------

#[tokio::test]
async fn gate_must_not_claim_for_already_cancelled_task_with_free_slot() {
    let (state, dir) = tmp_state("gate_cancelled");
    reset_aimd(&state, 1);
    let registry = TaskRegistry::new(&state);
    let task_id = registry
        .create("cancelled before acquire", dir.to_str().unwrap(), "sess_gate_cancel")
        .await
        .unwrap();
    registry
        .cancel(&task_id, Some("Cancelled by request.".into()))
        .await
        .unwrap();

    let gate = TaskGate::with_poll_interval_live_aimd(&state, 1, 25);
    let res = gate.acquire(&task_id).await;
    assert!(
        res.is_err(),
        "already-cancelled task must get GateError::TaskTerminal, got Ok guard: {res:?}"
    );
    assert_eq!(slot_files(&state), 0, "cancelled acquire must not leave a slot file");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn gate_must_not_claim_for_already_failed_task_with_free_slot() {
    let (state, dir) = tmp_state("gate_failed");
    reset_aimd(&state, 1);
    let registry = TaskRegistry::new(&state);
    let task_id = registry
        .create("failed before acquire", dir.to_str().unwrap(), "sess_gate_failed")
        .await
        .unwrap();
    registry
        .transition(&task_id, TaskStatus::Failed, Some("pre-failed".into()))
        .await
        .unwrap();

    let gate = TaskGate::with_poll_interval_live_aimd(&state, 1, 25);
    let res = gate.acquire(&task_id).await;
    assert!(res.is_err(), "already-failed (terminal) task must abort, got {res:?}");
    assert_eq!(slot_files(&state), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 2. Gate: shrinking cwnd below active count must pause admission
// ---------------------------------------------------------------------------

#[tokio::test]
async fn shrink_below_active_must_not_admit_while_active_exceeds_cwnd() {
    let (state, dir) = tmp_state("shrink");
    reset_aimd(&state, 4);
    let gate = TaskGate::with_poll_interval_live_aimd(&state, 4, 25);
    let h0 = gate.acquire("h0").await.unwrap();
    let h1 = gate.acquire("h1").await.unwrap();
    let h2 = gate.acquire("h2").await.unwrap();
    let h3 = gate.acquire("h3").await.unwrap();
    assert_eq!(slot_files(&state), 4);

    // KV pressure shrinks the window to 1 while 4 holders are active.
    reset_aimd(&state, 1);
    assert_eq!(read_aimd(&state, 1).cwnd, 1);

    let queued_gate = gate.clone();
    let mut queued = tokio::spawn(async move { queued_gate.acquire("queued").await });
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    assert!(!queued.is_finished(), "queued must wait while all slots held");

    // Only slot 0 frees: 3 holders still active (> cwnd 1), so the waiter
    // must NOT be admitted yet.
    h0.release();
    let admitted = tokio::time::timeout(std::time::Duration::from_millis(300), &mut queued)
        .await
        .is_ok();
    assert!(
        !admitted,
        "waiter admitted while active count (3) still exceeds shrunk cwnd (1)"
    );
    // Cleanup: release remaining holders, queued should now be able to proceed.
    drop(h1);
    drop(h2);
    drop(h3);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), &mut queued).await;
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 3. Gate: separate gate instances (as acquire_slot creates per worker)
//    must not let a latecomer barge past an earlier queued worker, and a
//    release must wake the earlier waiter, not only poll-interval rescue it.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn separate_gate_instances_must_not_barge_past_earlier_waiter() {
    let (state, dir) = tmp_state("barge");
    reset_aimd(&state, 1);
    let holder_gate = TaskGate::with_poll_interval_live_aimd(&state, 1, 10_000);
    let holder = holder_gate.acquire("holder").await.unwrap();

    let gate_a = TaskGate::with_poll_interval_live_aimd(&state, 1, 10_000);
    let mut a = tokio::spawn(async move { gate_a.acquire("queued_a").await });
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    assert!(!a.is_finished(), "A must be queued behind holder");

    holder.release();

    // A latecomer on its own fresh gate (exactly what acquire_slot builds).
    let gate_c = TaskGate::with_poll_interval_live_aimd(&state, 1, 10_000);
    let c = tokio::spawn(async move { gate_c.acquire("latecomer_c").await });
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    // Secure FIFO: A (earlier) wins the freed slot on release-wake; C waits.
    let a_result = tokio::time::timeout(std::time::Duration::from_secs(1), &mut a).await;
    assert!(
        a_result.is_ok(),
        "earlier waiter A was not woken/admitted on holder release (poll=10s); \
         latecomer C barged ahead: a={:?} c_finished={}",
        a.is_finished(),
        c.is_finished()
    );
    let guard_a = a_result.unwrap().expect("A join").expect("A acquire");
    assert_eq!(guard_a.task_id(), "queued_a");
    assert!(!c.is_finished(), "latecomer C must queue behind A");
    drop(guard_a);
    c.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 4. Gate: live raise via reset_aimd wakes a queued waiter (control)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn live_raise_wakes_queued_waiter_when_waiting() {
    let (state, dir) = tmp_state("raise");
    reset_aimd(&state, 1);
    let gate = TaskGate::with_poll_interval_live_aimd(&state, 1, 10_000);
    let holder = gate.acquire("holder").await.unwrap();
    let queued_gate = gate.clone();
    let queued = tokio::spawn(async move { queued_gate.acquire("queued").await });
    tokio::time::sleep(std::time::Duration::from_millis(120)).await;
    assert!(!queued.is_finished());
    reset_aimd(&state, 2);
    castor::task::semaphore::wake_queued_slots();
    let guard = tokio::time::timeout(std::time::Duration::from_secs(2), queued)
        .await
        .expect("queued must wake on raise")
        .expect("join")
        .expect("acquire");
    assert_ne!(guard.index(), holder.index());
    drop(guard);
    drop(holder);
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 5. effective_slots / stale aimd.json: a gate built with the cap-clamped
//    snapshot (as acquire_slot passes) must not admit above that cap merely
//    because a stale aimd.json from an earlier higher cap is still on disk.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stale_aimd_file_must_not_exceed_cap_snapshot_for_new_gate() {
    let (state, dir) = tmp_state("stale_aimd");
    // Earlier higher cap persisted.
    reset_aimd(&state, 4);
    assert_eq!(read_aimd(&state, 4).cwnd, 4);
    // Cap has since dropped to 1 (config/profile change, no reset_aimd);
    // acquire_slot clamps its snapshot via read_aimd(state, 1) -> 1, and
    // builds the live gate with initial_slots = 1.
    assert_eq!(read_aimd(&state, 1).cwnd, 1);
    let gate = TaskGate::with_poll_interval_live_aimd(&state, 1, 25);
    let _g0 = gate.acquire("t0").await.unwrap();
    let gate2 = gate.clone();
    let mut second = tokio::spawn(async move { gate2.acquire("t1").await });
    let admitted = tokio::time::timeout(std::time::Duration::from_millis(400), &mut second)
        .await
        .is_ok();
    assert!(
        !admitted,
        "gate admitted a second holder above the cap snapshot (1) solely because a stale aimd.json still says max_cap=4"
    );
    second.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 6. DGI holdout floor boundaries (u128 cross-multiplication)
// ---------------------------------------------------------------------------

#[test]
fn dgi_recall_boundary_exact() {
    use castor::mcp::dgi::HoldoutQuality;
    // recall == 0.50 exactly passes; just below fails.
    assert!(HoldoutQuality::from_counts(0.0, 1, 0, 10, 1).meets_floor(), "tp=1 fn=1 recall=0.5 must pass");
    assert!(!HoldoutQuality::from_counts(0.0, 49, 0, 10, 51).meets_floor(), "tp=49 fn=51 recall<0.5 must fail");
    assert!(HoldoutQuality::from_counts(0.0, 50, 0, 10, 50).meets_floor());
    assert!(!HoldoutQuality::from_counts(0.0, 1, 0, 10, 2).meets_floor());
}

#[test]
fn dgi_false_reject_boundary_exact() {
    use castor::mcp::dgi::HoldoutQuality;
    assert!(HoldoutQuality::from_counts(0.0, 10, 1, 19, 0).meets_floor(), "fp=1 tn=19 rate=0.05 must pass");
    assert!(!HoldoutQuality::from_counts(0.0, 10, 6, 94, 0).meets_floor(), "fp=6 tn=94 rate=0.06 must fail");
    assert!(HoldoutQuality::from_counts(0.0, 10, 2, 38, 0).meets_floor(), "fp=2 tn=38 rate=0.05 must pass");
    assert!(!HoldoutQuality::from_counts(0.0, 10, 2, 37, 0).meets_floor(), "fp=2 tn=37 rate>0.05 must fail");
}

#[test]
fn dgi_u64_max_recall_rounding_trap() {
    use castor::mcp::dgi::HoldoutQuality;
    // Exact recall = (2^63-1)/(2^64-1) = 0.5 - eps, f64 rounds to 0.5.
    let q = HoldoutQuality::from_counts(0.0, u64::MAX / 2, 0, 10, u64::MAX / 2 + 1);
    assert_eq!(q.recall, 0.5, "f64 recall rounds to boundary: {q:?}");
    assert!(!q.meets_floor(), "exact recall below 0.5 must fail despite f64==0.5: {q:?}");
}

#[test]
fn dgi_u64_max_false_reject_rounding_trap() {
    use castor::mcp::dgi::HoldoutQuality;
    // 20*fp = fp+tn+1 exactly: rate = 0.05 + eps, f64 rounds to 0.05.
    let fp: u64 = u64::MAX / 20;
    let tn: u64 = 19 * fp - 1;
    let q = HoldoutQuality::from_counts(0.0, 10, fp, tn, 0);
    assert_eq!(q.false_reject_rate, 0.05, "f64 rate rounds to boundary: {q:?}");
    assert!(!q.meets_floor(), "exact false_reject > 0.05 must fail despite f64==0.05: {q:?}");
}

#[test]
fn dgi_nan_selected_margin_must_not_bypass_margin_match() {
    use castor::mcp::dgi::holdout_quality_at_selected_margin;
    let record = json!({
        "confusion": {
            "holdout": {
                "at_selected_margin": {
                    "split": "holdout",
                    "margin": 0.5,
                    "tp": 10, "fp": 0, "tn": 10, "fn": 0,
                    "precision": 1.0, "recall": 1.0, "f1": 1.0, "false_reject_rate": 0.0
                }
            }
        }
    });
    // Control: finite mismatch must be an error.
    assert!(holdout_quality_at_selected_margin(&record, 0.6).is_err(), "finite margin mismatch must fail");
    // Control: matching margin succeeds.
    assert!(holdout_quality_at_selected_margin(&record, 0.5).is_ok());
    // Attack: NaN selected_margin makes the diff check NaN (not > tol).
    assert!(
        holdout_quality_at_selected_margin(&record, f64::NAN).is_err(),
        "NaN selected_margin must not bypass the margin match"
    );
    assert!(
        holdout_quality_at_selected_margin(&record, f64::INFINITY).is_err(),
        "Inf selected_margin must not bypass the margin match"
    );
}

// ---------------------------------------------------------------------------
// 7. Worker: pre-Failed task must not be resurrected / re-executed
// ---------------------------------------------------------------------------

struct ScriptedEngine {
    responses: Mutex<VecDeque<Completion>>,
}
#[async_trait]
impl ChatEngine for ScriptedEngine {
    async fn chat(
        &self,
        _m: &[Message],
        _t: &[ToolSchema],
        _s: bool,
        _e: Option<&str>,
    ) -> Result<Completion, EngineError> {
        self.responses
            .lock()
            .await
            .pop_front()
            .ok_or_else(|| EngineError::Malformed("no scripted response".into()))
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

fn hermetic_config(dir: &std::path::Path) -> castor::config::Config {
    let mut config = castor::config::load_isolated_defaults()
        .expect("builtin default config")
        .config;
    config.dgi_enabled = false;
    config.ports.engine = 0;
    config.state_dir = dir.to_path_buf();
    config
}

#[tokio::test]
async fn pre_failed_task_must_not_be_resurrected_by_worker() {
    let (state, dir) = tmp_state("prefailed_worker");
    let registry = TaskRegistry::new(&state);
    let task_id = registry
        .create("pre-failed worker race", dir.to_str().unwrap(), "sess_prefailed")
        .await
        .unwrap();
    registry
        .transition(&task_id, TaskStatus::Failed, Some("pre-failed".into()))
        .await
        .unwrap();
    castor::runner::events::append_final_event(
        &state,
        "sess_prefailed",
        &task_id,
        "failed",
        "pre-failed",
    );
    assert_eq!(count_finals_for(&state, "sess_prefailed", &task_id), 1);

    let spec = castor::mcp::worker::JobSpec {
        task_id: task_id.clone(),
        prompt: "pre-failed worker race".into(),
        cwd: dir.to_str().unwrap().to_string(),
        session_id: "sess_prefailed".into(),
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
    let config = hermetic_config(&dir);
    let result = castor::mcp::worker::run_job_with_engine(
        &spec,
        &state,
        &config,
        &(Arc::new(engine) as Arc<dyn ChatEngine>),
        None,
        &castor::mcp::receipt::Baseline::default(),
    )
    .await;
    let rec = registry.get(&task_id).await.unwrap();
    let finals = count_finals_for(&state, "sess_prefailed", &task_id);
    assert!(
        result.is_err() && rec.status == TaskStatus::Failed && finals == 1,
        "terminal Failed must not execute/resurrect/duplicate final: result={result:?} status={:?} finals={finals}",
        rec.status
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn cancelled_task_with_buried_tombstone_final_must_not_duplicate_via_worker() {
    // Control: worker's ledger_has_final_for_task scans ANY line, so a
    // tombstone final buried under a later event must suppress a duplicate.
    let (state, dir) = tmp_state("buried_worker");
    let registry = TaskRegistry::new(&state);
    let task_id = registry
        .create("cancelled with buried tombstone", dir.to_str().unwrap(), "sess_buried_worker")
        .await
        .unwrap();
    registry
        .cancel(&task_id, Some("Cancelled by request.".into()))
        .await
        .unwrap();
    castor::runner::events::append_final_event(
        &state,
        "sess_buried_worker",
        &task_id,
        "cancelled",
        "Cancelled by request",
    );
    EventLogger::new(&state, "sess_buried_worker")
        .append(json!({"type": "session_start", "sessionId": "sess_buried_worker"}))
        .unwrap();
    let spec = castor::mcp::worker::JobSpec {
        task_id: task_id.clone(),
        prompt: "cancelled with buried tombstone".into(),
        cwd: dir.to_str().unwrap().to_string(),
        session_id: "sess_buried_worker".into(),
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
    let result = castor::mcp::worker::run_job_with_engine(
        &spec,
        &state,
        &hermetic_config(&dir),
        &(Arc::new(engine) as Arc<dyn ChatEngine>),
        None,
        &castor::mcp::receipt::Baseline::default(),
    )
    .await;
    assert!(result.is_err(), "cancelled task must not execute: {result:?}");
    assert_eq!(count_finals_for(&state, "sess_buried_worker", &task_id), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn queued_cancelled_task_with_no_tombstone_yet_must_still_close_ledger() {
    // Registry-only cancel (tombstone step lost / not yet run), slot held by
    // another holder so the gate queues and then aborts. The worker's
    // acquire-failure path must still close the ledger with a final rather
    // than leaving 0 finals on the assumption a tombstone exists.
    let (state, dir) = tmp_state("queued_cancel_ledger");
    reset_aimd(&state, 1);
    let gate = TaskGate::with_poll_interval_live_aimd(&state, 1, 25);
    let holder = gate.acquire("holder").await.unwrap();
    let registry = TaskRegistry::new(&state);
    let task_id = registry
        .create("queued then cancelled", dir.to_str().unwrap(), "sess_queued_cancel")
        .await
        .unwrap();
    registry
        .cancel(&task_id, Some("Cancelled by request.".into()))
        .await
        .unwrap();
    let spec = castor::mcp::worker::JobSpec {
        task_id: task_id.clone(),
        prompt: "queued then cancelled".into(),
        cwd: dir.to_str().unwrap().to_string(),
        session_id: "sess_queued_cancel".into(),
        reasoning_effort: None,
        extensions: None,
        skills: None,
        test_command: None,
        timeout_ms: None,
        overrides: Default::default(),
    };
    let engine = ScriptedEngine { responses: Mutex::new(VecDeque::new()) };
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        castor::mcp::worker::run_job_with_engine(
            &spec,
            &state,
            &hermetic_config(&dir),
            &(Arc::new(engine) as Arc<dyn ChatEngine>),
            None,
            &castor::mcp::receipt::Baseline::default(),
        ),
    )
    .await
    .expect("worker must abort on queued cancel");
    assert!(result.is_err(), "queued cancelled task must not execute: {result:?}");
    drop(holder);
    assert_eq!(
        count_finals_for(&state, "sess_queued_cancel", &task_id),
        1,
        "queued-cancelled task left 0 finals (ledger: {:?})",
        EventLogger::new(&state, "sess_queued_cancel").read_all()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 8. Tombstone: a completed task whose final is buried under a later event
//    must not get a second (cancelled) final from task_cancel.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn task_cancel_must_not_duplicate_final_buried_under_trailing_event() {
    let (state, dir) = tmp_state("tombstone_buried");
    let registry = TaskRegistry::new(&state);
    let task_id = registry
        .create("completed then cancelled", dir.to_str().unwrap(), "sess_buried")
        .await
        .unwrap();
    registry
        .transition(&task_id, TaskStatus::Completed, None)
        .await
        .unwrap();
    castor::runner::events::append_final_event(
        &state,
        "sess_buried",
        &task_id,
        "completed",
        "done",
    );
    // A later event in the reused session (e.g. next dispatch's session_start).
    EventLogger::new(&state, "sess_buried")
        .append(json!({"type": "session_start", "sessionId": "sess_buried"}))
        .unwrap();
    assert_eq!(count_finals_for(&state, "sess_buried", &task_id), 1);

    let _ = castor::cli::task_cancel(&state, &task_id).await;
    assert_eq!(
        count_finals_for(&state, "sess_buried", &task_id),
        1,
        "cancel of an already-completed task must not append a second final; ledger: {:?}",
        EventLogger::new(&state, "sess_buried").read_all()
    );
    let _ = std::fs::remove_dir_all(&dir);
}
