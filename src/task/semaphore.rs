//! Cross-process FIFO task-slot gate.
//!
//! Slots are JSON slot files at `<state>/tasks/slots/slot_N.json` (N in
//! `0..max_slots`) claimed with an atomic O_EXCL create, published via
//! write-temp-then-rename, and freed by an ownership-checked unlink. A slot
//! whose owner pid is dead (including Linux zombies) is stale and reclaimed
//! by the next claimant or by [`TaskGate::reap_slots`].
//!
//! Semantics:
//! - **Mutual exclusion**: at most `max_slots` live holders across all
//!   processes; `max_slots == 1` is the default single-worker gate.
//! - **FIFO**: every claimant takes a queue position before attempting to
//!   claim, and only the queue head may claim, so a new claimant can never
//!   barge ahead of waiters already queued. A release wakes the head; when
//!   the head claims it hands the wake to the next waiter so multi-slot gates
//!   still fill in order. Cross-process hand-offs are picked up by a poll
//!   timeout.
//! - **Cancel-aware waiting**: while queued, the bound task's on-disk record
//!   is polled; once it reaches a terminal state the waiter aborts with
//!   [`GateError::TaskTerminal`] and never claims a slot (a cancel that lands
//!   during the slot wait stays terminal — the queued task never resurrects).
//! - **RAII**: [`SlotGuard`] releases the slot on drop, so every exit path
//!   (success, error, panic) frees the slot exactly once.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::Notify;
use tokio::time::sleep;

use crate::platform::now_epoch_ms as now_ms;
pub use crate::platform::pid_alive;
use crate::state::StateDir;

/// Default cross-process poll cadence (ms) while waiting for a slot.
const DEFAULT_POLL_MS: u64 = 1_000;
/// Cadence (ms) at which a queued waiter re-reads its task record to detect
/// a cancel (terminal state) while waiting.
const TASK_POLL_MS: u64 = 250;
/// A zero-byte slot file older than this (ms) is an abandoned claim: a worker
/// that crashed between the O_EXCL create and the publish rename leaves no
/// pid to probe, so age is the only reclamation signal. 30 s comfortably
/// exceeds any legitimate create-to-publish window (two same-directory IO
/// ops), so a live writer is never reclaimed.
const ZERO_BYTE_SLOT_STALE_MS: u64 = 30_000;

/// A slot record as persisted on disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Slot {
    /// Owning tenant (process id).
    pub tenant: u32,
    /// Pid namespace the tenant pid belongs to (`platform::host_scope`).
    /// `None` on leases written before the stamp existed (assumed local).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid_scope: Option<String>,
    /// Task id bound to this slot.
    pub task_id: String,
    /// Epoch ms at which the slot was claimed.
    pub at: u64,
}

/// Error from a cancel-aware [`TaskGate::acquire`] wait.
#[derive(Debug, Error)]
pub enum GateError {
    /// The bound task reached a terminal state while queued; no slot was
    /// claimed and the waiter aborted.
    #[error("task '{task_id}' reached terminal state while waiting for a slot")]
    TaskTerminal { task_id: String },
}

/// Cross-process FIFO task-slot gate.
///
/// Cheaply cloneable (all shared state lives behind an `Arc`); clones share
/// the same slots dir, capacity, and in-process FIFO queue.
#[derive(Clone)]
pub struct TaskGate {
    inner: Arc<Inner>,
}

#[derive(Default)]
struct Waiters {
    queue: VecDeque<u64>,
    wakes: HashMap<u64, Arc<Notify>>,
}

/// Process-wide FIFO waiter queues, keyed by slots directory. Separate
/// `TaskGate` instances over the same state dir (as `acquire_slot` builds
/// per worker) share one queue, so a latecomer on a fresh gate cannot
/// barge past a waiter that queued earlier on another gate instance.
fn shared_waiters_for(slots_dir: &Path) -> Arc<Mutex<Waiters>> {
    static REGISTRY: OnceLock<Mutex<HashMap<PathBuf, Arc<Mutex<Waiters>>>>> = OnceLock::new();
    let registry = REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = registry.lock().unwrap_or_else(|e| e.into_inner());
    map.entry(slots_dir.to_path_buf())
        .or_insert_with(|| Arc::new(Mutex::new(Waiters::default())))
        .clone()
}

/// Process-wide unique waiter id (per-gate counters would collide in the
/// shared queue's `wakes` map once distinct gates share it).
fn next_waiter_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::SeqCst)
}

/// Generation of `reset_aimd` (the `set_concurrency` path) calls for
/// `state`. A gate snapshots this at construction: a persisted `aimd.json`
/// written before the gate exists is stale and must not raise capacity
/// above the gate's cap snapshot, while a `reset_aimd` after construction
/// is a live raise the gate may follow. Keyed by the `aimd.json` path.
fn aimd_reset_generations() -> &'static Mutex<HashMap<PathBuf, u64>> {
    static GENERATIONS: OnceLock<Mutex<HashMap<PathBuf, u64>>> = OnceLock::new();
    GENERATIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn aimd_reset_generation(state: &StateDir) -> u64 {
    aimd_reset_generations()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&aimd_path(state))
        .copied()
        .unwrap_or(0)
}

fn bump_aimd_reset_generation(state: &StateDir) {
    let generations = aimd_reset_generations();
    *generations
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(aimd_path(state))
        .or_insert(0) += 1;
}

/// RAII queue position for one [`TaskGate::acquire`] call. Dropping it removes
/// the waiter from the FIFO queue and wakes the new head, so a cancelled
/// acquire future (timeout, abort, task terminal) can never leave a stale head
/// that blocks every later claimant.
struct QueueEntry<'a> {
    gate: &'a TaskGate,
    id: u64,
}

impl Drop for QueueEntry<'_> {
    fn drop(&mut self) {
        let next = {
            let mut w = self
                .gate
                .inner
                .waiters
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            w.queue.retain(|&q| q != self.id);
            w.wakes.remove(&self.id);
            w.queue.front().and_then(|head| w.wakes.get(head).cloned())
        };
        if let Some(wake) = next {
            wake.notify_one();
        }
    }
}

/// Process-wide wake for queued slot waiters.
///
/// `Notify::notify_waiters` only releases waiters currently blocked in
/// `acquire`'s select, but that is exactly the population a capacity
/// increase must reach: a waiter that has not entered the select yet
/// claims on its first loop pass, before it ever waits, so the wake is
/// never lost. Waking waiters whose capacity has not changed is a
/// spurious re-check, not an error: `acquire` re-validates headship and
/// claims atomically via O_EXCL slot files.
fn slot_wake_notify() -> &'static Notify {
    static WAKE: OnceLock<Notify> = OnceLock::new();
    WAKE.get_or_init(Notify::new)
}

/// Wake every queued in-process slot waiter so it re-reads the live
/// capacity immediately instead of sleeping until its poll interval (or
/// until another holder releases a slot). Cross-process waiters pick the
/// new capacity up on their next poll. Called by `reset_aimd` (the
/// `set_concurrency` path) and by the MCP `set_concurrency` handler.
pub fn wake_queued_slots() {
    slot_wake_notify().notify_waiters();
}

struct Inner {
    slots_dir: PathBuf,
    state: StateDir,
    max_slots: usize,
    /// Live-AIMD gates re-read the persisted `cwnd` on every wait
    /// iteration instead of fixing capacity at construction time, so a
    /// `set_concurrency` raise is admitted without waiting for a holder
    /// to release. Fixed gates (`new` / `with_poll_interval`) keep the
    /// capacity they were built with.
    live_aimd: bool,
    poll_interval: Duration,
    /// Zero-byte-slot staleness threshold (ms) for [`TaskGate::reap_slots`].
    /// Tests shorten it; production always uses [`ZERO_BYTE_SLOT_STALE_MS`].
    zero_byte_stale_ms: u64,
    waiters: Arc<Mutex<Waiters>>,
    /// `reset_aimd` generation observed at construction; see
    /// [`aimd_reset_generation`].
    aimd_generation_at_creation: u64,
}

impl TaskGate {
    /// Build a gate over `state` with `max_slots` slots (clamped to >= 1) and
    /// the default 1s poll interval.
    pub fn new(state: &StateDir, max_slots: usize) -> Self {
        Self::with_poll_interval(state, max_slots, DEFAULT_POLL_MS)
    }

    /// Build with an explicit poll interval (tests use short intervals to keep
    /// cross-process hand-offs tight).
    pub fn with_poll_interval(state: &StateDir, max_slots: usize, poll_ms: u64) -> Self {
        Self::with_options(state, max_slots, poll_ms, false)
    }

    /// Build a gate whose capacity is the live persisted AIMD `cwnd`,
    /// re-read on every wait iteration. `initial_slots` is the fallback
    /// only when no `aimd.json` is persisted yet; a later
    /// `reset_aimd` (via `set_concurrency`) can raise or lower the
    /// effective capacity above or below it.
    pub fn with_poll_interval_live_aimd(state: &StateDir, initial_slots: usize, poll_ms: u64) -> Self {
        Self::with_options(state, initial_slots, poll_ms, true)
    }

    /// Live-AIMD gate with the default poll interval.
    pub fn new_live_aimd(state: &StateDir, initial_slots: usize) -> Self {
        Self::with_poll_interval_live_aimd(state, initial_slots, DEFAULT_POLL_MS)
    }

    fn with_options(state: &StateDir, max_slots: usize, poll_ms: u64, live_aimd: bool) -> Self {
        let slots_dir = state.task_slots();
        Self {
            inner: Arc::new(Inner {
                waiters: shared_waiters_for(&slots_dir),
                aimd_generation_at_creation: aimd_reset_generation(state),
                slots_dir,
                state: state.clone(),
                max_slots: max_slots.max(1),
                live_aimd,
                poll_interval: Duration::from_millis(poll_ms.max(1)),
                zero_byte_stale_ms: ZERO_BYTE_SLOT_STALE_MS,
            }),
        }
    }

    /// Effective claimable slot count right now. Fixed gates report the
    /// capacity they were built with; live-AIMD gates read the persisted
    /// `aimd.json` directly. The re-read window is clamped to the gate's
    /// cap snapshot (`max_slots`, as passed at construction) unless a
    /// `reset_aimd` has run since construction: a stale `aimd.json`
    /// persisted under an earlier, higher cap must never admit above
    /// the cap this gate was built with, while a live `set_concurrency`
    /// raise (which bumps the reset generation) is admitted at once.
    /// Lowering via AIMD is always honoured, since the clamp is an
    /// upper bound only.
    fn effective_slots(&self) -> usize {
        if !self.inner.live_aimd {
            return self.inner.max_slots;
        }
        fs::read_to_string(aimd_path(&self.inner.state))
            .ok()
            .and_then(|raw| serde_json::from_str::<AimdState>(&raw).ok())
            .map_or(self.inner.max_slots, |aimd| {
                if aimd_reset_generation(&self.inner.state)
                    > self.inner.aimd_generation_at_creation
                {
                    aimd.cwnd.clamp(1, aimd.max_cap.max(1))
                } else {
                    aimd.cwnd.clamp(1, self.inner.max_slots)
                }
            })
    }

    pub fn max_slots(&self) -> usize {
        self.inner.max_slots
    }

    /// Path of slot index `i` (`<state>/tasks/slots/slot_{i}.json`).
    pub fn slot_path(&self, i: usize) -> PathBuf {
        self.inner.slots_dir.join(format!("slot_{i}.json"))
    }

    /// Acquire a slot for `task_id`, waiting in strict FIFO order.
    ///
    /// Every claimant queues before attempting to claim, and only the queue
    /// head may claim a slot: a newcomer can never barge ahead of waiters
    /// already queued. Aborts with [`GateError::TaskTerminal`] if the task's
    /// on-disk record reaches a terminal state while waiting; on that path no
    /// slot is held.
    pub async fn acquire(&self, task_id: &str) -> Result<SlotGuard, GateError> {
        let id = next_waiter_id();
        let wake = Arc::new(Notify::new());
        {
            let mut w = self.inner.waiters.lock().unwrap_or_else(|e| e.into_inner());
            w.queue.push_back(id);
            w.wakes.insert(id, wake.clone());
        }
        let entry = QueueEntry { gate: self, id };

        loop {
            // Terminal check before any claim attempt (including the
            // first): a pre-cancelled / pre-failed task must never claim
            // a free slot, even when it is the queue head.
            if self.task_is_terminal(task_id) {
                drop(entry);
                return Err(GateError::TaskTerminal {
                    task_id: task_id.to_string(),
                });
            }
            let is_head = {
                let w = self.inner.waiters.lock().unwrap_or_else(|e| e.into_inner());
                w.queue.front() == Some(&id)
            };
            if is_head {
                let effective = self.effective_slots();
                // Count live holders across ALL slot files, not just
                // `0..effective`: if `cwnd` shrank below the active
                // count, a free low index must not admit a new holder
                // while active holders still meet/exceed `effective`.
                if self.active_holder_count() < effective {
                    for i in 0..effective {
                        if let Some(guard) = self.try_claim(i, task_id) {
                            drop(entry);
                            return Ok(guard);
                        }
                    }
                }
            }

            // Wait for a wake (release/queue advance), the poll timeout
            // (cross-process hand-off), or the bound task turning terminal.
            let result = {
                let state = self.inner.state.clone();
                let tid = task_id.to_string();
                let cancelled = async move {
                    loop {
                        sleep(Duration::from_millis(TASK_POLL_MS)).await;
                        let path = state.tasks().join(format!("{tid}.json"));
                        if let Ok(raw) = fs::read_to_string(&path)
                            && let Ok(rec) =
                                serde_json::from_str::<crate::task::registry::TaskRecord>(&raw)
                            && rec.status.is_terminal()
                        {
                            return true;
                        }
                    }
                };
                tokio::select! {
                    _ = wake.notified() => false,
                    // `set_concurrency` / AIMD changes wake waiters here so
                    // a capacity raise is admitted at once, not on poll.
                    _ = slot_wake_notify().notified() => false,
                    _ = sleep(self.inner.poll_interval) => false,
                    done = cancelled => done,
                }
            };
            if result || self.task_is_terminal(task_id) {
                drop(entry);
                return Err(GateError::TaskTerminal {
                    task_id: task_id.to_string(),
                });
            }
        }
    }

    /// Whether the bound task's on-disk record exists and is terminal.
    ///
    /// A missing or unparseable record is treated as *not* terminal: only an
    /// explicit terminal status (e.g. `cancelled`) aborts a queued wait.
    fn task_is_terminal(&self, task_id: &str) -> bool {
        let path = self.inner.state.tasks().join(format!("{task_id}.json"));
        fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<crate::task::registry::TaskRecord>(&raw).ok())
            .is_some_and(|rec| rec.status.is_terminal())
    }

    /// Whether `task_id` names an existing, non-terminal task record. A
    /// missing/unparseable record is not active, so orphaned slots whose task
    /// was never persisted or already vanished stay reclaimable.
    fn task_is_active(&self, task_id: &str) -> bool {
        if task_id.trim().is_empty() {
            return false;
        }
        let path = self.inner.state.tasks().join(format!("{task_id}.json"));
        fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<crate::task::registry::TaskRecord>(&raw).ok())
            .is_some_and(|rec| !rec.status.is_terminal())
    }

    /// Whether `slot` is held by a live tenant: a foreign pid namespace
    /// cannot be probed (conservatively live), otherwise a live pid or a
    /// still-active bound task. Mirrors the refusal conditions in
    /// [`Self::try_claim`] / [`Self::reap_slots`].
    fn is_live_holder(&self, slot: &Slot) -> bool {
        if !crate::platform::pid_scope_is_local(slot.pid_scope.as_deref()) {
            return true;
        }
        pid_alive(slot.tenant) || self.task_is_active(&slot.task_id)
    }

    /// Count live holders across ALL slot files in the slots dir, not
    /// just `0..effective_slots()`. Admission is gated on this total so
    /// shrinking `cwnd` below the active count pauses new admission
    /// until holders drain back under the window. Unreadable / zero-byte
    /// files (in-flight or corrupt claims) do not parse as holders.
    fn active_holder_count(&self) -> usize {
        let Ok(entries) = fs::read_dir(&self.inner.slots_dir) else {
            return 0;
        };
        entries
            .flatten()
            .filter(|entry| {
                let file_name = entry.file_name();
                let name = file_name.to_string_lossy();
                name.starts_with("slot_") && name.ends_with(".json")
            })
            .filter_map(|entry| read_slot(&entry.path()))
            .filter(|slot| self.is_live_holder(slot))
            .count()
    }

    /// Try to claim slot `i` in one step: reclaim if stale, then O_EXCL create
    /// and publish. Returns `None` when the slot is held by a live tenant.
    fn try_claim(&self, i: usize, task_id: &str) -> Option<SlotGuard> {
        let path = self.slot_path(i);
        let _ = fs::create_dir_all(&self.inner.slots_dir);
        let tenant = std::process::id() as u32;

        match fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
        {
            Ok(_f) => {
                let slot = Slot {
                    tenant,
                    pid_scope: Some(crate::platform::host_scope().to_string()),
                    task_id: task_id.to_string(),
                    at: now_ms(),
                };
                if publish(&path, &slot) {
                    return Some(SlotGuard {
                        gate: self.clone(),
                        index: i,
                        path,
                        slot,
                        held: true,
                    });
                }
                // Publish failed: roll back the lock so the slot is not left
                // half-claimed.
                let _ = fs::remove_file(&path);
                return None;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(_) => return None,
        }

        // Exists: reclaim only if the owner is dead (or the file is corrupt).
        // A zero-byte file is an in-flight claim by a live writer and is
        // never reclaimed (the original claimant publishes to it next).
        let existing = read_slot(&path);
        match &existing {
            None if fs::metadata(&path).map(|m| m.len() == 0).unwrap_or(false) => return None,
            // A lease whose owner pid lives in another OS/pid namespace (a WSL
            // status server looking at a Windows worker's lease over a shared
            // state dir) cannot be probed here; treat it as alive so a live
            // worker is never double-booked onto the same GPU.
            Some(s) if !crate::platform::pid_scope_is_local(s.pid_scope.as_deref()) => return None,
            Some(s) if pid_alive(s.tenant) => return None,
            // Never steal a slot bound to a still-active task, even if the
            // recorded pid cannot be probed as alive.
            Some(s) if self.task_is_active(&s.task_id) => return None,
            _ => {
                let _ = fs::remove_file(&path);
            }
        }
        match fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
        {
            Ok(_f) => {
                let slot = Slot {
                    tenant,
                    pid_scope: Some(crate::platform::host_scope().to_string()),
                    task_id: task_id.to_string(),
                    at: now_ms(),
                };
                if publish(&path, &slot) {
                    return Some(SlotGuard {
                        gate: self.clone(),
                        index: i,
                        path,
                        slot,
                        held: true,
                    });
                }
                let _ = fs::remove_file(&path);
                None
            }
            Err(_) => None,
        }
    }

    /// Reap stale slot files (dead owner pid, corrupt/unreadable, or a
    /// zero-byte claim abandoned before its first publish) and return how
    /// many were removed. Idempotent.
    ///
    /// A zero-byte slot file is normally an in-flight claim by a live writer
    /// (between the O_EXCL create and the publish rename). If the worker
    /// crashes in that window the file would wedge the slot forever — no pid
    /// is recorded to probe — so a zero-byte file whose mtime is older than
    /// [`ZERO_BYTE_SLOT_STALE_MS`] is treated as abandoned and reclaimed.
    pub fn reap_slots(&self) -> usize {
        let entries = match fs::read_dir(&self.inner.slots_dir) {
            Ok(e) => e,
            Err(_) => return 0,
        };
        let now = now_ms();
        let mut reaped = 0;
        for entry in entries.flatten() {
            let path = entry.path();
            let name = path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            if !name.starts_with("slot_") || !name.ends_with(".json") {
                continue;
            }
            if let Some(slot) = read_slot(&path) {
                if crate::platform::pid_scope_is_local(slot.pid_scope.as_deref())
                    && !pid_alive(slot.tenant)
                    && !self.task_is_active(&slot.task_id)
                    && fs::remove_file(&path).is_ok()
                {
                    reaped += 1;
                }
                continue;
            }
            // Unreadable slot: a zero-byte file is an unpublished claim. It
            // is only reclaimable once provably old (see doc above); a fresh
            // empty file belongs to a live writer mid-publish.
            if let Ok(meta) = fs::metadata(&path)
                && meta.len() == 0
                && let Ok(modified) = meta.modified()
                && let Some(age_ms) = modified
                    .duration_since(std::time::UNIX_EPOCH)
                    .ok()
                    .map(|d| d.as_millis() as u64)
                    .and_then(|mtime_ms| now.checked_sub(mtime_ms))
                && age_ms > self.inner.zero_byte_stale_ms
                && fs::remove_file(&path).is_ok()
            {
                reaped += 1;
            }
        }
        reaped
    }

    /// Test seam: shorten the zero-byte-slot staleness threshold so the
    /// abandoned-claim reclaim is observable without wall-clock waits.
    #[cfg(test)]
    fn with_zero_byte_stale_ms(mut self, ms: u64) -> Self {
        Arc::get_mut(&mut self.inner)
            .expect("gate must not be cloned before tuning")
            .zero_byte_stale_ms = ms;
        self
    }
}

/// Read a slot file; `None` if absent, zero-byte (in-flight claim), or corrupt.
fn read_slot(path: &Path) -> Option<Slot> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Write-temp-then-rename so concurrent readers never observe a torn slot
/// file (the temp is same-directory, so the rename is atomic on one volume).
fn publish(path: &Path, slot: &Slot) -> bool {
    let Ok(json) = serde_json::to_string(slot) else {
        return false;
    };
    let Some(dir) = path.parent() else {
        return false;
    };
    let tmp = dir.join(format!(
        "slot_{}.{}_tmp",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("x"),
        std::process::id()
    ));
    if fs::write(&tmp, &json).is_ok() && fs::rename(&tmp, path).is_err() {
        // The atomic rename failed (a foreign holder or an AV scan window):
        // fall back to an in-place write so the claim is not lost, and log
        // the degraded path for diagnosis.
        eprintln!(
            "castor: slot publish rename failed for {}; falling back to in-place write",
            path.display()
        );
        let ok = fs::write(path, &json).is_ok();
        let _ = fs::remove_file(&tmp);
        return ok;
    }
    true
}

/// RAII handle to a held slot: the slot file is unlinked on drop (exactly
/// once), the head in-process waiter is woken, and any waiter whose task is
/// now terminal is released to abort.
pub struct SlotGuard {
    gate: TaskGate,
    index: usize,
    path: PathBuf,
    slot: Slot,
    held: bool,
}

impl std::fmt::Debug for SlotGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotGuard")
            .field("index", &self.index)
            .field("task_id", &self.slot.task_id)
            .finish()
    }
}

impl SlotGuard {
    pub fn task_id(&self) -> &str {
        &self.slot.task_id
    }

    pub fn index(&self) -> usize {
        self.index
    }

    /// Explicitly release the slot (idempotent; drop releases anyway).
    pub fn release(mut self) {
        self.held = false;
        self.do_release();
    }
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        if self.held {
            self.do_release();
        }
    }
}

impl SlotGuard {
    fn do_release(&self) {
        let me = std::process::id() as u32;
        let my_scope = crate::platform::host_scope();
        match read_slot(&self.path) {
            // Exact-match ownership: this guard's own live claim still holds
            // the slot; unlink it.
            Some(cur)
                if cur.tenant == me
                    && cur.task_id == self.slot.task_id
                    && cur.pid_scope.as_deref() == Some(my_scope) => {}
            // A live foreign claim owns the slot now: this guard's claim was
            // reclaimed and re-granted while it slept (a live same-pid
            // `task_id` match covers the pid-reuse / worker-restart case), so
            // unlinking here would steal the live holder's slot. A foreign
            // claim whose owner is dead is a stale lease: fall through and
            // reclaim it.
            Some(cur)
                if (cur.tenant != me
                    || cur.task_id != self.slot.task_id
                    || cur.pid_scope.as_deref() != Some(my_scope))
                    && crate::platform::pid_scope_is_local(cur.pid_scope.as_deref())
                    && pid_alive(cur.tenant) =>
            {
                return;
            }
            // A dead or foreign-namespace tenant: a crashed holder's stale
            // lease, safe to unlink so the next claimant reclaims the slot.
            // A live same-pid foreign-task claim already returned above.
            _ => {}
        }
        let _ = fs::remove_file(&self.path);

        // Wake the head in-process waiter (strict FIFO). The waiter keeps its
        // queue position until it claims a slot or aborts, so a newcomer
        // arriving now queues behind it instead of barging ahead. `Notify`
        // stores a permit if the head has not polled yet, so the wake-up is
        // never lost.
        let head_wake = {
            let w = self
                .gate
                .inner
                .waiters
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            w.queue.front().and_then(|head| w.wakes.get(head).cloned())
        };
        if let Some(wake) = head_wake {
            wake.notify_one();
        }
        // Also wake every queued waiter (all gate instances share the
        // queue): only the head can claim, so this is a safe re-check
        // and covers waiters whose per-waiter notify was not yet armed.
        wake_queued_slots();
    }
}


// ---------------------------------------------------------------------------
// AIMD KV-pressure controller
//
// `TaskGate` stays count-only. This controller shares one congestion window
// across processes via a tiny atomic state file at `tasks/aimd.json`:
// multiplicative decrease on KV pressure, additive increase on clean turns
// with a healthy cache ratio. It never kills or steals a task — at worst it
// shrinks admission (`cwnd`) or asks a worker to yield between turns.
// ---------------------------------------------------------------------------

/// Queue-reason values recorded on queued task records.
pub const QUEUE_REASON_SESSION_LEASE: &str = "session_lease";
pub const QUEUE_REASON_AIMD_KV_PRESSURE: &str = "aimd_kv_pressure";
pub const QUEUE_REASON_SLOT_CAP: &str = "slot_cap";

const AIMD_MD_RATIO: f64 = 0.82;
const AIMD_AI_RATIO: f64 = 0.68;
const AIMD_SOFT_PAUSE_RATIO: f64 = 0.92;
const AIMD_WARM_PROMPT_TOKENS: u64 = 32_768;
const AIMD_AI_COOLDOWN_MS: u64 = 5_000;

/// Persisted AIMD state at `<state>/tasks/aimd.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AimdState {
    pub cwnd: usize,
    pub max_cap: usize,
    pub last_update_ms: u64,
    pub last_reason: String,
}

impl AimdState {
    fn clamped(&mut self, max_cap: usize) {
        self.max_cap = max_cap.max(1);
        self.cwnd = self.cwnd.clamp(1, self.max_cap);
    }
}

/// Read-only concurrency snapshot for `castor_server status` / `castor concurrency`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AimdSnapshot {
    pub cwnd: usize,
    pub max_cap: usize,
    pub hard_cap: usize,
    pub effective_cap: usize,
    pub config_cap: usize,
    pub engine_slots: Option<usize>,
    pub active_kv_tokens: u64,
    pub active_tasks: usize,
    pub effective_max_ctx: Option<u32>,
    pub soft_pause: bool,
    pub last_update_ms: u64,
    pub last_reason: String,
}

pub fn aimd_path(state: &StateDir) -> PathBuf {
    state.tasks().join("aimd.json")
}

/// Load AIMD state, initializing `cwnd` to `max_cap` when absent/corrupt and
/// always clamping `cwnd` into `1..=max_cap` against the caller's cap. When
/// the persisted file is absent and `max_cap > 0`, the initial state is
/// atomically persisted (`cwnd = max_cap`, `last_reason = "init"`) so
/// readers such as `wait::slot_capacity` immediately see the live capacity
/// on a fresh state dir, before any AIMD mutation. Persistence is
/// best-effort: a write failure still returns the initialized state.
pub fn read_aimd(state: &StateDir, max_cap: usize) -> AimdState {
    let requested_max_cap = max_cap;
    let max_cap = max_cap.max(1);
    let path = aimd_path(state);
    let mut loaded = fs::read_to_string(&path)
        .ok()
        .and_then(|raw| serde_json::from_str::<AimdState>(&raw).ok())
        .unwrap_or_else(|| AimdState {
            cwnd: max_cap,
            max_cap,
            last_update_ms: now_ms(),
            last_reason: "init".to_string(),
        });
    loaded.clamped(max_cap);
    if !path.exists() && requested_max_cap > 0 {
        let _ = write_aimd(state, &loaded);
    }
    loaded
}

fn write_aimd(state: &StateDir, aimd: &AimdState) -> io::Result<()> {
    let _ = fs::create_dir_all(state.tasks());
    let json = serde_json::to_string(aimd)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    crate::tools::fs::atomic_write(&aimd_path(state), &json)
        .map_err(|e| io::Error::other(e.to_string()))
}

fn apply_aimd(state: &StateDir, max_cap: usize, new_cwnd: usize, reason: &str) -> AimdState {
    let mut aimd = read_aimd(state, max_cap);
    aimd.cwnd = new_cwnd.clamp(1, aimd.max_cap);
    aimd.last_update_ms = now_ms();
    aimd.last_reason = reason.to_string();
    let _ = write_aimd(state, &aimd);
    // The persisted window changed (this is the `reset_aimd` path behind
    // `set_concurrency`): wake queued waiters so a raise is admitted
    // immediately instead of on their poll interval / next release.
    wake_queued_slots();
    aimd
}

fn ratio_exceeded(kv: u64, ctx: u32, ratio: f64) -> bool {
    (kv as f64) > ratio * (ctx as f64)
}

fn aimd_adjust(
    state: &StateDir,
    max_cap: usize,
    effective_max_ctx: Option<u32>,
    prompt_tokens: Option<u64>,
    cached_ratio: Option<f64>,
) -> AimdState {
    let max_cap = max_cap.max(1);
    let (active_kv, active_tasks) = crate::task::registry::scan_active_kv(state);
    if let Some(ctx) = effective_max_ctx
        && ratio_exceeded(active_kv, ctx, AIMD_MD_RATIO)
    {
        let current = read_aimd(state, max_cap).cwnd;
        return apply_aimd(state, max_cap, (current / 2).max(1), "kv_pressure_gt_82pct");
    }
    if let (Some(prompt), Some(ratio)) = (prompt_tokens, cached_ratio)
        && prompt >= AIMD_WARM_PROMPT_TOKENS
        && ratio < 0.50
        && active_tasks >= 2
    {
        let current = read_aimd(state, max_cap).cwnd;
        return apply_aimd(state, max_cap, (current / 2).max(1), "warm_cache_miss");
    }
    if let Some(ratio) = cached_ratio
        && ratio >= 0.85
        && let Some(ctx) = effective_max_ctx
        && (active_kv as f64) < AIMD_AI_RATIO * (ctx as f64)
    {
        let current = read_aimd(state, max_cap);
        if now_ms().saturating_sub(current.last_update_ms) >= AIMD_AI_COOLDOWN_MS {
            return apply_aimd(
                state,
                max_cap,
                (current.cwnd + 1).min(max_cap),
                "clean_turn_low_pressure",
            );
        }
    }
    read_aimd(state, max_cap)
}

/// AIMD hook for runner turn telemetry. Multiplicative decrease on KV
/// pressure (`> 0.82 * effective_max_ctx`) or on a warm-turn cache miss
/// (`prompt >= 32768`, cached ratio `< 0.50`, `active_tasks >= 2`);
/// additive increase on a clean, cache-hot turn under pressure.
pub fn aimd_on_turn(
    state: &StateDir,
    max_cap: usize,
    effective_max_ctx: Option<u32>,
    prompt_tokens: u64,
    cached_tokens: Option<u64>,
) -> AimdState {
    let cached_ratio = cached_tokens
        .filter(|_| prompt_tokens > 0)
        .map(|c| c as f64 / prompt_tokens as f64);
    aimd_adjust(state, max_cap, effective_max_ctx, Some(prompt_tokens), cached_ratio)
}

/// AIMD hook for clean task completion. Additive increase when KV pressure
/// is low (`< 0.68 * effective_max_ctx`) and the cached ratio is `>= 0.85`,
/// subject to the cooldown; still multiplicative-decreases under pressure.
pub fn aimd_on_clean_completion(
    state: &StateDir,
    max_cap: usize,
    effective_max_ctx: Option<u32>,
    cached_ratio: Option<f64>,
) -> AimdState {
    aimd_adjust(state, max_cap, effective_max_ctx, None, cached_ratio)
}

/// True when newer workers should briefly yield between turns: KV pressure
/// above `0.92 * effective_max_ctx` with at least two active tasks. Pressure
/// must fall below `0.82` before resuming; tasks are never killed.
pub fn should_soft_pause_turn(state: &StateDir, effective_max_ctx: Option<u32>) -> bool {
    let Some(ctx) = effective_max_ctx else {
        return false;
    };
    let (active_kv, active_tasks) = crate::task::registry::scan_active_kv(state);
    active_tasks >= 2 && ratio_exceeded(active_kv, ctx, AIMD_SOFT_PAUSE_RATIO)
}

/// Reset the persisted AIMD window to `max_cap` (the new ceiling): called
/// when `max_concurrent_tasks` changes so admission follows the new cap
/// immediately instead of clamping a stale window down.
pub fn reset_aimd(state: &StateDir, max_cap: usize) -> AimdState {
    let result = apply_aimd(state, max_cap.max(1), max_cap.max(1), "concurrency_reset");
    // Mark the write as a live reset *after* the file is persisted, then
    // wake again so woken gates observe the new generation and may
    // follow the raised cap instead of their construction snapshot.
    bump_aimd_reset_generation(state);
    wake_queued_slots();
    result
}

/// Read-only snapshot: `config_cap` hard-clamped by engine slots (unknown
/// slots fail safe to `1`), then by the persisted AIMD `cwnd`.
pub fn aimd_snapshot(
    state: &StateDir,
    config_cap: usize,
    engine_slots: Option<usize>,
    effective_max_ctx: Option<u32>,
) -> AimdSnapshot {
    let hard_cap = config_cap.max(1).min(engine_slots.unwrap_or(1)).max(1);
    let aimd = read_aimd(state, hard_cap);
    let (active_kv, active_tasks) = crate::task::registry::scan_active_kv(state);
    AimdSnapshot {
        cwnd: aimd.cwnd,
        max_cap: hard_cap,
        hard_cap,
        effective_cap: aimd.cwnd.min(hard_cap),
        config_cap,
        engine_slots,
        active_kv_tokens: active_kv,
        active_tasks,
        effective_max_ctx,
        soft_pause: should_soft_pause_turn(state, effective_max_ctx),
        last_update_ms: aimd.last_update_ms,
        last_reason: aimd.last_reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_state(tag: &str) -> (StateDir, crate::platform::TempDirGuard) {
        let guard = crate::platform::TempDirGuard::new(&format!("castor_gate_{tag}"));
        let state = StateDir::new(guard.path().to_path_buf());
        state.ensure().unwrap();
        (state, guard)
    }

    fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    }

    /// Spawn a trivial child, wait for it to exit; its pid is (almost
    /// certainly) dead by the time this returns.
    fn spawn_and_wait_dead_pid() -> u32 {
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

    #[test]
    fn single_slot_mutual_exclusion() {
        let (state, _guard) = tmp_state("mutex");
        let gate = TaskGate::with_poll_interval(&state, 1, 50);
        let a = rt().block_on(gate.acquire("a")).unwrap();
        // A second claimant cannot get in while `a` holds the only slot.
        let blocked = rt().block_on(async {
            let g = gate.clone();
            tokio::time::timeout(Duration::from_millis(150), g.acquire("b")).await
        });
        assert!(blocked.is_err(), "second acquire must block");
        a.release();
        let b = rt().block_on(gate.acquire("b")).unwrap();
        assert_eq!(b.task_id(), "b");
        let _ = fs::remove_dir_all(state.root());
    }

    #[tokio::test]
    async fn two_slots_allow_concurrency_and_queue_the_third() {
        let (state, _guard) = tmp_state("conc");
        let gate = TaskGate::with_poll_interval(&state, 2, 50);
        let a = gate.acquire("a").await.unwrap();
        let b = gate.acquire("b").await.unwrap();
        assert_ne!(a.index(), b.index());
        let c = tokio::time::timeout(Duration::from_millis(150), gate.acquire("c")).await;
        assert!(c.is_err(), "third acquire must block with 2 slots busy");
        a.release();
        let c = tokio::time::timeout(Duration::from_millis(300), gate.acquire("c"))
            .await
            .expect("c acquires after a releases")
            .unwrap();
        assert_eq!(c.task_id(), "c");
        b.release();
        c.release();
        let _ = fs::remove_dir_all(state.root());
    }

    /// Strict FIFO: a new claimant must not barge into a free slot while an
    /// earlier waiter is still queued ahead of it.
    #[tokio::test]
    async fn fifo_head_is_not_barged_by_new_claimant() {
        let (state, _guard) = tmp_state("fifo_no_barge");
        let gate = TaskGate::with_poll_interval(&state, 1, 25);
        let holder = gate.acquire("holder").await.unwrap();

        let (b_claimed_tx, b_claimed_rx) = tokio::sync::oneshot::channel::<()>();
        let b_gate = gate.clone();
        let b_task = tokio::spawn(async move {
            let guard = b_gate.acquire("b").await.unwrap();
            let _ = b_claimed_tx.send(());
            // Hold long enough that a barging newcomer would win the slot.
            tokio::time::sleep(Duration::from_millis(120)).await;
            drop(guard);
        });
        // Let B enqueue behind the holder.
        tokio::time::sleep(Duration::from_millis(50)).await;

        holder.release();
        // C arrives while the released slot is free on disk but B has not been
        // polled yet on this current-thread runtime. With barging, C would
        // claim immediately; strict FIFO queues C behind B.
        let c_fut = gate.acquire("c");
        tokio::pin!(c_fut);
        assert!(
            tokio::time::timeout(Duration::from_millis(60), &mut c_fut)
                .await
                .is_err(),
            "C must not barge ahead of queued B"
        );
        tokio::time::timeout(Duration::from_secs(2), b_claimed_rx)
            .await
            .expect("B must be woken and claim the released slot")
            .unwrap();
        let c_guard = tokio::time::timeout(Duration::from_secs(2), &mut c_fut)
            .await
            .expect("C must acquire after B releases")
            .unwrap();
        assert_eq!(c_guard.task_id(), "c");
        b_task.await.unwrap();
        drop(c_guard);
        let _ = fs::remove_dir_all(state.root());
    }

    /// Dropping a queued acquire future (e.g. a caller timeout) removes its
    /// queue position; a stale head must never block later claimants.
    #[tokio::test]
    async fn dropped_queued_acquire_does_not_wedge_fifo() {
        let (state, _guard) = tmp_state("fifo_drop");
        let gate = TaskGate::with_poll_interval(&state, 1, 25);
        let holder = gate.acquire("holder").await.unwrap();
        let _ = tokio::time::timeout(Duration::from_millis(50), gate.acquire("dropped")).await;

        let c_gate = gate.clone();
        let c = tokio::spawn(async move { c_gate.acquire("c").await });
        tokio::time::sleep(Duration::from_millis(30)).await;
        holder.release();
        let c_guard = tokio::time::timeout(Duration::from_secs(2), c)
            .await
            .expect("C must not be blocked behind a dropped waiter")
            .unwrap()
            .unwrap();
        assert_eq!(c_guard.task_id(), "c");
        drop(c_guard);
        let _ = fs::remove_dir_all(state.root());
    }

    #[tokio::test]
    async fn stale_slot_of_dead_pid_is_reclaimed() {
        let (state, _guard) = tmp_state("stale");
        let gate = TaskGate::new(&state, 1);
        // Simulate a crashed worker's slot file: a dead pid holds slot 0.
        let dead = spawn_and_wait_dead_pid();
        fs::write(
            gate.slot_path(0),
            serde_json::to_string(&Slot {
                tenant: dead,
                pid_scope: None,
                task_id: "ghost".into(),
                at: now_ms(),
            })
            .unwrap(),
        )
        .unwrap();
        let guard = gate.acquire("live").await.unwrap();
        assert_eq!(guard.task_id(), "live");
        assert_eq!(gate.reap_slots(), 0, "live slot must not be reaped");
        guard.release();
        let _ = fs::remove_dir_all(state.root());
    }

    /// The slot reaper checks the slot's bound task_id against the task
    /// record: a dead-owner slot bound to a still-active task is kept, while
    /// terminal or missing task records let the stale slot be reclaimed.
    #[tokio::test]
    async fn reap_slots_preserves_active_task_slot_and_reclaims_terminal_or_orphan() {
        let (state, _guard) = tmp_state("reap_active");
        let gate = TaskGate::new(&state, 4);
        let dead = spawn_and_wait_dead_pid();
        let write_task = |id: &str, status: &str| {
            let rec = serde_json::json!({
                "id": id, "status": status, "prompt": "p", "cwd": "/tmp",
                "session_id": "s", "heartbeat": now_ms(), "created_at": now_ms(),
                "last_prompt_tokens": null,
            });
            fs::write(state.tasks().join(format!("{id}.json")), rec.to_string()).unwrap();
        };
        write_task("active_task", "executing");
        write_task("terminal_task", "cancelled");
        for (idx, task_id) in ["active_task", "terminal_task", "missing_task"]
            .into_iter()
            .enumerate()
        {
            fs::write(
                gate.slot_path(idx),
                serde_json::to_string(&Slot {
                    tenant: dead,
                    pid_scope: None,
                    task_id: task_id.into(),
                    at: now_ms(),
                })
                .unwrap(),
            )
            .unwrap();
        }
        assert_eq!(
            gate.reap_slots(),
            2,
            "terminal and missing-task slots are stale; the active task's slot must be preserved"
        );
        assert!(
            gate.slot_path(0).exists(),
            "active task's slot must not be reclaimed"
        );
        assert!(!gate.slot_path(1).exists());
        assert!(!gate.slot_path(2).exists());

        // A claimant must not steal the active task's slot either.
        assert!(
            gate.try_claim(0, "other_task").is_none(),
            "try_claim must not steal an active task's slot"
        );
        let _ = fs::remove_dir_all(state.root());
    }

    /// A zero-byte slot file is a worker that crashed between the O_EXCL
    /// create and the publish rename: with no pid recorded, age is the only
    /// reclamation signal. A fresh zero-byte file (a live writer mid-publish)
    /// must survive; one older than the staleness threshold must be reclaimed
    /// so the slot never wedges permanently.
    #[tokio::test]
    async fn zero_byte_slot_is_reclaimed_once_stale() {
        let (state, _guard) = tmp_state("zero_byte");
        // 100 ms threshold: long enough that the fresh file below is well
        // inside the live-writer window, short enough to age out in-test.
        let gate = TaskGate::new(&state, 1).with_zero_byte_stale_ms(100);

        // Fresh zero-byte claim: untouched.
        fs::write(gate.slot_path(0), b"").unwrap();
        assert_eq!(
            gate.reap_slots(),
            0,
            "a fresh zero-byte slot is a live writer mid-publish"
        );
        assert!(gate.slot_path(0).exists());

        // Age past the threshold, then reclaim.
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert_eq!(
            gate.reap_slots(),
            1,
            "an abandoned zero-byte slot must be reclaimed"
        );
        assert!(!gate.slot_path(0).exists());

        // The slot is free again: a fresh acquire succeeds.
        let guard = gate.acquire("after").await.unwrap();
        assert_eq!(guard.task_id(), "after");
        guard.release();
        let _ = fs::remove_dir_all(state.root());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancel_while_queued_aborts_without_claiming() {
        let (state, _guard) = tmp_state("cancel");
        let gate = TaskGate::with_poll_interval(&state, 1, 25);
        let holder = gate.acquire("holder").await.unwrap();
        // Create the waiting task's record as `queued`.
        let rec = crate::task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: "waiter".into(),
            status: crate::task::registry::TaskStatus::Queued,
            reason: None,
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "s".into(),
            parent_task_id: None,
            lineage: Vec::new(),
            depth: 0,
            role: None,
            pid: None,
            heartbeat: now_ms(),
            last_prompt_tokens: None,
            queue_reason: None,
            pid_scope: None,
            created_at: now_ms(),
            started_at: None,
            ended_at: None,
            #[cfg(feature = "mcp")]
            baseline: None,
            receipt: None,
        };
        fs::write(
            state.tasks().join("waiter.json"),
            serde_json::to_string(&rec).unwrap(),
        )
        .unwrap();

        let waiter = tokio::spawn({
            let gate = gate.clone();
            async move { gate.acquire("waiter").await }
        });
        // While queued, the operator cancels the task.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let mut terminal = rec;
        terminal.status = crate::task::registry::TaskStatus::Cancelled;
        fs::write(
            state.tasks().join("waiter.json"),
            serde_json::to_string(&terminal).unwrap(),
        )
        .unwrap();

        let err = tokio::time::timeout(Duration::from_secs(5), waiter)
            .await
            .expect("waiter must wake promptly on cancel")
            .unwrap()
            .unwrap_err();
        assert!(matches!(err, GateError::TaskTerminal { .. }));
        // The waiter never claimed a slot: the holder still owns slot 0.
        assert_eq!(gate.reap_slots(), 0);
        holder.release();
        let _ = fs::remove_dir_all(state.root());
    }

    /// Invariant: a release must never unlink a slot file
    /// owned by a *different* slot instance of the same tenant pid. PIDs are
    /// reused on every OS; a stale guard from a crashed/restarted worker whose
    /// pid now matches the new owner must not delete the live owner's claim.
    #[tokio::test]
    async fn release_never_unlinks_a_foreign_task_slot_of_same_pid() {
        let (state, _guard) = tmp_state("tenant_reuse");
        let gate = TaskGate::with_poll_interval(&state, 1, 25);
        let holder = gate.acquire("worker-A").await.unwrap();

        // Simulate pid reuse: a second worker in a process that happens to
        // share this pid claims a *different* task into the same slot index
        // (the holder's guard is now stale, as after a crash-and-restart).
        let foreign = Slot {
            tenant: std::process::id() as u32,
            pid_scope: Some(crate::platform::host_scope().to_string()),
            task_id: "worker-B".into(),
            at: now_ms(),
        };
        publish(&gate.slot_path(0), &foreign);

        // The stale guard releases: it must NOT unlink worker-B's live claim.
        holder.release();
        let cur = read_slot(&gate.slot_path(0)).expect("foreign slot survives");
        assert_eq!(cur.task_id, "worker-B", "stale guard stole the slot");

        fs::remove_file(gate.slot_path(0)).ok();
        let _ = fs::remove_dir_all(state.root());
    }

    #[tokio::test]
    async fn drop_releases_slot_and_no_leftover_files() {
        let (state, _guard) = tmp_state("drop");
        let gate = TaskGate::new(&state, 1);
        {
            let _g = gate.acquire("dropper").await.unwrap();
            assert!(gate.slot_path(0).exists());
        } // drop here
        assert!(!gate.slot_path(0).exists(), "drop must unlink the slot");
        let _g = gate.acquire("again").await.unwrap();
        drop(_g);
        let entries = fs::read_dir(state.task_slots()).unwrap().count();
        assert_eq!(entries, 0, "zero leftover slot files");
        let _ = fs::remove_dir_all(state.root());
    }

    /// A guard whose lease was reclaimed (its recorded owner pid is dead, e.g.
    /// after pid reuse) still releases cleanly: the dead lease is unlinked so
    /// the slot returns to the free pool instead of wedging.
    #[tokio::test]
    async fn release_unlinks_a_reclaimed_dead_lease() {
        let (state, _guard) = tmp_state("dead_lease");
        let gate = TaskGate::new(&state, 1);
        let holder = gate.acquire("worker-x").await.unwrap();
        let dead = spawn_and_wait_dead_pid();
        // Same tenant + task identity as the guard (pid-reuse shape), but the
        // recorded owner pid is dead: the lease is stale and reclaimable.
        let reclaimed = Slot {
            tenant: dead,
            pid_scope: Some(crate::platform::host_scope().to_string()),
            task_id: holder.task_id().to_string(),
            at: now_ms(),
        };
        publish(&gate.slot_path(0), &reclaimed);
        // The slot's recorded owner is dead: releasing must unlink it.
        holder.release();
        assert!(
            !gate.slot_path(0).exists(),
            "dead-lease slot must be unlinked on release"
        );
        let _ = fs::remove_dir_all(state.root());
    }

    fn write_executing(state: &StateDir, id: &str, prompt_tokens: Option<u64>) {
        let rec = serde_json::json!({
            "id": id, "status": "executing", "prompt": "p", "cwd": "/tmp",
            "session_id": "s", "heartbeat": now_ms(), "created_at": now_ms(),
            "last_prompt_tokens": prompt_tokens,
        });
        fs::write(state.tasks().join(format!("{id}.json")), rec.to_string()).unwrap();
    }

    #[test]
    fn aimd_initializes_to_max_cap_and_clamps() {
        let (state, _guard) = tmp_state("aimd_init");
        assert_eq!(read_aimd(&state, 4).cwnd, 4);
        fs::write(aimd_path(&state), r#"{"cwnd":99,"max_cap":4,"last_update_ms":1,"last_reason":"x"}"#).unwrap();
        assert_eq!(read_aimd(&state, 4).cwnd, 4, "cwnd clamps to max_cap");
        fs::write(aimd_path(&state), "garbage").unwrap();
        assert_eq!(read_aimd(&state, 3).cwnd, 3, "corrupt state re-initializes");
    }

    #[test]
    fn read_aimd_persists_initial_state_on_fresh_dir_and_wait_reads_it() {
        let (state, _guard) = tmp_state("aimd_fresh_persist");
        assert!(!aimd_path(&state).exists(), "fresh state dir has no aimd.json");
        let initial = read_aimd(&state, 4);
        assert_eq!(initial.cwnd, 4);
        assert_eq!(initial.last_reason, "init");
        let persisted: AimdState =
            serde_json::from_str(&fs::read_to_string(aimd_path(&state)).expect("aimd.json persisted"))
                .expect("persisted aimd.json parses");
        assert_eq!(persisted.cwnd, 4);
        assert_eq!(persisted.max_cap, 4);
        assert_eq!(persisted.last_reason, "init");
        // `wait::slot_capacity` reads the persisted file, so a fresh dir
        // reports the real live capacity instead of failing safe to 1.
        assert_eq!(
            crate::task::wait::slot_capacity(&state),
            4,
            "slot_capacity reads the persisted initial aimd.json"
        );
    }

    #[test]
    fn aimd_md_on_kv_pressure_above_82pct() {
        let (state, _guard) = tmp_state("aimd_md_kv");
        write_executing(&state, "task_a", Some(90_000));
        let aimd = aimd_on_turn(&state, 4, Some(100_000), 90_000, Some(90_000));
        assert_eq!(aimd.cwnd, 2, "4 -> max(1, 4/2)");
        assert_eq!(aimd.last_reason, "kv_pressure_gt_82pct");
        // Already at floor: second decrease stays at 1 after repeated hits.
        let aimd = aimd_on_turn(&state, 4, Some(100_000), 90_000, Some(90_000));
        assert_eq!(aimd.cwnd, 1);
    }

    #[test]
    fn aimd_md_on_warm_cache_miss_with_two_active() {
        let (state, _guard) = tmp_state("aimd_md_warm");
        write_executing(&state, "task_a", Some(1_000));
        write_executing(&state, "task_b", Some(1_000));
        let aimd = aimd_on_turn(&state, 4, Some(100_000), 40_000, Some(10_000));
        assert_eq!(aimd.cwnd, 2);
        assert_eq!(aimd.last_reason, "warm_cache_miss");
    }

    #[test]
    fn aimd_ai_recovers_on_clean_hot_turn_with_cooldown() {
        let (state, _guard) = tmp_state("aimd_ai");
        write_executing(&state, "task_a", Some(1_000));
        // Seed a decremented, aged window so the cooldown has elapsed.
        fs::write(aimd_path(&state), serde_json::json!({
            "cwnd": 2, "max_cap": 4, "last_update_ms": now_ms() - 10_000, "last_reason": "kv_pressure_gt_82pct"
        }).to_string()).unwrap();
        let aimd = aimd_on_clean_completion(&state, 4, Some(100_000), Some(0.90));
        assert_eq!(aimd.cwnd, 3);
        // Immediate re-increase is suppressed by the 5s cooldown.
        let aimd = aimd_on_clean_completion(&state, 4, Some(100_000), Some(0.90));
        assert_eq!(aimd.cwnd, 3, "cooldown blocks a second ramp");
        // Cold cache never increases.
        let aimd = aimd_on_clean_completion(&state, 4, Some(100_000), Some(0.40));
        assert_eq!(aimd.cwnd, 3);
    }

    #[test]
    fn aimd_soft_pause_predicate() {
        let (state, _guard) = tmp_state("aimd_pause");
        write_executing(&state, "task_a", Some(50_000));
        write_executing(&state, "task_b", Some(45_000));
        assert!(should_soft_pause_turn(&state, Some(100_000)), "95% KV, 2 active");
        write_executing(&state, "task_b", Some(35_000));
        assert!(!should_soft_pause_turn(&state, Some(100_000)), "85% KV is below 92%");
        write_executing(&state, "task_b", Some(50_000));
        fs::remove_file(state.tasks().join("task_a.json")).unwrap();
        assert!(!should_soft_pause_turn(&state, Some(100_000)), "single active never pauses");
    }

    #[test]
    fn aimd_snapshot_hard_cap_and_effective_cap() {
        let (state, _guard) = tmp_state("aimd_snap");
        let snap = aimd_snapshot(&state, 8, Some(4), Some(100_000));
        assert_eq!(snap.hard_cap, 4);
        assert_eq!(snap.cwnd, 4);
        assert_eq!(snap.effective_cap, 4);
        let snap = aimd_snapshot(&state, 8, None, Some(100_000));
        assert_eq!(snap.hard_cap, 1, "unknown slots fail safe to 1");
        assert_eq!(snap.effective_cap, 1);
    }

    /// Cross-process holder: when `CASTOR_SEM_CHILD_*` env vars are set, this
    /// test process acts as a `__sem_child` worker (acquire, print HELD,
    /// hold, release). Without them it is a no-op so the suite stays green.
    ///
    /// The holder keeps its slot until the parent writes the release marker
    /// file `CASTOR_SEM_CHILD_RELEASE` (or `CASTOR_SEM_CHILD_HOLD_SECS`
    /// elapses as a safety timeout), so the observation window never races a
    /// fixed sleep.
    #[tokio::test]
    async fn __sem_child_holder() {
        let Ok(state_root) = std::env::var("CASTOR_SEM_CHILD_STATE") else {
            return;
        };
        let task_id = std::env::var("CASTOR_SEM_CHILD_TASK").unwrap_or_default();
        let max_slots: usize = std::env::var("CASTOR_SEM_CHILD_MAX_SLOTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let hold_secs: u64 = std::env::var("CASTOR_SEM_CHILD_HOLD_SECS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(30);
        let release_marker = std::env::var("CASTOR_SEM_CHILD_RELEASE")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(&state_root).join("__release"));
        let state = StateDir::new(state_root);
        let _ = state.ensure();
        let gate = TaskGate::with_poll_interval(&state, max_slots, 50);
        let guard = gate.acquire(&task_id).await.expect("holder acquires");
        println!("HELD {task_id}");
        use std::io::Write as _;
        let _ = std::io::stdout().flush();
        let deadline = std::time::Instant::now() + Duration::from_secs(hold_secs);
        while !release_marker.exists() && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        guard.release();
    }

    #[test]
    fn cross_process_four_slots_concurrent_and_cap_enforced() {
        let (state, _guard) = tmp_state("xproc");
        let exe = std::env::current_exe().unwrap();
        let release_marker = state.root().join("__release");
        let spawn = |task: &str| {
            std::process::Command::new(&exe)
                .args([
                    "--exact",
                    "task::semaphore::tests::__sem_child_holder",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env("CASTOR_SEM_CHILD_STATE", state.root())
                .env("CASTOR_SEM_CHILD_TASK", task)
                .env("CASTOR_SEM_CHILD_MAX_SLOTS", "4")
                .env("CASTOR_SEM_CHILD_HOLD_SECS", "30")
                .env("CASTOR_SEM_CHILD_RELEASE", &release_marker)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::null())
                .spawn()
                .expect("spawn __sem_child_holder")
        };
        let mut children = Vec::new();
        let mut held_rx = Vec::new();
        for i in 0..4 {
            let mut child = spawn(&format!("task_x{i}"));
            let (tx, rx) = std::sync::mpsc::channel::<String>();
            let stdout = child.stdout.take().unwrap();
            std::thread::spawn(move || {
                use std::io::{BufRead, BufReader};
                for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                    let _ = tx.send(line);
                }
            });
            children.push(child);
            held_rx.push(rx);
        }
        // All four must print HELD while holding concurrently (cap is 4).
        // Harness chatter precedes HELD, so scan until the marker.
        fn wait_held(rx: &std::sync::mpsc::Receiver<String>, secs: u64) -> String {
            let deadline = std::time::Instant::now() + Duration::from_secs(secs);
            loop {
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                assert!(!remaining.is_zero(), "no HELD line before deadline");
                match rx.recv_timeout(remaining) {
                    Ok(line) if line.contains("HELD") => return line,
                    Ok(_) => continue,
                    Err(e) => panic!("no HELD line before deadline: {e}"),
                }
            }
        }
        for (i, rx) in held_rx.iter().enumerate() {
            let line = wait_held(rx, 10);
            assert!(line.contains("HELD"), "holder {i} line: {line}");
        }
        // A fifth claimant with max_slots=4 must NOT print HELD while four hold.
        let mut fifth = spawn("task_x5");
        let (tx5, rx5) = std::sync::mpsc::channel::<String>();
        let stdout5 = fifth.stdout.take().unwrap();
        std::thread::spawn(move || {
            use std::io::{BufRead, BufReader};
            for line in BufReader::new(stdout5).lines().map_while(Result::ok) {
                let _ = tx5.send(line);
            }
        });
        let deadline = std::time::Instant::now() + Duration::from_millis(800);
        let mut cap_violation: Option<String> = None;
        while std::time::Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            match rx5.recv_timeout(remaining) {
                Ok(line) if line.contains("HELD") => {
                    cap_violation = Some(line);
                    break;
                }
                Ok(_) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => break,
                Err(e) => panic!("fifth claimant channel closed early: {e}"),
            }
        }
        // Signal holders to release only after the observation window closes.
        // The marker is written even on a cap violation so no child lingers.
        fs::write(&release_marker, "release").expect("write release marker");
        if let Some(line) = cap_violation {
            panic!("fifth claimant broke the 4-slot cap: {line}");
        }
        // After holders release, the fifth acquires.
        let line = wait_held(&rx5, 10);
        assert!(line.contains("HELD"), "fifth line: {line}");
        for mut c in children.into_iter().chain([fifth]) {
            let status = c.wait().unwrap();
            assert!(status.success(), "child must exit cleanly: {status}");
        }
        assert_eq!(gate_reap(&state), 0, "no leftover slot files");
    }

    fn gate_reap(state: &StateDir) -> usize {
        TaskGate::new(state, 4).reap_slots()
    }
}
