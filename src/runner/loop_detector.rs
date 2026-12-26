//! Sliding-window action-hash loop detector with anti-thrash signals.
//!
//! Hashes each executed action (tool name + args) into a sliding window of
//! the most recent calls. Two deterministic signals guard against spin loops
//! that interleaving defeats:
//!
//! - **Repeated-action signal**: the same `(tool_name, args)` hash occurring
//!   [`LOOP_ADVISORY_COUNT`] / [`LOOP_BREAK_COUNT`] times inside the last
//!   [`LOOP_WINDOW`] calls — even when interleaved with other calls.
//! - **Periodic-cycle signal**: the window ending with a periodic pattern of
//!   period 2..=3 repeating [`LOOP_THRESHOLD`] times with at least two
//!   distinct actions in one period (an alternating `A, B, A, B, ...` spin).
//!
//! The repeated-action signal fires an advisory once at
//! [`LOOP_ADVISORY_COUNT`] occurrences and a loop break at
//! [`LOOP_BREAK_COUNT`]; the cycle signal fires an advisory once when the
//! pattern completes and a loop break on the next cycle repetition. Both
//! signals are order-tolerant: healthy distinct work (different commands,
//! different files) never accumulates either count.
//!
//! Two further deterministic anti-thrash signals guard mutated retry storms
//! that the exact-hash window cannot see:
//!
//! - **Per-file consecutive-error circuit breaker**: `TOOL_ERROR_STREAK`
//!   consecutive tool failures against the same file (keyed by
//!   `(tool_name, path)`) break the session with an actionable diagnostic
//!   naming the file and the error streak.
//! - **Failed-call fuzzy-retry stagnation**: `TOOL_ERROR_STREAK` consecutive
//!   *failing* `edit_file` / `write_file` / `bash` calls whose arguments are
//!   near-identical (bigram Jaccard similarity at or above
//!   [`FUZZY_RETRY_THRESHOLD`]) — the `patch_cli2.py` → `patch_cli3.py`
//!   mutation-retry shape that defeats path-keyed breakers.
//!
//! Both error signals count *errors only*: healthy distinct work (different
//! files, different commands, successful or recovered calls) can never trip
//! them.

use std::collections::{HashMap, VecDeque, hash_map::DefaultHasher};

/// Number of recent tool calls tracked by the sliding-window loop detector.
pub(crate) const LOOP_WINDOW: usize = 20;

/// Occurrences of one identical action inside [`LOOP_WINDOW`] that inject the
/// loop advisory.
pub(crate) const LOOP_ADVISORY_COUNT: usize = 4;

/// Occurrences of one identical action inside [`LOOP_WINDOW`] that end the
/// session as a loop.
pub(crate) const LOOP_BREAK_COUNT: usize = 6;

/// Repetitions of a periodic cycle (period 2..=3) inside the window that
/// inject the loop advisory; the next cycle repetition ends the session.
pub(crate) const LOOP_THRESHOLD: usize = 3;

/// Number of consecutive tool failures against the same file that trips the
/// per-file circuit breaker.
pub(crate) const TOOL_ERROR_STREAK: usize = 4;

/// Bigram Jaccard similarity at or above which two argument strings count as
/// near-identical retries of the same intent.
pub(crate) const FUZZY_RETRY_THRESHOLD: f64 = 0.85;

use std::hash::{Hash, Hasher};

/// Outcome of recording an action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopState {
    /// No loop detected.
    Ok,
    /// A loop was detected; an advisory has been injected (once).
    Advisory,
    /// The loop persisted after the advisory; the session must stop.
    LoopDetected,
}

/// Breaker decision for a mutating file-tool error streak.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileErrorDecision {
    /// No breaker action yet.
    Ok,
    /// First [`TOOL_ERROR_STREAK`] hit: inject a recovery advisory and
    /// continue the session (the streak was reset).
    Advisory,
    /// A second consecutive [`TOOL_ERROR_STREAK`] without recovery: the
    /// session must stop with an `AntiThrashBreak`.
    Break,
}

/// Outcome of [`LoopDetector::record_file_error_outcome`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileErrorOutcome {
    /// Consecutive error count reported by this call (the pre-reset streak
    /// on an advisory hit; `0` for untracked tools / successes).
    pub streak: usize,
    pub decision: FileErrorDecision,
}

impl FileErrorOutcome {
    fn ok(streak: usize) -> Self {
        Self {
            streak,
            decision: FileErrorDecision::Ok,
        }
    }
    fn new(streak: usize, decision: FileErrorDecision) -> Self {
        Self { streak, decision }
    }
}

/// Sliding-window detector for repeated identical actions.
#[derive(Debug)]
pub struct LoopDetector {
    window: usize,
    threshold: usize,
    history: VecDeque<u64>,
    /// Exact per-hash occurrence counts inside the window, kept in lockstep
    /// with `history` (entries are removed when they fall out of the window).
    counts: HashMap<u64, usize>,
    /// Whether the repeated-action advisory has been injected once.
    repeat_advisory_injected: bool,
    /// Whether the periodic-cycle advisory has been injected once.
    cycle_advisory_injected: bool,
    /// Consecutive error counts keyed by `(tool_name, path)` (mutating file
    /// tools only: `edit_file` / `write_file`).
    error_streaks: HashMap<(String, String), usize>,
    /// Per-key latch: the recovery advisory for a first [`TOOL_ERROR_STREAK`]
    /// hit has been injected and the streak reset, so a second consecutive
    /// streak (without an intervening success) hard-breaks the session.
    file_error_advisory_given: std::collections::HashSet<(String, String)>,
    /// Consecutive count of failing mutating/shell calls whose arguments are
    /// near-identical to the previous failing call's arguments.
    fuzzy_error_streak: usize,
    /// Bigram set of the last failing mutating/shell call's arguments.
    fuzzy_error_grams: Option<Vec<u64>>,
}

impl LoopDetector {
    pub fn new(window: usize, threshold: usize) -> Self {
        let threshold = threshold.max(2);
        let window = window.max(threshold * 3);
        Self {
            window,
            threshold,
            history: VecDeque::with_capacity(window),
            counts: HashMap::new(),
            repeat_advisory_injected: false,
            cycle_advisory_injected: false,
            error_streaks: HashMap::new(),
            file_error_advisory_given: std::collections::HashSet::new(),
            fuzzy_error_streak: 0,
            fuzzy_error_grams: None,
        }
    }

    /// Record an executed action and report the loop state.
    pub fn record(&mut self, name: &str, args: &str) -> LoopState {
        let hash = hash_action(name, args);
        self.history.push_back(hash);
        *self.counts.entry(hash).or_insert(0) += 1;
        if self.history.len() > self.window
            && let Some(evicted) = self.history.pop_front()
            && let Some(slot) = self.counts.get_mut(&evicted)
        {
            *slot -= 1;
            if *slot == 0 {
                self.counts.remove(&evicted);
            }
        }
        // Periodic-cycle signal: a genuine alternation (period >= 2) whose
        // individual action counts stay below the repeat thresholds. One
        // advisory when the pattern completes, a loop break on the next
        // repetition. Checked first so a cycle in progress is never preempted
        // by its own advisory; period 1 is owned by the repeated-action
        // signal below.
        if self.detect_cycle() {
            if self.cycle_advisory_injected {
                return LoopState::LoopDetected;
            }
            self.cycle_advisory_injected = true;
            return LoopState::Advisory;
        }
        // Repeated-action signal: one advisory at [`LOOP_ADVISORY_COUNT`],
        // a clean loop break at [`LOOP_BREAK_COUNT`]. The count is exact and
        // order-tolerant, so an interleaved spin (the same command separated
        // by other reads) trips it exactly like a consecutive run.
        let max_count = self.counts.values().copied().max().unwrap_or(0);
        if max_count >= LOOP_BREAK_COUNT {
            return LoopState::LoopDetected;
        }
        if max_count >= LOOP_ADVISORY_COUNT && !self.repeat_advisory_injected {
            self.repeat_advisory_injected = true;
            return LoopState::Advisory;
        }
        LoopState::Ok
    }

    /// Whether an error is self-correcting: the tool named the fix (an
    /// ambiguous target to disambiguate, a target not found to re-read, or
    /// an unknown parameter to drop). Such errors never count toward the
    /// file-error breaker — the model repairs them on the next call.
    pub fn is_self_correcting_file_error(error_text: Option<&str>) -> bool {
        let Some(text) = error_text else {
            return false;
        };
        text.contains("AmbiguousTargetError")
            || text.contains("TargetNotFound")
            || text.contains("Target content not found")
            || text.contains("Unknown parameter")
    }

    /// Record one tool outcome against the per-file consecutive-error circuit
    /// breaker, keyed by `(tool_name, path)`. Only mutating file tools
    /// (`edit_file`, `write_file`) are tracked — reads (`read_file`,
    /// `list_dir`) never touch the breaker. Self-correcting edit errors
    /// (see [`Self::is_self_correcting_file_error`]) do not count. Returns
    /// the consecutive error count for that key (`0` on success, which
    /// resets the streak). Calls without a `path` argument never touch the
    /// breaker.
    pub fn record_file_error(&mut self, tool_name: &str, args: &str, is_error: bool) -> usize {
        self.record_file_error_outcome(tool_name, args, is_error, None).streak
    }

    /// Like [`Self::record_file_error`] but carries the error text (so
    /// self-correcting errors can be excluded) and reports the breaker
    /// decision: the first [`TOOL_ERROR_STREAK`] hit yields
    /// [`FileErrorDecision::Advisory`] (inject a recovery advisory, reset
    /// the streak, keep the session alive); a second consecutive streak
    /// without an intervening success yields [`FileErrorDecision::Break`].
    pub fn record_file_error_outcome(
        &mut self,
        tool_name: &str,
        args: &str,
        is_error: bool,
        error_text: Option<&str>,
    ) -> FileErrorOutcome {
        if !matches!(tool_name, "edit_file" | "write_file") {
            return FileErrorOutcome::ok(0);
        }
        let Some(path) = extract_path(args) else {
            return FileErrorOutcome::ok(0);
        };
        let key = (tool_name.to_string(), path);
        if !is_error {
            // Recovery: reset the streak and the advisory latch.
            self.error_streaks.remove(&key);
            self.file_error_advisory_given.remove(&key);
            return FileErrorOutcome::ok(0);
        }
        if Self::is_self_correcting_file_error(error_text) {
            return FileErrorOutcome::ok(
                self.error_streaks.get(&key).copied().unwrap_or(0),
            );
        }
        let streak = {
            let slot = self.error_streaks.entry(key.clone()).or_insert(0);
            *slot += 1;
            *slot
        };
        if streak < TOOL_ERROR_STREAK {
            return FileErrorOutcome::ok(streak);
        }
        if self.file_error_advisory_given.contains(&key) {
            return FileErrorOutcome::new(streak, FileErrorDecision::Break);
        }
        // First streak: advisory only, and reset the streak so a hard break
        // requires a second full consecutive streak.
        self.file_error_advisory_given.insert(key.clone());
        self.error_streaks.remove(&key);
        FileErrorOutcome::new(streak, FileErrorDecision::Advisory)
    }

    /// Record one mutating/shell tool outcome (`edit_file`, `write_file`,
    /// `bash`) for failed-call fuzzy-retry stagnation detection. Returns
    /// `true` when [`TOOL_ERROR_STREAK`] consecutive *failing* calls carry
    /// near-identical arguments (bigram Jaccard similarity at or above
    /// [`FUZZY_RETRY_THRESHOLD`]). A successful call, or a call whose
    /// arguments diverge from the previous failing call's, resets the
    /// streak; healthy (non-error) work can therefore never trip it.
    pub fn record_failed_mutating_call(&mut self, name: &str, args: &str, is_error: bool) -> bool {
        if !matches!(name, "edit_file" | "write_file" | "bash") || !is_error {
            self.fuzzy_error_streak = 0;
            self.fuzzy_error_grams = None;
            return false;
        }
        let grams = bigram_set(&normalize_args(args));
        let near_identical = match &self.fuzzy_error_grams {
            Some(prev) => jaccard_similarity(prev, &grams) >= FUZZY_RETRY_THRESHOLD,
            None => false,
        };
        self.fuzzy_error_streak = if near_identical {
            self.fuzzy_error_streak + 1
        } else {
            1
        };
        self.fuzzy_error_grams = Some(grams);
        self.fuzzy_error_streak >= TOOL_ERROR_STREAK
    }

    /// Checks if the history ends with a periodic pattern of period p in
    /// 2..=3 repeating at least `threshold` times, where one period holds at
    /// least two distinct hashes (a constant run is owned by the
    /// repeated-action signal, which counts exact occurrences). This signal
    /// covers genuine alternations whose individual counts stay below the
    /// repeat thresholds.
    fn detect_cycle(&self) -> bool {
        let n = self.history.len();
        for p in 2..=3 {
            let required = p * self.threshold;
            if n < required {
                continue;
            }
            // A constant last period is not an alternation: the repeated-
            // action signal owns identical runs.
            let mut alternating = false;
            for i in 1..p {
                if self.history[n - 1 - i] != self.history[n - 1] {
                    alternating = true;
                    break;
                }
            }
            if !alternating {
                continue;
            }
            let mut matches = true;
            for k in 1..self.threshold {
                for i in 0..p {
                    let curr = self.history[n - 1 - i];
                    let prev = self.history[n - 1 - i - k * p];
                    if curr != prev {
                        matches = false;
                        break;
                    }
                }
                if !matches {
                    break;
                }
            }
            if matches {
                return true;
            }
        }
        false
    }
}

fn hash_action(name: &str, args: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    name.hash(&mut hasher);
    args.hash(&mut hasher);
    hasher.finish()
}

/// Lowercase the argument text so case-only mutations still count as
/// near-identical retries.
fn normalize_args(args: &str) -> String {
    args.to_lowercase()
}

/// Sorted, deduplicated set of character-bigram hashes of `s`.
fn bigram_set(s: &str) -> Vec<u64> {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() < 2 {
        return Vec::new();
    }
    let mut grams: Vec<u64> = chars
        .windows(2)
        .map(|w| {
            let mut hasher = DefaultHasher::new();
            w.hash(&mut hasher);
            hasher.finish()
        })
        .collect();
    grams.sort_unstable();
    grams.dedup();
    grams
}

/// Jaccard similarity of two sorted, deduplicated bigram sets.
fn jaccard_similarity(a: &[u64], b: &[u64]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let mut intersection = 0usize;
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                intersection += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let union = a.len() + b.len() - intersection;
    intersection as f64 / union as f64
}

/// Extract the `"path"` argument from a JSON argument string, if present.
pub(crate) fn extract_path(args: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(args).ok()?;
    let path = value.get("path")?.as_str()?.trim();
    if path.is_empty() {
        None
    } else {
        Some(path.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinct_actions_never_loop() {
        let mut d = LoopDetector::new(6, 3);
        for i in 0..10 {
            assert_eq!(d.record("read", &format!("file_{i}")), LoopState::Ok);
        }
    }

    #[test]
    fn identical_actions_advisory_then_detected() {
        let mut d = LoopDetector::new(LOOP_WINDOW, LOOP_THRESHOLD);
        for _ in 0..3 {
            assert_eq!(d.record("bash", "ls"), LoopState::Ok);
        }
        // Fourth occurrence: advisory (the repeated-action signal; a
        // constant run is never a cycle, so the cycle signal stays silent).
        assert_eq!(d.record("bash", "ls"), LoopState::Advisory);
        // Fifth occurrence: the advisory is latched, so this stays Ok.
        assert_eq!(d.record("bash", "ls"), LoopState::Ok);
        // Sixth occurrence: clean loop break.
        assert_eq!(d.record("bash", "ls"), LoopState::LoopDetected);
    }

    #[test]
    fn interleaved_repeats_still_count_toward_the_break() {
        // The `fix_2_clean` shape: the same command interleaved with other
        // reads. The exact-count window is order-tolerant, so the advisory
        // lands at the fourth occurrence of the repeated action and the break
        // at the sixth — no consecutive-run requirement.
        let mut d = LoopDetector::new(LOOP_WINDOW, LOOP_THRESHOLD);
        assert_eq!(d.record("bash", "cargo test"), LoopState::Ok);
        assert_eq!(d.record("read_file", "a.rs"), LoopState::Ok);
        assert_eq!(d.record("bash", "cargo test"), LoopState::Ok);
        assert_eq!(d.record("read_file", "b.rs"), LoopState::Ok);
        assert_eq!(d.record("bash", "cargo test"), LoopState::Ok);
        assert_eq!(d.record("read_file", "c.rs"), LoopState::Ok);
        // Fourth `cargo test`: advisory.
        assert_eq!(d.record("bash", "cargo test"), LoopState::Advisory);
        assert_eq!(d.record("read_file", "d.rs"), LoopState::Ok);
        // Fifth and sixth: the break lands on the sixth occurrence.
        assert_eq!(d.record("bash", "cargo test"), LoopState::Ok);
        assert_eq!(d.record("bash", "cargo test"), LoopState::LoopDetected);
    }

    #[test]
    fn a_different_action_resets_the_streak() {
        let mut d = LoopDetector::new(LOOP_WINDOW, LOOP_THRESHOLD);
        assert_eq!(d.record("bash", "ls"), LoopState::Ok); // count=1
        assert_eq!(d.record("bash", "ls"), LoopState::Ok); // count=2
        assert_eq!(d.record("read", "other"), LoopState::Ok);
        assert_eq!(d.record("bash", "ls"), LoopState::Ok); // count=3
        // Fourth occurrence of `ls`: advisory (not a hard stop).
        assert_eq!(d.record("bash", "ls"), LoopState::Advisory);
    }

    #[test]
    fn advisory_latches_then_hard_stops() {
        let mut d = LoopDetector::new(LOOP_WINDOW, LOOP_THRESHOLD);
        for _ in 0..3 {
            assert_eq!(d.record("bash", "ls"), LoopState::Ok);
        }
        assert_eq!(d.record("bash", "ls"), LoopState::Advisory);
        // The advisory is injected once; further occurrences stay Ok until
        // the break count is reached.
        assert_eq!(d.record("bash", "ls"), LoopState::Ok);
        assert_eq!(d.record("bash", "ls"), LoopState::LoopDetected);
    }

    #[test]
    fn cycle_advisory_latches_then_hard_stops() {
        let mut d = LoopDetector::new(LOOP_WINDOW, LOOP_THRESHOLD);
        // Period 2: A, B. The cycle advisory lands when the third period
        // completes (sixth action); the next action is a hard stop.
        assert_eq!(d.record("bash", "ls"), LoopState::Ok);
        assert_eq!(d.record("read", "foo"), LoopState::Ok);
        assert_eq!(d.record("bash", "ls"), LoopState::Ok);
        assert_eq!(d.record("read", "foo"), LoopState::Ok);
        assert_eq!(d.record("bash", "ls"), LoopState::Ok);
        assert_eq!(d.record("read", "foo"), LoopState::Advisory);
        assert_eq!(d.record("bash", "ls"), LoopState::LoopDetected);
    }

    #[test]
    fn alternating_actions_cycle_detected() {
        let mut d = LoopDetector::new(LOOP_WINDOW, LOOP_THRESHOLD);
        // Period 2: A, B repeating 3 times (6 actions total)
        assert_eq!(d.record("bash", "ls"), LoopState::Ok);
        assert_eq!(d.record("read", "foo"), LoopState::Ok);
        assert_eq!(d.record("bash", "ls"), LoopState::Ok);
        assert_eq!(d.record("read", "foo"), LoopState::Ok);
        assert_eq!(d.record("bash", "ls"), LoopState::Ok);
        // 3rd period completes: advisory fires
        assert_eq!(d.record("read", "foo"), LoopState::Advisory);
        // Next repeat: loop detected
        assert_eq!(d.record("bash", "ls"), LoopState::LoopDetected);
    }

    #[test]
    fn three_step_cycle_detected() {
        let mut d = LoopDetector::new(LOOP_WINDOW, LOOP_THRESHOLD);
        // Period 3: A, B, C repeating 3 times (9 actions total)
        assert_eq!(d.record("bash", "ls"), LoopState::Ok);
        assert_eq!(d.record("read", "foo"), LoopState::Ok);
        assert_eq!(d.record("edit", "bar"), LoopState::Ok);

        assert_eq!(d.record("bash", "ls"), LoopState::Ok);
        assert_eq!(d.record("read", "foo"), LoopState::Ok);
        assert_eq!(d.record("edit", "bar"), LoopState::Ok);

        assert_eq!(d.record("bash", "ls"), LoopState::Ok);
        assert_eq!(d.record("read", "foo"), LoopState::Ok);
        // 3rd period completes: advisory fires
        assert_eq!(d.record("edit", "bar"), LoopState::Advisory);
        // Next action in cycle: loop detected
        assert_eq!(d.record("bash", "ls"), LoopState::LoopDetected);
    }

    #[test]
    fn cycle_interrupted_does_not_loop() {
        let mut d = LoopDetector::new(LOOP_WINDOW, LOOP_THRESHOLD);
        assert_eq!(d.record("bash", "ls"), LoopState::Ok);
        assert_eq!(d.record("read", "foo"), LoopState::Ok);
        assert_eq!(d.record("bash", "ls"), LoopState::Ok);
        assert_eq!(d.record("read", "foo"), LoopState::Ok);
        // Interrupted by a different command
        assert_eq!(d.record("bash", "pwd"), LoopState::Ok);
        assert_eq!(d.record("bash", "ls"), LoopState::Ok);
        assert_eq!(d.record("read", "foo"), LoopState::Ok);
    }

    // ---- Failed-call fuzzy-retry stagnation ----

    /// The `patch_cli2.py` → `patch_cli3.py` mutation-retry shape: four
    /// consecutive failing calls with near-identical arguments (different
    /// paths) trip the stagnation signal on the fourth.
    #[test]
    fn mutated_retry_storm_trips_fuzzy_stagnation() {
        let mut d = LoopDetector::new(6, 3);
        let base =
            "fn handle_cli(args: Vec<String>) -> Result<(), CliError> { parse(args)?; run() }";
        let mut tripped_at: Option<usize> = None;
        for i in 2..=8 {
            let args = format!(
                r#"{{"path":"src/patch_cli{i}.py","content":"{base} // patch number {i}"}}"#
            );
            if d.record_failed_mutating_call("edit_file", &args, true) {
                tripped_at = Some(i);
                break;
            }
        }
        assert_eq!(
            tripped_at,
            Some(5),
            "storm trips on the fourth failing call"
        );
    }

    /// Healthy successful mutating calls never trip the signal, no matter how
    /// similar their arguments look.
    #[test]
    fn successful_mutating_calls_never_trip() {
        let mut d = LoopDetector::new(6, 3);
        let base =
            "fn handle_cli(args: Vec<String>) -> Result<(), CliError> { parse(args)?; run() }";
        for i in 0..10 {
            let args =
                format!(r#"{{"path":"src/patch_cli.py","content":"{base} // patch number {i}"}}"#);
            assert!(!d.record_failed_mutating_call("edit_file", &args, false));
        }
    }

    /// Distinct edits (different files, languages, and bodies) never trip
    /// even when they all fail: their arguments diverge below the similarity
    /// threshold.
    #[test]
    fn distinct_failing_edits_never_trip() {
        let mut d = LoopDetector::new(6, 3);
        let payloads = [
            "{\"path\":\"src/lib.rs\",\"content\":\"pub fn alpha(x: i32) -> i32 { x * 2 + 1 }\"}",
            "{\"path\":\"src/main.py\",\"content\":\"def beta(items): return [i for i in items if i]\"}",
            "{\"path\":\"web/app.ts\",\"content\":\"export const gamma = (v: number): string => String(v);\"}",
            "{\"path\":\"etc/config.toml\",\"content\":\"[server] host = 0.0.0.0 port = 8080\"}",
            "{\"path\":\"docs/guide.md\",\"content\":\"# Guide: run the agent loop with the runner subcommand.\"}",
            "{\"path\":\"src/engine.rs\",\"content\":\"impl Engine { fn delta(&self) -> usize { self.queue.len() } }\"}",
            "{\"path\":\"src/util.js\",\"content\":\"function eps(a, b) { return a.reduce((s, v) => s + v, b); }\"}",
            "{\"path\":\"src/store.go\",\"content\":\"func (z *Store) Zeta(k string) ([]byte, error) { return z.m[k], nil }\"}",
            "{\"path\":\"src/svc.java\",\"content\":\"int eta(int n) { return n < 2 ? n : eta(n - 1) + eta(n - 2); }\"}",
            "{\"path\":\"src/shell.sh\",\"content\":\"theta() { find . -name rs | wc -l; }\"}",
        ];
        for args in payloads {
            assert!(!d.record_failed_mutating_call("edit_file", args, true));
        }
    }

    /// One successful call in the middle of a failing run resets the streak.
    #[test]
    fn success_resets_fuzzy_error_streak() {
        let mut d = LoopDetector::new(6, 3);
        let args =
            r#"{"path":"src/a.py","content":"fn main() { println!(\"hi\"); } retry variant"}"#;
        assert!(!d.record_failed_mutating_call("edit_file", args, true));
        assert!(!d.record_failed_mutating_call("edit_file", args, true));
        assert!(!d.record_failed_mutating_call("edit_file", args, false));
        assert!(!d.record_failed_mutating_call("edit_file", args, true));
        assert!(!d.record_failed_mutating_call("edit_file", args, true));
    }

    /// Reads are outside the signal's scope entirely.
    #[test]
    fn reads_are_not_tracked_by_fuzzy_signal() {
        let mut d = LoopDetector::new(6, 3);
        for _ in 0..10 {
            assert!(!d.record_failed_mutating_call("read_file", r#"{"path":"a.rs"}"#, true));
        }
        assert_eq!(d.fuzzy_error_streak, 0);
    }

    // ---- Per-file consecutive-error circuit breaker ----

    /// The first four consecutive errors on the same `(tool, path)` key
    /// report an advisory (streak reset), a second consecutive streak of
    /// four hard-breaks.
    #[test]
    fn same_file_error_streak_advisory_then_break() {
        let mut d = LoopDetector::new(6, 3);
        let args = r#"{"path":"src/broken.py","content":"x"}"#;
        for expected in 1..=3 {
            assert_eq!(d.record_file_error("edit_file", args, true), expected);
        }
        let first = d.record_file_error_outcome("edit_file", args, true, None);
        assert_eq!(first.streak, TOOL_ERROR_STREAK);
        assert_eq!(first.decision, FileErrorDecision::Advisory);
        for expected in 1..=3 {
            assert_eq!(d.record_file_error("edit_file", args, true), expected);
        }
        let second = d.record_file_error_outcome("edit_file", args, true, None);
        assert_eq!(second.decision, FileErrorDecision::Break);
    }

    /// Reads / listings never count, even when they error.
    #[test]
    fn reads_never_count_toward_file_error_breaker() {
        let mut d = LoopDetector::new(6, 3);
        for _ in 0..(TOOL_ERROR_STREAK + 2) {
            assert_eq!(
                d.record_file_error("read_file", r#"{"path":"a.rs"}"#, true),
                0
            );
            assert_eq!(
                d.record_file_error("list_dir", r#"{"path":"a"}"#, true),
                0
            );
        }
        assert!(d.error_streaks.is_empty());
    }

    /// Self-correcting edit errors never count toward the breaker.
    #[test]
    fn self_correcting_edit_errors_are_excluded() {
        let mut d = LoopDetector::new(6, 3);
        let args = r#"{"path":"src/a.py","old_string":"x","new_string":"y"}"#;
        for text in [
            "AmbiguousTargetError: old_string found 2 times",
            "TargetNotFound: target not present",
            "Target content not found in file: src/a.py",
            "Unknown parameter 'new_text' for edit_file",
        ] {
            for _ in 0..(TOOL_ERROR_STREAK + 1) {
                let outcome =
                    d.record_file_error_outcome("edit_file", args, true, Some(text));
                assert_eq!(outcome.decision, FileErrorDecision::Ok, "{text}");
                assert_eq!(outcome.streak, 0, "{text}");
            }
        }
        assert!(d.error_streaks.is_empty());
        // A non-self-correcting error still counts.
        assert_eq!(
            d.record_file_error_outcome("edit_file", args, true, Some("Error: disk full"))
                .streak,
            1
        );
    }

    /// A success between streaks clears the advisory latch: the next
    /// streak advises again instead of breaking.
    #[test]
    fn success_between_streaks_re_arms_advisory() {
        let mut d = LoopDetector::new(6, 3);
        let args = r#"{"path":"src/flaky.py"}"#;
        for _ in 0..TOOL_ERROR_STREAK {
            d.record_file_error_outcome("edit_file", args, true, None);
        }
        assert_eq!(
            d.record_file_error_outcome("edit_file", args, false, None).decision,
            FileErrorDecision::Ok
        );
        let mut decision = FileErrorDecision::Ok;
        for _ in 0..TOOL_ERROR_STREAK {
            decision = d.record_file_error_outcome("edit_file", args, true, None).decision;
        }
        assert_eq!(decision, FileErrorDecision::Advisory);
    }

    /// A success on the same file resets its streak to zero.
    #[test]
    fn success_resets_file_error_streak() {
        let mut d = LoopDetector::new(6, 3);
        let args = r#"{"path":"src/flaky.py","content":"x"}"#;
        assert_eq!(d.record_file_error("edit_file", args, true), 1);
        assert_eq!(d.record_file_error("edit_file", args, true), 2);
        assert_eq!(d.record_file_error("edit_file", args, false), 0);
        assert_eq!(d.record_file_error("edit_file", args, true), 1);
    }

    /// Errors on different files accumulate independently; a healthy file
    /// interleaved between failures never reaches the threshold.
    #[test]
    fn different_files_accumulate_independently() {
        let mut d = LoopDetector::new(6, 3);
        let a = r#"{"path":"a.rs"}"#;
        let b = r#"{"path":"b.rs"}"#;
        assert_eq!(d.record_file_error("edit_file", a, true), 1);
        assert_eq!(d.record_file_error("edit_file", b, true), 1);
        assert_eq!(d.record_file_error("edit_file", a, true), 2);
        assert_eq!(d.record_file_error("edit_file", b, true), 2);
        assert_eq!(d.record_file_error("edit_file", a, true), 3);
        assert_eq!(d.record_file_error("edit_file", b, true), 3);
        assert_eq!(d.record_file_error("edit_file", a, true), 4);
    }

    /// Healthy distinct reads against the same file (all successful) never
    /// register an error and never trip anything.
    #[test]
    fn healthy_reads_same_file_never_trip() {
        let mut d = LoopDetector::new(6, 3);
        for _ in 0..10 {
            assert_eq!(
                d.record_file_error("read_file", r#"{"path":"a.rs"}"#, false),
                0
            );
        }
        assert!(d.error_streaks.is_empty());
    }

    /// Calls without a `path` argument never touch the breaker.
    #[test]
    fn pathless_calls_are_ignored_by_breaker() {
        let mut d = LoopDetector::new(6, 3);
        for _ in 0..6 {
            assert_eq!(d.record_file_error("bash", r#"{"command":"ls"}"#, true), 0);
        }
        assert!(d.error_streaks.is_empty());
    }
}
