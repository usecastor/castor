//! Structured verification evidence derived from the session event ledger.
//!
//! Terminal task records carry a compact, bounded summary of what the worker
//! actually edited and ran, so status/wait/batch/final JSON readers can
//! inspect verification without re-parsing the full ledger or duplicating the
//! rendered Ground-Truth Receipt text. Derivation is pure over existing
//! events (`dispatch` tool_calls + `tool_result` entries + `session_start`
//! `test_command`).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::state::StateDir;

/// Bounded caps for persisted evidence: never grow a task record or a status
/// response with the full command history.
pub const MAX_EVIDENCE_COMMANDS: usize = 20;
pub const MAX_EVIDENCE_PATHS: usize = 50;
const MAX_COMMAND_CHARS: usize = 400;
const MAX_PATH_CHARS: usize = 400;

/// One executed `bash`/`execute` call recovered from the session ledger.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandRun {
    pub command: String,
    pub exit_code: i32,
    pub is_error: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub masked_failure: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
}

/// Compact structured verification evidence for a task/final record.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationEvidence {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub edited_paths: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub commands_run: Vec<CommandRun>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_command: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub test_summary: String,
    #[serde(rename = "verification", default, skip_serializing_if = "String::is_empty")]
    pub outcome: String,
}

impl VerificationEvidence {
    /// True when nothing was recorded (no ledger, or no evidence fields).
    pub fn is_empty(&self) -> bool {
        self.edited_paths.is_empty()
            && self.commands_run.is_empty()
            && self.test_command.is_none()
            && self.test_summary.is_empty()
            && self.outcome.is_empty()
    }

    /// Copy the evidence fields onto a JSON object (omitting empty ones, so
    /// legacy/active payloads stay unchanged).
    pub fn insert_into(&self, body: &mut Value) {
        let Some(obj) = body.as_object_mut() else {
            return;
        };
        if !self.edited_paths.is_empty() {
            obj.insert("edited_paths".into(), serde_json::json!(self.edited_paths));
        }
        if !self.commands_run.is_empty() {
            obj.insert("commands_run".into(), serde_json::json!(self.commands_run));
        }
        if let Some(cmd) = &self.test_command {
            obj.insert("test_command".into(), serde_json::json!(cmd));
        }
        if !self.test_summary.is_empty() {
            obj.insert("test_summary".into(), serde_json::json!(self.test_summary));
        }
        if !self.outcome.is_empty() {
            obj.insert("verification".into(), serde_json::json!(self.outcome));
        }
    }
}

fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let keep = max.saturating_sub(1);
    let mut out: String = text.chars().take(keep).collect();
    out.push('…');
    out
}

fn command_key(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A top-level shell operator understood by the canonical verification matcher.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CmdOp {
    Pipe,
    And,
    Or,
    Semi,
    Background,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CmdToken {
    Word(String),
    Op(CmdOp),
}

/// Lex a command line into literal words and top-level operators.
///
/// Quotes group literal text and are stripped, operators and `#` comments
/// inside quotes never split a command, an escaped character is literal,
/// and `#` at a word boundary starts a comment running to end of line.
/// Redirection, substitution, grouping and unbalanced quotes fail closed
/// (return `None`) so the caller falls back to whole-string equality.
fn lex_command_segments(cmd: &str) -> Option<Vec<CmdToken>> {
    let mut tokens: Vec<CmdToken> = Vec::new();
    let mut word = String::new();
    let mut has_word = false;
    let mut quote: Option<char> = None;
    let mut at_word_start = true;
    let mut chars = cmd.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(q) = quote {
            if c == q {
                quote = None;
            } else if q == '"' && c == '\\' {
                if let Some(next) = chars.next() {
                    word.push(next);
                }
            } else {
                word.push(c);
            }
            has_word = true;
            at_word_start = false;
            continue;
        }
        match c {
            '\'' | '"' => {
                quote = Some(c);
                has_word = true;
                at_word_start = false;
            }
            '\\' => {
                let next = chars.next()?;
                word.push(next);
                has_word = true;
                at_word_start = false;
            }
            ' ' | '\t' => {
                if has_word {
                    tokens.push(CmdToken::Word(std::mem::take(&mut word)));
                    has_word = false;
                }
                at_word_start = true;
            }
            '\n' | '\r' => {
                if has_word {
                    tokens.push(CmdToken::Word(std::mem::take(&mut word)));
                    has_word = false;
                }
                if c == '\r' && chars.peek() == Some(&'\n') {
                    let _ = chars.next();
                }
                tokens.push(CmdToken::Op(CmdOp::Semi));
                at_word_start = true;
            }
            '#' if at_word_start => {
                // Comment to end of line; the newline itself is handled
                // by the next loop iteration as a separator.
                while let Some(&next) = chars.peek() {
                    if next == '\n' {
                        break;
                    }
                    let _ = chars.next();
                }
            }
            '|' => {
                if has_word {
                    tokens.push(CmdToken::Word(std::mem::take(&mut word)));
                    has_word = false;
                }
                if chars.peek() == Some(&'|') {
                    let _ = chars.next();
                    tokens.push(CmdToken::Op(CmdOp::Or));
                } else if chars.peek() == Some(&'&') {
                    let _ = chars.next();
                    tokens.push(CmdToken::Op(CmdOp::Pipe));
                } else {
                    tokens.push(CmdToken::Op(CmdOp::Pipe));
                }
                at_word_start = true;
            }
            '&' => {
                if has_word {
                    tokens.push(CmdToken::Word(std::mem::take(&mut word)));
                    has_word = false;
                }
                if chars.peek() == Some(&'&') {
                    let _ = chars.next();
                    tokens.push(CmdToken::Op(CmdOp::And));
                } else {
                    tokens.push(CmdToken::Op(CmdOp::Background));
                }
                at_word_start = true;
            }
            ';' => {
                if has_word {
                    tokens.push(CmdToken::Word(std::mem::take(&mut word)));
                    has_word = false;
                }
                tokens.push(CmdToken::Op(CmdOp::Semi));
                at_word_start = true;
            }
            '>' | '<' | '$' | '`' | '(' | ')' => return None,
            _ => {
                word.push(c);
                has_word = true;
                at_word_start = false;
            }
        }
    }
    if quote.is_some() {
        return None;
    }
    if has_word {
        tokens.push(CmdToken::Word(word));
    }
    Some(tokens)
}

fn split_cmd_tokens(
    tokens: &[CmdToken],
) -> Option<(Vec<Vec<String>>, Vec<CmdOp>)> {
    if tokens.is_empty() {
        return None;
    }
    let mut segments: Vec<Vec<String>> = Vec::new();
    let mut ops: Vec<CmdOp> = Vec::new();
    let mut current: Vec<String> = Vec::new();
    for token in tokens {
        match token {
            CmdToken::Word(word) => current.push(word.clone()),
            CmdToken::Op(op) => {
                if current.is_empty() {
                    return None;
                }
                segments.push(std::mem::take(&mut current));
                ops.push(*op);
            }
        }
    }
    if current.is_empty() {
        return None;
    }
    segments.push(current);
    Some((segments, ops))
}

/// The single canonical test-command matcher shared by the session
/// verification latch and by evidence derivation (`summarize`), so the
/// `Completed` gate and the reported `verification` can never split-brain.
///
/// A command counts only when the expected command is the *final*,
/// unmasked segment whose exit code determines the shell exit code:
/// a bare match, or a match preceded by `&&` / `;` (the final command
/// always runs and its exit code is the shell's). Matches hidden behind
/// `echo`, `||`, a pipe, a background `&`, a preceding `;`-free wrapper,
/// quotes (a quoted `"cargo test"` is one word, not two), or comments
/// never count. When the expected command itself is compound, only an
/// exactly equal segment/operator sequence counts; when either side
/// cannot be lexed (redirection, substitution, grouping, ...), only a
/// whitespace-normalised whole-string equality counts.
///
pub(crate) fn command_matches_test_command(actual: &str, expected: &str) -> bool {
    let actual = actual.trim();
    let expected = expected.trim();
    if actual.is_empty() || expected.is_empty() {
        return false;
    }
    let Some(actual_tokens) = lex_command_segments(actual) else {
        return command_key(actual) == command_key(expected);
    };
    let Some(expected_tokens) = lex_command_segments(expected) else {
        return command_key(actual) == command_key(expected);
    };
    let Some((actual_segments, actual_ops)) = split_cmd_tokens(&actual_tokens) else {
        return command_key(actual) == command_key(expected);
    };
    let Some((expected_segments, expected_ops)) = split_cmd_tokens(&expected_tokens) else {
        return command_key(actual) == command_key(expected);
    };
    if expected_segments.len() == 1 {
        let last = actual_segments.len() - 1;
        if actual_segments[last] != expected_segments[0] {
            return false;
        }
        actual_segments.len() == 1
            || matches!(actual_ops[last - 1], CmdOp::And | CmdOp::Semi)
    } else {
        actual_segments == expected_segments && actual_ops == expected_ops
    }
}

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
struct CallInfo {
    command: Option<String>,
    path: Option<String>,
    raw_args: Option<String>,
    run_in_background: bool,
    turn: Option<i64>,
    // Dispatch position within its turn; retained as part of the
    // (turn, seq, tool_call_id) attribution key even though matching
    // currently prefers `turn` then FIFO order.
    seq: usize,
}

fn parse_arguments(raw: &Value) -> Value {
    match raw {
        Value::String(s) => serde_json::from_str::<Value>(s).unwrap_or(Value::Null),
        other => other.clone(),
    }
}

/// Extract a command string from an argument object (`command` or legacy
/// `cmd` attribution for `bash`, `code` for the Code-Mode `execute` tool).
fn extract_command(name: &str, args: &Value) -> Option<String> {
    let raw = match name {
        "execute" => args.get("code"),
        "bash" => args.get("command").or_else(|| args.get("cmd")),
        _ => args
            .get("command")
            .or_else(|| args.get("cmd"))
            .or_else(|| args.get("code")),
    };
    raw.and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn extract_path(args: &Value) -> Option<String> {
    args.get("path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| truncate_chars(s, MAX_PATH_CHARS))
}

/// Parse the `(exit code N)` prefix the bash tool prepends on non-zero exits.
fn parse_exit_code_from_output(output: &str) -> Option<i32> {
    for line in output.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("(exit code ")
            && let Some(num) = rest.strip_suffix(')')
            && let Ok(code) = num.trim().parse::<i32>()
        {
            return Some(code);
        }
    }
    None
}

fn detect_masked(command: &str, exit_code: i32, output: &str) -> bool {
    output.contains("[masked failure:")
        || crate::tools::detect_masked_failure(command, exit_code, output, "").is_some()
}

/// Derive verification evidence from an ordered list of session ledger events.
pub fn derive_verification_from_events(
    events: &[Value],
    test_command_override: Option<&str>,
) -> VerificationEvidence {
    // Queue per `tool_call_id`: ids may repeat across turns, so results are
    // matched sequentially (preferring the entry from the result's own
    // `turn`, otherwise FIFO) instead of overwriting earlier dispatches.
    let mut calls: std::collections::HashMap<String, std::collections::VecDeque<CallInfo>> =
        std::collections::HashMap::new();
    let mut discovered_test_command: Option<String> = None;

    for ev in events {
        match ev.get("type").and_then(Value::as_str) {
            Some("session_start") | Some("final") => {
                if let Some(cmd) = ev
                    .get("test_command")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    && discovered_test_command.is_none()
                {
                    discovered_test_command = Some(cmd.to_string());
                }
            }
            Some("dispatch") => {
                let Some(tool_calls) = ev.get("tool_calls").and_then(Value::as_array) else {
                    continue;
                };
                for (seq, call) in tool_calls.iter().enumerate() {
                    let Some(id) = call.get("id").and_then(Value::as_str) else {
                        continue;
                    };
                    let raw_name = call.get("name").and_then(Value::as_str).unwrap_or("");
                    let canonical_name = crate::tools::canonicalize_tool_name(raw_name);
                    let args = call
                        .get("arguments")
                        .map(parse_arguments)
                        .unwrap_or(Value::Null);
                    let raw_args = serde_json::to_string(&args).ok();
                    let run_in_background = args
                        .get("run_in_background")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    calls.entry(id.to_string()).or_default().push_back(CallInfo {
                        command: extract_command(&canonical_name, &args),
                        path: extract_path(&args),
                        raw_args,
                        run_in_background,
                        turn: ev.get("turn").and_then(Value::as_i64),
                        seq,
                    });
                }
            }
            _ => {}
        }
    }

    let mut edited_paths: Vec<String> = Vec::new();
    let mut commands_run: Vec<CommandRun> = Vec::new();
    let mut command_seqs: Vec<usize> = Vec::new();
    let mut last_verifiable_edit_seq: Option<usize> = None;
    let mut result_seq: usize = 0;

    for ev in events {
        if ev.get("type").and_then(Value::as_str) != Some("tool_result") {
            continue;
        }
        let this_seq = result_seq;
        result_seq += 1;
        let raw_name = ev.get("name").and_then(Value::as_str).unwrap_or("");
        let name = crate::tools::canonicalize_tool_name(raw_name);
        // Consume the next queued dispatch for this id: prefer the entry
        // from the result's own turn (keyed by (turn, seq, tool_call_id)),
        // otherwise take the earliest unconsumed dispatch for the id.
        let call = ev.get("tool_call_id").and_then(Value::as_str).and_then(|id| {
            let queue = calls.get_mut(id)?;
            if let Some(turn) = ev.get("turn").and_then(Value::as_i64)
                && let Some(pos) = queue.iter().position(|c| c.turn == Some(turn))
            {
                return queue.remove(pos);
            }
            queue.pop_front()
        });
        let is_error = ev.get("is_error").and_then(Value::as_bool).unwrap_or(false);
        let output = ev.get("output").and_then(Value::as_str).unwrap_or("");

        if matches!(name.as_str(), "write_file" | "edit_file" | "ast_replace") && !is_error {
            let is_verifiable = match call.as_ref().and_then(|c| c.raw_args.as_deref()) {
                Some(raw_args) => {
                    crate::runner::session::is_verifiable_code_mutation(&name, raw_args, is_error)
                }
                None => {
                    let fallback = serde_json::json!({
                        "path": ev.get("path").and_then(Value::as_str).unwrap_or("")
                    });
                    crate::runner::session::is_verifiable_code_mutation(
                        &name,
                        &fallback.to_string(),
                        is_error,
                    )
                }
            };
            if is_verifiable {
                last_verifiable_edit_seq = Some(this_seq);
            }
            let path = call
                .and_then(|c| c.path.clone())
                .or_else(|| ev.get("path").and_then(Value::as_str).map(str::to_string))
                .map(|p| truncate_chars(p.trim(), MAX_PATH_CHARS));
            if let Some(path) = path
                && !path.is_empty()
                && !edited_paths.iter().any(|p| p == &path)
                && edited_paths.len() < MAX_EVIDENCE_PATHS
            {
                edited_paths.push(path);
            }
            continue;
        }

        if !matches!(name.as_str(), "bash" | "execute") {
            continue;
        }
        // A background job spawn returns immediately before the command has
        // run or exited, so it must never be recorded as a completed run.
        if call.as_ref().is_some_and(|c| c.run_in_background)
            || ev
                .get("run_in_background")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        {
            continue;
        }
        let command = call
            .and_then(|c| c.command.clone())
            .or_else(|| ev.get("command").and_then(Value::as_str).map(str::to_string))
            .unwrap_or_default();
        let command = truncate_chars(command.trim(), MAX_COMMAND_CHARS);
        let explicit_exit = ev
            .get("exit_code")
            .and_then(Value::as_i64)
            .and_then(|c| i32::try_from(c).ok());
        let parsed_exit = parse_exit_code_from_output(output);
        let masked = ev
            .get("masked_failure")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || output.contains("[masked failure:")
            || detect_masked(
                &command,
                parsed_exit.unwrap_or(if is_error { 1 } else { 0 }),
                output,
            );
        let exit_code = explicit_exit.or(parsed_exit).unwrap_or(if masked {
            0
        } else if is_error {
            1
        } else {
            0
        });
        // Catch masking patterns when the event didn't carry the tool's inline marker.
        let masked = masked || detect_masked(&command, exit_code, output);
        commands_run.push(CommandRun {
            command,
            exit_code,
            is_error,
            masked_failure: masked,
            duration_ms: ev.get("duration_ms").and_then(Value::as_u64),
        });
        command_seqs.push(this_seq);
    }

    let test_command = test_command_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or(discovered_test_command);

    // Summarize over ALL commands first: truncating before this would
    // false-red `not_run` when the verification run falls out of the
    // last-20 display window. Only the reported list is truncated, and
    // the matching verification entry is always retained there.
    let (test_summary, outcome) = summarize(
        test_command.as_deref(),
        &commands_run,
        &command_seqs,
        &edited_paths,
        last_verifiable_edit_seq,
    );
    let commands_run = truncate_evidence_commands(commands_run, test_command.as_deref());

    VerificationEvidence {
        edited_paths,
        commands_run,
        test_command,
        test_summary,
        outcome,
    }
}

/// Bound `commands_run` to the last [`MAX_EVIDENCE_COMMANDS`] entries for
/// display, always retaining the last command that matches `test_command`
/// (dropping the oldest retained entry instead, in chronological order).
fn truncate_evidence_commands(
    all: Vec<CommandRun>,
    test_command: Option<&str>,
) -> Vec<CommandRun> {
    if all.len() <= MAX_EVIDENCE_COMMANDS {
        return all;
    }
    let mut keep = vec![false; all.len()];
    let start = all.len() - MAX_EVIDENCE_COMMANDS;
    for slot in keep.iter_mut().skip(start) {
        *slot = true;
    }
    if let Some(expected) = test_command.map(str::trim).filter(|s| !s.is_empty())
        && let Some(match_idx) = all
            .iter()
            .rposition(|c| command_matches_test_command(&c.command, expected))
        && !keep[match_idx]
    {
        keep[start] = false;
        keep[match_idx] = true;
    }
    all.into_iter()
        .zip(keep)
        .filter_map(|(run, kept)| kept.then_some(run))
        .collect()
}

fn summarize(
    test_command: Option<&str>,
    commands_run: &[CommandRun],
    command_seqs: &[usize],
    edited_paths: &[String],
    last_verifiable_edit_seq: Option<usize>,
) -> (String, String) {
    let any_failed = commands_run
        .iter()
        .any(|c| c.is_error || c.masked_failure || c.exit_code != 0);
    match test_command {
        Some(cmd) => {
            let last = commands_run
                .iter()
                .enumerate()
                .rev()
                .find(|(_, c)| command_matches_test_command(&c.command, cmd));
            match last {
                None => ("not_run".to_string(), "unverified".to_string()),
                Some((_, run)) if run.masked_failure => {
                    ("masked_failure".to_string(), "failed".to_string())
                }
                Some((_, run)) if run.is_error || run.exit_code != 0 => {
                    ("failed".to_string(), "failed".to_string())
                }
                Some((idx, _)) => {
                    // A verifiable edit after the last passing run invalidates
                    // verification until the test command runs again.
                    if let Some(edit_seq) = last_verifiable_edit_seq
                        && command_seqs
                            .get(idx)
                            .is_some_and(|&pass_seq| edit_seq > pass_seq)
                    {
                        ("not_run".to_string(), "unverified".to_string())
                    } else {
                        ("passed".to_string(), "verified".to_string())
                    }
                }
            }
        }
        None => {
            if any_failed {
                ("no_test_command".to_string(), "failed".to_string())
            } else if edited_paths.is_empty() && commands_run.is_empty() {
                ("no_test_command".to_string(), "not_applicable".to_string())
            } else {
                ("no_test_command".to_string(), "unverified".to_string())
            }
        }
    }
}

/// Derive verification evidence from the session ledger on disk. Returns
/// `None` when the session has no ledger (evidence is only reported when
/// available from the ledger).
pub fn derive_verification_evidence(
    state: &StateDir,
    session_id: &str,
    test_command: Option<&str>,
) -> Option<VerificationEvidence> {
    let dir = state.sessions().join(session_id);
    let raw = crate::runner::events::read_session_ledger(&dir)?;
    let events: Vec<Value> = raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .collect();
    Some(derive_verification_from_events(&events, test_command))
}

/// Evidence for a task record: the persisted evidence when present,
/// otherwise (for terminal records) derived from the session ledger.
pub fn evidence_for_record(
    state: &StateDir,
    rec: &crate::task::registry::TaskRecord,
) -> VerificationEvidence {
    if !rec.evidence.is_empty() {
        return rec.evidence.clone();
    }
    if rec.status.is_terminal() {
        derive_verification_evidence(state, &rec.session_id, None).unwrap_or_default()
    } else {
        VerificationEvidence::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tmp_state(tag: &str) -> (StateDir, crate::platform::TempDirGuard) {
        let guard = crate::platform::TempDirGuard::new(&format!("castor_verification_{tag}"));
        let state = StateDir::new(guard.path().to_path_buf());
        state.ensure().unwrap();
        (state, guard)
    }

    fn write_ledger(state: &StateDir, session_id: &str, events: &[Value]) {
        let dir = state.sessions().join(session_id);
        std::fs::create_dir_all(&dir).unwrap();
        let body = events
            .iter()
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(dir.join("events.jsonl"), format!("{body}\n")).unwrap();
    }

    #[test]
    fn successful_edit_and_test_derives_evidence() {
        let events = vec![
            json!({"type":"session_start","test_command":"cargo test"}),
            json!({"type":"dispatch","tool_calls":[
                {"id":"w1","name":"edit_file","arguments":"{\"path\":\"src/lib.rs\"}"},
                {"id":"b1","name":"bash","arguments":"{\"command\":\"cargo test\"}"}
            ]}),
            json!({"type":"tool_result","tool_call_id":"w1","name":"edit_file","is_error":false,"output":"ok"}),
            json!({"type":"tool_result","tool_call_id":"b1","name":"bash","is_error":false,"duration_ms":42,"output":"test result: ok. 3 passed"}),
        ];
        let ev = derive_verification_from_events(&events, None);
        assert_eq!(ev.edited_paths, vec!["src/lib.rs"]);
        assert_eq!(ev.test_command.as_deref(), Some("cargo test"));
        assert_eq!(ev.test_summary, "passed");
        assert_eq!(ev.outcome, "verified");
        assert_eq!(ev.commands_run.len(), 1);
        let run = &ev.commands_run[0];
        assert_eq!(run.command, "cargo test");
        assert_eq!(run.exit_code, 0);
        assert!(!run.is_error);
        assert!(!run.masked_failure);
        assert_eq!(run.duration_ms, Some(42));
    }

    #[test]
    fn failing_test_sets_failed_summary_and_exit_code() {
        let events = vec![
            json!({"type":"session_start","test_command":"cargo test"}),
            json!({"type":"dispatch","tool_calls":[
                {"id":"b1","name":"bash","arguments":"{\"command\":\"cargo test\"}"}
            ]}),
            json!({"type":"tool_result","tool_call_id":"b1","name":"bash","is_error":true,"output":"(exit code 101)\nfailures:\ntest result: FAILED. 1 failed"}),
        ];
        let ev = derive_verification_from_events(&events, None);
        assert_eq!(ev.test_summary, "failed");
        assert_eq!(ev.outcome, "failed");
        assert_eq!(ev.commands_run[0].exit_code, 101);
        assert!(ev.commands_run[0].is_error);
        assert!(!ev.commands_run[0].masked_failure);
    }

    #[test]
    fn masked_test_failure_is_flagged() {
        let cmd = "cargo test 2>&1 | tail -5";
        let events = vec![
            json!({"type":"session_start","test_command":cmd}),
            json!({"type":"dispatch","tool_calls":[
                {"id":"b1","name":"bash","arguments":serde_json::to_string(&json!({"command":cmd})).unwrap()}
            ]}),
            json!({"type":"tool_result","tool_call_id":"b1","name":"bash","is_error":false,"output":"test result: FAILED. 1 failed\n"}),
        ];
        let ev = derive_verification_from_events(&events, Some(cmd));
        assert_eq!(ev.commands_run[0].exit_code, 0);
        assert!(ev.commands_run[0].masked_failure);
        assert_eq!(ev.test_summary, "masked_failure");
        assert_eq!(ev.outcome, "failed");
    }

    #[test]
    fn no_test_task_reports_no_test_command_and_edited_paths() {
        let events = vec![
            json!({"type":"dispatch","tool_calls":[
                {"id":"w1","name":"write_file","arguments":"{\"path\":\"notes.md\"}"},
                {"id":"b1","name":"bash","arguments":"{\"command\":\"echo hi\"}"}
            ]}),
            json!({"type":"tool_result","tool_call_id":"w1","name":"write_file","is_error":false,"output":"ok"}),
            json!({"type":"tool_result","tool_call_id":"b1","name":"bash","is_error":false,"output":"hi"}),
        ];
        let ev = derive_verification_from_events(&events, None);
        assert_eq!(ev.edited_paths, vec!["notes.md"]);
        assert_eq!(ev.test_command, None);
        assert_eq!(ev.test_summary, "no_test_command");
        assert_eq!(ev.outcome, "unverified");

        // Read-only, no commands: nothing to verify.
        let read_only = derive_verification_from_events(
            &[json!({"type":"dispatch","tool_calls":[{"id":"r1","name":"read_file","arguments":"{\"path\":\"a\"}"}]})],
            None,
        );
        assert_eq!(read_only.outcome, "not_applicable");
    }

    #[test]
    fn failed_write_does_not_count_as_edited_path() {
        let events = vec![
            json!({"type":"dispatch","tool_calls":[
                {"id":"w1","name":"write_file","arguments":"{\"path\":\"src/lib.rs\"}"}
            ]}),
            json!({"type":"tool_result","tool_call_id":"w1","name":"write_file","is_error":true,"output":"SyntaxValidationError"}),
        ];
        let ev = derive_verification_from_events(&events, None);
        assert!(ev.edited_paths.is_empty());
    }

    #[test]
    fn repeated_tool_call_id_matches_results_sequentially() {
        // The same id is reused on two turns with different commands: the
        // second dispatch must not overwrite the first, and each result
        // must be attributed to its own dispatch (by turn, then FIFO).
        let events = vec![
            json!({"type":"session_start","test_command":"cargo test"}),
            json!({"type":"dispatch","turn":1,"tool_calls":[
                {"id":"b1","name":"bash","arguments":"{\"command\":\"cargo test\"}"}
            ]}),
            json!({"type":"tool_result","turn":1,"tool_call_id":"b1","name":"bash","is_error":true,"output":"(exit code 101)\nFAILED"}),
            json!({"type":"dispatch","turn":2,"tool_calls":[
                {"id":"b1","name":"bash","arguments":"{\"command\":\"cargo test\"}"}
            ]}),
            json!({"type":"tool_result","turn":2,"tool_call_id":"b1","name":"bash","is_error":false,"output":"ok"}),
        ];
        let ev = derive_verification_from_events(&events, None);
        assert_eq!(ev.commands_run.len(), 2);
        assert_eq!(ev.commands_run[0].exit_code, 101);
        assert!(ev.commands_run[0].is_error);
        assert_eq!(ev.commands_run[1].exit_code, 0);
        assert!(!ev.commands_run[1].is_error);
        assert_eq!(ev.test_summary, "passed");
        assert_eq!(ev.outcome, "verified");
    }

    #[test]
    fn truncation_keeps_verification_over_all_and_retains_match() {
        // The verification run is the first of 25 commands, far outside the
        // last-20 display window: summary must still be `passed` and the
        // matching entry must still be reported.
        let mut events = vec![json!({"type":"session_start","test_command":"cargo test"})];
        events.push(json!({"type":"dispatch","tool_calls":[
            {"id":"b0","name":"bash","arguments":"{\"command\":\"cargo test\"}"}
        ]}));
        events.push(json!({"type":"tool_result","tool_call_id":"b0","name":"bash","is_error":false,"output":"ok"}));
        for i in 1..25usize {
            events.push(json!({"type":"dispatch","tool_calls":[
                {"id":format!("b{i}"),"name":"bash","arguments":serde_json::to_string(&json!({"command":format!("echo {i}")})).unwrap()}
            ]}));
            events.push(json!({"type":"tool_result","tool_call_id":format!("b{i}"),"name":"bash","is_error":false,"output":"hi"}));
        }
        let ev = derive_verification_from_events(&events, None);
        assert_eq!(ev.test_summary, "passed");
        assert_eq!(ev.outcome, "verified");
        assert_eq!(ev.commands_run.len(), MAX_EVIDENCE_COMMANDS);
        assert!(
            ev.commands_run
                .iter()
                .any(|c| c.command == "cargo test"),
            "matching entry must be retained: {:?}",
            ev.commands_run.iter().map(|c| &c.command).collect::<Vec<_>>()
        );
    }

    #[test]
    fn canonical_matcher_rejects_masked_wrappers() {
        let expected = "cargo test --lib";
        for masked in [
            "echo cargo test --lib",
            "cargo test --lib || true",
            "cargo test --lib || echo fail",
            "cargo test --lib; echo done",
            "cargo test --lib && echo done",
            "cargo test --lib | tail -5",
            "echo \"cargo test --lib\"",
            "\"cargo test --lib\"",
            "echo hi # cargo test --lib",
            "cargo test --lib-extra",
            "cargo test",
        ] {
            assert!(
                !command_matches_test_command(masked, expected),
                "{masked:?} must not match"
            );
        }
        for genuine in [
            "cargo test --lib",
            "  cargo   test   --lib  ",
            "ls && cargo test --lib",
            "echo hi; cargo test --lib",
            "cargo test --lib # comment",
            "\"cargo\" test --lib",
        ] {
            assert!(
                command_matches_test_command(genuine, expected),
                "{genuine:?} must match"
            );
        }
        // A compound expected command only matches itself exactly.
        assert!(command_matches_test_command(
            "cargo test 2>&1 | tail -5",
            "cargo test 2>&1 | tail -5"
        ));
        assert!(!command_matches_test_command(
            "cargo test | tail -5",
            "cargo test 2>&1 | tail -5"
        ));
    }

    #[test]
    fn masked_wrappers_do_not_count_as_verification_in_evidence() {
        let events = vec![
            json!({"type":"session_start","test_command":"cargo test --lib"}),
            json!({"type":"dispatch","tool_calls":[
                {"id":"b1","name":"bash","arguments":"{\"command\":\"cargo test --lib || true\"}"}
            ]}),
            json!({"type":"tool_result","tool_call_id":"b1","name":"bash","is_error":false,"output":"ok"}),
        ];
        let ev = derive_verification_from_events(&events, None);
        assert_eq!(ev.test_summary, "not_run");
        assert_eq!(ev.outcome, "unverified");
    }

    #[tokio::test]
    async fn terminal_transitions_persist_evidence_for_cancelled_and_failed() {
        let (state, _guard) = tmp_state("terminal");
        let reg = crate::task::registry::TaskRegistry::new(&state);

        // Cancelled task: a ledger with an edit but no test run.
        let cancelled = reg.create("p", "/tmp", "sess_cancel").await.unwrap();
        write_ledger(
            &state,
            "sess_cancel",
            &[
                json!({"type":"dispatch","tool_calls":[
                    {"id":"w1","name":"write_file","arguments":"{\"path\":\"a.rs\"}"}
                ]}),
                json!({"type":"tool_result","tool_call_id":"w1","name":"write_file","is_error":false,"output":"ok"}),
            ],
        );
        let rec = reg
            .cancel(&cancelled, Some("Cancelled by request.".into()))
            .await
            .unwrap();
        assert_eq!(rec.evidence.edited_paths, vec!["a.rs"]);
        assert_eq!(rec.evidence.outcome, "unverified");
        // Persisted on the disk mirror and exposed by status/wait/batch JSON.
        let body = crate::task::wait::task_body(&state, &rec);
        assert_eq!(body["edited_paths"], json!(["a.rs"]));
        assert_eq!(
            crate::task::wait::completed_receipt(&state, &rec)["verification"],
            "unverified"
        );
        let on_disk: crate::task::registry::TaskRecord = serde_json::from_str(
            &std::fs::read_to_string(reg.task_path(&cancelled)).unwrap(),
        )
        .unwrap();
        assert_eq!(on_disk.evidence.edited_paths, vec!["a.rs"]);

        // Failed task: test command ran and failed.
        let failed = reg.create("p", "/tmp", "sess_fail").await.unwrap();
        write_ledger(
            &state,
            "sess_fail",
            &[
                json!({"type":"session_start","test_command":"cargo test"}),
                json!({"type":"dispatch","tool_calls":[
                    {"id":"b1","name":"bash","arguments":"{\"command\":\"cargo test\"}"}
                ]}),
                json!({"type":"tool_result","tool_call_id":"b1","name":"bash","is_error":true,"output":"(exit code 101)\ntest result: FAILED"}),
            ],
        );
        let rec = reg
            .transition(
                &failed,
                crate::task::registry::TaskStatus::Failed,
                Some("runner error".into()),
            )
            .await
            .unwrap();
        assert_eq!(rec.evidence.test_command.as_deref(), Some("cargo test"));
        assert_eq!(rec.evidence.test_summary, "failed");
        assert_eq!(rec.evidence.outcome, "failed");
        assert_eq!(rec.evidence.commands_run[0].exit_code, 101);
    }

    #[test]
    fn append_final_event_carries_evidence() {
        let (state, _guard) = tmp_state("final_ev");
        write_ledger(
            &state,
            "sess_final",
            &[
                json!({"type":"session_start","test_command":"cargo test"}),
                json!({"type":"dispatch","tool_calls":[
                    {"id":"w1","name":"write_file","arguments":"{\"path\":\"a.rs\"}"},
                    {"id":"b1","name":"bash","arguments":"{\"command\":\"cargo test\"}"}
                ]}),
                json!({"type":"tool_result","tool_call_id":"w1","name":"write_file","is_error":false,"output":"ok"}),
                json!({"type":"tool_result","tool_call_id":"b1","name":"bash","is_error":true,"output":"(exit code 1)\ntest result: FAILED"}),
            ],
        );
        crate::runner::events::append_final_event(
            &state, "sess_final", "t1", "failed", "worker died",
        );
        let raw = crate::runner::events::read_session_ledger(&state.sessions().join("sess_final"))
            .unwrap();
        let final_ev = raw
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .rfind(|e| e["type"] == "final")
            .expect("final event");
        assert_eq!(final_ev["taskId"], "t1");
        assert_eq!(final_ev["edited_paths"], json!(["a.rs"]));
        assert_eq!(final_ev["test_summary"], "failed");
        assert_eq!(final_ev["verification"], "failed");
        assert_eq!(final_ev["commands_run"][0]["exit_code"], 1);
    }

    #[test]
    fn dir_ledger_derivation_and_record_helper() {
        let (state, _guard) = tmp_state("dir");
        let events = vec![
            json!({"type":"session_start","test_command":"cargo test | tail"}),
            json!({"type":"dispatch","tool_calls":[
                {"id":"w1","name":"write_file","arguments":"{\"path\":\"a.rs\"}"},
                {"id":"b1","name":"bash","arguments":"{\"command\":\"cargo test | tail\"}"}
            ]}),
            json!({"type":"tool_result","tool_call_id":"w1","name":"write_file","is_error":false,"output":"ok"}),
            json!({"type":"tool_result","tool_call_id":"b1","name":"bash","is_error":true,"output":"[masked failure: exit code 0 from a command with a pipe/masking operator, but output contains 'test result: FAILED'; treating this command as failed]"}),
        ];
        write_ledger(&state, "s1", &events);
        let ev = derive_verification_evidence(&state, "s1", None).unwrap();
        assert!(ev.commands_run[0].masked_failure);
        assert_eq!(ev.outcome, "failed");

        // No ledger -> None (evidence is only reported when available).
        assert!(derive_verification_evidence(&state, "missing", None).is_none());

        let mut rec = crate::task::registry::TaskRecord {
            evidence: Default::default(),
            serving_context: None,
            id: "t1".into(),
            status: crate::task::registry::TaskStatus::Failed,
            reason: Some("boom".into()),
            output: None,
            prompt: "p".into(),
            cwd: "/tmp".into(),
            session_id: "s1".into(),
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
        // Terminal failed record without persisted evidence derives from ledger.
        let derived = evidence_for_record(&state, &rec);
        assert_eq!(derived.outcome, "failed");
        rec.evidence = derived.clone();
        assert_eq!(evidence_for_record(&state, &rec), derived);
    }
}
