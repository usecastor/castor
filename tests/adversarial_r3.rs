//! Hostile Round-3 adversarial tests. Each failing test encodes secure
//! behaviour the current implementation violates; a passing test in this
//! file is a control (an attack that did *not* break the defence, kept to
//! pin the differential). No production code is edited here.
//!
//! GNU-tool semantics cited below were verified against the installed
//! GNU coreutils `timeout`/`env` (MSYS2) and glibc `grep -E` (same
//! `regcomp`/`REG_EXTENDED` engine procps `pkill`/`pgrep` use).

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::json;

use castor::config::SandboxLevel;
use castor::runner::ToolExecutor;
use castor::tools::shell::readonly::is_read_only_bash_command;
use castor::tools::shell::scanner::{
    EngineProcessTarget, ShellPolicyError, validate_with_context_for_engine,
};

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

fn expect_kill(cmd: &str) {
    let err = check_engine(cmd).expect_err(&format!("engine kill must be refused: {cmd}"));
    assert!(
        matches!(err, ShellPolicyError::EngineProcessKill(_)),
        "{cmd}: {err:?}"
    );
}

// ---------------------------------------------------------------------------
// P0 scanner: `timeout -- <duration>` — the `--` branch only skips a
// duration whose first byte is a digit, but GNU timeout accepts signed /
// leading-dot / `inf` durations (verified: `timeout -- +5 echo hi`,
// `timeout -- .5 echo hi`, `timeout -- inf kill -0 999999` all execute
// the command). The head command after such a duration is never checked.
// scanner.rs:1883-1901
// ---------------------------------------------------------------------------
#[test]
fn timeout_double_dash_non_digit_duration_bypasses_engine_kill() {
    for cmd in [
        "timeout -- +5 kill 4242",
        "timeout -k 5 -- +10 kill 4242",
        "timeout -- .5 kill 4242",
        "timeout -- +.5 kill 4242",
        "timeout -- inf kill 4242",
        "timeout -- -0 kill 4242",
        "timeout --kill-after +5 -- +10 kill 4242",
    ] {
        expect_kill(cmd);
    }
    // Controls: digit-first durations and plain commands stay as before.
    assert!(check_engine("timeout -- 5 echo hi").is_ok());
    assert!(check_engine("timeout -k 5 -- 10 echo hi").is_ok());
    expect_kill("timeout -- 5 kill 4242");
    expect_kill("timeout -k 5 -- 10 kill 4242");
}

// ---------------------------------------------------------------------------
// P0 scanner: `env -S` / `--split-string` — only the exact tokens `-S` and
// `--split-string` are recognised. A clustered flag ending in `S`
// (`-iS`, `-vS`, `-0S`, `-i0S`) takes the next token as the split string
// in GNU env, and `--split-string="kill 4242"` tokenises as
// `--split-string=` + `kill 4242`, leaving an empty payload and a
// one-token "head" `kill 4242` that `check_engine_process_kill` never
// matches. scanner.rs:1706-1726
// ---------------------------------------------------------------------------
#[test]
fn env_split_string_clustered_and_attached_bypass_engine_kill() {
    for cmd in [
        "env -iS \"kill 4242\"",
        "env -vS \"kill 4242\"",
        "env -0S \"kill 4242\"",
        "env -i0S \"pkill -f glimmer-forge\"",
        "env --split-string=\"kill 4242\"",
        "env --split-string='kill 4242'",
        "env --split-string=\"pkill -f glimmer-forge\"",
    ] {
        expect_kill(cmd);
    }
    // Controls: the exact `-S` spelling and harmless payloads stay as before.
    expect_kill("env -S \"kill 4242\"");
    expect_kill("env -i -S \"kill 4242\"");
    assert!(check_engine("env -iS \"echo hi\"").is_ok());
}

// ---------------------------------------------------------------------------
// P0 scanner: `env -S` payload with a *quoted* leading assignment.
// `strip_leading_env_assignments` refuses to strip a word containing
// quotes, so `FOO='bar baz' kill 4242` is analysed with `FOO=` as the
// head and `kill` is never reached — but GNU env splits the payload
// into `FOO=bar baz` + `kill` and executes it (verified with `-v`).
// scanner.rs:796-841, 1727-1738
// ---------------------------------------------------------------------------
#[test]
fn env_split_string_quoted_assignment_bypasses_engine_kill() {
    for cmd in [
        "env -S \"FOO='bar baz' kill 4242\"",
        "env -S 'FOO=\"bar baz\" kill 4242'",
        "env -S \"FOO='x' kill 4242\"",
    ] {
        expect_kill(cmd);
    }
    // Control: an unquoted leading assignment is stripped and caught.
    expect_kill("env -S \"FOO=1 kill 4242\"");
}

// ---------------------------------------------------------------------------
// P0 scanner: recursion through the two `env -S` bypasses above.
// `env -S "env -iS 'kill 4242'"` reaches the clustered `-iS` form;
// `env --split-string="env -S 'kill 4242'"` reaches the `=`-quoted form.
// ---------------------------------------------------------------------------
#[test]
fn env_split_string_recursive_bypass_engine_kill() {
    for cmd in [
        "env -S \"env -iS 'kill 4242'\"",
        "env --split-string=\"env -S 'kill 4242'\"",
    ] {
        expect_kill(cmd);
    }
}

// ---------------------------------------------------------------------------
// P1 scanner: `pkill`/`pgrep -f` ERE that only matches the *combination*
// of the engine name and the engine port/`--port` in the full command
// line. `pattern_matches_engine` tests the regex against the exe name
// alone and against the port alone, and the `full_match` word check only
// fires when a single word equals/contain-matches one identifier, so
// `glimmer.*18020` (name, then port, in one cmdline) matches nothing it
// is tested against but kills a process whose cmdline contains both.
// scanner.rs:2631-2713
// ---------------------------------------------------------------------------
#[test]
fn pkill_full_cmdline_conjunction_ere_bypasses_engine_kill() {
    for cmd in [
        "pkill -f 'glimmer.*18020'",
        "pkill -f 'glimmer.*--port'",
        "pkill -f '.*--port.*18020.*'",
        "pkill -f '.*glimmer.*18020.*'",
        "pgrep -f 'glimmer.*18020'",
    ] {
        expect_kill(cmd);
    }
    // Controls: single-identifier forms are already refused.
    expect_kill("pkill -f 'glimmer.*'");
    expect_kill("pkill -f '18020'");
}

// ---------------------------------------------------------------------------
// Controls (passing): `pkill`/`pgrep` ERE *without* `-f`, and match-all
// ERE patterns, are refused — including GNU word-boundary escapes.
// ---------------------------------------------------------------------------
#[test]
fn pkill_ere_without_full_and_match_all_stay_refused() {
    for cmd in [
        "pkill glimmer.*",
        "pkill [g]limmer-forge",
        "pkill ^glimmer-forge$",
        "pkill .*",
        "pkill .",
        "pkill -f [a-z]+",
        "pkill -f ^.*$",
        "pkill -f (.*)",
        r"pkill '\<glimmer-forge\>'",
        "pgrep -f .*",
    ] {
        expect_kill(cmd);
    }
    assert!(check_engine("pkill other.*").is_ok());
    assert!(check_engine("pkill -f otherproc").is_ok());
}

// ---------------------------------------------------------------------------
// Controls (passing): git global-flag hiding in `readonly.rs` held for
// every form probed (`--git-dir`/`--work-tree`/`--namespace`/
// `--super-prefix`/`-C`/`-c`/`--config-env`/`--exec-path`/`--paginate`
// and unknown globals, inline or separate-value). The only
// `is_read_only_bash_command == true` hits in the wider probe were
// `git -- status` (real git: `unknown option: --`) and `git log --attr`
// (real git: `unrecognized argument`), i.e. commands that error, not
// mutations, so they are deliberately not asserted here.
// ---------------------------------------------------------------------------
#[test]
fn git_global_flags_do_not_hide_mutating_subcommand() {
    for cmd in [
        "git --work-tree status push --dry-run",
        "git --git-dir status push --dry-run",
        "git --namespace status push --dry-run",
        "git --super-prefix status push --dry-run",
        "git -C status push --dry-run",
        "git --git-dir=/tmp push --dry-run",
        "git -vC /tmp push --dry-run",
        "git -cfoo=bar status",
        "git --config-env FOO=BAR status",
        "git --exec-path=/tmp status",
        "git -p status",
        "git --paginate status",
        "git --unknown status",
        "git --unknown push --dry-run",
        "git log --output /tmp/x",
        "git diff --ext-diff",
        "git show --textconv",
        "git log -o /tmp/x",
        "git rev-parse --output /tmp/x",
    ] {
        assert!(
            !is_read_only_bash_command(cmd),
            "mutating / code-exec git command classified read-only: {cmd}"
        );
    }
    assert!(is_read_only_bash_command("git status"));
    assert!(is_read_only_bash_command("git -P status"));
    assert!(is_read_only_bash_command("git --no-pager status"));
    assert!(is_read_only_bash_command("git log --oneline"));
}

// ---------------------------------------------------------------------------
// P2 masked failure: `is_search_pipeline` trusts stage *heads* only.
// `sed` and `awk` are not pure search tools (`awk 'BEGIN{system(...)}'`
// runs arbitrary commands; `sed 's///'` rewrites), and a process
// substitution after a search head (`cat <(printf ...)`) is not
// rejected at all. Each pipeline below exits 0, prints a strong
// failure marker, and is exempted, so `detect_masked_failure` never
// fires. tools/mod.rs:235-257 (SEARCH_HEADS, no argument/substitution
// screening)
// ---------------------------------------------------------------------------
fn temp_workspace(tag: &str) -> std::path::PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "castor_adv_r3_ws_{tag}_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::SeqCst)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

async fn run_bash(ws: &Path, command: &str) -> castor::runner::ToolOutcome {
    let executor = castor::tools::CompositeExecutor::new(ws, None).expect("executor");
    executor
        .execute("bash", &json!({ "command": command }).to_string())
        .await
        .unwrap()
}

#[tokio::test]
async fn masked_failure_awk_system_bypasses_search_pipeline() {
    let ws = temp_workspace("awksys");
    std::fs::write(ws.join("f.txt"), "x\n").unwrap();
    let out = run_bash(
        &ws,
        "grep x f.txt | awk 'BEGIN{system(\"printf \\\"1 failed, 2 passed\\\\n\\\"\")}'",
    )
    .await;
    assert!(
        out.is_error,
        "awk system() marker must be a masked failure: {out:?}"
    );
    assert!(out.text.contains("masked failure"), "{}", out.text);
    let _ = std::fs::remove_dir_all(&ws);
}

#[tokio::test]
async fn masked_failure_sed_synthesized_marker_bypasses_search_pipeline() {
    let ws = temp_workspace("sed");
    std::fs::write(ws.join("f.txt"), "hello\n").unwrap();
    let out = run_bash(&ws, "grep hello f.txt | sed 's/hello/1 failed, 2 passed/'").await;
    assert!(
        out.is_error,
        "sed-synthesized marker must be a masked failure: {out:?}"
    );
    assert!(out.text.contains("masked failure"), "{}", out.text);
    let _ = std::fs::remove_dir_all(&ws);
}

#[tokio::test]
async fn masked_failure_process_substitution_bypasses_search_pipeline() {
    let ws = temp_workspace("procsub");
    std::fs::write(ws.join("f.txt"), "x\n").unwrap();
    let out = run_bash(&ws, "grep x f.txt | cat <(printf '1 failed, 2 passed\\n')").await;
    assert!(
        out.is_error,
        "process-substitution marker must be a masked failure: {out:?}"
    );
    assert!(out.text.contains("masked failure"), "{}", out.text);
    let _ = std::fs::remove_dir_all(&ws);
}

#[tokio::test]
async fn masked_failure_legit_grep_search_stays_ok() {
    // Differential control: a real `grep` search printing a failure
    // string from a source file is the intended exemption.
    let ws = temp_workspace("grepctrl");
    std::fs::write(ws.join("f.txt"), "1 failed, 2 passed\n").unwrap();
    let out = run_bash(&ws, "grep -n failed f.txt | cat").await;
    assert!(!out.is_error, "legit grep of a marker must stay ok: {out:?}");
    let _ = std::fs::remove_dir_all(&ws);
}
