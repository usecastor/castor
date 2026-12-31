//! Pre-spawn prompt lint for clear verification contradictions.
//!
//! A dispatch that supplies `test_command` (or that explicitly asks for a
//! verification command in prose) while the same prompt explicitly forbids
//! running tests or that command can never satisfy its own contract. The lint
//! is deliberately conservative: it only fires on an explicit prohibition
//! phrase whose target is the required verification command or tests /
//! verification in general, so ordinary prompts are unaffected.

use std::sync::OnceLock;

use regex::Regex;

/// Explicit prohibition phrases, normalized to lowercase and matched at word
/// boundaries. Each entry is `(pattern, display phrase)`.
const PROHIBITIONS: &[&str] = &[
    r"\bdo\s+not\s+run\b",
    r"\bdon'?t\s+run\b",
    r"\bnever\s+run\b",
    r"\bwithout\s+running\b",
    r"\bdo\s+not\s+test\b",
    r"\bdon'?t\s+test\b",
    r"\bnever\s+test\b",
    r"\bdo\s+not\s+execute\b",
    r"\bno\s+tests?\b",
    r"\bno\s+testing\b",
    r"\bno\s+verification\b",
    r"\bwithout\s+tests?\b",
    r"\bskip\s+(?:the\s+)?tests?\b",
];

/// Words that identify a prohibition as targeting verification in general
/// rather than a specific unrelated command.
const VERIFICATION_KEYWORDS: &[&str] = &[
    "test",
    "tests",
    "testing",
    "test suite",
    "unit test",
    "unit tests",
    "integration test",
    "integration tests",
    "pytest",
    "jest",
    "vitest",
    "mocha",
    "rspec",
    "ctest",
    "verification",
    "verify",
    "check",
    "checks",
];

/// Generic command runners whose bare name is too broad to identify a single
/// verification command (the full command / first two tokens carry the target).
const GENERIC_RUNNERS: &[&str] = &[
    "cargo",
    "npm",
    "pnpm",
    "yarn",
    "go",
    "dotnet",
    "mvn",
    "gradle",
    "make",
    "python",
    "python3",
    "py",
    "node",
    "deno",
    "bun",
    "bash",
    "sh",
    "zsh",
    "cmd",
    "pwsh",
    "powershell",
];

fn prohibition_regexes() -> &'static Vec<Regex> {
    static REGEXES: OnceLock<Vec<Regex>> = OnceLock::new();
    REGEXES.get_or_init(|| {
        PROHIBITIONS
            .iter()
            .map(|p| Regex::new(p).expect("valid prohibition regex"))
            .collect()
    })
}

fn normalize(text: &str) -> String {
    text.replace(['\u{2019}', '\u{2018}'], "'")
        .to_ascii_lowercase()
}

/// Split into sentence-like clauses on `.`, `!`, `?`, `;`, and newlines.
/// Comma clauses are handled inside [`prohibition_scope`].
fn sentences(prompt: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in prompt.chars() {
        if matches!(ch, '.' | '!' | '?' | ';' | '\n' | '\r') {
            if !cur.trim().is_empty() {
                out.push(cur.trim().to_string());
            }
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// The target portion of a sentence following a prohibition match. Stops at a
/// comma once the prohibition already has an object before it, so
/// `do not run the app, run cargo test` scopes the prohibition to `the app`,
/// while `do not, under any circumstances, run cargo test` keeps scanning.
fn prohibition_scope(after_match: &str) -> String {
    let trimmed = after_match.trim_start();
    let Some(comma) = trimmed.find(',') else {
        return trimmed.to_string();
    };
    let before = trimmed[..comma].trim();
    let filler: &[&str] = &[
        "under",
        "any",
        "all",
        "circumstances",
        "circumstance",
        "at",
        "ever",
        "please",
        "whatsoever",
        "absolutely",
        "on",
        "no",
        "account",
    ];
    let has_object = before
        .split_whitespace()
        .any(|w| !w.is_empty() && !filler.contains(&w.trim_matches(|c: char| !c.is_ascii_alphabetic())));
    if has_object {
        before.to_string()
    } else {
        trimmed.to_string()
    }
}

fn basename(token: &str) -> String {
    let raw = token
        .trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .replace('\\', "/");
    let base = raw.rsplit('/').next().unwrap_or(&raw).to_ascii_lowercase();
    base.strip_suffix(".exe").unwrap_or(&base).to_string()
}

fn command_signatures(test_command: &str) -> Vec<String> {
    let normalized = normalize(test_command.trim());
    let normalized = normalized.trim_matches(|c| c == '`' || c == '"' || c == '\'').to_string();
    if normalized.is_empty() {
        return Vec::new();
    }
    let tokens: Vec<String> = shlex::split(&normalized).unwrap_or_else(|| {
        normalized
            .split_whitespace()
            .map(|s| s.trim_matches(|c| c == '"' || c == '\'').to_string())
            .collect()
    });
    let mut sigs = vec![normalized.clone()];
    if tokens.len() >= 2 {
        sigs.push(format!("{} {}", tokens[0], tokens[1]));
    }
    if let Some(first) = tokens.first() {
        let base = basename(first);
        if !base.is_empty() && !GENERIC_RUNNERS.contains(&base.as_str()) {
            sigs.push(base.clone());
        }
        if matches!(base.as_str(), "python" | "python3" | "py")
            && let Some(pos) = tokens.iter().position(|t| t == "-m")
            && let Some(module) = tokens.get(pos + 1)
        {
            sigs.push(basename(module));
        }
    }
    // Also include any non-flag token that names a test runner directly
    // (`python -m pytest` -> `pytest`).
    for tok in &tokens {
        let base = basename(tok);
        if matches!(
            base.as_str(),
            "pytest" | "jest" | "vitest" | "mocha" | "rspec" | "ctest" | "unittest"
        ) {
            sigs.push(base);
        }
    }
    sigs.retain(|s| !s.is_empty());
    sigs.sort();
    sigs.dedup();
    sigs
}

fn backticked_commands(text: &str) -> Vec<String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"`([^`]+)`").expect("valid backtick regex"));
    re.captures_iter(text)
        .filter_map(|c| c.get(1).map(|m| normalize(m.as_str()).trim().to_string()))
        .filter(|s| !s.is_empty())
        .collect()
}

fn has_explicit_command(text: &str) -> bool {
    if !backticked_commands(text).is_empty() {
        return true;
    }
    static RUNNER_RE: OnceLock<Regex> = OnceLock::new();
    let re = RUNNER_RE.get_or_init(|| {
        Regex::new(
            r"\b(cargo|npm|pnpm|yarn|go|dotnet|mvn|gradle|make|pytest|jest|vitest|mocha|rspec|ctest|python3?|py|node|deno|bun|bash|sh|zsh|cmd|pwsh|powershell)\b",
        )
        .expect("valid runner regex")
    });
    re.is_match(text)
}

fn targets_verification(prohibition: &str, scope: &str, signatures: &[String]) -> bool {
    let scope_norm = normalize(scope);
    if signatures
        .iter()
        .any(|sig| !sig.is_empty() && scope_norm.contains(sig))
    {
        return true;
    }
    // If the prohibition names a different explicit command (`do not run
    // `cargo fmt`` while test_command is `pytest`), do not treat a generic
    // word inside that command as a prohibition of the test command.
    if has_explicit_command(&scope_norm) {
        return false;
    }
    if prohibition.contains("test")
        || prohibition.contains("verification")
        || prohibition.contains("verify")
    {
        return true;
    }
    VERIFICATION_KEYWORDS
        .iter()
        .any(|kw| scope_norm.contains(kw))
}

/// Find an explicit verification command required by the prompt prose (used
/// only when no `test_command` field was supplied).
fn required_command_from_prompt(prompt: &str) -> Option<String> {
    for sentence in sentences(prompt) {
        let lower = normalize(&sentence);
        if prohibition_regexes().iter().any(|re| re.is_match(&lower)) {
            continue;
        }
        // Backticked command in an affirmative run/verify sentence.
        if lower.contains("run") || lower.contains("verify") || lower.contains("check") {
            let backticks = backticked_commands(&sentence);
            if let Some(cmd) = backticks.into_iter().next() {
                return Some(cmd);
            }
        }
        static AFFIRMATIVE_RE: OnceLock<Regex> = OnceLock::new();
        let re = AFFIRMATIVE_RE.get_or_init(|| {
            Regex::new(
                r"\b(?:must|should|need\s+to|required\s+to|have\s+to|always|please)\s+(?:run|execute)\s+([a-z0-9_./\\:-]+(?:\s+[a-z0-9_./\\:-]+){0,3})",
            )
            .expect("valid affirmative regex")
        });
        if let Some(cap) = re.captures(&lower)
            && let Some(cmd) = cap.get(1)
        {
            let cmd = cmd.as_str().trim().trim_matches(|c| c == '"' || c == '\'');
            if !cmd.is_empty() {
                return Some(cmd.to_string());
            }
        }
        // `run the tests` / `run tests` phrase without a command.
        if lower.contains("run tests")
            || lower.contains("run the tests")
            || lower.contains("verify with tests")
            || lower.contains("must verify")
        {
            return Some("tests".to_string());
        }
    }
    None
}

/// Reject a prompt that clearly contradicts its verification contract.
///
/// Returns a descriptive error string on contradiction; `Ok(())` otherwise.
pub fn lint_verification_contract(
    prompt: &str,
    test_command: Option<&str>,
) -> Result<(), String> {
    let command = test_command.map(str::trim).filter(|c| !c.is_empty());
    let required = match command {
        Some(cmd) => cmd.to_string(),
        None => match required_command_from_prompt(prompt) {
            Some(cmd) => cmd,
            None => return Ok(()),
        },
    };
    let signatures = command_signatures(&required);
    for sentence in sentences(prompt) {
        let lower = normalize(&sentence);
        for re in prohibition_regexes() {
            for m in re.find_iter(&lower) {
                let scope = prohibition_scope(&lower[m.end()..]);
                if targets_verification(m.as_str(), &scope, &signatures) {
                    return Err(format!(
                        "prompt contradicts the required verification command `{required}`: \
                         the prompt contains the explicit prohibition `{matched}` targeting `{scope}`. \
                         Remove the prohibition, or omit the verification requirement/test_command.",
                        matched = m.as_str().trim(),
                        scope = scope.trim(),
                    ));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_explicit_prohibition_of_supplied_test_command() {
        for (prompt, cmd) in [
            ("Fix the bug. Do not run `cargo test`.", "cargo test"),
            ("Fix the bug. Don't run cargo test --lib.", "cargo test --lib"),
            ("Implement the change, without running pytest.", "pytest -q"),
            ("Update the code and do not test it.", "npm test"),
            ("Fix the issue (no tests required).", "go test ./..."),
        ] {
            let res = lint_verification_contract(prompt, Some(cmd));
            assert!(res.is_err(), "must reject: {prompt} / {cmd}");
            let err = res.unwrap_err();
            assert!(err.contains("contradicts"), "{err}");
            assert!(err.contains(cmd), "error must name command: {err}");
        }
    }

    #[test]
    fn rejects_generic_test_prohibition_with_supplied_command() {
        for prompt in [
            "Fix the bug. Do not run tests.",
            "Fix the bug. Don't run tests.",
            "Fix the bug without running tests.",
            "Fix the bug; no tests.",
            "Fix the bug (do not test).",
        ] {
            let err = lint_verification_contract(prompt, Some("python -m pytest -q")).unwrap_err();
            assert!(err.contains("contradicts"), "{prompt}: {err}");
        }
    }

    #[test]
    fn normal_prompts_are_unaffected() {
        for (prompt, cmd) in [
            ("Fix the bug and run cargo test.", Some("cargo test")),
            ("Do not modify the docs; run `cargo test --lib`.", Some("cargo test --lib")),
            ("Do not run the app. Run `pytest -q`.", Some("pytest -q")),
            ("Do not run migrations. Run tests with `go test ./...`.", Some("go test ./...")),
            ("Do not run `cargo fmt`; verify with `cargo test`.", Some("cargo test")),
            ("Fix the typo in README only.", None),
            ("Do not run tests; this is a documentation-only review.", None),
        ] {
            assert!(
                lint_verification_contract(prompt, cmd).is_ok(),
                "normal prompt must pass: {prompt} / {cmd:?}"
            );
        }
    }

    #[test]
    fn prompt_required_command_rejects_contradiction_without_field() {
        let err = lint_verification_contract(
            "You must run `cargo test` before finishing. Do not run cargo test.",
            None,
        )
        .unwrap_err();
        assert!(err.contains("contradicts"), "{err}");
        let err = lint_verification_contract(
            "You must run tests. Do not run tests.",
            None,
        )
        .unwrap_err();
        assert!(err.contains("contradicts"), "{err}");
    }

    #[test]
    fn prohibition_of_a_different_command_is_not_a_test_contradiction() {
        assert!(
            lint_verification_contract("Do not run `npm run lint`; run `cargo test`.", Some("cargo test"))
                .is_ok()
        );
    }
}
