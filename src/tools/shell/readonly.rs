//! Conservative classifier for provably read-only `bash` commands.
//!
//! A command qualifies for the concurrent Phase-1 read lane only when it is
//! a compound command (simple commands joined by `|`, `&&`, `||`, or `;`)
//! whose every simple-command segment resolves to an explicit read-only
//! allowlist program, contains no redirection, backgrounding, substitution,
//! globbing, grouping, or escapes, and has no flags outside the per-program
//! allowlists. Literal quoting is understood by the lexer so quoted arguments
//! cannot hide operators; anything the classifier is not certain about stays
//! on the serialized Phase-3 barrier (fail-closed).

use super::scanner;

/// Programs whose every invocation is a pure read.
const UNCONDITIONAL: &[&str] = &[
    "ls", "cat", "head", "tail", "wc", "pwd", "echo", "rg", "grep",
];

/// Read-only subcommands (and, for multi-word tools, the read-only actions
/// beneath them). The parent program may also accept mutating subcommands,
/// so only these spellings qualify.
const SUBCOMMANDS: &[(&str, &[&str], &[&str])] = &[
    ("gh", &["pr", "issue"], &["view", "list", "show"]),
    ("cargo", &["tree", "metadata"], &[]),
];

/// Flags accepted per program (exact match, before `=` splitting). Every
/// other flag on an allowlisted program disqualifies the command: an
/// unlisted flag's semantics are unknown, and unknown means serialized.
const FLAGS: &[(&str, &[&str])] = &[
    (
        "ls",
        &[
            "-a",
            "-l",
            "-A",
            "-R",
            "-r",
            "-S",
            "-t",
            "-h",
            "--all",
            "--human-readable",
            "--recursive",
            "--almost-all",
            "--ignore-backups",
        ],
    ),
    (
        "head",
        &[
            "-n",
            "-c",
            "-q",
            "--lines",
            "--bytes",
            "--quiet",
            "--verbose",
        ],
    ),
    (
        "tail",
        &[
            "-n",
            "-c",
            "-q",
            "--lines",
            "--bytes",
            "--quiet",
            "--verbose",
        ],
    ),
    (
        "wc",
        &[
            "-l", "-c", "-w", "-m", "--lines", "--bytes", "--words", "--chars",
        ],
    ),
    (
        "rg",
        &[
            "-n",
            "-F",
            "-w",
            "-v",
            "-e",
            "-A",
            "-B",
            "-C",
            "--line-number",
            "--fixed-strings",
            "--word-regexp",
            "--invert-match",
            "--regexp",
            "--after-context",
            "--before-context",
            "--context",
        ],
    ),
    (
        "grep",
        &[
            "-n",
            "-r",
            "-R",
            "-F",
            "-w",
            "-v",
            "-c",
            "-l",
            "-e",
            "-A",
            "-B",
            "-C",
            "--line-number",
            "--recursive",
            "--fixed-strings",
            "--word-regexp",
            "--invert-match",
            "--count",
            "--files-with-matches",
            "--regexp",
            "--after-context",
            "--before-context",
            "--context",
        ],
    ),
    (
        "gh",
        &[
            "--repo", "--limit", "--json", "--state", "--author", "--base", "--head",
        ],
    ),
    (
        "cargo",
        &[
            "--quiet",
            "--offline",
            "--manifest-path",
            "--all-features",
            "--no-default-features",
            "--no-deps",
        ],
    ),
];

fn flag_allowlist(program: &str) -> Option<&'static [&'static str]> {
    FLAGS
        .iter()
        .find(|(name, _)| *name == program)
        .map(|(_, flags)| *flags)
}

fn subcommand_allowlist(
    program: &str,
) -> Option<(&'static [&'static str], &'static [&'static str])> {
    SUBCOMMANDS
        .iter()
        .find(|(name, _, _)| *name == program)
        .map(|(_, subs, actions)| (*subs, *actions))
}

/// Strip the path (and `.exe`) from a program token, matching how the
/// scanner resolves command names.
fn program_name(token: &str) -> String {
    scanner::command_name(token)
}

/// Flags that turn a read-only `git` subcommand into a mutating or
/// arbitrary-code-execution invocation (`git log --output=/etc/passwd`,
/// `git diff --ext-diff`, `git -c core.pager=... status`,
/// `git diff --textconv`, `git --exec-path=... status`): never qualify for
/// the read lane. Includes external-driver flags (`--external-diff`,
/// `--ext-diff`, `--textconv`), config injection (`-c`, `--config-env`),
/// helper resolution (`--exec-path`), transport handlers
/// (`--upload-pack`, `--receive-pack`), and pager invocation
/// (`--paginate`), whether the flag carries its value inline (`=`) or in
/// the following token.
const GIT_DISQUALIFYING_FLAGS: &[&str] = &[
    "--output",
    "--external-diff",
    "--ext-diff",
    "--textconv",
    "--config-env",
    "--exec-path",
    "--upload-pack",
    "--receive-pack",
    "--paginate",
];

fn git_flag_disqualifies(tok: &str, before_subcommand: bool) -> bool {
    let name = tok.split('=').next().unwrap_or(tok);
    if GIT_DISQUALIFYING_FLAGS.contains(&name) {
        return true;
    }
    // `-c` (global config override), `-o` (short `--output` on log/diff/show),
    // and global `-p` (paginate, before the subcommand) in separate, attached,
    // or short-flag cluster form. Case-sensitive: `-C` (work-tree) is distinct.
    if name.starts_with('-') && !name.starts_with("--") && name.len() > 1 {
        return name[1..]
            .chars()
            .any(|c| c == 'c' || c == 'o' || (before_subcommand && c == 'p'));
    }
    false
}

fn is_bare_program_token(token: &str) -> bool {
    !token.is_empty()
        && !token.contains('/')
        && !token.contains('\\')
        && !token.to_ascii_lowercase().ends_with(".exe")
}

/// The first positional (non-flag, non-flag-value) tokens of a segment, so
/// subcommand allowlists can be checked without tripping on arguments.
fn positional_tokens(tokens: &[String]) -> Vec<&str> {
    let mut out = Vec::new();
    let mut expect_value = false;
    for tok in tokens {
        if expect_value {
            expect_value = false;
            continue;
        }
        if tok.starts_with('-') {
            // `-n 5` style flags consume the next token; `--flag=value`
            // and single-dash short clusters do not.
            let takes_value = matches!(
                tok.as_str(),
                "-n" | "-c"
                    | "-A"
                    | "-B"
                    | "-C"
                    | "-e"
                    | "--manifest-path"
                    | "--repo"
                    | "--limit"
                    | "--lines"
                    | "--bytes"
                    | "--after-context"
                    | "--before-context"
                    | "--context"
                    | "--regexp"
            );
            expect_value = takes_value && !tok.contains('=');
            continue;
        }
        out.push(tok.as_str());
    }
    out
}

fn segment_is_read_only(tokens: &[String]) -> bool {
    if tokens.is_empty() {
        return false;
    }
    // Path-qualified programs (`./ls`, `/bin/rm`, `/usr/bin/git`, `ls.exe`)
    // may execute an arbitrary binary or planted script instead of the system
    // utility; never treat them as provably read-only.
    if !is_bare_program_token(&tokens[0]) {
        return false;
    }
    let program = program_name(&tokens[0]);

    if program == "git" {
        // `git` itself spans read and write subcommands; only an explicit
        // read-only subcommand (the first positional token) qualifies, and
        // output-writing / external-diff / global paginate flags disqualify.
        //
        // Global options before the subcommand may consume a separate
        // value token (`-C <path>`, `--git-dir <path>`, `--work-tree
        // <path>`, `--namespace <name>`, `--super-prefix <prefix>`, ...).
        // That value must be consumed here, not mistaken for the
        // subcommand: `git --work-tree status push` treats `status` as
        // the work-tree value and `push` as the (mutating) subcommand.
        // Unknown global flags before the subcommand fail closed: an
        // unrecognised flag may take a value, so assuming it is boolean
        // could again hide the real subcommand. After the subcommand,
        // flags belong to the subcommand and are only screened for
        // disqualifying forms.
        let rest = &tokens[1..];
        let mut before_sub = true;
        let mut seen_double_dash = false;
        let mut expect_value = false;
        let mut sub: Option<String> = None;
        for t in rest {
            if expect_value {
                expect_value = false;
                continue;
            }
            let is_flag = t.len() > 1 && t.starts_with('-') && !(before_sub && seen_double_dash);
            if is_flag {
                if t == "--" && before_sub {
                    seen_double_dash = true;
                    continue;
                }
                if git_flag_disqualifies(t, before_sub) {
                    return false;
                }
                if !before_sub {
                    // Subcommand flag: only the disqualifying screen above
                    // applies; its value (if any) cannot hide the
                    // subcommand, which was already captured.
                    continue;
                }
                if let Some(long) = t.strip_prefix("--") {
                    let (flag_name, has_inline) = match long.split_once('=') {
                        Some((name, _)) => (name, true),
                        None => (long, false),
                    };
                    if has_inline {
                        // Inline values are self-contained; only known
                        // global value-taking flags may carry one.
                        if matches!(
                            flag_name,
                            "git-dir" | "work-tree" | "namespace" | "super-prefix"
                        ) {
                            continue;
                        }
                        return false;
                    }
                    match flag_name {
                        "git-dir" | "work-tree" | "namespace" | "super-prefix" => {
                            expect_value = true;
                        }
                        "bare" | "no-pager" | "no-replace-objects" | "replace-objects"
                        | "no-lazy-fetch" | "lazy-fetch" | "no-optional-locks"
                        | "optional-locks" | "no-advice" | "advice" | "version" | "help"
                        | "html-path" | "man-path" | "info-path" | "literal-pathspecs"
                        | "no-literal-pathspecs" | "glob-pathspecs" | "no-glob-pathspecs"
                        | "noglob-pathspecs" | "no-noglob-pathspecs" | "icase-pathspecs"
                        | "no-icase-pathspecs" | "not-pathspecs" | "no-not-pathspecs"
                        | "list-cmds" => {}
                        _ => return false,
                    }
                    continue;
                }
                // Short-flag cluster: `-C` takes a value (attached if
                // characters follow it, otherwise the next token); `-v`,
                // `-h`, and `-P` are boolean. Anything else fails closed.
                let mut chars = t[1..].chars();
                let mut ok_cluster = true;
                let mut consume_next = false;
                while let Some(c) = chars.next() {
                    match c {
                        'C' => {
                            if chars.next().is_none() {
                                consume_next = true;
                            }
                            break;
                        }
                        'v' | 'h' | 'P' => {}
                        _ => {
                            ok_cluster = false;
                            break;
                        }
                    }
                }
                if !ok_cluster {
                    return false;
                }
                if consume_next {
                    expect_value = true;
                }
                continue;
            }
            if before_sub {
                sub = Some(t.to_ascii_lowercase());
                before_sub = false;
                seen_double_dash = false;
            }
            // Non-flag tokens after the subcommand are its arguments.
        }
        return matches!(
            sub.as_deref(),
            Some("status" | "log" | "diff" | "show" | "rev-parse")
        );
    }

    if let Some((subs, actions)) = subcommand_allowlist(&program) {
        // Only the subcommand and the action tokens are positionally
        // meaningful; trailing operands (issue numbers, paths) are inert.
        // Flags, however, must be allowlisted for the program: an unlisted
        // flag (e.g. `gh … --web`) disqualifies the segment.
        let allowed_flags = flag_allowlist(&program).unwrap_or(&[]);
        let mut expect_value = false;
        for tok in &tokens[1..] {
            if expect_value {
                expect_value = false;
                continue;
            }
            if !tok.starts_with('-') {
                continue;
            }
            let name = tok.split('=').next().unwrap_or(tok);
            if !allowed_flags.contains(&name) {
                return false;
            }
            expect_value = matches!(
                name,
                "--repo"
                    | "--limit"
                    | "--manifest-path"
                    | "--after-context"
                    | "--before-context"
                    | "--context"
                    | "--regexp"
            );
        }
        // Plain operands (issue numbers, paths, `--no-deps`-style longs
        // already checked above) are inert for the subcommand decision.
        let positionals = positional_tokens(&tokens[1..]);
        return match positionals.first() {
            Some(sub) => {
                let sub = sub.to_ascii_lowercase();
                if !subs.contains(&sub.as_str()) {
                    return false;
                }
                match (positionals.get(1), actions.is_empty()) {
                    // Single-word subcommands (`cargo tree`) carry no action.
                    (_, true) => true,
                    // `gh pr view` / `gh issue list`: the action must be
                    // allowlisted; `gh pr merge` fails here.
                    (Some(action), false) => {
                        actions.contains(&action.to_ascii_lowercase().as_str())
                    }
                    (None, false) => false,
                }
            }
            None => false,
        };
    }

    if !UNCONDITIONAL.contains(&program.as_str()) {
        return false;
    }
    let allowed_flags: &[&str] = flag_allowlist(&program).unwrap_or(&[]);

    // Unconditionally read-only programs: flags must be allowlisted; plain
    // operands (paths, patterns) are accepted — the compound lexer already
    // rejected metacharacters, so operands here are inert literal tokens.
    // The POSIX legacy bare-number forms (`tail -20`, `head -5`) are
    // accepted as numeric operands of the count flags.
    let mut expect_value = false;
    for tok in &tokens[1..] {
        if expect_value {
            expect_value = false;
            continue;
        }
        if tok.starts_with('-') {
            let name = tok.split('=').next().unwrap_or(tok);
            if !allowed_flags.contains(&name) {
                // Legacy `head -N` / `tail -N`: the digits are the count.
                let digits = &name[1..];
                if !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) {
                    continue;
                }
                return false;
            }
            expect_value = matches!(name, "-n" | "-c" | "-A" | "-B" | "-C" | "-e");
        }
    }
    true
}

/// Top-level compound-command operators the classifier understands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CompoundOp {
    Pipe,
    And,
    Or,
    Semi,
}

/// A lexed compound-command token: a literal word (quotes stripped) or a
/// top-level operator.
#[derive(Debug, PartialEq, Eq)]
enum CompoundToken {
    Word(String),
    Op(CompoundOp),
}

/// Lex a command line into literal words and the small set of understood
/// compound operators.
///
/// Conservative by construction:
/// - Expansion, redirection, globbing, grouping, history, comments, escapes,
///   and control whitespace are rejected everywhere, even inside quotes.
/// - Single and double quotes only group literal text; they are stripped and
///   never introduce expansion. Unbalanced quotes reject the command.
/// - `|`, `||`, `&&`, and `;` are recognized only outside quotes. A lone `&`
///   (backgrounding) rejects the command.
fn lex_compound(cmd: &str) -> Option<Vec<CompoundToken>> {
    if cmd.chars().any(|c| {
        matches!(
            c,
            '$' | '`'
                | '>'
                | '<'
                | '*'
                | '?'
                | '['
                | ']'
                | '{'
                | '}'
                | '!'
                | '('
                | ')'
                | '~'
                | '#'
                | '\\'
                | '\n'
                | '\r'
                | '\t'
        )
    }) {
        return None;
    }

    let mut tokens = Vec::new();
    let mut word = String::new();
    let mut has_word = false;
    let mut quote: Option<char> = None;
    let mut chars = cmd.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(q) = quote {
            if c == q {
                quote = None;
            } else {
                word.push(c);
            }
            continue;
        }
        match c {
            '\'' | '"' => {
                quote = Some(c);
                has_word = true;
            }
            ' ' => {
                if has_word {
                    tokens.push(CompoundToken::Word(std::mem::take(&mut word)));
                    has_word = false;
                }
            }
            '|' => {
                if has_word {
                    tokens.push(CompoundToken::Word(std::mem::take(&mut word)));
                    has_word = false;
                }
                if chars.peek() == Some(&'|') {
                    chars.next();
                    tokens.push(CompoundToken::Op(CompoundOp::Or));
                } else {
                    tokens.push(CompoundToken::Op(CompoundOp::Pipe));
                }
            }
            '&' => {
                if chars.peek() != Some(&'&') {
                    // A single `&` backgrounds the pipeline: a side effect.
                    return None;
                }
                if has_word {
                    tokens.push(CompoundToken::Word(std::mem::take(&mut word)));
                    has_word = false;
                }
                chars.next();
                tokens.push(CompoundToken::Op(CompoundOp::And));
            }
            ';' => {
                if has_word {
                    tokens.push(CompoundToken::Word(std::mem::take(&mut word)));
                    has_word = false;
                }
                tokens.push(CompoundToken::Op(CompoundOp::Semi));
            }
            _ => {
                word.push(c);
                has_word = true;
            }
        }
    }
    if quote.is_some() {
        return None;
    }
    if has_word {
        tokens.push(CompoundToken::Word(word));
    }
    Some(tokens)
}

/// Split a lexed compound command into simple-command segments. Every
/// operator must sit between two non-empty segments: a leading, trailing, or
/// doubled operator rejects the command.
fn split_segments(tokens: &[CompoundToken]) -> Option<Vec<Vec<String>>> {
    if tokens.is_empty() {
        return None;
    }
    let mut segments = Vec::new();
    let mut current: Vec<String> = Vec::new();
    for token in tokens {
        match token {
            CompoundToken::Word(word) => current.push(word.clone()),
            CompoundToken::Op(_) => {
                if current.is_empty() {
                    return None;
                }
                segments.push(std::mem::take(&mut current));
            }
        }
    }
    if current.is_empty() {
        return None;
    }
    segments.push(current);
    Some(segments)
}

/// Pure decision: may this `bash` command run in the concurrent Phase-1
/// read lane instead of the serialized Phase-3 barrier?
///
/// The command qualifies only when:
/// - it is a compound command of simple commands joined by `|`, `&&`, `||`,
///   or `;` (no leading/trailing/doubled operators, no redirection,
///   backgrounding, substitution, globbing, grouping, escapes, or control
///   whitespace; literal single/double quotes are allowed but never hide
///   any of those),
/// - every simple-command segment starts with an allowlisted read-only
///   program (`git status/log/diff/show/rev-parse`, `rg`, `grep`, `ls`,
///   `cat`, `head`, `tail`, `wc`, `pwd`, `echo`, `gh pr/issue`,
///   `cargo tree/metadata`),
/// - every flag on an allowlisted program is itself allowlisted.
///
/// Unknown constructs fail closed to the serialized lane.
/// `run_in_background` is the caller's responsibility to exclude (a background
/// spawn never reaches this lane); this function classifies the command text.
pub fn is_read_only_bash_command(command: &str) -> bool {
    let cmd = command.trim();
    if cmd.is_empty() {
        return false;
    }
    let Some(tokens) = lex_compound(cmd) else {
        return false;
    };
    let Some(segments) = split_segments(&tokens) else {
        return false;
    };
    segments.iter().all(|segment| segment_is_read_only(segment))
}

#[cfg(test)]
mod tests {
    use super::is_read_only_bash_command as ok;

    #[test]
    fn allowlisted_commands_qualify() {
        for cmd in [
            "git status",
            "git log --oneline -20",
            "git diff HEAD",
            "git show HEAD:src/main.rs",
            "git rev-parse HEAD",
            "rg -n TODO src",
            "grep -r pattern .",
            "ls -l -a",
            "cat src/main.rs",
            "head -n 50 Cargo.toml",
            "tail -20 out.log",
            "wc -l src/lib.rs",
            "pwd",
            "echo hello",
            "gh pr view 42",
            "gh issue list --limit 20",
            "cargo tree",
            "cargo metadata --no-deps",
            // Pipelines of allowlisted segments.
            "git log --oneline | head -5",
            "rg -n foo src | wc -l",
        ] {
            assert!(ok(cmd), "must qualify: {cmd}");
        }
    }

    #[test]
    fn redirections_and_substitutions_are_rejected() {
        for cmd in [
            "echo hi > out.txt",
            "echo hi >> out.txt",
            "cat a | tee b",
            "echo $(whoami)",
            "echo `whoami`",
            "(ls)",
            "ls > /dev/null",
            "cat < input",
        ] {
            assert!(!ok(cmd), "must be rejected: {cmd}");
        }
    }

    #[test]
    fn safe_compound_commands_qualify() {
        for cmd in [
            "ls; pwd",
            "ls && pwd",
            "ls || pwd",
            "git status && git diff --stat",
            "ls | head -5; pwd",
            "rg -n foo src | wc -l && echo done",
            "cat Cargo.toml | head -n 5 && wc -l Cargo.toml",
            "git log --oneline | head -5 || echo empty",
            // Literal quoting: quotes only group text and never hide an
            // operator or a forbidden construct.
            "rg -n \"TODO\" src",
            "grep 'needle' src/lib.rs | wc -l",
            "echo 'a|b' && echo \"c && d\"",
            // Operators need no surrounding whitespace.
            "ls&&pwd",
            "ls|head -1;git status",
        ] {
            assert!(ok(cmd), "must qualify: {cmd}");
        }
    }

    #[test]
    fn unsafe_compound_commands_are_rejected() {
        for cmd in [
            // One unsafe segment poisons the whole compound command.
            "ls && rm -rf target",
            "pwd; rm -rf target",
            "git status || git push",
            "ls | tee out.txt",
            "git status && cargo build",
            "ls && gh pr merge 1",
            // Substitution / redirection / background / grouping / globbing
            // anywhere in a compound command rejects it.
            "ls && echo $(whoami)",
            "ls && echo `whoami`",
            "ls && echo hi > out.txt",
            "ls && echo hi >> out.txt",
            "ls && cat < input",
            "ls & pwd",
            "ls && (pwd)",
            "ls && { pwd; }",
            "ls && echo *",
            "ls && echo $HOME",
            "ls && echo {a..b}",
            // Malformed or incomplete operator structure fails closed.
            "ls &&",
            "&& ls",
            "ls |",
            "| ls",
            "ls ;; pwd",
            "ls | | head",
            "ls && && pwd",
            "ls || || pwd",
            "ls;",
            // Unbalanced quotes and forbidden constructs inside quotes.
            "ls && echo 'unterminated",
            "ls && echo \"unterminated",
            "ls && echo \"a > b\"",
            "ls && echo '$HOME'",
        ] {
            assert!(!ok(cmd), "must be rejected: {cmd}");
        }
    }

    #[test]
    fn non_allowlisted_and_mutating_programs_are_rejected() {
        for cmd in [
            "rm -rf target",
            "cargo build",
            "cargo test",
            "git commit -m x",
            "git push",
            "gh pr merge 1",
            "gh repo delete x",
            "sudo ls",
            "python -c print(1)",
            "npm install",
        ] {
            assert!(!ok(cmd), "must be rejected: {cmd}");
        }
    }

    #[test]
    fn unknown_flags_and_globs_are_rejected() {
        for cmd in [
            "ls --delete",
            "rg --pre x",
            "grep -P pattern",
            "cat *.rs",
            "ls ?.txt",
            "head -n50 file",
            "ls ~",
            "echo $HOME",
            "echo {a..b}",
            "git status > out.txt",
            // Output-writing / external-diff flags turn a read-only git
            // subcommand into a write or arbitrary-code-execution path.
            "git log --output=/etc/passwd",
            "git diff --ext-diff",
            "git diff --external-diff",
            "git diff --textconv",
            "git -c core.pager=cat status",
            "git -cfoo=bar status",
            "git --config-env FOO status",
            "git --config-env=FOO status",
            "git --exec-path /evil status",
            "git --exec-path=/evil status",
            "git --upload-pack evil status",
            "git --receive-pack evil status",
            "git log --paginate",
            "git status --paginate",
            "git show --output=x",
            // `--web` is no longer an allowlisted gh flag.
            "gh pr view --web",
        ] {
            assert!(!ok(cmd), "must be rejected: {cmd}");
        }
    }

    #[test]
    fn empty_and_interactive_commands_are_rejected() {
        assert!(!ok(""));
        assert!(!ok("   "));
        // `-i` is not on any allowlist: an interactive or case-insensitive
        // unknown-mode flag disqualifies the segment.
        assert!(!ok("grep -i pattern file"));
        assert!(!ok("rg -i foo"));
    }
}
