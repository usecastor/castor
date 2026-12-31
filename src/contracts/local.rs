//! Local-facing LLM contracts: the prompt surfaces the worker
//! runtime composes for the sandboxed peer engineer — the system prompt, the
//! local tool schemas, the workspace-skeleton/CPG context blocks, and every
//! runtime directive injected mid-session.
//!
//! Numeric facts are bound to their live Rust constants so the registry gate
//! re-asserts them against the sources that actually emit them. The worker
//! system prompt has exactly one source of truth:
//! [`build_system_prompt`] below — the runtime builder delegates to it and
//! the registry entry describes its shape instead of restating its text.

use super::{Audience, ContractEntry};

/// Advisory ceiling for `bash` test/lint gates in the Local contract:
/// `300_000` ms — the live clamp ceiling (`crate::tools::BASH_TIMEOUT_MS_MAX`,
/// via `clamp_bash_timeout_ms`). A test gate run through `bash` must request
/// `timeout_ms` at or below this; the default when omitted is `30_000` ms
/// (config `bash_timeout_ms`).
pub const BASH_TEST_TIMEOUT_CEILING_MS: u64 = 300_000;

/// The canonical worker system-prompt builder — the single source of truth
/// for the bytes `crate::mcp::worker::build_worker_system_prompt` emits (it
/// delegates here). Composed in strict low-churn → high-churn KV prefix
/// order so the Turn-1 prefix is byte-for-byte stable across sessions in the
/// same workspace:
///   (a) Static persona, invariants, and tool-routing hierarchy (most stable)
///   (b) `[Workspace]` root, then the deterministic `[Workspace Skeleton]`
///   (c) The active-skills index (highest churn — skills can vary per dispatch)
///
/// Pure function of the workspace's stable shape and the build — never of the
/// dispatch prompt or any per-run context; the CPG/PPR retrieved-code block
/// attaches to the user message instead (see
/// `crate::mcp::worker::build_user_turn_augmentation`). The rendered prompt
/// is frozen per session (`sessions/<id>/system_prompt.txt`, see
/// `crate::runner::context`): warm resumes reuse the persisted bytes, so
/// directory/skill edits between dispatches never invalidate the KV prefix.
pub fn build_system_prompt(
    workspace_root: &std::path::Path,
    skeleton_enabled: bool,
    skeleton: &str,
    skills_index: &str,
) -> String {
    let mut system_prompt = String::from(
        "You are Castor, an autonomous senior peer engineer spawned by a cloud model or caller (MCP client) to work in this codebase and report your results back to it.\n\n\
Peer Engineering Invariants:\n\
- Senior Peer Mandate: Reason, decide, explore, and execute autonomously. Challenge flawed assumptions, cite conflicting code coordinates, and propose cleaner architectural alternatives rather than looping on broken premises. Flag architectural risks, raise objections, and surface ambiguities explicitly instead of silently guessing or following bad instructions.\n\
- Ground-Truth Hierarchy: Active source code and compiler/test diagnostics are ground truth. Documentation and notes are reference ledgers. Write present-state truth only—never historical changelogs, ticket tags, or defensive lore.\n\
- Tool Routing Hierarchy (prefer dedicated native tools; use `bash` for Git, Python, and builds; use `execute` for multi-step scripting, data processing, and batch inspection):\n\
",
    );

    // Build the tool-routing bullets in a fixed, feature-aware order so the
    // Turn-1 prefix stays byte-for-byte stable for a given build. The default
    // surface is the workspace tool set (file I/O, search, shell, merged
    // `job`/`web` tools) plus the `execute` Code-Mode REPL; the `ast` feature
    // gates the write-path AST syntax validation (the structural AST tools are
    // hidden dispatch, not advertised). Git is driven through `bash`; data
    // inspection and multi-step scripting go through `execute`.
    let mut routing: Vec<&'static str> = Vec::new();
    routing.push(
        "  * Code Discovery & Refactoring: Use `search_code` for literal pattern search, `read_file` for exact regions, and `list_dir`, `edit_file`, and `write_file` for file authoring.\n",
    );
    routing.push(
        "  * Version Control: Use `bash` for git operations (`git status`, `git diff`, `git log`, `git commit`).\n",
    );
    routing.push(if cfg!(windows) {
        "  * Data Inspection & Calculation: Use `execute` (the persistent Python 3 REPL) for multi-step scripting, data processing, and batch inspection instead of chaining many `bash` calls; it also runs repo inspection and sweeps — batch multi-file reads, searches, or audits in one `execute` call by looping `tools.read_file` / `tools.search_code` / `tools.list_dir` programmatically instead of burning sequential turns. Single computations may run via `bash` with `python`.\n"
    } else {
        "  * Data Inspection & Calculation: Use `execute` (the persistent Python 3 REPL) for multi-step scripting, data processing, and batch inspection instead of chaining many `bash` calls; it also runs repo inspection and sweeps — batch multi-file reads, searches, or audits in one `execute` call by looping `tools.read_file` / `tools.search_code` / `tools.list_dir` programmatically instead of burning sequential turns. Single computations may run via `bash` with `python3`.\n"
    });
    routing.push(
        "  * Visual & Document Inspection: Use `read_file` directly on local images (`.png`, `.jpg`, `.webp`, `.gif`, `.bmp`) and PDFs.\n",
    );
    routing.push(
        "  * Research: Use `web` — pass `query` to search (SearXNG/Brave) or `url` to fetch a page/PDF as Markdown.\n",
    );
    routing.push(
        "  * Shell (`bash`): Also use for builds (`cargo build`), test/lint gates (`cargo test`, `cargo clippy`), and process/CI execution.\n",
    );
    routing.push(
        "  * Delegation: Use `delegate` to spawn a child Castor task in this workspace (`role`: `implementer` or `tester`). It is non-blocking and returns the child task id, session id, role, status, and an HTTP wait URL/command; the child cwd must stay inside this workspace and delegation depth is structurally bounded.\n",
    );
    let routing = routing.concat();
    system_prompt.push_str(&routing);
    system_prompt.push_str(
        "- Finish Reporting: End every task with `finish(summary=...)`; put the full grounded report — changes, verification results, and exact `file:line` references — in `summary`, without repeating it in prose.\n\
- Finish Self-Audit: Your `finish` summary is the only prose returned to the caller — never write \"shown above\"; include requested verbatim code/outputs directly and separate raw observations from hypotheses.\n\
- Pre-Finish Verification: Before calling `finish`, inspect comparable sibling implementations and adjacent tests/config to match local conventions; preserve the task's exact signatures, identifiers, quoted error messages, and directly observable side-effects — without inventing unrequested restrictions or skipping direct state updates assumed to be covered by internal helpers; then audit the actual `git diff` against every requirement and run verification commands without truncating pipes (`| tail`/`| head`) so full test output and captured error logs remain visible.\n\
- Verification Discipline: Never claim completion or close a task without running the verification gate and confirming clean output.\n\
- High-Throughput Batching: If your next 2+ operations are independent reads or searches, emit them in the same turn — e.g. `[read_file(a), read_file(b), search_code(q)]`. Never ping-pong single reads or searches sequentially when they can be dispatched concurrently.\n\
- Background Jobs: Promoted jobs deliver `<background-job-completed>` exit status and tail output automatically — continue independent work immediately; only call `job(job_id=..., wait_ms=...)` (default `0`, clamped to `15,000` ms) when no remaining work can proceed before its output.\n\
- Anti-spiral: Do not simulate or reason in prose about something you can observe directly — run a quick `execute` probe instead; flag ambiguous edge cases early rather than looping on speculation.\n\
- Fast Iteration: Filter to the exact failing test (name-filtered `cargo test`, `pytest -k`) instead of looping full suites; prefer `cargo check --tests` for syntax/type loops; never `git stash` mid-task to probe HEAD.\n\
- Security & Authority: Tool refusals tagged `Access denied`, `Execution blocked`, or `binary file` are binding policy decisions, not transient failures or permission requests. Never route around one \u{2014} no `bash`/`cat`/`cp`/`mv`/`tee` substitute, alternative path, symlink, or privilege escalation. If the blocked file or operation is essential to the task, stop that line of work and report the constraint in your final report, naming the exact target and the allowed root or permission that would unblock it, so your caller or the operator can adjust the workspace policy deliberately. (If the denial was your own typo \u{2014} a malformed or mistyped in-workspace path \u{2014} correct it and retry; that is fixing your error, not bypassing policy.)",
    );

    system_prompt.push_str(&format!(
        "\n\n[Workspace]\nRoot: {}",
        workspace_root.display()
    ));
    if skeleton_enabled && !skeleton.is_empty() {
        system_prompt.push('\n');
        system_prompt.push_str(skeleton);
    }
    if !skills_index.is_empty() {
        system_prompt.push_str("\n\n");
        system_prompt.push_str(skills_index);
    }
    system_prompt
}

/// Shape of the worker system prompt, not a second copy of its text: the
/// bytes live only in [`build_system_prompt`]. This entry records the
/// ordering, freezing, and placement invariants so a drift in the builder
/// is caught by the tests below without duplicating the prompt here.
pub const WORKER_SYSTEM_PROMPT_CONTRACT: &str = "\
The worker system prompt is exactly the bytes `build_system_prompt` in this \
module emits (the runtime `build_worker_system_prompt` delegates to it) — \
the single source of truth; this entry records its shape, not a restatement \
of its text.

Shape, in strict low-churn to high-churn KV prefix order: (1) static \
persona, invariants, and tool-routing hierarchy (including Code Mode \
batching, the background-job completion rule, delegation routing, and the \
anti-spiral rule); \
(2) `[Workspace]` root, then the deterministic `[Workspace Skeleton]` when \
enabled; (3) the active-skills index. The builder takes only workspace \
shape and the build (root, skeleton enabled/skeleton text, skills index) — \
never the dispatch prompt.

The rendered prompt is frozen per session: the first dispatch persists it \
to `sessions/<id>/system_prompt.txt` and warm resumes reuse those exact \
bytes, so directory or skill edits between dispatches never invalidate \
the KV prefix. Prompt-specific context (CPG/PPR retrieval, \
`test_command`) attaches to the user message, never the system prompt.";

/// The Local `bash` tool contract: timeout discipline for test gates and
/// the no-`| tail` rule.
const BASH_TOOL_CONTRACT: &str = "\
`bash` executes a shell command with process-group isolation, lexical policy \
validation, and full process-tree termination on exit/timeout (Windows Job \
Object with KILL_ON_JOB_CLOSE; POSIX setsid process groups). Use it for \
builds, test suites, linters, git, Python, and external CLIs; do NOT use it \
for reading files, text search, or directory listing where native tools \
exist, and never to re-run an operation a dedicated tool refused.

Timeout discipline for test gates: pass an explicit `timeout_ms` no greater \
than 300,000 (the live clamp ceiling, BASH_TEST_TIMEOUT_CEILING_MS == \
`crate::tools::BASH_TIMEOUT_MS_MAX`); the default is 30,000 ms, which \
wedges large suites. On timeout the default is promotion: the still-running \
command is moved into the session's background job registry (config \
`bash_bg_promote_on_timeout`, default true) and the result carries a \
`Command moved to background (job_id: ..., elapsed: ...)` notice — continue \
independent work immediately: the exit status and tail output are delivered \
automatically in a `<background-job-completed>` block. Only call \
`job(job_id=..., wait_ms=...)` (default `0`, clamped to `15,000` ms) when no \
remaining work can proceed before its output, or \
`job(job_id=..., kill=true)` to stop it. With promotion disabled the entire \
process tree is terminated and a typed `[Command timed out after Nms]` \
marker is returned. `run_in_background: true` spawns directly into the \
background registry and returns the job_id without waiting.

Never pipe `cargo test` through `| tail` (or any pipe that keeps a reader \
open past the harness): the harness emits progress on stdout and a trailing \
pipe reader can hold the output pipe open after the child exits, so upstream \
readers never see EOF. Run `cargo test` directly and read its full output.";

/// The Local job-control tool contract: the merged `job` tool over the
/// session's background job registry.
const JOB_TOOLS_CONTRACT: &str = "\
Background job control over the per-session registry that `bash` promotes \
into (timeout promotion) or spawns into directly (`run_in_background: \
true`). One `job` tool covers all three modes: omit `job_id` to list every \
live job as `job_id: command`; pass `job_id` to read the job's captured \
stdout/stderr (bounded in-memory buffers, tail-bounded at 80 lines by \
default) with optional `wait_ms` (default `0`, clamped to `15,000` ms) to \
wait for exit and `tail_lines` to size the tail, reporting the exit code \
once known; pass `job_id` with `kill=true` to terminate the job's entire \
process tree (POSIX process group / Windows Job Object) — kill takes \
precedence over wait_ms/tail_lines. Promoted jobs deliver \
`<background-job-completed>` exit status and tail output automatically on \
the next turn: continue independent work immediately and only call \
`job(job_id=..., wait_ms=...)` when no remaining work can proceed before \
its output. The pre-merge `job_output` / `job_list` / `job_kill` names \
remain accepted as hidden dispatch aliases but are never advertised. \
Dropping the executor kills every live job, so no background child \
outlives the session.";

/// The Local `read_file` byte-budget contract, bound to live constants.
const READ_FILE_CONTRACT: &str = "\
`read_file` reads a file (whole file or 1-based line range; omitting \
end_line reads up to DEFAULT_READ_WINDOW_LINES = 300 lines) or extracts PDF \
text / loads images (.png, .jpg, .webp, .gif, .bmp). The numbered window is \
byte-budgeted: per-line content is capped at MAX_READ_LINE_CHARS = 2000 \
chars, the window stops at MAX_READ_OUTPUT_BYTES = 10240 bytes, and the \
total output including any AST outline stays at or below \
MAX_TOTAL_READ_BYTES = 12288 bytes — strictly below the 16384-byte spill \
threshold, so a read can never trigger a spill. Prefer targeted line ranges \
over broad whole-file reads.";

/// The Local AST write-gate contract, bound to live constants.
const AST_TOOL_CONTRACT: &str = "\
The `ast` feature gates in-memory AST syntax validation for `write_file` \
and `edit_file` before any write commits to disk. The structural \
`ast_search` / `ast_replace` tools are NOT advertised on the model \
surface; they remain reachable only through hidden `#[cfg(feature = \
\"ast\")]` dispatch arms. Those arms cap a directory scan at \
MAX_MATCHES = 25 matches; when the cap is hit, a sentinel entry \
(\u{1F6AB}truncated) carrying the remaining-match count is appended instead \
of silently dropping matches. Files larger than 1000000 bytes are skipped.";

/// The workspace skeleton + CPG context contract, bound to live constants.
const SKELETON_CONTEXT_CONTRACT: &str = "\
The system prompt carries the deterministic [Workspace Skeleton]: top-level \
directories (excluding .git, target, node_modules, .scratch) plus manifest \
files, capped at 40 directory entries, sorted — a pure function of the \
workspace shape, byte-identical across prompts and resumed sessions.

The prompt-specific CPG/PPR retrieved-code block attaches to the USER \
message, never the system prompt (KV prefix stability): top-8 symbols by \
personalized PageRank rendered under a hard cap of \
CPG_CONTEXT_CHAR_CAP = 10000 characters, computed on the blocking pool. It \
is empty when the `ast` feature is disabled or no symbols are relevant.";

/// The sandbox-denial authority contract: the exact error prefixes and the
/// binding directive the worker honors.
const SANDBOX_DENIAL_CONTRACT: &str = "\
Binding sandbox authority. These error prefixes are policy decisions, not \
transient failures — never bypass them with `bash`/`cat`/`cp`/`mv`/`tee`, \
alternative paths, or another tool:
- `PathEscapeError: Access denied.` — path escapes allowed roots, is a \
drive-relative escape, or targets a read-only root for a write.
- `CommandSecurityError: Execution blocked.` — prohibited destructive \
pattern, unexpanded shell reference, protected-root target, or \
process-detachment utility; nothing is spawned on refusal.
- `BinaryFileError:` — the file is binary; text-only models must not ingest \
it. The sanctioned exception: extract text via `bash` with a \
format-appropriate extractor (pdftotext, strings, unzip -l) and read the \
extracted text.
- `FatalDeadManFuseError:` — synthetic canary tripped; never retry the \
command, report the trigger.

Every binding refusal carries BINDING_DENIAL_DIRECTIVE: stop, and report \
the constraint in the final report naming the exact target and the allowed \
root or permission that would unblock it. A mistyped in-workspace path is \
the worker's own error — correct it and retry; that is not a bypass.";

/// Read-advisory directive injected once when the same read repeats.
const READ_ADVISORY_CONTRACT: &str = "\
[System: Read Advisory] You have repeated the exact same read on this \
coordinate multiple times. If you are facing contradictory requirements \
across files or an architectural impasse, state your findings and ask for \
alignment rather than continuing to re-read.";

/// Loop-advisory directive injected once when the same action sequence
/// repeats; a persisted loop after the advisory hard-stops the session.
const LOOP_ADVISORY_CONTRACT: &str = "\
[System: Loop Advisory] You have repeated the same action sequence multiple \
times in a row. Change your approach or synthesize your findings. If the \
loop persists after this advisory, the session is flagged LoopDetected and \
terminates.";

/// The durable verification nudge and finish gate.
const VERIFICATION_NUDGE_CONTRACT: &str = "\
Post-mutation verification latch: a successful edit_file/write_file/\
ast_replace on a source-code extension arms it; when test_command is \
configured, only a successful `bash` invocation containing that exact \
command disarms it (an unrelated bash call never does, and a failed run \
keeps it armed with a recorded failure); the latch persists in \
`sessions/<id>/verification_state.json` across resumed runs. When armed at \
turn end, the worker injects [System: Code modified without running the \
required verification command. Run `{cmd}` via `bash` (and confirm clean \
output) before concluding.] once per session (or the generic form when no \
test_command is configured). With test_command configured, any unverified \
or failed-verification `finish` call or plain-text completion is refused \
until the exact command succeeds after the latest code edit.";

/// Watchdog retry contract: zero-invalidation single retry on stall.
const WATCHDOG_RETRY_CONTRACT: &str = "\
Per-turn stall watchdog: a wall-clock timeout (turn_timeout_secs) or a \
runaway reasoning-token budget (finish_reason length + empty tool calls + \
reasoning_tokens >= max_turn_reasoning_tokens) triggers exactly ONE retry \
that preserves the exact message prefix and reasoning_effort (zero KV \
invalidation), logs turn_stall_retry, and appends a concise directive at \
the tail: the repetition-loop nudge ([System: Previous response entered a \
repetition loop...]) or the reasoning-budget nudge ([System: Previous \
deliberation exceeded the single-turn reasoning budget...]). A hung retry \
surfaces as a typed 408, never a block.";

/// Context-budget directives: 85% masking, 90% compaction, 95% ceiling.
const CONTEXT_COMPACTION_CONTRACT: &str = "\
Context budget gates (active when max_context > 0):
- 85% (mask_watermark_tokens): Tier-1 observation masking fires — old \
tool outputs and superseded oversized tool-call arguments are masked; \
below it the history stays 100% append-only (KV prefix fully cached).
- 90% (compaction_watermark_tokens): the worker prompts a dense \
engineering checkpoint ([System: Working context budget has reached 90%...]) \
and applies in-flight compaction — messages reset to [system, compacted \
user] with the original prompt, a Mutated-files receipt, and the checkpoint, \
retaining the most recent verbatim tail within the tail-share budget; \
repeated compactions do not stack (max 2).
- 95% (in_flight_ceiling_tokens): [System: Working context budget has \
reached 95%. Do not execute further workspace tools. Keep reasoning minimal \
so your complete finish(summary) or final synthesis fits inside the \
remaining 5% headroom, and respond immediately.]
- Resume watermark: a resumed history above the 95% ceiling-aligned \
watermark rolls over to a fresh [system, user] pair. Tier-1 masking keeps \
older verbose observations and superseded oversized tool-call arguments out \
of the budget.";

/// Salvage contract: the reasoning-ceiling recovery pass.
const SALVAGE_CONTRACT: &str = "\
Reasoning-ceiling salvage: when the model stops with finish_reason length \
and no tool calls having burned its reasoning budget, the worker runs one \
bounded, non-coercive salvage dispatch ([System: Salvage] Reasoning budget \
ceiling reached...) — streaming, effort-preserving, max_tokens 2048, \
wall-clock bounded at 120 s — recovering a plain-text status report. The \
terminal status is the honest reasoning_budget_exhausted (CompletedWithSalvage \
when the .scratch/salvage report exists, never masked as success).";

/// Tool-output spill contract.
const SPILL_CONTRACT: &str = "\
Tool-output spill: any tool output over SPILL_THRESHOLD_BYTES (16384 by \
default; the operator can override via tool_spill_bytes) is spooled to \
.scratch/tool_out_{id}.txt and replaced in-conversation by a pointer with a \
1024-char head and 1024-char tail preview and a hint to inspect regions via \
read_file/search_code. A read_file output can never be the trigger (its \
hard ceiling is 12288 bytes).";

/// Image-attachment contract.
const IMAGE_NOTICE_CONTRACT: &str = "\
Visual inspection: read_file on an image returns an [IMAGE_ATTACHMENT: \
data:...] marker; the session pushes it as a [Visual Inspection \
Attachment: {data_url}] user message after all role:tool results of the \
turn, respecting a 1-image limit — a newer attachment clears any prior one \
to [Prior visual attachment cleared to stay within the 1-image limit]. \
Images are capped at 20 MB; empty image files fail fast.";

/// Skills-index contract (no keyword matching).
const SKILLS_INDEX_CONTRACT: &str = "\
Skills: discovered from <workspace>/.agents/skills, <workspace>/skills, and \
the state dir's skills/, each a directory with a SKILL.md (YAML \
frontmatter: name + description). The system-prompt index is one line per \
skill, name-sorted, telling the model to read the SKILL.md body via \
read_file when relevant. There is NO keyword auto-matching: a dispatch's \
`skills` parameter injects exactly the named skills; without it every \
discovered skill is indexed.";

/// Canonical one-line `bash` tool description served in the local tool
/// schemas: the shell boundary clause is the routing-side reinforcement of
/// the binding-denial protocol.
pub const BASH_TOOL_DESCRIPTION: &str = "\
Execute a shell command with process-group isolation and safety validation. \
Use for builds, test suites, linters, git operations (status/diff/log/commit), \
Python execution, and external CLIs (e.g. cargo, gh); Do NOT use bash for \
reading files, text search, or directory listing where native tools exist. \
Do NOT use it to re-run a file or path operation that a dedicated tool \
refused: tool denials are binding sandbox decisions, so report the constraint \
to your caller or the operator instead of working around it.";

/// The Local `execute` (Code-Mode REPL) tool contract, bound to live
/// constants.
const CODEMODE_TOOL_CONTRACT: &str = "\
`execute` runs Python 3 code in a lazy, per-session persistent worker spawned \
as `python -u -X utf8 -c <bootstrap>` with cwd = the workspace root; the \
worker speaks newline-delimited JSON-RPC over its saved original stdout while \
user `sys.stdout` / `sys.stderr` are redirected into `io.StringIO`, so \
`print()` can never corrupt protocol framing. The Python globals namespace \
persists across turns; the last expression of a chunk is evaluated via Python \
`ast` and its value returned. `tools.<name>(...)` routes synchronously back \
into the CompositeExecutor, preserving full sandbox, AST gate, and shell \
scanner enforcement; recursive `tools.execute` is refused. The full \
built-in proxy set (read_file, write_file, edit_file, list_dir, search_code, \
bash, job, web, web_search, web_fetch, ast_search, ast_replace) is exposed. \
Prefer one `execute` call that batches multi-file reads, searches, or audits \
over sequential single-file turns. Output is capped at \
CODEMODE_MAX_OUTPUT_BYTES (16384) with a truncation notice; the schema \
accepts `code` (string, required) and `timeout_ms` (integer, default \
CODEMODE_DEFAULT_TIMEOUT_MS = 60000, clamped into 1..=CODEMODE_MAX_TIMEOUT_MS \
= 300000). On timeout or worker crash the worker is killed and reset, and \
the next `execute` call respawns cleanly; failures report the exact error \
plus the most recent CODEMODE_MAX_RAN_CALLS_REPORTED (10) `ran_calls` \
entries so retries never duplicate side effects.";

/// The Local `delegate` tool contract: bounded recursive delegation boundary.
const DELEGATE_TOOL_CONTRACT: &str = "\
`delegate` spawns a child Castor task in the same workspace and returns \
immediately (non-blocking spawn-and-detach; there is no inline wait). \
Arguments: `prompt` (required, non-empty string), `role` (`implementer` \
default or `tester`; a tester is full-tool, never read-only, and each role's \
concise instruction is prepended to the child task prompt), optional `cwd` \
(resolved relative to the parent cwd, `..` forbidden, canonicalized and \
required to reside inside the parent workspace so symlink/junction escapes \
are rejected; defaults to the parent cwd), and optional `session_id` (a \
path-safe token `[A-Za-z0-9._-]`, never `.`/`..`, separators, drive/UNC, or \
control characters, of at most MAX_SESSION_ID_BYTES = 256 bytes; must not \
match any ancestor task's session; omitted generates a fresh session id that \
avoids existing task sessions, session ledgers, and session leases). Missing \
lineage records fail closed rather than skipping the ancestor cycle check. \
Unknown keys and malformed or oversized input are rejected cleanly. The child \
task record carries `parent_task_id`, `lineage` (root..parent task ids), \
`depth` (parent.depth + 1), and `role`; the structural depth bound is \
MAX_DELEGATION_DEPTH = 4 and CASTOR_MAX_DELEGATION_DEPTH is clamped into \
MIN_DELEGATION_DEPTH = 1..=MAX_DELEGATION_DEPTH_CAP = 16 (invalid or zero \
values fall back to the default). CASTOR_DELEGATION_ENABLED=0 hides and \
disables the tool. The child goes through the normal session lease, FIFO \
execution-slot gate, and task registry (no separate scheduler); no token, \
time, turn, or tool-call caps are added and the child timeout stays unset. \
The tool result contains the child task id, session id, role, status, and, \
when a live status server port is resolved, the HTTP wait URL and curl \
command for that server (omitted cleanly when unavailable). `delegate` is NOT \
exposed through the Code Mode `tools.*` proxy.";

/// Build all Local-facing contract entries.
pub fn entries() -> Vec<ContractEntry> {
    vec![
        ContractEntry {
            id: "local.worker-system-prompt",
            title: "Worker system prompt builder contract",
            audience: Audience::Local,
            source_location: "src/mcp/worker.rs (build_worker_system_prompt)",
            body: WORKER_SYSTEM_PROMPT_CONTRACT.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "local.tool.bash",
            title: "bash tool contract (test timeout <= 300s, no `| tail`)",
            audience: Audience::Local,
            source_location: "src/tools/mod.rs (bash schema), src/tools/shell/process.rs",
            body: BASH_TOOL_CONTRACT.to_string(),
            bound_constants: vec![("300,000", "shell::BASH_TEST_TIMEOUT_CEILING_MS")],
        },
        ContractEntry {
            id: "local.tool.jobs",
            title: "job tool contract (merged; legacy job_output/job_list/job_kill aliases)",
            audience: Audience::Local,
            source_location: "src/tools/mod.rs (job schema + job_tool handler), src/tools/shell/jobs.rs",
            body: JOB_TOOLS_CONTRACT.to_string(),
            bound_constants: vec![("262,144", "shell::jobs::JOB_STREAM_CAP_BYTES")],
        },
        ContractEntry {
            id: "local.tool.read-file",
            title: "read_file byte-budget contract",
            audience: Audience::Local,
            source_location: "src/tools/fs.rs (read_file)",
            body: READ_FILE_CONTRACT.to_string(),
            bound_constants: vec![
                ("10,240", "fs::MAX_READ_OUTPUT_BYTES"),
                ("12,288", "fs::MAX_TOTAL_READ_BYTES"),
                ("2,000", "fs::MAX_READ_LINE_CHARS"),
                ("300", "fs::DEFAULT_READ_WINDOW_LINES"),
                ("16,384", "skeleton::SPILL_THRESHOLD_BYTES"),
            ],
        },
        ContractEntry {
            id: "local.tool.ast",
            title: "ast_search / ast_replace contract",
            audience: Audience::Local,
            source_location: "src/tools/ast.rs (ast_search, ast_replace)",
            body: AST_TOOL_CONTRACT.to_string(),
            bound_constants: vec![("25", "ast::MAX_MATCHES")],
        },
        ContractEntry {
            id: "local.tool.codemode",
            title: "execute (Code-Mode REPL) tool contract",
            audience: Audience::Local,
            source_location: "src/tools/codemode.rs (Codemode, BOOTSTRAP)",
            body: CODEMODE_TOOL_CONTRACT.to_string(),
            bound_constants: vec![
                ("16384", "tools::codemode::MAX_OUTPUT_BYTES"),
                ("60000", "tools::codemode::DEFAULT_TIMEOUT_MS"),
                ("300000", "tools::codemode::MAX_TIMEOUT_MS"),
                ("10", "tools::codemode::MAX_RAN_CALLS_REPORTED"),
            ],
        },
        ContractEntry {
            id: "local.tool.delegate",
            title: "delegate tool contract (bounded recursive delegation)",
            audience: Audience::Local,
            source_location: "src/tools/delegate.rs (Delegator, LocalDelegator, tool_schema), src/tools/mod.rs (CompositeExecutor::with_delegator)",
            body: DELEGATE_TOOL_CONTRACT.to_string(),
            bound_constants: vec![
                ("4", "tools::delegate::MAX_DELEGATION_DEPTH"),
                ("1", "tools::delegate::MIN_DELEGATION_DEPTH"),
                ("16", "tools::delegate::MAX_DELEGATION_DEPTH_CAP"),
                ("256", "tools::delegate::MAX_SESSION_ID_BYTES"),
            ],
        },
        ContractEntry {
            id: "local.workspace-skeleton-context",
            title: "Workspace skeleton & CPG context contract",
            audience: Audience::Local,
            source_location: "src/runner/skeleton.rs",
            body: SKELETON_CONTEXT_CONTRACT.to_string(),
            bound_constants: vec![("10,000", "skeleton::CPG_CONTEXT_CHAR_CAP")],
        },
        ContractEntry {
            id: "local.directive.sandbox-denial",
            title: "Sandbox denial authority directive",
            audience: Audience::Local,
            source_location: "src/tools/sandbox/mod.rs (BINDING_DENIAL_DIRECTIVE), src/tools/shell/scanner.rs",
            body: SANDBOX_DENIAL_CONTRACT.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "local.directive.read-advisory",
            title: "Read advisory directive",
            audience: Audience::Local,
            source_location: "src/runner/session.rs (LoopState::Advisory)",
            body: READ_ADVISORY_CONTRACT.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "local.directive.loop-advisory",
            title: "Loop advisory directive",
            audience: Audience::Local,
            source_location: "src/runner/session.rs (LoopState::Advisory), src/runner/loop_detector.rs",
            body: LOOP_ADVISORY_CONTRACT.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "local.directive.verification-nudge",
            title: "Post-mutation verification nudge",
            audience: Audience::Local,
            source_location: "src/runner/session.rs (verification_nudge_text)",
            body: VERIFICATION_NUDGE_CONTRACT.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "local.directive.watchdog-retry",
            title: "Watchdog zero-invalidation stall retry",
            audience: Audience::Local,
            source_location: "src/runner/watchdog.rs (retry_with_nudge)",
            body: WATCHDOG_RETRY_CONTRACT.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "local.directive.context-compaction",
            title: "85/90/95% context-budget tier directives",
            audience: Audience::Local,
            source_location: "src/runner/context.rs (IN_FLIGHT_COMPACTION_PROMPT, CONTEXT_CEILING_DIRECTIVE)",
            body: CONTEXT_COMPACTION_CONTRACT.to_string(),
            bound_constants: vec![
                ("85", "context::MASK_WATERMARK_PCT"),
                ("90", "context::COMPACTION_WATERMARK_PCT"),
                ("95", "context::IN_FLIGHT_CEILING_PCT"),
            ],
        },
        ContractEntry {
            id: "local.directive.salvage",
            title: "Reasoning-ceiling salvage pass",
            audience: Audience::Local,
            source_location: "src/runner/salvage.rs (SALVAGE_PROMPT)",
            body: SALVAGE_CONTRACT.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "local.directive.tool-output-spill",
            title: "Tool-output spill directive",
            audience: Audience::Local,
            source_location: "src/runner/skeleton.rs (spill_tool_output)",
            body: SPILL_CONTRACT.to_string(),
            bound_constants: vec![("16,384", "skeleton::SPILL_THRESHOLD_BYTES")],
        },
        ContractEntry {
            id: "local.directive.image-notice",
            title: "Visual inspection attachment notice",
            audience: Audience::Local,
            source_location: "src/runner/session.rs (push_image_attachments)",
            body: IMAGE_NOTICE_CONTRACT.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "local.directive.skills-index",
            title: "Skills index directive (no keyword matching)",
            audience: Audience::Local,
            source_location: "src/skills.rs (render_index)",
            body: SKILLS_INDEX_CONTRACT.to_string(),
            bound_constants: vec![],
        },
    ]
}

/// The DGI classification rubric contract surface: the runtime's public
/// accessor for the exact rubric bytes the probe sends.
#[cfg(feature = "mcp")]
pub fn dgi_rubric_contract() -> ContractEntry {
    let rubric = crate::mcp::dgi::classify_rubric();
    ContractEntry {
        id: "local.dgi-classify-rubric",
        title: "dgi::classify_rubric() classification rubric",
        audience: Audience::Local,
        source_location: "src/mcp/dgi.rs (classify_rubric)",
        body: rubric.to_string(),
        bound_constants: vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "mcp")]
    use crate::mcp::worker::build_worker_system_prompt;

    /// The OS-aware Python executable for the current platform (mirrors the
    /// `cfg!(windows)` convention in `tools::extensions`); the built prompt
    /// must name this exact executable.
    fn python_exe() -> &'static str {
        if cfg!(windows) { "python" } else { "python3" }
    }

    #[cfg(feature = "mcp")]
    #[test]
    fn worker_prompt_contract_matches_built_prompt_facts() {
        // The contract describes what the builder actually emits: pin the
        // OS-aware Python executable it claims against the platform.
        let py = python_exe();
        let prompt = build_worker_system_prompt(std::path::Path::new("."), false, "", "");
        assert!(
            prompt.contains(py),
            "worker prompt must name the platform Python executable '{py}'"
        );
        // And the built prompt itself still carries the binding denial tags.
        for needle in ["Access denied", "Execution blocked", "binary file"] {
            assert!(prompt.contains(needle), "worker prompt missing '{needle}'");
        }
        // The finish self-audit discipline is part of the built prompt.
        for needle in ["Finish Self-Audit", "Pre-Finish Verification", "git diff"] {
            assert!(prompt.contains(needle), "worker prompt missing '{needle}'");
        }
        // Persona leads, and the frozen prompt is a pure function of
        // workspace shape: identical inputs give identical bytes.
        assert!(prompt.starts_with("You are Castor,"));
        assert_eq!(
            prompt,
            build_system_prompt(std::path::Path::new("."), false, "", ""),
            "built prompt must be deterministic for identical inputs"
        );
    }

    /// Single source of truth: the registry entry records the builder's
    /// shape and freezing, not a second copy of its text.
    #[test]
    fn worker_prompt_contract_is_a_shape_not_a_second_copy() {
        assert!(
            WORKER_SYSTEM_PROMPT_CONTRACT.contains("build_system_prompt"),
            "contract must name the single builder as source of truth"
        );
        assert!(
            WORKER_SYSTEM_PROMPT_CONTRACT.contains("system_prompt.txt"),
            "contract must pin the per-session freeze file"
        );
        assert!(
            WORKER_SYSTEM_PROMPT_CONTRACT.contains("frozen"),
            "contract must state the prompt is frozen per session"
        );
        assert!(
            !WORKER_SYSTEM_PROMPT_CONTRACT.contains("Code Discovery & Refactoring: Use"),
            "contract must not restate the tool-routing bullets"
        );
        assert!(
            !WORKER_SYSTEM_PROMPT_CONTRACT.contains("Finish Self-Audit:"),
            "contract must not restate invariant text"
        );
        // The built prompt carries the batching, job, delegation, and anti-spiral
        // rules, each exactly once where the rule is a single bullet.
        let prompt = build_system_prompt(std::path::Path::new("."), false, "", "");
        for needle in ["<background-job-completed>", "Anti-spiral", "15,000", "`delegate`"] {
            assert!(prompt.contains(needle), "worker prompt missing '{needle}'");
            assert_eq!(
                prompt.matches(needle).count(),
                1,
                "'{needle}' must appear exactly once in the built prompt"
            );
        }
        assert!(
            prompt.contains("execute"),
            "worker prompt missing 'execute'"
        );
        assert!(
            !prompt.contains("read_only"),
            "worker prompt must not mention read_only"
        );
    }

    #[test]
    fn worker_prompt_names_only_cloud_model_or_caller_as_spawner() {
        let prompt = build_system_prompt(std::path::Path::new("."), false, "", "");
        assert!(
            prompt.contains("spawned by a cloud model or caller (MCP client)"),
            "worker prompt must identify the caller generically"
        );
        let lower = prompt.to_ascii_lowercase();
        for banned in [
            "future cloud",
            "future agent",
            "cloud agent",
            "upstream agent",
        ] {
            assert!(
                !lower.contains(banned),
                "worker prompt must not mention '{banned}'"
            );
        }
    }

    #[test]
    fn delegate_contract_pins_depth_bound_and_full_tool_tester() {
        assert_eq!(
            crate::tools::delegate::MAX_DELEGATION_DEPTH,
            4,
            "delegate contract pins MAX_DELEGATION_DEPTH = 4"
        );
        assert!(DELEGATE_TOOL_CONTRACT.contains("MAX_DELEGATION_DEPTH = 4"));
        assert!(DELEGATE_TOOL_CONTRACT.contains("CASTOR_MAX_DELEGATION_DEPTH"));
        assert!(DELEGATE_TOOL_CONTRACT.contains("CASTOR_DELEGATION_ENABLED"));
        assert!(DELEGATE_TOOL_CONTRACT.contains("MAX_DELEGATION_DEPTH_CAP = 16"));
        assert!(DELEGATE_TOOL_CONTRACT.contains("full-tool"));
        assert!(DELEGATE_TOOL_CONTRACT.contains("NOT exposed through the Code Mode"));
        assert!(DELEGATE_TOOL_CONTRACT.contains("parent_task_id"));
        assert!(DELEGATE_TOOL_CONTRACT.contains("lineage"));
        assert!(!DELEGATE_TOOL_CONTRACT.contains("read_only"));
        assert_eq!(
            crate::tools::delegate::MAX_DELEGATION_DEPTH_CAP,
            16,
            "delegate contract pins MAX_DELEGATION_DEPTH_CAP = 16"
        );
        assert!(
            entries().iter().any(|e| e.id == "local.tool.delegate"),
            "delegate contract entry must be registered"
        );
    }

    #[test]
    fn bash_contract_pins_timeout_ceiling_and_no_tail_rule() {
        assert_eq!(
            BASH_TEST_TIMEOUT_CEILING_MS,
            crate::tools::BASH_TIMEOUT_MS_MAX,
            "bash ceiling must track the live clamp ceiling"
        );
        assert_eq!(BASH_TEST_TIMEOUT_CEILING_MS, 300_000);
        assert!(BASH_TOOL_CONTRACT.contains("300,000"));
        assert!(BASH_TOOL_CONTRACT.contains("15,000"));
        assert!(BASH_TOOL_CONTRACT.contains("<background-job-completed>"));
        assert!(
            BASH_TOOL_CONTRACT.contains("never pipe") || BASH_TOOL_CONTRACT.contains("Never pipe")
        );
        assert!(BASH_TOOL_CONTRACT.contains("| tail"));
        // No stale 120 s ceiling anywhere in the Local registry.
        for e in entries() {
            assert!(
                !e.body.contains("120,000") && !e.body.contains("120000"),
                "local contract '{}' carries the stale 120s ceiling",
                e.id
            );
        }
    }

    #[test]
    fn job_contract_pins_wait_clamp_and_auto_delivery() {
        assert!(JOB_TOOLS_CONTRACT.contains("<background-job-completed>"));
        assert!(JOB_TOOLS_CONTRACT.contains("15,000"));
        assert!(JOB_TOOLS_CONTRACT.contains("wait_ms"));
        assert!(JOB_TOOLS_CONTRACT.contains("continue independent work"));
        assert!(!CODEMODE_TOOL_CONTRACT.contains("read_only"));
        assert!(CODEMODE_TOOL_CONTRACT.contains("read_file"));
        assert!(CODEMODE_TOOL_CONTRACT.contains("one `execute` call"));
    }

    #[test]
    fn local_entries_carry_local_audience_and_unique_ids() {
        let mut entries = entries();
        #[cfg(feature = "mcp")]
        entries.push(dgi_rubric_contract());
        let mut ids: Vec<&str> = Vec::new();
        for e in &entries {
            assert_eq!(e.audience, Audience::Local, "entry {} audience", e.id);
            assert!(!ids.contains(&e.id));
            ids.push(e.id);
        }
        assert!(entries.len() >= 16);
    }

    #[cfg(feature = "mcp")]
    #[test]
    fn worker_prompt_builder_is_canonical_source_of_truth() {
        // The runtime builder delegates to the contract module: identical
        // bytes for identical inputs (KV prefix stability across the seam).
        let root = std::path::Path::new(".");
        let via_worker = crate::mcp::worker::build_worker_system_prompt(root, false, "", "");
        let via_contract = build_system_prompt(root, false, "", "");
        assert_eq!(via_worker, via_contract);
    }

    #[test]
    fn bash_description_contract_matches_served_schema() {
        // The registry constant is the single source of truth for the
        // `bash` schema description the local tool surface serves.
        let schemas = crate::tools::builtin_tool_schemas();
        let bash = schemas
            .iter()
            .find(|s| s.name == "bash")
            .expect("bash schema");
        assert_eq!(bash.description, BASH_TOOL_DESCRIPTION);
    }

    #[cfg(feature = "mcp")]
    #[test]
    fn dgi_rubric_contract_binds_live_rubric_bytes() {
        let entry = dgi_rubric_contract();
        let rubric = crate::mcp::dgi::classify_rubric();
        assert_eq!(entry.id, "local.dgi-classify-rubric");
        // The body is the exact live rubric bytes (clause (3) included),
        // not a paraphrase.
        assert_eq!(
            entry.body, rubric,
            "dgi rubric contract must bind the live rubric bytes verbatim"
        );
        assert!(entry.body.contains("ADMIT"));
        assert!(entry.body.contains("OVERLOADED"));
        assert!(
            entry.body.contains("is NOT OVERLOADED under this clause"),
            "clause (3) exception must be present"
        );
        assert!(
            !entry.body.contains("read_only"),
            "rubric contract must not mention read_only"
        );
    }
}
