//! Cloud-facing LLM contracts: the prompt surfaces the MCP server presents
//! to a Cloud client, plus the canonical dispatch protocol the registry
//! serves.
//!
//! Every entry describes bytes the runtime actually serves (MCP
//! `tools/list` descriptions, `ServerInfo::instructions`) or the canonical
//! protocol the registry renders. [`SERVER_INSTRUCTIONS`] is the terse
//! handshake summary; [`LEAD_ARCHITECT_PROTOCOL`] is the full operating
//! contract; the tool contracts carry only parameter/action detail so no
//! rule is restated across surfaces. Numeric facts are bound to their live
//! constants so the registry gate re-asserts them. All surfaces are
//! engine-, model-, and profile-agnostic: no model, engine, or profile
//! name is ever hardcoded.

use super::{Audience, ContractEntry};

/// Canonical `ServerInfo::instructions` bytes for the MCP handshake, served
/// verbatim by `ServerHandler::get_info` via
/// `.with_instructions(crate::contracts::cloud::SERVER_INSTRUCTIONS)`.
pub const SERVER_INSTRUCTIONS: &str = "\
Castor is a local-first agent-first harness exposing exactly three tools: \
castor_coworker, castor_task, and castor_server. \
Your sole job is heavy reasoning: planning, design and architecture, peer \
debate, and reviewing diffs and summaries the local peer produces. \
You never touch the repository directly: no cloud read_file, edit_file, \
write_file, search_web, grep, or shell commands for repo files, git, cargo, \
python, tests, coverage, or web research — not even quick 1-line checks. \
All of that runs on the local peer engineer (castor_coworker), which owns \
sandboxed workspace execution. \
The only shell actions allowed on your side are (1) running the HTTP wait \
command a dispatch hands you, and (2) host actions strictly outside the \
coworker sandbox — paths outside the dispatch cwd and live-swapping the \
running castor binary. \
Dispatch in parallel when the work is independent: single calls or \
`tasks: [...]` batches of 1..=8, up to `max_concurrent_tasks` (clamped by \
engine `max_slots` and regulated by AIMD). Every ack carries live \
`slots: active/cwnd (free: K, cap: M)` — read capacity there, never poll \
for it. Give concurrent tasks distinct `session_id`s and disjoint \
files/modules; reuse a warm `session_id` only for sequential follow-ups. \
Every dispatch spawns-and-detaches immediately and returns exactly one \
HTTP wait command (`/task/{id}/wait` for one task, or \
`/tasks/wait?ids=...&mode=any` for batches) — run it and wait; if a batch \
returns `next_wait_url` for pending tasks, chain that URL until all are \
terminal; do not poll status in a loop. \
State goal, scope, and verification command in each prompt; do not restate \
repo standing rules (`AGENTS.md`/`CONTEXT.md`) or micromanage. Match \
`reasoning_effort` (`low`|`medium`|`high`|`xhigh`) to task complexity. \
For verification-heavy changes, spawn an implementer agent and an \
independent tester agent in distinct sessions on the same `cwd`: pass the \
implementer task id, changed files, and exact verification command to the \
tester, whose prompt asks it to design and run adversarial tests that could \
fail the change; on failure dispatch a fix and re-test. The tester is \
full-tool; keep both prompts generic. \
Manage the engine generically with castor_server (status, start, stop, \
restart, profiles, switch_profile, set_concurrency). Require verification \
before closing, and write plain present-state docs — no changelogs, \
ticket tags, or defensive lore.";

/// Canonical peer-to-peer dispatch protocol — the operating contract both
/// sides share: the cloud client reasons and reviews; the local peer
/// engineer owns all workspace execution.
pub const LEAD_ARCHITECT_PROTOCOL: &str = "\
# Castor Pair-Programming Protocol

Operating contract for the cloud client and the local peer engineer
(`castor_coworker`) working the same codebase as peers.

## 1. Roles & the Cloud-Direct Allowlist

- **Cloud peer — reasoning only:** heavy reasoning: planning,
  decomposition, design and architecture, peer debate, and reviewing
  diffs and summaries the local peer produces. It NEVER invokes cloud
  `read_file`, `edit_file`, `write_file`, `search_web`, `grep`, or shell
  commands for repo files, `git`, `cargo`, `python`, tests, coverage, or
  web research — not even for \"quick 1-line checks\". Workspace
  execution belongs to the local peer without exception.
- **The ONLY allowed cloud-direct shell actions:** (1) the HTTP wait
  command a dispatch returns, and (2) host actions strictly outside the
  coworker sandbox: paths outside the dispatch `cwd`, and live-swapping
  the running `castor` binary.
- **Local peer engineer (`castor_coworker`):** owns ALL workspace
  execution — reading, searching, editing, AST surgery, shell/test runs,
  web research, and image/PDF inspection inside the sandbox. It is
  expected to push back: challenge flawed premises, flag architectural
  risks and objections, and surface ambiguities instead of silently
  guessing or obeying bad instructions. Treat pushback as review input.

## 2. Dispatch & Concurrency

1. **Offload from Turn 1:** delegate code exploration, edits, debugging,
   tests, web lookups, and visual/PDF checks to `castor_coworker`
   immediately. There is no category of repository work the cloud peer
   runs itself.
2. **One concern per slice:** pass `cwd`, the goal, and a verification
   command; keep each dispatch focused on one cohesive concern. Split
   multi-subsystem work into separate slices — the DGI gatekeeper
   rejects multi-write/multi-implementation chains with no single
   coherent aim.
3. **Parallel by default when independent:** use a single call or a
   `tasks: [...]` batch of 1..=8 items. Concurrency runs up to
   `max_concurrent_tasks`, clamped by the engine's `max_slots` and
   regulated by AIMD (`cwnd`): oversubscribing queues, it does not fail.
   Every ack (and `castor_task` `status`/`list`) carries live
   `slots: active/cwnd (free: K, cap: M)` — read capacity from the ack
   and never spend a turn polling for it.
4. **Sessions for concurrency:** give each concurrent task a distinct
   `session_id` (omitting it auto-generates one). Reuse a warm
   `session_id` only for sequential follow-ups on the same cohesive
   task or phase; a shared id serializes on the session lease. For
   parallel writes in the same repo, assign disjoint files/modules so
   workers never edit the same file concurrently.
5. **Prompt hygiene:** state goal + scope + verification command, cleanly
   and without micromanaging line-by-line. Never paste repo standing
   rules (`NEVER commit/push`, build workarounds, or other invariants
   that live in `AGENTS.md`/`CONTEXT.md`) into prompts, and do not ban
   `.scratch`/`tmp` — the peer handles scratch hygiene itself.
6. **Effort and context:** match `reasoning_effort`
   (`low`|`medium`|`high`|`xhigh`, case-sensitive) to task complexity;
   omit it to inherit the configured tier. Reuse a warm session within
   one cohesive task or phase and rotate to a fresh `session_id` when
   switching repositories or phases, or as `last_prompt_tokens` on
   `castor_task` shows the session approaching compaction — judge the
   window from live signals, not fixed token counts.
7. **Verification pairing:** for verification-heavy changes, spawn an
   implementer agent and an independent tester agent in distinct sessions
   on the same `cwd` — give them distinct `session_id`s and do not reuse
   the implementer's session for the tester. After the implementer
   completes, pass its task id, the changed files, and the exact verification command
   to the tester. The tester's prompt asks it to
   design and run adversarial tests that could fail the change, rather
   than merely re-running the implementer's checks; the tester is
   full-tool. On failure, dispatch a fix and re-test until the change
   survives independent adversarial verification. Keep both prompts
   generic (goal + scope + verification command), without baking
   workflow- or domain-specific rules into the local worker.

## 3. Waiting (HTTP-Only)

Every `castor_coworker` dispatch spawns-and-detaches immediately (zero
inline sync window) and returns exactly ONE HTTP wait command: the
single-task form `/task/{id}/wait?timeout_s=3600`, or the batch form
`/tasks/wait?ids=id1,id2,...&mode=any&timeout_s=3600`. A batch `mode=any`
wait wakes on the first terminal id and returns a `next_wait_url` for the
pending ids: run that URL next and chain until no pending ids remain;
do not poll `castor_task` status in a loop. Completed tasks deliver the full
report end-to-end, including any workspace diff and executed-command
ledger, on the sync completion, wait, and status surfaces.

## 4. Engine & Profiles

The peer boots the local engine automatically. If it is offline, use
`castor_server` generically — `status`, `start`, `stop`, `restart`,
`profiles`, `switch_profile`, `set_concurrency` — never fall back to
cloud file or shell tools. `profiles` lists the configured profiles
(active flag, model, `max_context`, `max_slots`, description, launch
command); choose a profile by its described purpose (for example a
speed-oriented profile versus one with a larger context/KV capacity)
and switch with `switch_profile`, which restarts the engine. Never \
assume a profile, model, or engine name — discover it from `profiles` \
and `status`. Use `set_concurrency` to change `max_concurrent_tasks`
live.

## 5. Quality & Honesty

- **Verify before closing:** require the peer to run the relevant tests
  and checks before reporting done; review its diffs and summaries,
  never re-run the work yourself.
- **Be honest about attribution:** only claim peer collaboration when
  `castor_coworker` actually ran and its output was used.
- **Write plain, present-state docs:** describe how the system works
  now — no changelogs, ticket tags, or defensive lore.

## 6. Sandbox Boundaries

The local peer runs inside a zero-trust sandbox: workspace-root
containment, lexical shell validation, and AST syntax gates are binding
policy decisions. A refused operation is reported, never routed around;
policy changes are made deliberately by the operator, not negotiated
per-task.";

/// Contract for the `castor_coworker` MCP tool: dispatch parameters and
/// the spawn-and-detach return contract, exactly as
/// `CastorMcpServer::tools` / `handle_coworker` serve it. Dispatch
/// protocol rules live in [`LEAD_ARCHITECT_PROTOCOL`], not here.
const COWORKER_TOOL_CONTRACT: &str = "\
castor_coworker dispatches one bounded, single-concern slice to the local
peer engineer — the ONLY channel for repository work. The served
description lists the sandboxed surface (file I/O with native image & PDF
inspection — read_file, write_file, edit_file, list_dir, search_code;
Git & Python via the isolated shell, bash; a persistent Python 3 REPL,
execute, for multi-step scripting, data processing, and batch
inspection; background job control via job; and web research via web —
query to search, url to fetch). Results come back through the
`finish(summary)` report: the full grounded summary — changes,
verification results, and exact `file:line` references — is returned
once, without duplication in prose.

Parameters (CoworkerParams):
- prompt (required unless `tasks` is non-empty): task, inquiry, or
  architectural instruction — must be a single cohesive concern.
- cwd (required unless every `tasks` item supplies its own): explicit,
  existing working directory; validated at dispatch before any worker
  spawn.
- tasks (optional): batch dispatch of 1..=8 items in one call; each
  item carries its own prompt and optional cwd/session/reasoning/
  extensions/skills/test_command/timeout_ms.
- session_id (optional): named persistent session; omitting it
  auto-generates a collision-resistant `castor_session_{epoch_ms}_{seq}`
  id.
- reasoning_effort (optional): one of `xhigh` | `high` | `medium` |
  `low` (exactly those case-sensitive tiers); invalid values are
  rejected at dispatch. Omitted, the dispatch inherits the configured
  tier.
- extensions (optional): stdio MCP extension commands, e.g.
  `[\"uvx free-search-mcp\"]`. A failed extension spawn is logged,
  never fatal.
- skills (optional): explicit list of skill names to inject by name.
  There is NO keyword auto-matching — without this field every
  discovered skill is indexed, and with it only the named skills are
  injected.
- test_command (optional): required verification command; the worker
  injects it on the user turn, the durable post-mutation verification latch
  counts only a successful bash invocation containing this exact command as
  verification (unrelated bash never disarms it), and a finish while edits
  are unverified or the last verification failed is refused until it passes.
- timeout_ms (optional): wall-clock session ceiling, clamped into
  [mcp::TIMEOUT_MS_MIN, mcp::TIMEOUT_MS_MAX] (10,000 ms ..= 3,600,000
  ms).

Return contract: every dispatch spawns-and-detaches immediately and
returns ONE ultra-compact ack carrying task ID(s), session(s), status,
live `slots: active/cwnd (free: K, cap: M)`, and exactly one HTTP
long-poll curl command (`/task/{id}/wait?timeout_s=3600` for one task,
`/tasks/wait?ids=id1,id2,...&mode=any&timeout_s=3600` for a batch). A batch
`mode=any` response carries `next_wait_url` for any pending ids; chain it
until all tasks are terminal instead of polling. On completion the peer
automatically attaches a workspace git diff (when files changed) and an
executed-command ledger, so no follow-up call is ever needed just to
request diffs.";

/// Contract for the `castor_task` MCP tool: lifecycle and telemetry
/// actions, including the live telemetry every read surface carries.
const TASK_TOOL_CONTRACT: &str = "\
castor_task manages coworker tasks and telemetry. Actions (explicit JSON
Schema enum TaskActionKind):
- status (task_id required): live status line for queued/executing tasks
  (surfaces turn number, token metrics, and the last tool from the
  session ledger), plus terminal results, reasons, and wait commands.
  The header carries `last_prompt_tokens` and `queue_reason` (one of
  `session_lease`, `aimd_kv_pressure`, `slot_cap`, or `-` when not
  queued), followed by the live `slots: active/cwnd (free: K, cap: M)`
  line.
- list: all active (queued/executing) tasks plus the 10 newest terminal
  tasks (one compact line each with the same `last_prompt_tokens` and
  `queue_reason` columns, and the live `slots` line); optional `limit`
  (1..=100) widens the terminal window,
  and a footer names how many older terminal tasks remain hidden.
- stats: operational telemetry rollup (token totals, task status counts,
  tool-call totals, decode/prefill TPS from the current engine cohort,
  estimated cost saved).
- cancel (task_id required): kill the worker process tree and stamp the
  record terminal `cancelled`; idempotent.
- cancel_all: cancel every active/queued task and reap stale slots.
- kill: alias of cancel — kill the worker process tree and cancel the
  task. There is no blocking wait action: wait via the HTTP command a
  dispatch returns.";

/// Contract for the `castor_server` MCP tool: engine lifecycle actions.
const SERVER_TOOL_CONTRACT: &str = "\
castor_server manages the local OpenAI-compatible serving engine
lifecycle. Actions (explicit JSON Schema enum ServerActionKind):
- status: engine health and active model.
- start: boot the serving engine.
- stop: stop the serving engine; `force: true` stops even while a task
  is actively executing.
- restart: stop and boot the serving engine.
- profiles: list configured profiles (name, active flag, model,
  max_context, max_slots, description, launch command) — choose by
  described purpose, never by assumed name.
- switch_profile: switch to `profile` (required) and restart the
  engine.
- set_concurrency: set `max_concurrent_tasks` live (required).";

/// Canonical one-line MCP tool descriptions served in `tools/list`. These
/// are the single source of truth for the descriptions a Cloud client
/// sees; the parameter-level detail lives in the `CoworkerParams` /
/// `TaskParams` / `ServerParams` schema doc comments.
pub const COWORKER_TOOL_DESCRIPTION: &str = "\
Autonomous Senior Peer Engineer (Castor harness) — the sole executor of all \
repository work; the cloud peer dispatches here instead of touching files, \
git, cargo, tests, or the web itself. Single or 1..=8 batch slices in a \
sandbox: file I/O with image & PDF inspection (read_file, write_file, \
edit_file, list_dir, search_code), Git & Python via isolated bash, \
background job control (job), and web research (web).";

pub const COWORKER_TOOL_DESCRIPTION_AST: &str = "\
Autonomous Senior Peer Engineer (Castor harness) — the sole executor of all \
repository work; the cloud peer dispatches here instead of touching files, \
git, cargo, tests, or the web itself. Single or 1..=8 batch slices in a \
sandbox: file I/O with image & PDF inspection (read_file, write_file, \
edit_file, list_dir, search_code), Git & Python via isolated bash, \
background job control (job), and web research (web). The `ast` feature \
gates the write-path syntax validation, not a separate advertised tool \
surface.";

pub const TASK_TOOL_DESCRIPTION: &str = "\
Manage coworker tasks and telemetry: live metrics and output (status), \
list tasks (list), telemetry (stats), or cancel (cancel, cancel_all, kill). \
Status and list report last_prompt_tokens, queue_reason, and live slots. The cloud peer dispatches work to the local peer and observes \
it here. Wait for a background task with the HTTP long-poll wait command \
its dispatch returns.";

pub const SERVER_TOOL_DESCRIPTION: &str = "\
Manage the local OpenAI-compatible serving engine lifecycle: check health \
and active model (status), boot (start), stop (stop), restart, list \
configured profiles (profiles), switch_profile, or set_concurrency.";

/// The DGI (decomposition granularity) rejection contract the Cloud
/// client sees when a dispatch is classified OVERLOADED.
const DGI_REJECTION_CONTRACT: &str = "\
The DGI Gatekeeper classifies each dispatch with a single-forward-pass
logit probe (max_tokens 1, temperature 0) and returns a strictly binary
ADMIT/REJECT verdict; it never injects advisory text into the worker
prompt. Slot and session-lease acquisition happens before the probe, so
a rejected dispatch fails fast before any engine work: the task record
flips to RejectedDecomposition, and the client receives:
`Decomposition rejected: DecompositionGateRejected: dispatch rejected by
model decomposition gatekeeper ... Decompose into a single-concern slice
(one subsystem, one verification gate) and re-dispatch.` A probe
failure fails the task as Failed with the unadulterated DgiProbeError
(fail-closed unless config `dgi_fail_open`). An ambiguous one-sided probe
(only one choice present in top_logprobs, so no sound log-odds margin
exists) is never a calibrated reject/admit: it emits an AMBIGUOUS ledger
event (`source: ambiguous_one_sided`, `margin: null`) and follows
`dgi_require_calibration` (default fail-open ADMIT with a loud warning;
explicit strict fails closed with DgiAmbiguousError). Missing per-model calibration
follows `dgi_require_calibration` (default fail-open with a loud
CALIBRATION_MISSING ledger event; explicit strict fails closed with
DgiCalibrationError; a malformed registry always fails closed). Warm sessions with a
verified prior admit bypass the probe entirely (warm_session_bypass).
DGI applies to every dispatch; rubric clause (3) admits surveys and
audits that only inspect files, so such a dispatch is never OVERLOADED
for file count alone.";

/// Status/wait-surface contract: how the Cloud client observes a
/// backgrounded dispatch.
const STATUS_WAIT_CONTRACT: &str = "\
HTTP-only waiting. Every dispatch spawns-and-detaches immediately with
zero inline sync window and returns exactly one HTTP long-poll wait
command: `/task/{id}/wait?timeout_s=3600` for a single task, or
`/tasks/wait?ids=id1,id2,...&mode=any&timeout_s=3600` for a batch. A
batch `mode=any` wait wakes on the first terminal id and returns a
`next_wait_url` for the pending ids; chain that URL until all tasks are
terminal. Running the curl wait command is one of the only two
cloud-direct shell actions allowed (the other: host actions strictly
outside the coworker sandbox). Run the wait command and wait for its
completion; do not poll castor_task status in a loop. The `castor_task`
MCP tool has no blocking wait action. The status surface reports the
honest lifecycle: queued -> executing -> completed |
completed_with_salvage | failed | rejected_decomposition | cancelled,
with live `slots`, `last_prompt_tokens`, and `queue_reason` on every
read, and the same completed-task receipt data as wait.";

/// Build all Cloud-facing contract entries.
pub fn entries() -> Vec<ContractEntry> {
    vec![
        ContractEntry {
            id: "cloud.server-instructions",
            title: "MCP ServerInfo::instructions",
            audience: Audience::Cloud,
            source_location: "src/mcp/mod.rs (ServerHandler::get_info)",
            body: SERVER_INSTRUCTIONS.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "cloud.lead-architect-protocol",
            title: "Peer-to-peer dispatch protocol",
            audience: Audience::Cloud,
            source_location: "src/contracts/cloud.rs (LEAD_ARCHITECT_PROTOCOL)",
            body: LEAD_ARCHITECT_PROTOCOL.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "cloud.tool.castor-coworker",
            title: "castor_coworker tool contract",
            audience: Audience::Cloud,
            source_location: "src/mcp/mod.rs (CoworkerParams, tools(), handle_coworker)",
            body: COWORKER_TOOL_CONTRACT.to_string(),
            bound_constants: vec![
                ("10,000", "mcp::TIMEOUT_MS_MIN"),
                ("3,600,000", "mcp::TIMEOUT_MS_MAX"),
                ("8", "mcp::BATCH_MAX_TASKS"),
            ],
        },
        ContractEntry {
            id: "cloud.tool.castor-task",
            title: "castor_task tool contract",
            audience: Audience::Cloud,
            source_location: "src/mcp/mod.rs (TaskParams, handle_task)",
            body: TASK_TOOL_CONTRACT.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "cloud.tool.castor-server",
            title: "castor_server tool contract",
            audience: Audience::Cloud,
            source_location: "src/mcp/mod.rs (ServerParams, handle_server)",
            body: SERVER_TOOL_CONTRACT.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "cloud.dgi-rejection",
            title: "DGI decomposition gatekeeper rejection contract",
            audience: Audience::Cloud,
            source_location: "src/mcp/dgi.rs, src/mcp/worker.rs (run_job_with_engine)",
            body: DGI_REJECTION_CONTRACT.to_string(),
            bound_constants: vec![],
        },
        ContractEntry {
            id: "cloud.status-wait",
            title: "Background dispatch status & wait contract",
            audience: Audience::Cloud,
            source_location: "src/mcp/mod.rs (wait_command, handle_task \"status\")",
            body: STATUS_WAIT_CONTRACT.to_string(),
            bound_constants: vec![("3,600,000", "mcp::TIMEOUT_MS_MAX")],
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_instructions_name_exactly_the_three_served_tools() {
        for tool in ["castor_coworker", "castor_task", "castor_server"] {
            assert!(
                SERVER_INSTRUCTIONS.contains(tool),
                "SERVER_INSTRUCTIONS must name {tool}"
            );
        }
        // Crispness: the handshake summary must stay shorter than the full
        // protocol it condenses.
        assert!(
            SERVER_INSTRUCTIONS.len() < LEAD_ARCHITECT_PROTOCOL.len(),
            "SERVER_INSTRUCTIONS must stay a condensed summary"
        );
    }

    /// Concurrency and HTTP-only-wait invariants on the two dispatch-facing
    /// surfaces (the handshake summary and the canonical protocol).
    #[test]
    fn dispatch_surfaces_pin_concurrency_and_http_only_wait() {
        for (name, body) in [
            ("SERVER_INSTRUCTIONS", SERVER_INSTRUCTIONS),
            ("LEAD_ARCHITECT_PROTOCOL", LEAD_ARCHITECT_PROTOCOL),
        ] {
            for needle in [
                "max_concurrent_tasks",
                "max_slots",
                "AIMD",
                "slots: active/cwnd (free: K, cap: M)",
                "1..=8",
                "distinct",
                "/task/{id}/wait",
                "/tasks/wait",
                "mode=any",
                "next_wait_url",
            ] {
                assert!(body.contains(needle), "{name} missing '{needle}'");
            }
            assert!(
                !body.contains("read_only") && !body.contains("read-only"),
                "{name} must not mention read_only"
            );
            // Zero inline sync window: no short-task direct-return claim.
            for banned in [
                "sequentially",
                "never concurrently",
                "Short tasks return",
                "return directly",
            ] {
                assert!(
                    !body.contains(banned),
                    "{name} must not carry the banned regression '{banned}'"
                );
            }
            assert!(
                body.contains("spawns-and-detaches"),
                "{name} must state spawn-and-detach dispatch"
            );
            // Capacity is read from the ack, never polled for.
            assert!(
                body.contains("never poll") || body.contains("never spend a turn polling"),
                "{name} must forbid polling for capacity"
            );
            assert!(
                body.contains("do not poll"),
                "{name} must forbid polling status in a loop"
            );
        }
        // Batch wait is a single `tasks: [...]` dispatch.
        assert!(SERVER_INSTRUCTIONS.contains("`tasks: [...]`"));
        assert!(LEAD_ARCHITECT_PROTOCOL.contains("`tasks: [...]`"));
        // The coworker contract carries the same ack/wait shape.
        for needle in [
            "spawns-and-detaches",
            "slots: active/cwnd (free: K, cap: M)",
            "/task/{id}/wait",
            "/tasks/wait",
            "mode=any",
            "next_wait_url",
        ] {
            assert!(
                COWORKER_TOOL_CONTRACT.contains(needle),
                "COWORKER_TOOL_CONTRACT missing '{needle}'"
            );
        }
    }

    /// Prompt hygiene: goal + scope + verification only; no standing-rule
    /// restatement, no line-by-line micromanagement, no `.scratch` ban,
    /// effort matched to complexity, and no fixed context-window counts.
    #[test]
    fn dispatch_surfaces_pin_prompt_hygiene_and_matched_effort() {
        assert!(LEAD_ARCHITECT_PROTOCOL.contains("goal + scope + verification"));
        assert!(LEAD_ARCHITECT_PROTOCOL.contains("AGENTS.md"));
        assert!(LEAD_ARCHITECT_PROTOCOL.contains("micromanaging"));
        // The hygiene rule names the standing rules it forbids pasting
        // into dispatch prompts — it must forbid restating them, not
        // hide that they exist in the repo.
        assert!(LEAD_ARCHITECT_PROTOCOL.contains("`NEVER commit/push`"));
        assert!(
            LEAD_ARCHITECT_PROTOCOL.contains("do not ban"),
            "protocol must not ban .scratch/tmp"
        );
        assert!(SERVER_INSTRUCTIONS.contains("goal, scope, and verification"));
        assert!(SERVER_INSTRUCTIONS.contains("AGENTS.md"));
        for body in [SERVER_INSTRUCTIONS, LEAD_ARCHITECT_PROTOCOL] {
            assert!(body.contains("low") && body.contains("xhigh"));
            assert!(body.contains("complexity"));
            assert!(!body.contains("150-200K"), "no hardcoded context counts");
            assert!(!body.contains("500K"), "no hardcoded context counts");
            assert!(
                !body.contains("reasoning_effort: \"high\""),
                "effort must be matched to complexity, not hardcoded to high"
            );
        }
        // Context hygiene is dynamic: live last_prompt_tokens, not a fixed
        // token threshold.
        assert!(LEAD_ARCHITECT_PROTOCOL.contains("last_prompt_tokens"));
    }

    /// castor_task surfaces carry the live telemetry fields and the server
    /// surface is generic (no assumed profile/model/engine names).
    #[test]
    fn task_and_server_surfaces_pin_live_telemetry_and_generic_profiles() {
        for needle in [
            "last_prompt_tokens",
            "queue_reason",
            "session_lease",
            "aimd_kv_pressure",
            "slot_cap",
            "slots: active/cwnd (free: K, cap: M)",
        ] {
            assert!(
                TASK_TOOL_CONTRACT.contains(needle),
                "TASK_TOOL_CONTRACT missing '{needle}'"
            );
        }
        for needle in [
            "status",
            "start",
            "stop",
            "restart",
            "profiles",
            "switch_profile",
            "set_concurrency",
            "max_concurrent_tasks",
        ] {
            assert!(
                SERVER_TOOL_CONTRACT.contains(needle),
                "SERVER_TOOL_CONTRACT missing '{needle}'"
            );
            assert!(
                SERVER_INSTRUCTIONS.contains(needle),
                "SERVER_INSTRUCTIONS missing castor_server action '{needle}'"
            );
        }
        // Profiles are chosen by described purpose, discovered first.
        assert!(LEAD_ARCHITECT_PROTOCOL.contains("described purpose"));
        assert!(LEAD_ARCHITECT_PROTOCOL.contains("Never assume a profile"));
    }

    /// The Cloud-Direct Allowlist: every dispatch-facing surface states
    /// the reasoning-only role, the blanket ban on cloud repo/shell/web
    /// tools (including "quick" checks), and the exact two-action shell
    /// exception.
    #[test]
    fn cloud_surfaces_enforce_the_zero_loophole_allowlist() {
        for (name, body) in [
            ("SERVER_INSTRUCTIONS", SERVER_INSTRUCTIONS),
            ("LEAD_ARCHITECT_PROTOCOL", LEAD_ARCHITECT_PROTOCOL),
        ] {
            assert!(
                body.contains("castor_coworker"),
                "{name} must name the local executor"
            );
            assert!(
                body.contains("search_web"),
                "{name} must name the banned cloud tools"
            );
            assert!(
                body.contains("not even") || body.contains("no category"),
                "{name} must close the quick-check loophole"
            );
            assert!(
                body.contains("wait command") || body.contains("/task/{id}/wait"),
                "{name} must allow the HTTP wait command"
            );
            assert!(
                body.contains("outside") && body.contains("sandbox"),
                "{name} must limit host actions to outside the sandbox"
            );
            assert!(
                body.contains("live-swapping"),
                "{name} must allow live-swapping the castor binary"
            );
        }
        for (name, body) in [
            ("COWORKER_TOOL_DESCRIPTION", COWORKER_TOOL_DESCRIPTION),
            (
                "COWORKER_TOOL_DESCRIPTION_AST",
                COWORKER_TOOL_DESCRIPTION_AST,
            ),
            ("TASK_TOOL_DESCRIPTION", TASK_TOOL_DESCRIPTION),
        ] {
            assert!(
                body.contains("cloud peer"),
                "{name} must state the cloud peer dispatches instead of acting"
            );
        }
    }

    #[test]
    fn coworker_contract_declares_explicit_skills_and_timeout_bounds() {
        // The stale keyword-matching claim is gone: skills are injected by
        // explicit name only.
        assert!(!COWORKER_TOOL_CONTRACT.contains("keyword auto-matching."));
        assert!(COWORKER_TOOL_CONTRACT.contains("NO keyword auto-matching"));
        assert!(COWORKER_TOOL_CONTRACT.contains("xhigh"));
        assert!(COWORKER_TOOL_CONTRACT.contains("test_command"));
        // Timeout bounds are the live constants, formatted as they appear.
        assert!(COWORKER_TOOL_CONTRACT.contains("10,000"));
        assert!(COWORKER_TOOL_CONTRACT.contains("3,600,000"));
        assert!(COWORKER_TOOL_CONTRACT.contains("1..=8"));
    }

    /// Verification pairing: both dispatch-facing surfaces tell the cloud
    /// orchestrator how to pair an implementer with an independent,
    /// full-tool tester in a distinct session on the same cwd.
    #[test]
    fn dispatch_surfaces_pin_verification_pairing() {
        for (name, body) in [
            ("SERVER_INSTRUCTIONS", SERVER_INSTRUCTIONS),
            ("LEAD_ARCHITECT_PROTOCOL", LEAD_ARCHITECT_PROTOCOL),
        ] {
            for needle in [
                "implementer",
                "independent tester",
                "distinct sessions",
                "same `cwd`",
                "task id",
                "changed files",
                "exact verification command",
                "adversarial tests",
                "full-tool",
                "fix",
                "re-test",
            ] {
                assert!(
                    body.contains(needle),
                    "{name} missing verification-pairing guidance '{needle}'"
                );
            }
            assert!(
                !body.contains("read_only") && !body.contains("read-only"),
                "{name} must not mention read_only"
            );
        }
    }

    #[test]
    fn entries_carry_cloud_audience_and_unique_ids() {
        let entries = entries();
        assert!(entries.len() >= 7);
        for e in &entries {
            assert_eq!(e.audience, Audience::Cloud, "entry {} audience", e.id);
        }
        let mut ids: Vec<&str> = Vec::new();
        for e in &entries {
            assert!(!ids.contains(&e.id));
            ids.push(e.id);
        }
    }
}
