# AGENTS.md

L0 routing — read the row that matches the task, then stop:

| File | Read when |
|---|---|
| [CONTEXT.md](CONTEXT.md) | Crate overview, concurrency, waiting, profiles, directory roles |
| [map/AGENTS.md](map/AGENTS.md) | Cross-module map (Part 2) |
| `src/*/CONTEXT.md` | Module-specific context (Part 2) |
| [README.md](README.md) | Public-facing summary only; never duplicate its facts here |

## Invariants

- **Minimalism:** prefer proven OSS crates over hand-rolled code; scope
  dependencies to features actually used; keep `target/` lean.
- **Zero shims:** no legacy parsers, fallback branches, or migration glue.
  The canonical schema is the only schema.
- **Exact engine telemetry:** report only engine-reported metrics (error
  under 0.1%); never estimate, fabricate, or blend historical averages.
  Unmeasurable metrics are not reported.
- **Fast, non-blocking tests:** pure, deterministic, virtual-time or
  short deadlines; iterate on the exact failing test; never `git stash`
  mid-task.
- **Strict engine-/model-agnosticism:** never assume an engine, model, or
  profile name. Profiles are data over any OpenAI-compatible endpoint.
- **No unsolicited version bumps:** leave `Cargo.toml` / `package.json`
  versions untouched unless explicitly asked.
- **Commits on `main`; push allowed after green checks.**
- **Live-swap** the Windows binary via `scripts/dev_swap_binary.ps1`.
- **Present-state only:** comments and docs describe current invariants —
  no changelogs, tickets, or `TODO` / `FIXME` markers.
- **Verification:** `python -I _tools/links.py . && cargo clippy --all-targets -- -D warnings`
  plus the full test suite green before any push.
