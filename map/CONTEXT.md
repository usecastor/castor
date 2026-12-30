# map/CONTEXT.md

How to walk this map. The catalog is [AGENTS.md](AGENTS.md); this file
only defines the walk and the universes. No facts are restated here —
open the card that owns the fact.

## Walk order

1. Start at [AGENTS.md](AGENTS.md) and pick the single row that matches
   the task (object, process, or change-impact index).
2. Open that one card. Follow only its `Connected to` / `See` links if
   the change crosses a boundary; do not read sibling cards speculatively.
3. For a change, open [effects/CONTEXT.md](effects/CONTEXT.md) first,
   then the cards it names — in the order listed there.
4. Verify against the cited `src/...:line` before editing. Docs are
   ledgers; source and compiler/test diagnostics are ground truth
   ([../AGENTS.md](../AGENTS.md)).

## Universes

- **Live** — code and scripts in `src/` and `scripts/` that the cards
  cite, plus the generated `map/objects/_index.md` /
  `map/processes/_index.md` (regenerated, never hand-edited). A live
  card is `status: verified`.
- **Leftover** — present on disk but not authoritative: `_archive/`
  (superseded material, per [../CONTEXT.md](../CONTEXT.md)), stale
  `*.prev` binaries left by a locked swap
  (`scripts/dev_swap_binary.ps1:10`), lock tombstones
  (`src/state/mod.rs:15`), and exited background jobs retained only
  until eviction (`src/tools/shell/jobs.rs:610`). Never cite leftover
  material as current behavior.
- **Ghost** — a name, endpoint, or behavior referenced somewhere
  (docs, eval fixtures, history) with no live `src/...` definition.
  Ghosts get no card. If a walk lands on one, stop and re-derive it
  from source before writing anything; do not promote a ghost into a
  card by copying prose.

## Boundaries

- Engine-/model-agnostic: profiles are data over any OpenAI-compatible
  endpoint; discovery is generic (`src/engine/backend.rs:210`).
- `AccessClass::ReadOnly` path classification and sandbox refusals are
  binding policy, not transient failures (`src/tools/sandbox/mod.rs:95`,
  `src/tools/sandbox/mod.rs:115`).
- A fresh binary from a live swap is picked up only on the next MCP
  server restart (`scripts/dev_swap_binary.ps1:25`).
