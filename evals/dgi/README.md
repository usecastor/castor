# Decomposition Granularity Index (DGI) Benchmark & Stress Test

This directory houses the benchmark datasets and evaluation suite for Castor's
DGI Gatekeeper (`src/mcp/dgi.rs`).

## Dataset Architecture (v2, zero-trust rebuild)

- `calibration_balanced.json`: **v2 calibration set (105 examples, 52 ADMIT /
  53 OVERLOADED)** — every example individually audited line-by-line against
  the v2 single-concurrency (N=1, Qwen4-35B-A3B 262K Strata) criteria. Covers
  every hard-boundary stratum: single-subsystem read-only audits, focused
  1–2-file bugfixes, single-module refactors, targeted doc/config edits,
  multi-track research monoliths, 3-subsystem write monoliths, exhaustive
  repo-wide multi-rubric sweeps, and unbounded multi-phase epics. All prior v1
  labels were discarded at harvest time; labels, categories, sources,
  rationales, and SHA-256 pins are recorded per example.
- `field_eval.json`: **v2 field-eval set (79 individually audited real-world
  dispatch prompts)** mined from recent Castor v2 sessions and sanitized
  production task logs. Strictly disjoint from `calibration_balanced.json`
  (zero overlap by SHA-256).
- `dataset.json`, `dataset_110.json`, `dataset_claude_77.json`: **legacy v1
  datasets (1,053 / 110 / 77 prompts)**. Their labels are NOT v2 ground truth;
  they remain only as the historical harvest pool. Do not calibrate against
  their `expected` fields.

## Calibration Doctrine: v2 Single-Concurrency Criteria

- **ADMIT**: a single cohesive concern — one subsystem, one verification gate.
  This includes single-subsystem multi-file read-only audits, focused bugfixes,
  single-module refactors, and targeted doc/config edits. Prompt length is not
  the deciding signal: a long-but-cohesive spec is ADMIT.
- **OVERLOADED**: a monolithic dispatch bundling 2+ independent
  concerns/subsystems with orthogonal verification gates, an exhaustive
  repo-wide multi-rubric sweep, or an unbounded multi-phase epic.
- Retraction of arbitrary formulas (hard character-length ceilings, soft
  penalty scoring) from v1 stands: classification is cohesion-first.

## Anchors & Fixture Integrity

`src/mcp/dgi_anchors.json` holds 24 high-signal anchors (12 ADMIT, 12
OVERLOADED) selected from `calibration_balanced.json`, each pinned by the
SHA-256 of its exact prompt text. The Rust test
`mcp::dgi::tests::dgi_anchors_fixture_integrity` verifies the 12/12 split and
the SHA-256 pins. Validate or regenerate the fixture with:

```bash
python3 scripts/gen_dgi_fixture.py --check   # verify fixture matches calibration set
python3 scripts/gen_dgi_fixture.py --write   # regenerate fixture from calibration set
```

## Running the Evaluation

```bash
# Live model-probe evaluation against a dataset file
python evals/dgi/eval.py evals/dgi/calibration_balanced.json
python evals/dgi/eval.py evals/dgi/field_eval.json
```