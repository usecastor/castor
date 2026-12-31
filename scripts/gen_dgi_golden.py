#!/usr/bin/env python3
"""gen_dgi_golden.py - Build/check evals/dgi/golden_set.json.

The golden DGI benchmark set is curated ONLY from real dispatch prompts:
  - evals/dgi/field_eval.json (individually audited v2 field prompts)
  - evals/dgi/dataset.json, restricted to entries with domain == "real_session"

Synthetic/calibration/stress fixtures (evals/dgi/calibration_balanced.json,
src/mcp/dgi_anchors.json) are intentionally kept separate and never enter the
golden set.

Curating rules:
  * field_eval is filtered deliberately to `audited_v2 == true`; records
    without the audited v2 mark are excluded (and listed in `excluded`).
    Labels normalize to ADMIT | OVERLOADED. field_eval already uses those
    labels; dataset real_session maps ADMIT -> ADMIT and REJECT -> OVERLOADED.
  * Exact-prompt label conflicts across sources (same prompt SHA-256, differing
    normalized labels) are NEVER silently resolved in favor of one source: the
    conflicting prompt is excluded from golden gold and recorded under
    `excluded` with both labels and provenance. A self-check fails the build
    if any exact-prompt conflict remains unresolved (present in `examples`).
  * A field_eval record whose recorded `sha256` does not match the SHA-256 of
    its prompt bytes is excluded (`source_sha256_mismatch`) instead of being
    re-pinned silently; the original recorded value is preserved in `excluded`.
  * Deduplicate on sha256(prompt UTF-8 bytes). When both sources carry the
    same label for the same prompt, the audited field_eval record is canonical
    and the dataset record is recorded under `duplicates`.
  * Every prompt hash is recomputed from the exact prompt text.
  * Deterministic stratified split: within each label, examples are sorted by
    prompt sha256 and every HOLDOUT_STRIDE-th is assigned to `holdout`; the
    rest go to `calibration`. `calibration` is the fitting split used ONLY for
    threshold selection. `holdout` is untouched evaluation/reporting data and
    is NEVER used for threshold selection.
  * Per-split hash: sha256 of the concatenation, over examples in the split
    sorted by id, of "<id>\\t<label>\\t<sha256>\\n". The Rust runtime
    (src/mcp/dgi.rs) computes the identical digest and refuses a calibration
    record whose split hashes do not match the embedded golden set.

Modes:
  --check   (default) verify the tracked golden_set.json matches a fresh build.
  --write   regenerate evals/dgi/golden_set.json.
"""

import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELD_EVAL = os.path.join(ROOT, "evals", "dgi", "field_eval.json")
DATASET = os.path.join(ROOT, "evals", "dgi", "dataset.json")
GOLDEN = os.path.join(ROOT, "evals", "dgi", "golden_set.json")

SPLIT_SALT = "castor-dgi-golden-v2"
HOLDOUT_STRIDE = 4
MIN_HOLDOUT_OVERLOADED = 5
SPLIT_FIT = "calibration"
SPLIT_EVAL = "holdout"
SPLITS = (SPLIT_FIT, SPLIT_EVAL)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def split_hash(examples: list[dict]) -> str:
    rows = sorted(examples, key=lambda e: e["id"])
    payload = "".join(
        f"{e['id']}\t{e['label']}\t{e['sha256']}\n" for e in rows
    )
    return sha256_text(payload)


def build_golden() -> dict:
    field_hash = sha256_file(FIELD_EVAL)
    dataset_hash = sha256_file(DATASET)
    with open(FIELD_EVAL, encoding="utf-8") as fh:
        field_doc = json.load(fh)
    with open(DATASET, encoding="utf-8") as fh:
        dataset_doc = json.load(fh)

    field_examples = field_doc["examples"]
    real_session = [x for x in dataset_doc if x.get("domain") == "real_session"]

    # Collect every eligible source record with its normalized label and
    # provenance. field_eval records must be explicitly audited v2.
    groups: dict[str, list[dict]] = {}
    field_version_excluded: list[dict] = []

    for ex in field_examples:
        prompt = ex["prompt"]
        digest = sha256_text(prompt)
        recorded = ex.get("sha256")
        matches = recorded == digest if recorded is not None else None
        if ex.get("audited_v2") is not True:
            field_version_excluded.append(
                {
                    "sha256": digest,
                    "source": "field_eval",
                    "source_id": ex["id"],
                    "source_label": ex.get("label"),
                    "reason": "field_eval_not_audited_v2",
                }
            )
            continue
        groups.setdefault(digest, []).append(
            {
                "source": "field_eval",
                "source_id": ex["id"],
                "source_file": "evals/dgi/field_eval.json",
                "source_file_sha256": field_hash,
                "label": ex["label"],
                "source_label": ex["label"],
                "source_provenance": ex.get("source"),
                "source_recorded_sha256": recorded,
                "source_recorded_sha256_matches": matches,
                "category": ex.get("category", ""),
                "rationale": ex.get("rationale"),
                "prompt": prompt,
                "sha256": digest,
            }
        )

    label_map = {"ADMIT": "ADMIT", "REJECT": "OVERLOADED"}
    for ex in real_session:
        prompt = ex["prompt"]
        digest = sha256_text(prompt)
        label = label_map.get(ex["expected"])
        if label is None:
            raise SystemExit(
                f"dataset real_session {ex['id']}: unknown expected label {ex['expected']!r}"
            )
        groups.setdefault(digest, []).append(
            {
                "source": "dataset_real_session",
                "source_id": ex["id"],
                "source_file": "evals/dgi/dataset.json",
                "source_file_sha256": dataset_hash,
                "label": label,
                "source_label": ex["expected"],
                "source_provenance": f"evals/dgi/dataset.json#{ex['id']}",
                "source_recorded_sha256": None,
                "source_recorded_sha256_matches": None,
                "category": "real_session",
                "rationale": None,
                "prompt": prompt,
                "sha256": digest,
            }
        )

    entries: dict[str, dict] = {}
    excluded: list[dict] = []

    for digest in sorted(groups):
        records = groups[digest]
        labels = sorted({r["label"] for r in records})
        reasons: list[str] = []
        if len(labels) > 1:
            reasons.append("label_conflict")
        if any(
            r["source"] == "field_eval"
            and r["source_recorded_sha256_matches"] is False
            for r in records
        ):
            reasons.append("source_sha256_mismatch")
        if reasons:
            excluded.append(
                {
                    "sha256": digest,
                    "prompt": records[0]["prompt"],
                    "reasons": sorted(reasons),
                    "labels": labels,
                    "records": [
                        {
                            "source": r["source"],
                            "source_id": r["source_id"],
                            "source_label": r["source_label"],
                            "normalized_label": r["label"],
                            "source_recorded_sha256": r["source_recorded_sha256"],
                            "source_recorded_sha256_matches": r[
                                "source_recorded_sha256_matches"
                            ],
                        }
                        for r in records
                    ],
                }
            )
            continue

        # Same normalized label across all records for this prompt: field_eval
        # (if present) is canonical; other records become duplicates.
        ordered = sorted(
            records,
            key=lambda r: (
                0 if r["source"] == "field_eval" else 1,
                r["source_id"],
            ),
        )
        canonical = ordered[0]
        duplicates = [
            {
                "source": r["source"],
                "source_id": r["source_id"],
                "source_label": r["source_label"],
                "normalized_label": r["label"],
            }
            for r in ordered[1:]
        ]
        entries[digest] = {
            "id": canonical["source_id"],
            "prompt": canonical["prompt"],
            "label": canonical["label"],
            "source": canonical["source"],
            "source_id": canonical["source_id"],
            "source_file": canonical["source_file"],
            "source_file_sha256": canonical["source_file_sha256"],
            "source_label": canonical["source_label"],
            "source_provenance": canonical["source_provenance"],
            "source_recorded_sha256": canonical["source_recorded_sha256"],
            "source_recorded_sha256_matches": canonical[
                "source_recorded_sha256_matches"
            ],
            "category": canonical["category"],
            "rationale": canonical["rationale"],
            "sha256": canonical["sha256"],
            "duplicates": duplicates,
        }

    examples = list(entries.values())

    # Generator check: refuse to emit golden gold if any exact-prompt label
    # conflict is unresolved (still present in the golden examples).
    assert_no_unresolved_conflicts(groups, examples, excluded)

    # Deterministic stratified split. `calibration` is the fitting split used
    # for threshold selection; `holdout` is untouched evaluation only.
    for label in ("ADMIT", "OVERLOADED"):
        group = sorted(
            (e for e in examples if e["label"] == label),
            key=lambda e: e["sha256"],
        )
        for index, entry in enumerate(group):
            entry["split"] = (
                SPLIT_EVAL if index % HOLDOUT_STRIDE == 0 else SPLIT_FIT
            )
    examples.sort(key=lambda e: (e["split"], e["label"], e["id"]))

    holdout_overloaded = sum(
        1 for e in examples if e["split"] == SPLIT_EVAL and e["label"] == "OVERLOADED"
    )
    if holdout_overloaded < MIN_HOLDOUT_OVERLOADED:
        raise SystemExit(
            f"holdout split has {holdout_overloaded} real OVERLOADED examples; "
            f"need at least {MIN_HOLDOUT_OVERLOADED}"
        )

    split_hashes = {
        split: split_hash([e for e in examples if e["split"] == split])
        for split in SPLITS
    }
    splits = {}
    for split in SPLITS:
        rows = [e for e in examples if e["split"] == split]
        splits[split] = {
            "role": (
                "fitting: threshold selection only"
                if split == SPLIT_FIT
                else "evaluation/reporting only; never used for threshold selection"
            ),
            "count": len(rows),
            "label_counts": {
                "ADMIT": sum(1 for e in rows if e["label"] == "ADMIT"),
                "OVERLOADED": sum(1 for e in rows if e["label"] == "OVERLOADED"),
            },
            "sha256": split_hashes[split],
        }

    return {
        "schema_version": 2,
        "description": (
            "DGI golden benchmark set curated only from real dispatch prompts: "
            "audited v2 evals/dgi/field_eval.json and real_session entries of "
            "evals/dgi/dataset.json. Synthetic calibration/stress fixtures are "
            "kept separate. Deduplicated by prompt SHA-256; exact-prompt label "
            "conflicts and stale source SHA-256 records are excluded with "
            "provenance. Stratified calibration (fit/selection) and holdout "
            "(untouched evaluation) splits."
        ),
        "schema": {
            "schema_version": "golden set format version",
            "sources": "source files, filters, and SHA-256 pins",
            "label_mapping": "source label -> canonical ADMIT/OVERLOADED label",
            "split_algorithm": "deterministic stratified split rule and split roles",
            "split_hash_definition": "sha256 over '<id>\\t<label>\\t<sha256>\\n' for examples sorted by id",
            "excluded": "real prompts excluded from golden gold with reason and provenance",
            "splits": "per-split roles, counts, label counts, and SHA-256 pins",
            "examples": {
                "id": "stable example id from the source record",
                "prompt": "verbatim real dispatch prompt text",
                "label": "canonical golden label: ADMIT | OVERLOADED",
                "split": "calibration | holdout",
                "sha256": "sha256 of the exact prompt UTF-8 bytes",
                "source": "field_eval | dataset_real_session",
                "source_id": "id in the source file",
                "source_file": "source file path",
                "source_file_sha256": "sha256 of the source file bytes",
                "source_label": "verbatim label in the source record",
                "source_provenance": "source record provenance string",
                "source_recorded_sha256": "sha256 recorded in the source (when present)",
                "source_recorded_sha256_matches": "whether that recorded pin matches the prompt",
                "category": "source category or real_session",
                "rationale": "source rationale (field_eval) or null (dataset real_session)",
                "duplicates": "same-prompt same-label records dropped by deduplication",
            },
        },
        "sources": [
            {
                "path": "evals/dgi/field_eval.json",
                "sha256": field_hash,
                "selected": len(field_examples),
                "filter": "audited_v2 == true",
                "note": "individually audited v2 field prompts (labels ADMIT/OVERLOADED)",
            },
            {
                "path": "evals/dgi/dataset.json",
                "sha256": dataset_hash,
                "selected": len(real_session),
                "filter": "domain == real_session",
                "note": "real-session dispatch prompts (labels ADMIT/REJECT mapped to ADMIT/OVERLOADED)",
            },
        ],
        "label_mapping": {
            "field_eval": {"ADMIT": "ADMIT", "OVERLOADED": "OVERLOADED"},
            "dataset_real_session": {"ADMIT": "ADMIT", "REJECT": "OVERLOADED"},
            "dedup_policy": (
                "same-prompt same-label: audited field_eval is canonical; "
                "same-prompt conflicting labels: excluded from golden gold, never silently resolved"
            ),
            "conflict_policy": (
                "exclude every exact-prompt label conflict from examples and record it in excluded; "
                "the generator fails if any conflict remains unresolved"
            ),
            "source_sha256_policy": (
                "exclude field_eval records whose recorded sha256 does not match the prompt bytes; "
                "record the mismatch in excluded"
            ),
        },
        "split_algorithm": {
            "salt": SPLIT_SALT,
            "fit_split": SPLIT_FIT,
            "eval_split": SPLIT_EVAL,
            "fit_split_use": "threshold selection only",
            "eval_split_use": "untouched evaluation/reporting only; never used for threshold selection",
            "rule": (
                "within each label, sort by prompt sha256 and assign every "
                f"{HOLDOUT_STRIDE}th example (index % {HOLDOUT_STRIDE} == 0) to holdout"
            ),
            "holdout_stride": HOLDOUT_STRIDE,
            "min_holdout_overloaded": MIN_HOLDOUT_OVERLOADED,
        },
        "split_hash_definition": (
            "sha256 of the UTF-8 concatenation of '<id>\\t<label>\\t<sha256>\\n' "
            "for every example in the split sorted ascending by id"
        ),
        "deduplication": {
            "key": "sha256(prompt UTF-8 bytes)",
            "unique_prompts": len(examples),
            "dropped_duplicates": sum(len(e["duplicates"]) for e in examples),
            "excluded_label_conflicts": sum(
                1 for e in excluded if "label_conflict" in e["reasons"]
            ),
            "excluded_source_sha256_mismatches": sum(
                1 for e in excluded if "source_sha256_mismatch" in e["reasons"]
            ),
            "excluded_not_audited_v2": len(field_version_excluded),
            "field_eval_source_hash_mismatches": sorted(
                r["source_id"]
                for e in excluded
                if "source_sha256_mismatch" in e["reasons"]
                for r in e["records"]
                if r["source"] == "field_eval"
                and r["source_recorded_sha256_matches"] is False
            ),
        },
        "excluded": excluded,
        "excluded_not_audited_v2": sorted(
            field_version_excluded, key=lambda e: e["source_id"]
        ),
        "splits": splits,
        "examples": examples,
    }


def assert_no_unresolved_conflicts(
    groups: dict[str, list[dict]],
    examples: list[dict],
    excluded: list[dict],
) -> None:
    """Fail loudly if any exact-prompt source label conflict is still in golden gold."""
    excluded_shas = {e["sha256"] for e in excluded}
    golden_labels: dict[str, str] = {}
    for example in examples:
        digest = example["sha256"]
        if digest in golden_labels:
            raise SystemExit(f"duplicate golden prompt sha256: {digest}")
        golden_labels[digest] = example["label"]
    for digest, records in groups.items():
        labels = {r["label"] for r in records}
        if len(labels) > 1:
            if digest not in excluded_shas:
                raise SystemExit(
                    f"unresolved label conflict for prompt {digest}: {sorted(labels)}"
                )
            if digest in golden_labels:
                raise SystemExit(
                    f"conflicting prompt {digest} must not appear in golden examples"
                )
    for example in examples:
        expected = {r["label"] for r in groups[example["sha256"]]}
        if expected != {example["label"]}:
            raise SystemExit(
                f"golden example {example['id']} label {example['label']!r} "
                f"does not match source labels {sorted(expected)}"
            )


def main() -> None:
    write_mode = "--write" in sys.argv[1:]
    golden = build_golden()
    cal = golden["splits"][SPLIT_FIT]
    hold = golden["splits"][SPLIT_EVAL]
    if write_mode:
        with open(GOLDEN, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(golden, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        print(
            f"wrote {os.path.relpath(GOLDEN, ROOT)} "
            f"({len(golden['examples'])} examples; "
            f"{SPLIT_FIT}={cal['count']} "
            f"(ADMIT={cal['label_counts']['ADMIT']}, OVERLOADED={cal['label_counts']['OVERLOADED']}), "
            f"{SPLIT_EVAL}={hold['count']} "
            f"(ADMIT={hold['label_counts']['ADMIT']}, OVERLOADED={hold['label_counts']['OVERLOADED']}); "
            f"excluded={len(golden['excluded'])})"
        )
        return
    with open(GOLDEN, encoding="utf-8") as fh:
        tracked = json.load(fh)
    if tracked == golden:
        print(
            f"OK: {os.path.relpath(GOLDEN, ROOT)} matches curated sources "
            f"({len(golden['examples'])} examples; "
            f"{SPLIT_FIT}={cal['count']} "
            f"(ADMIT={cal['label_counts']['ADMIT']}, OVERLOADED={cal['label_counts']['OVERLOADED']}), "
            f"{SPLIT_EVAL}={hold['count']} "
            f"(ADMIT={hold['label_counts']['ADMIT']}, OVERLOADED={hold['label_counts']['OVERLOADED']}); "
            f"excluded={len(golden['excluded'])})"
        )
        return
    raise SystemExit(
        "golden_set.json drift detected; run python -I scripts/gen_dgi_golden.py --write"
    )


if __name__ == "__main__":
    main()
