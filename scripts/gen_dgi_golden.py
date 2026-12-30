#!/usr/bin/env python3
"""gen_dgi_golden.py - Build/check evals/dgi/golden_set.json.

The golden DGI benchmark set is curated ONLY from real dispatch prompts:
  - evals/dgi/field_eval.json (individually audited v2 field prompts)
  - evals/dgi/dataset.json, restricted to entries with domain == "real_session"

Synthetic/calibration/stress fixtures (evals/dgi/calibration_balanced.json,
src/mcp/dgi_anchors.json) are intentionally kept separate and never enter the
golden set.

Curating rules:
  * Labels normalize to ADMIT | OVERLOADED. field_eval already uses those
    labels; dataset real_session maps ADMIT -> ADMIT and REJECT -> OVERLOADED.
  * Deduplicate on sha256(prompt UTF-8 bytes). When one prompt appears in both
    sources, the field_eval record is canonical (it is the individually
    audited v2 label); the dataset record is recorded under duplicates.
  * Every prompt hash is recomputed from the exact prompt text. Two field_eval
    records carry a stale recorded sha256; that mismatch is preserved in the
    per-example provenance fields instead of being copied into the golden pin.
  * Deterministic stratified split: within each label, examples are sorted by
    prompt sha256 and every 5th is assigned to the held-out split (20%).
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

SPLIT_SALT = "castor-dgi-golden-v1"
HOLDOUT_STRIDE = 5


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

    entries: dict[str, dict] = {}
    recorded_hash_mismatches = []

    for ex in field_examples:
        prompt = ex["prompt"]
        digest = sha256_text(prompt)
        recorded = ex.get("sha256")
        matches = recorded == digest
        if not matches:
            recorded_hash_mismatches.append(ex["id"])
        entries[digest] = {
            "id": ex["id"],
            "prompt": prompt,
            "label": ex["label"],
            "source": "field_eval",
            "source_id": ex["id"],
            "source_file": "evals/dgi/field_eval.json",
            "source_file_sha256": field_hash,
            "source_label": ex["label"],
            "source_provenance": ex.get("source"),
            "source_recorded_sha256": recorded,
            "source_recorded_sha256_matches": matches,
            "category": ex.get("category", ""),
            "rationale": ex.get("rationale"),
            "sha256": digest,
            "duplicates": [],
        }

    label_map = {"ADMIT": "ADMIT", "REJECT": "OVERLOADED"}
    for ex in real_session:
        prompt = ex["prompt"]
        digest = sha256_text(prompt)
        label = label_map.get(ex["expected"])
        if label is None:
            raise SystemExit(
                f"dataset real_session {ex['id']}: unknown expected label {ex['expected']!r}"
            )
        if digest in entries:
            entries[digest]["duplicates"].append(
                {
                    "source": "dataset_real_session",
                    "source_id": ex["id"],
                    "source_label": ex["expected"],
                    "normalized_label": label,
                }
            )
            continue
        entries[digest] = {
            "id": ex["id"],
            "prompt": prompt,
            "label": label,
            "source": "dataset_real_session",
            "source_id": ex["id"],
            "source_file": "evals/dgi/dataset.json",
            "source_file_sha256": dataset_hash,
            "source_label": ex["expected"],
            "source_provenance": f"evals/dgi/dataset.json#{ex['id']}",
            "source_recorded_sha256": None,
            "source_recorded_sha256_matches": None,
            "category": "real_session",
            "rationale": None,
            "sha256": digest,
            "duplicates": [],
        }

    examples = list(entries.values())
    # Deterministic stratified split with an untouched holdout.
    for label in ("ADMIT", "OVERLOADED"):
        group = sorted(
            (e for e in examples if e["label"] == label),
            key=lambda e: e["sha256"],
        )
        for index, entry in enumerate(group):
            entry["split"] = (
                "holdout" if index % HOLDOUT_STRIDE == 0 else "calibration"
            )
    examples.sort(key=lambda e: (e["split"], e["label"], e["id"]))

    split_hashes = {
        split: split_hash([e for e in examples if e["split"] == split])
        for split in ("calibration", "holdout")
    }
    splits = {}
    for split in ("calibration", "holdout"):
        rows = [e for e in examples if e["split"] == split]
        splits[split] = {
            "count": len(rows),
            "label_counts": {
                "ADMIT": sum(1 for e in rows if e["label"] == "ADMIT"),
                "OVERLOADED": sum(1 for e in rows if e["label"] == "OVERLOADED"),
            },
            "sha256": split_hashes[split],
        }

    over_field = sum(
        1 for e in examples if e["source"] == "field_eval"
    )
    return {
        "schema_version": 1,
        "description": (
            "DGI golden benchmark set curated only from real dispatch prompts: "
            "evals/dgi/field_eval.json and real_session entries of "
            "evals/dgi/dataset.json. Synthetic calibration/stress fixtures are "
            "kept separate. Deduplicated by prompt SHA-256 with a stratified "
            "held-out split."
        ),
        "schema": {
            "schema_version": "golden set format version",
            "sources": "source files, filters, and SHA-256 pins",
            "label_mapping": "source label -> canonical ADMIT/OVERLOADED label",
            "split_algorithm": "deterministic stratified split rule",
            "split_hash_definition": "sha256 over '<id>\\t<label>\\t<sha256>\\n' for examples sorted by id",
            "splits": "per-split counts, label counts, and SHA-256 pins",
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
                "duplicates": "same-prompt records dropped by deduplication",
            },
        },
        "sources": [
            {
                "path": "evals/dgi/field_eval.json",
                "sha256": field_hash,
                "selected": len(field_examples),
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
            "dedup_policy": "field_eval is canonical when the same prompt SHA-256 appears in both sources",
        },
        "split_algorithm": {
            "salt": SPLIT_SALT,
            "rule": (
                "within each label, sort by prompt sha256 and assign every "
                f"{HOLDOUT_STRIDE}th example (index % {HOLDOUT_STRIDE} == 0) to holdout"
            ),
            "holdout_stride": HOLDOUT_STRIDE,
        },
        "split_hash_definition": (
            "sha256 of the UTF-8 concatenation of '<id>\\t<label>\\t<sha256>\\n' "
            "for every example in the split sorted ascending by id"
        ),
        "deduplication": {
            "key": "sha256(prompt UTF-8 bytes)",
            "unique_prompts": len(examples),
            "dropped_duplicates": sum(len(e["duplicates"]) for e in examples),
            "field_eval_source_hash_mismatches": sorted(recorded_hash_mismatches),
        },
        "splits": splits,
        "examples": examples,
    }


def main() -> None:
    write_mode = "--write" in sys.argv[1:]
    golden = build_golden()
    if write_mode:
        with open(GOLDEN, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(golden, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        print(
            f"wrote {os.path.relpath(GOLDEN, ROOT)} "
            f"({len(golden['examples'])} examples; "
            f"calibration={golden['splits']['calibration']['count']}, "
            f"holdout={golden['splits']['holdout']['count']})"
        )
        return
    with open(GOLDEN, encoding="utf-8") as fh:
        tracked = json.load(fh)
    if tracked == golden:
        print(
            f"OK: {os.path.relpath(GOLDEN, ROOT)} matches curated sources "
            f"({len(golden['examples'])} examples; "
            f"calibration={golden['splits']['calibration']['count']}, "
            f"holdout={golden['splits']['holdout']['count']})"
        )
        return
    raise SystemExit(
        "golden_set.json drift detected; run python -I scripts/gen_dgi_golden.py --write"
    )


if __name__ == "__main__":
    main()
