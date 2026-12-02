#!/usr/bin/env python3
"""Backfill per-session velocity from engine-measured vLLM request traces.

The session ledger records client wall clock and token counts, but older turns
predate per-request engine timings. This script applies the current engine's
measured rates to those turns and writes a sidecar that `castor stats` folds
into the velocity aggregate. It never mutates the ledgers.

Calibration
-----------
3,176 vLLM OpenAI responses from the Patchwork benchmark, all carrying the
`metrics{time_to_first_token_ms, queue_time_ms, generation_time_ms}` block
returned by `--enable-per-request-metrics`:

- decode: 111.17 tok/s token-weighted (median 119.13, p90 137)
- fresh prefill: 914.25 tok/s token-weighted (median 932.5; 990.6 for prompts
  above 5k fresh tokens)

Only sessions without native engine timings are included. `castor stats`
always prefers native `llama.cpp` `timings`, SGLang `meta_info`, or vLLM
per-request `metrics` when present.

Run with `--dry-run` to print the summary without writing.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

BASELINE_NAME = "__baseline__"
SOURCE = "vllm-per-request calibration"
DECODE_TPS = 111.17
PREFILL_TPS = 914.25
SAMPLES = 3176


def session_estimate(events_path: Path) -> dict | None:
    turns = 0
    completion = 0
    prompt = 0
    cached = 0
    native = False

    with events_path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") != "dispatch":
                continue
            metrics = ev.get("metrics") or {}
            if (metrics.get("engine_decode_ms") or 0) > 0 or (
                metrics.get("engine_prompt_ms") or 0
            ) > 0:
                native = True
            turns += 1
            completion += metrics.get("completion_tokens") or 0
            prompt += metrics.get("prompt_tokens") or 0
            cached += metrics.get("cached_tokens") or 0

    if native or turns == 0:
        return None

    fresh = max(prompt - cached, 0)
    return {
        "decode_tokens": completion,
        "decode_ms": completion / DECODE_TPS * 1000.0,
        "prefill_tokens": fresh,
        "prefill_ms": fresh / PREFILL_TPS * 1000.0 if fresh else 0.0,
        "turns": turns,
    }


def baseline_estimate(state: Path) -> dict | None:
    path = state / "telemetry" / "archive" / "archived_baseline.json"
    if not path.exists():
        path = state / "telemetry" / "archived_baseline.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    completion = int(data.get("completion_tokens") or 0)
    fresh = max(int(data.get("prompt_tokens") or 0) - int(data.get("cached_tokens") or 0), 0)
    if not completion and not fresh:
        return None
    return {
        "decode_tokens": completion,
        "decode_ms": completion / DECODE_TPS * 1000.0,
        "prefill_tokens": fresh,
        "prefill_ms": fresh / PREFILL_TPS * 1000.0 if fresh else 0.0,
        "turns": int(data.get("turns") or 0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state-dir",
        default=os.environ.get("CASTOR_STATE_DIR") or str(Path.home() / ".castor"),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    state = Path(args.state_dir).expanduser()
    estimates = {}
    sessions_dir = state / "sessions"
    if sessions_dir.is_dir():
        for session in sorted(p for p in sessions_dir.iterdir() if p.is_dir()):
            result = session_estimate(session / "events.jsonl")
            if result:
                estimates[session.name] = result
    baseline = baseline_estimate(state)
    if baseline:
        estimates[BASELINE_NAME] = baseline

    total_tokens = sum(v["decode_tokens"] for v in estimates.values())
    total_ms = sum(v["decode_ms"] for v in estimates.values())
    prefill_tokens = sum(v["prefill_tokens"] for v in estimates.values())
    prefill_ms = sum(v["prefill_ms"] for v in estimates.values())
    print(
        f"backfilled sessions={len(estimates)} "
        f"decode={total_tokens / (total_ms / 1000.0):.1f} tok/s "
        f"prefill={prefill_tokens / (prefill_ms / 1000.0):.1f} tok/s"
    )
    if args.dry_run:
        return 0

    out = {
        "version": 1,
        "source": SOURCE,
        "samples": SAMPLES,
        "calibration": {
            "decode_tps": DECODE_TPS,
            "prefill_tps": PREFILL_TPS,
            "samples": SAMPLES,
        },
        "sessions": estimates,
    }
    path = state / "telemetry" / "velocity_backfill.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
