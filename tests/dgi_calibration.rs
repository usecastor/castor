//! Live DGI calibration sweep against the configured serving engine.
//!
//! `#[ignore]`-gated: runs ONLY when explicitly invoked with `--ignored`,
//! because it requires a live OpenAI-compatible engine. The effective
//! `model` and `base_url` are discovered from Castor's normal configuration
//! precedence (environment variables > `config.json` > `auto_config.json` >
//! built-in defaults, including the active profile), with the engine's live
//! profile model id used when no model is pinned. Nothing is hardcoded to a
//! particular engine, model, or profile.
//!
//! It calls the exact production probe path
//! (`castor::mcp::dgi::evaluate_configured_model_probe_with_margin` with
//! `max_tokens: 1`), over the curated real-prompt golden set in
//! `evals/dgi/golden_set.json`. Threshold selection runs ONLY on the
//! `calibration` fitting split under a false-reject constraint (never raw
//! F1, never the holdout split). The separate untouched `holdout` split is
//! evaluated and reported only. The resulting per-model record is merged into
//! `evals/dgi/calibration_results.json` keyed by model id + rubric hash +
//! probe-shape hash + golden split hashes, with the selected margin, confusion
//! tables, and per-example margins. The registry is never written before the
//! selection has passed validation.
//!
//! Run: `cargo test --test dgi_calibration -- --ignored --nocapture`
//! Also run `cargo test --test dgi_calibration` for the pure selection tests.

#![cfg(feature = "mcp")]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use castor::mcp::dgi::{
    CALIBRATION_EVAL_SPLIT, CALIBRATION_FIT_SPLIT, CalibrationError, MAX_FALSE_REJECT_RATE,
    evaluate_configured_model_probe_with_margin, golden_split_hashes,
    golden_split_hashes_from_value, probe_shape_sha256, resolve_calibration_from_json,
    rubric_sha256, validate_calibration_registry_for_config, validate_calibration_registry_json,
};
use serde_json::{Value, json};

/// Margin sweep thresholds (reject iff `delta_z > threshold`).
const SWEEP: &[f64] = &[
    -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0,
];

/// Minimum examples per label required in each split before selection is
/// allowed; prevents vacuous/NaN metrics from selecting a threshold.
const MIN_SAMPLES_PER_LABEL: usize = 5;

/// A very low probe margin makes the production decode report the raw
/// two-sided log-odds margin (`delta_z`) rather than only the verdict, so one
/// probe yields a threshold-independent margin. One-sided top-K probes are
/// recorded as ambiguous (no margin) and excluded from confusion statistics.
const PROBE_MARGIN: f64 = -1_000_000.0;

const GOLDEN_SET_PATH: &str = "evals/dgi/golden_set.json";
const CALIBRATION_RESULTS_PATH: &str = "evals/dgi/calibration_results.json";
const SELECTION_CRITERION: &str = "maximize calibration recall subject to false_reject_rate <= max_false_reject_rate; tie-break lower false_reject_rate, then higher precision, then lower margin";

/// One probed golden example.
#[derive(Clone)]
struct ProbeRecord {
    id: String,
    split: String,
    category: String,
    source: String,
    ground_truth: String,
    /// `None` when the production decode returned `DgiVerdict::Ambiguous`
    /// (one choice side absent from top_logprobs). Ambiguous records are
    /// excluded from every confusion statistic and tracked separately.
    margin: Option<f64>,
    source_kind: String,
    latency_ms: u64,
}

impl ProbeRecord {
    fn is_ambiguous(&self) -> bool {
        self.margin.is_none()
    }
}

/// A golden-set example as loaded from disk.
struct Example {
    id: String,
    prompt: String,
    label: String,
    category: String,
    source: String,
    split: String,
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn load_golden_doc(path: &Path) -> Value {
    let raw =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

fn default_test_config() -> castor::config::Config {
    let loaded = castor::config::load_isolated_defaults().expect("builtin default config");
    let _ = std::fs::remove_dir_all(&loaded.config.state_dir);
    loaded.config
}

fn examples_from_golden(doc: &Value) -> Vec<Example> {
    let examples = doc["examples"]
        .as_array()
        .expect("golden set must contain an examples array");
    let mut out = Vec::with_capacity(examples.len());
    for ex in examples {
        let id = ex["id"].as_str().expect("golden example id").to_string();
        let prompt = ex["prompt"]
            .as_str()
            .expect("golden example prompt")
            .to_string();
        let label = ex["label"]
            .as_str()
            .expect("golden example label")
            .to_string();
        let split = ex["split"]
            .as_str()
            .expect("golden example split")
            .to_string();
        let recorded = ex["sha256"]
            .as_str()
            .expect("golden example sha256");
        let computed = castor::mcp::dgi::sha256_hex_bytes(prompt.as_bytes());
        assert_eq!(
            computed, recorded,
            "golden example {id}: prompt sha256 drifted"
        );
        assert!(
            matches!(label.as_str(), "ADMIT" | "OVERLOADED"),
            "golden example {id}: invalid label {label:?}"
        );
        assert!(
            matches!(split.as_str(), "calibration" | "holdout"),
            "golden example {id}: invalid split {split:?}"
        );
        out.push(Example {
            id,
            prompt,
            label,
            category: ex["category"].as_str().unwrap_or("").to_string(),
            source: ex["source"].as_str().unwrap_or("").to_string(),
            split,
        });
    }
    out
}

/// Discover the effective serving target from Castor's config/profile/env
/// precedence rather than pinning any model or engine name.
async fn discover_target() -> (castor::config::Config, String, String) {
    let loaded = castor::config::load().expect("castor config loads");
    let cfg = loaded.config;
    let state = castor::state::StateDir::from_config(&cfg);
    let model = match cfg.model.clone() {
        Some(model) if !model.trim().is_empty() => model,
        _ => {
            let profile = castor::engine::EngineLifecycle::new(&cfg, &state)
                .profile()
                .await
                .unwrap_or_else(|e| {
                    panic!(
                        "cannot discover the serving model from config/profile/env: {e}; \
                         set CASTOR_MODEL or a profile model"
                    )
                });
            profile.model_id
        }
    };
    let base_url = cfg
        .base_url
        .clone()
        .filter(|url| !url.trim().is_empty())
        .unwrap_or_else(|| {
            panic!("no base_url configured; set CASTOR_BASE_URL or config base_url")
        });
    (cfg, model, base_url)
}

fn verdict_at(margin: Option<f64>, threshold: f64) -> &'static str {
    match margin {
        Some(margin) if margin > threshold => "REJECT",
        Some(_) => "ADMIT",
        None => "AMBIGUOUS",
    }
}

/// One split's confusion matrix at a threshold. Positive class = OVERLOADED.
/// Ambiguous records are never folded into TP/FP/TN/FN; they are counted in
/// `ambiguous` and excluded from every rate.
#[derive(Debug, Clone, Copy)]
struct Confusion {
    tp: usize,
    fp: usize,
    tn: usize,
    fn_: usize,
    ambiguous: usize,
}

fn confusion(records: &[&ProbeRecord], threshold: f64) -> Confusion {
    let mut c = Confusion {
        tp: 0,
        fp: 0,
        tn: 0,
        fn_: 0,
        ambiguous: 0,
    };
    for r in records {
        let Some(margin) = r.margin else {
            c.ambiguous += 1;
            continue;
        };
        let predicted_reject = verdict_at(Some(margin), threshold) == "REJECT";
        match (r.ground_truth == "OVERLOADED", predicted_reject) {
            (true, true) => c.tp += 1,
            (true, false) => c.fn_ += 1,
            (false, true) => c.fp += 1,
            (false, false) => c.tn += 1,
        }
    }
    c
}

fn precision(c: &Confusion) -> f64 {
    if c.tp + c.fp == 0 {
        f64::NAN
    } else {
        c.tp as f64 / (c.tp + c.fp) as f64
    }
}

fn recall(c: &Confusion) -> f64 {
    if c.tp + c.fn_ == 0 {
        f64::NAN
    } else {
        c.tp as f64 / (c.tp + c.fn_) as f64
    }
}

fn f1(c: &Confusion) -> f64 {
    let (p, r) = (precision(c), recall(c));
    if p.is_nan() || r.is_nan() || p + r == 0.0 {
        f64::NAN
    } else {
        2.0 * p * r / (p + r)
    }
}

/// False-reject rate: fraction of ADMIT ground truths wrongly rejected.
fn false_reject_rate(c: &Confusion) -> f64 {
    if c.fp + c.tn == 0 {
        f64::NAN
    } else {
        c.fp as f64 / (c.fp + c.tn) as f64
    }
}

fn fmt3(v: f64) -> String {
    if v.is_nan() {
        "  n/a".to_string()
    } else {
        format!("{v:.3}")
    }
}

/// One threshold's metrics.
#[derive(Debug, Clone, Copy)]
struct Selection {
    margin: f64,
    confusion: Confusion,
    precision: f64,
    recall: f64,
    f1: f64,
    false_reject_rate: f64,
}

impl Selection {
    fn at(records: &[&ProbeRecord], threshold: f64) -> Self {
        let c = confusion(records, threshold);
        Self {
            margin: threshold,
            confusion: c,
            precision: precision(&c),
            recall: recall(&c),
            f1: f1(&c),
            false_reject_rate: false_reject_rate(&c),
        }
    }
}

/// True when `candidate` beats `incumbent` under the selection tie-break:
/// higher recall, then lower false-reject rate, then higher precision, then
/// lower margin.
fn is_better_valid(candidate: &Selection, incumbent: &Selection) -> bool {
    candidate.recall > incumbent.recall + 1e-12
        || ((candidate.recall - incumbent.recall).abs() <= 1e-12
            && (candidate.false_reject_rate < incumbent.false_reject_rate - 1e-12
                || ((candidate.false_reject_rate - incumbent.false_reject_rate).abs() <= 1e-12
                    && (candidate.precision > incumbent.precision + 1e-12
                        || ((candidate.precision - incumbent.precision).abs() <= 1e-12
                            && candidate.margin < incumbent.margin)))))
}

/// Select the reject threshold on the `calibration` fitting split ONLY:
/// among thresholds whose false-reject rate is <= `MAX_FALSE_REJECT_RATE`,
/// maximize recall (tie-break lower false-reject rate, then higher precision,
/// then lower margin). Returns `Err` when the split lacks the minimum samples
/// per label or when no threshold satisfies the false-reject constraint; it
/// never falls back to an invalid threshold.
fn select_margin_on_calibration(records: &[&ProbeRecord]) -> Result<Selection, String> {
    let ambiguous = records.iter().filter(|r| r.is_ambiguous()).count();
    let scored: Vec<&ProbeRecord> = records
        .iter()
        .copied()
        .filter(|r| !r.is_ambiguous())
        .collect();
    let admit = scored
        .iter()
        .filter(|r| r.ground_truth == "ADMIT")
        .count();
    let overloaded = scored
        .iter()
        .filter(|r| r.ground_truth == "OVERLOADED")
        .count();
    let unknown = scored.len() - admit - overloaded;
    if unknown != 0 {
        return Err(format!(
            "calibration split has {unknown} examples with an unknown label"
        ));
    }
    if admit < MIN_SAMPLES_PER_LABEL || overloaded < MIN_SAMPLES_PER_LABEL {
        return Err(format!(
            "calibration split has {admit} ADMIT and {overloaded} OVERLOADED scored examples \
             ({ambiguous} ambiguous excluded); need at least {MIN_SAMPLES_PER_LABEL} of each"
        ));
    }
    let mut valid: Option<Selection> = None;
    for &t in SWEEP {
        let raw = Selection::at(records, t);
        if raw.recall.is_nan() || raw.false_reject_rate.is_nan() {
            continue;
        }
        if raw.false_reject_rate > MAX_FALSE_REJECT_RATE + 1e-12 {
            continue;
        }
        let candidate = Selection {
            precision: if raw.precision.is_nan() {
                0.0
            } else {
                raw.precision
            },
            ..raw
        };
        if valid
            .as_ref()
            .is_none_or(|incumbent| is_better_valid(&candidate, incumbent))
        {
            valid = Some(candidate);
        }
    }
    valid.ok_or_else(|| {
        format!(
            "no threshold in SWEEP satisfies false_reject_rate <= {MAX_FALSE_REJECT_RATE} \
             on the calibration split ({admit} ADMIT, {overloaded} OVERLOADED)"
        )
    })
}

/// Validate a selected threshold before it can ever be persisted.
fn validate_selection(selection: &Selection) -> Result<(), String> {
    if !selection.margin.is_finite() {
        return Err("selected margin is not finite".to_string());
    }
    if selection.false_reject_rate.is_nan()
        || selection.false_reject_rate > MAX_FALSE_REJECT_RATE + 1e-12
    {
        return Err(format!(
            "selected threshold false_reject_rate {} exceeds max {}",
            selection.false_reject_rate, MAX_FALSE_REJECT_RATE
        ));
    }
    if selection.recall.is_nan() {
        return Err("selected threshold recall is undefined (no positives)".to_string());
    }
    Ok(())
}

fn print_sweep_table(name: &str, records: &[&ProbeRecord]) {
    let ambiguous = records.iter().filter(|r| r.is_ambiguous()).count();
    println!(
        "\n=== margin sweep: {name} (n={}, ambiguous excluded={ambiguous}) ===",
        records.len()
    );
    println!(
        "{:>8} | {:>3} {:>3} {:>3} {:>3} | {:>6} {:>6} {:>6} {:>7}",
        "margin", "TP", "FP", "TN", "FN", "prec", "rec", "f1", "frr"
    );
    for &t in SWEEP {
        let c = confusion(records, t);
        println!(
            "{:>8.2} | {:>3} {:>3} {:>3} {:>3} | {:>6} {:>6} {:>6} {:>7}",
            t,
            c.tp,
            c.fp,
            c.tn,
            c.fn_,
            fmt3(precision(&c)),
            fmt3(recall(&c)),
            fmt3(f1(&c)),
            fmt3(false_reject_rate(&c)),
        );
    }
}

fn sweep_rows(name: &str, records: &[&ProbeRecord]) -> Vec<Value> {
    SWEEP
        .iter()
        .map(|&t| {
            let c = confusion(records, t);
            json!({
                "split": name,
                "margin": t,
                "tp": c.tp, "fp": c.fp, "tn": c.tn, "fn": c.fn_,
                "ambiguous": c.ambiguous,
                "precision": precision(&c),
                "recall": recall(&c),
                "f1": f1(&c),
                "false_reject_rate": false_reject_rate(&c),
            })
        })
        .collect()
}

fn confusion_row(name: &str, s: &Selection) -> Value {
    json!({
        "split": name,
        "margin": s.margin,
        "tp": s.confusion.tp,
        "fp": s.confusion.fp,
        "tn": s.confusion.tn,
        "fn": s.confusion.fn_,
        "ambiguous": s.confusion.ambiguous,
        "precision": s.precision,
        "recall": s.recall,
        "f1": s.f1,
        "false_reject_rate": s.false_reject_rate,
    })
}

/// Probe every golden example sequentially at the neutral probe margin,
/// recording the raw margin + decode source + latency.
async fn probe_all(
    cfg: &castor::config::Config,
    model: &str,
    http: &reqwest::Client,
    examples: &[Example],
) -> Vec<ProbeRecord> {
    let mut out = Vec::with_capacity(examples.len());
    for (i, ex) in examples.iter().enumerate() {
        let started = Instant::now();
        let eval = evaluate_configured_model_probe_with_margin(
            cfg,
            model,
            &ex.prompt,
            PROBE_MARGIN,
            http,
        )
        .await
        .unwrap_or_else(|e| panic!("probe {} ({}) failed: {e}", ex.id, ex.split));
        let latency_ms = started.elapsed().as_millis() as u64;
        let margin = if eval.verdict.is_ambiguous() {
            // One-sided top_logprobs: no sound delta_z exists. Keep the
            // record with margin None so it is excluded from confusion
            // statistics and counted separately as ambiguous.
            assert_eq!(
                eval.margin, None,
                "probe {} ({}) ambiguous outcome must not carry a margin",
                ex.id, ex.split
            );
            None
        } else {
            let Some(margin) = eval.margin else {
                panic!(
                    "probe {} ({}) returned no log-odds margin (source={}); \
                     the serving engine must return token-0 logprobs for calibration",
                    ex.id, ex.split, eval.source
                );
            };
            if !margin.is_finite() {
                panic!(
                    "probe {} ({}) returned a non-finite margin ({margin})",
                    ex.id, ex.split
                );
            }
            Some(margin)
        };
        out.push(ProbeRecord {
            id: ex.id.clone(),
            split: ex.split.clone(),
            category: ex.category.clone(),
            source: ex.source.clone(),
            ground_truth: ex.label.clone(),
            margin,
            source_kind: eval.source.to_string(),
            latency_ms,
        });
        if (i + 1) % 25 == 0 || i + 1 == examples.len() {
            println!("  probed {}/{}", i + 1, examples.len());
        }
    }
    out
}

fn record_json(r: &ProbeRecord, selected_margin: f64) -> Value {
    json!({
        "id": r.id,
        "split": r.split,
        "category": r.category,
        "source": r.source,
        "ground_truth": r.ground_truth,
        "verdict": verdict_at(r.margin, selected_margin),
        "margin": r.margin,
        "probe_source": r.source_kind,
        "latency_ms": r.latency_ms,
    })
}

fn median_p95(values: &mut [u64]) -> (u64, u64, u64) {
    values.sort_unstable();
    if values.is_empty() {
        return (0, 0, 0);
    }
    let p50 = values[values.len() / 2];
    let p95 = values[((values.len() as f64 * 0.95).ceil() as usize).saturating_sub(1)];
    (p50, p95, values[0])
}

fn selection_policy_json() -> Value {
    json!({
        "fit_split": CALIBRATION_FIT_SPLIT,
        "eval_split": CALIBRATION_EVAL_SPLIT,
        "max_false_reject_rate": MAX_FALSE_REJECT_RATE,
        "criterion": SELECTION_CRITERION,
    })
}

fn default_registry() -> Value {
    json!({
        "schema_version": 2,
        "golden_set": GOLDEN_SET_PATH,
        "selection_policy": selection_policy_json(),
        "records": [],
    })
}

/// Validate and merge this model's record into the tracked registry,
/// replacing any prior record for the same `model_id` while preserving other
/// models. A malformed existing registry is an error (never silently reset).
fn merge_record_into_registry(
    path: &Path,
    record: Value,
    model_id: &str,
) -> Result<(), String> {
    let mut doc = match std::fs::read_to_string(path) {
        Ok(raw) => {
            validate_calibration_registry_json(&raw)
                .map_err(|e| format!("existing calibration registry is invalid: {e}"))?;
            serde_json::from_str::<Value>(&raw)
                .map_err(|e| format!("parse existing calibration registry: {e}"))?
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => default_registry(),
        Err(e) => return Err(format!("read calibration registry: {e}")),
    };
    let mut records = doc["records"]
        .as_array()
        .cloned()
        .ok_or_else(|| "existing calibration registry is missing records array".to_string())?;
    records.retain(|r| r["model_id"].as_str() != Some(model_id));
    records.push(record);
    records.sort_by(|a, b| {
        a["model_id"]
            .as_str()
            .unwrap_or("")
            .cmp(b["model_id"].as_str().unwrap_or(""))
    });
    doc["schema_version"] = json!(2);
    doc["golden_set"] = json!(GOLDEN_SET_PATH);
    doc["selection_policy"] = selection_policy_json();
    doc["records"] = Value::Array(records);
    let text = serde_json::to_string_pretty(&doc)
        .map_err(|e| format!("serialize calibration registry: {e}"))?;
    validate_calibration_registry_json(&text)
        .map_err(|e| format!("refusing to write invalid calibration registry: {e}"))?;
    atomic_write_registry(path, &format!("{text}\n"))
}

/// Write the registry atomically: tempfile in the target directory, fsync,
/// then persist/rename onto the target so a crash never leaves a partial
/// registry and readers see either the old or the new complete file.
fn atomic_write_registry(path: &Path, content: &str) -> Result<(), String> {
    use std::io::Write;

    let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)
        .map_err(|e| format!("create calibration registry directory: {e}"))?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)
        .map_err(|e| format!("create temporary calibration registry: {e}"))?;
    tmp.write_all(content.as_bytes())
        .map_err(|e| format!("write temporary calibration registry: {e}"))?;
    tmp.as_file()
        .sync_all()
        .map_err(|e| format!("sync temporary calibration registry: {e}"))?;
    if let Err(e) = tmp.persist(path) {
        let io_err: std::io::Error = e.into();
        return Err(format!("persist calibration registry: {io_err}"));
    }
    Ok(())
}

/// Validate then persist. Selection must already be `Ok` (the live sweep
/// refuses to build/write a record when selection fails), the record's
/// `selected_margin` must equal the validated `Selection.margin`, and the
/// selection is re-validated here so no invalid or mismatched threshold can
/// ever reach disk.
fn write_validated_record(
    path: &Path,
    selection: &Selection,
    record: Value,
    model_id: &str,
) -> Result<(), String> {
    validate_selection(selection)?;
    let record_margin = record
        .get("selected_margin")
        .and_then(Value::as_f64)
        .ok_or_else(|| "calibration record is missing a numeric selected_margin".to_string())?;
    if record_margin != selection.margin {
        return Err(format!(
            "calibration record selected_margin {record_margin} does not equal selected margin {}",
            selection.margin
        ));
    }
    merge_record_into_registry(path, record, model_id)
}

fn make_probe(id: &str, label: &str, margin: f64) -> ProbeRecord {
    ProbeRecord {
        id: id.to_string(),
        split: CALIBRATION_FIT_SPLIT.to_string(),
        category: String::new(),
        source: String::new(),
        ground_truth: label.to_string(),
        margin: Some(margin),
        source_kind: "probe".to_string(),
        latency_ms: 0,
    }
}

fn make_ambiguous_probe(id: &str, label: &str) -> ProbeRecord {
    ProbeRecord {
        id: id.to_string(),
        split: CALIBRATION_FIT_SPLIT.to_string(),
        category: String::new(),
        source: String::new(),
        ground_truth: label.to_string(),
        margin: None,
        source_kind: "ambiguous_one_sided".to_string(),
        latency_ms: 0,
    }
}

fn valid_record(model_id: &str, margin: f64, probe_shape: &str) -> Value {
    json!({
        "model_id": model_id,
        "base_url": "http://127.0.0.1:1/v1",
        "rubric_sha256": rubric_sha256(),
        "probe_shape_sha256": probe_shape,
        "split_hashes": {
            "calibration": "0".repeat(64),
            "holdout": "1".repeat(64),
        },
        "selected_margin": margin,
        "selection": {
            "fit_split": CALIBRATION_FIT_SPLIT,
            "max_false_reject_rate": MAX_FALSE_REJECT_RATE,
            "criterion": SELECTION_CRITERION,
            "confusion": {
                "split": CALIBRATION_FIT_SPLIT,
                "margin": margin,
                "tp": 5, "fp": 0, "tn": 20, "fn": 0,
                "precision": 1.0, "recall": 1.0, "f1": 1.0,
                "false_reject_rate": 0.0,
            },
        },
        "confusion": {
            "calibration": {"at_selected_margin": {}, "sweep": []},
            "holdout": {
                "at_selected_margin": {
                    "split": CALIBRATION_EVAL_SPLIT,
                    "margin": margin,
                    "tp": 8,
                    "fp": 2,
                    "tn": 38,
                    "fn": 2,
                    "precision": 0.8,
                    "recall": 0.8,
                    "f1": 0.8,
                    "false_reject_rate": 0.05,
                },
                "sweep": [],
            },
        },
        "latency_ms": {"p50": 1, "p95": 1, "min": 1, "n": 25},
        "date": "2026-01-01T00:00:00Z",
        "dgi_reasoning_effort": "none",
        "dgi_fail_open": false,
        "per_example": [],
    })
}

#[test]
fn selection_uses_calibration_false_reject_constraint_not_raw_f1() {
    // 10 ADMIT (one near the threshold) + 5 OVERLOADED.
    // t = 0.0: TP=5, FP=1, FN=0, TN=9 -> recall 1.0, FRR 0.10 > 0.05 (invalid).
    // t = 0.5: TP=0, FP=0, FN=5, TN=10 -> recall 0.0, FRR 0.00 (valid).
    // Raw F1 would prefer t = 0.0; the false-reject constraint forbids it.
    let mut records = Vec::new();
    for i in 0..9 {
        records.push(make_probe(&format!("a{i}"), "ADMIT", -1.0));
    }
    records.push(make_probe("a9", "ADMIT", 0.4));
    for i in 0..5 {
        records.push(make_probe(
            &format!("o{i}"),
            "OVERLOADED",
            0.45 + i as f64 * 0.01,
        ));
    }
    let refs: Vec<&ProbeRecord> = records.iter().collect();
    let selected = select_margin_on_calibration(&refs)
        .expect("a valid threshold exists under the false-reject constraint");
    assert!(
        selected.false_reject_rate <= MAX_FALSE_REJECT_RATE + 1e-12,
        "selected threshold must satisfy the false-reject constraint: {selected:?}"
    );
    assert_eq!(selected.margin, 0.5);
    assert_eq!(selected.confusion.fp, 0);
}

#[test]
fn selection_excludes_ambiguous_examples_transparently() {
    let mut records = Vec::new();
    for i in 0..9 {
        records.push(make_probe(&format!("a{i}"), "ADMIT", -1.0));
    }
    records.push(make_probe("a9", "ADMIT", 0.4));
    for i in 0..5 {
        records.push(make_probe(
            &format!("o{i}"),
            "OVERLOADED",
            0.45 + i as f64 * 0.01,
        ));
    }
    // Ambiguous examples must not enter the confusion matrix or flip the
    // selected threshold; they are tracked in `ambiguous`.
    records.push(make_ambiguous_probe("amb_a", "ADMIT"));
    records.push(make_ambiguous_probe("amb_o", "OVERLOADED"));

    let refs: Vec<&ProbeRecord> = records.iter().collect();
    let selected = select_margin_on_calibration(&refs)
        .expect("ambiguous examples are excluded, valid threshold remains");
    assert_eq!(selected.margin, 0.5);
    assert_eq!(selected.confusion.tp, 0);
    assert_eq!(selected.confusion.fp, 0);
    assert_eq!(selected.confusion.tn, 10);
    assert_eq!(selected.confusion.fn_, 5);
    assert_eq!(selected.confusion.ambiguous, 2);

    // Ambiguous examples never count toward the per-label sample minimum.
    let mut too_few = Vec::new();
    for i in 0..4 {
        too_few.push(make_probe(&format!("a{i}"), "ADMIT", -1.0));
    }
    for i in 0..5 {
        too_few.push(make_probe(&format!("o{i}"), "OVERLOADED", 1.0));
    }
    too_few.push(make_ambiguous_probe("amb_a", "ADMIT"));
    let refs: Vec<&ProbeRecord> = too_few.iter().collect();
    let err = select_margin_on_calibration(&refs)
        .expect_err("ambiguous examples must not satisfy MIN_SAMPLES_PER_LABEL");
    assert!(err.contains("ambiguous excluded"), "unexpected error: {err}");

    // Records preserve the distinction (verdict AMBIGUOUS, margin null).
    let amb = &records[15];
    let rec = record_json(amb, 0.5);
    assert_eq!(rec["verdict"], json!("AMBIGUOUS"));
    assert_eq!(rec["margin"], json!(null));
    assert_eq!(rec["probe_source"], json!("ambiguous_one_sided"));
    let scored = record_json(&records[0], 0.5);
    assert_eq!(scored["verdict"], json!("ADMIT"));
    assert_eq!(scored["margin"], json!(-1.0));
}

#[test]
fn selection_rejects_when_no_threshold_meets_false_reject_bound() {
    let mut records = Vec::new();
    for i in 0..10 {
        records.push(make_probe(&format!("a{i}"), "ADMIT", 100.0));
    }
    for i in 0..5 {
        records.push(make_probe(&format!("o{i}"), "OVERLOADED", 101.0));
    }
    let refs: Vec<&ProbeRecord> = records.iter().collect();
    let err = select_margin_on_calibration(&refs)
        .expect_err("no threshold can satisfy FRR <= 0.05 when all ADMIT margins are 100");
    assert!(
        err.contains("no threshold") && err.contains("false_reject_rate"),
        "unexpected error: {err}"
    );
}

#[test]
fn selection_rejects_insufficient_samples() {
    let mut records = Vec::new();
    for i in 0..4 {
        records.push(make_probe(&format!("a{i}"), "ADMIT", -1.0));
    }
    for i in 0..5 {
        records.push(make_probe(&format!("o{i}"), "OVERLOADED", 1.0));
    }
    let refs: Vec<&ProbeRecord> = records.iter().collect();
    let err = select_margin_on_calibration(&refs)
        .expect_err("fewer than 5 ADMIT samples must fail selection");
    assert!(err.contains("at least"), "unexpected error: {err}");
}

#[test]
fn selection_allows_false_reject_rate_exactly_at_bound() {
    // 20 ADMIT: 1 misclassified at t=0.0 -> FRR = 1/20 = 0.05 (allowed).
    let mut records = Vec::new();
    for i in 0..19 {
        records.push(make_probe(&format!("a{i}"), "ADMIT", -1.0));
    }
    records.push(make_probe("a19", "ADMIT", 0.1));
    for i in 0..5 {
        records.push(make_probe(&format!("o{i}"), "OVERLOADED", 0.2));
    }
    let refs: Vec<&ProbeRecord> = records.iter().collect();
    let selected = select_margin_on_calibration(&refs).expect("FRR 0.05 is allowed");
    assert!((selected.false_reject_rate - 0.05).abs() < 1e-12);
    // Tie-break prefers the lower valid margin (-1.0 still classifies the
    // single 0.1-margin ADMIT as a false reject and all 5 OVERLOADED as TP).
    assert_eq!(selected.margin, -1.0);
    validate_selection(&selected).expect("FRR == max is valid");
}

#[test]
fn invalid_selection_never_writes_registry() {
    let path = std::env::temp_dir().join(format!(
        "castor_dgi_invalid_selection_{}.json",
        std::process::id()
    ));
    let sentinel = "{\"sentinel\":\"untouched\"}\n";
    std::fs::write(&path, sentinel).unwrap();
    let before = std::fs::read_to_string(&path).unwrap();

    // 10 ADMIT at margin 100 -> FRR = 1.0 > 0.05.
    let mut bad = Vec::new();
    for i in 0..10 {
        bad.push(make_probe(&format!("a{i}"), "ADMIT", 100.0));
    }
    for i in 0..5 {
        bad.push(make_probe(&format!("o{i}"), "OVERLOADED", 101.0));
    }
    let refs: Vec<&ProbeRecord> = bad.iter().collect();
    assert!(select_margin_on_calibration(&refs).is_err());

    let invalid = Selection::at(&refs, 0.0);
    assert!(validate_selection(&invalid).is_err());
    let err = write_validated_record(
        &path,
        &invalid,
        valid_record("bad-model", 0.0, &"0".repeat(64)),
        "bad-model",
    )
    .expect_err("invalid selection must not be persisted");
    assert!(err.contains("false_reject_rate"), "unexpected error: {err}");
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        before,
        "the registry file must remain untouched"
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn merge_record_into_registry_preserves_other_models() {
    let path = std::env::temp_dir().join(format!(
        "castor_dgi_merge_test_{}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);
    let shape = "a".repeat(64);

    merge_record_into_registry(&path, valid_record("model-a", 0.5, &shape), "model-a")
        .expect("merge model-a");
    merge_record_into_registry(&path, valid_record("model-b", 1.5, &shape), "model-b")
        .expect("merge model-b");
    // Replacing model-a keeps model-b and replaces the old model-a record.
    merge_record_into_registry(&path, valid_record("model-a", 2.5, &shape), "model-a")
        .expect("replace model-a");

    let raw = std::fs::read_to_string(&path).unwrap();
    validate_calibration_registry_json(&raw).expect("merged registry is valid");
    let doc: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(doc["schema_version"], json!(2));
    assert_eq!(doc["golden_set"], json!(GOLDEN_SET_PATH));
    assert_eq!(
        doc["selection_policy"]["fit_split"],
        json!(CALIBRATION_FIT_SPLIT)
    );
    let records = doc["records"].as_array().unwrap();
    assert_eq!(records.len(), 2);
    assert_eq!(records[0]["model_id"], json!("model-a"));
    assert_eq!(records[0]["selected_margin"], json!(2.5));
    assert_eq!(records[1]["model_id"], json!("model-b"));
    assert_eq!(records[1]["selected_margin"], json!(1.5));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn registry_schema_and_policy_validation_is_enforced() {
    let shape = "a".repeat(64);
    let mut doc = default_registry();
    doc["records"] = json!([valid_record("model-a", 0.5, &shape)]);
    let raw = serde_json::to_string(&doc).unwrap();
    validate_calibration_registry_json(&raw).expect("canonical non-empty registry validates");

    // Old holdout-based policy is rejected.
    let mut bad_policy = doc.clone();
    bad_policy["selection_policy"]["fit_split"] = json!("holdout");
    assert!(
        validate_calibration_registry_json(&bad_policy.to_string())
            .unwrap_err()
            .contains("fit_split")
    );

    // Wrong schema version is rejected.
    let mut bad_schema = doc.clone();
    bad_schema["schema_version"] = json!(1);
    assert!(validate_calibration_registry_json(&bad_schema.to_string()).is_err());

    // Record selection evidence must name the fitting split.
    let mut bad_record = doc.clone();
    bad_record["records"][0]["selection"]["fit_split"] = json!("holdout");
    assert!(
        validate_calibration_registry_json(&bad_record.to_string())
            .unwrap_err()
            .contains("selection.fit_split")
    );

    // Duplicate model ids are rejected.
    let mut dup = doc.clone();
    let rec = dup["records"][0].clone();
    dup["records"].as_array_mut().unwrap().push(rec);
    assert!(
        validate_calibration_registry_json(&dup.to_string())
            .unwrap_err()
            .contains("duplicate model_id")
    );

    // Non-finite margin is rejected.
    let mut bad_margin = doc.clone();
    bad_margin["records"][0]["selected_margin"] = json!(null);
    assert!(validate_calibration_registry_json(&bad_margin.to_string()).is_err());
}

#[test]
fn embedded_registry_is_policy_valid_and_empty_or_calibrated() {
    let root = repo_root();
    let raw = std::fs::read_to_string(root.join(CALIBRATION_RESULTS_PATH))
        .expect("tracked calibration registry must exist");
    validate_calibration_registry_json(&raw)
        .expect("embedded calibration_results.json must satisfy schema and policy");
    let shipped: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(shipped["schema_version"], json!(2));
    assert_eq!(shipped["golden_set"], json!(GOLDEN_SET_PATH));
    assert_eq!(
        shipped["selection_policy"]["fit_split"],
        json!(CALIBRATION_FIT_SPLIT)
    );
    assert_eq!(
        shipped["selection_policy"]["eval_split"],
        json!(CALIBRATION_EVAL_SPLIT)
    );
    assert_eq!(
        shipped["selection_policy"]["max_false_reject_rate"],
        json!(MAX_FALSE_REJECT_RATE)
    );
    assert_eq!(
        shipped["selection_policy"]["criterion"],
        json!(SELECTION_CRITERION),
        "shipped criterion metadata must match the selection comparator"
    );
    assert!(
        SELECTION_CRITERION.contains("lower margin"),
        "tie-break metadata must name the lower-margin comparator"
    );
    let records = shipped["records"]
        .as_array()
        .expect("registry must have a records array");

    let golden_raw =
        std::fs::read_to_string(root.join(GOLDEN_SET_PATH)).expect("golden set exists");
    let cfg = default_test_config();
    if records.is_empty() {
        // Explicit empty-with-policy check: an empty registry is valid by
        // policy, but it must resolve as a missing record (never fabricate a
        // default margin). The worker's default policy then fails open loudly;
        // strict mode fails closed.
        let err = resolve_calibration_from_json(&raw, &golden_raw, &cfg, "uncalibrated-model")
            .expect_err("empty registry must not resolve a calibration record");
        assert!(err.is_missing_record(), "{err}");
        assert!(
            err.to_string().contains("no matching DGI calibration record"),
            "{err}"
        );
    } else {
        // A real shipped record must match the current golden/rubric/probe
        // identity. It resolves only when its holdout quality meets the floor;
        // a schema-valid below-floor record must bypass with
        // `BelowHoldoutQualityFloor`.
        validate_calibration_registry_for_config(&raw, &golden_raw, &cfg)
            .expect("shipped calibration records must match current identity");
        let model_id = records[0]["model_id"]
            .as_str()
            .expect("record model_id");
        let margin = records[0]["selected_margin"]
            .as_f64()
            .expect("selected_margin");
        let quality = castor::mcp::dgi::holdout_quality_at_selected_margin(&records[0], margin)
            .expect("shipped record has valid holdout evidence");
        if quality.meets_floor() {
            let resolved = resolve_calibration_from_json(&raw, &golden_raw, &cfg, model_id)
                .expect("above-floor shipped record resolves");
            assert_eq!(resolved.source, "calibration_record");
        } else {
            let err = resolve_calibration_from_json(&raw, &golden_raw, &cfg, model_id)
                .expect_err("below-floor shipped record must bypass DGI by default");
            assert!(
                matches!(err, CalibrationError::BelowHoldoutQualityFloor(_)),
                "expected BelowHoldoutQualityFloor, got {err:?}"
            );
        }
    }
}

fn current_identity_registry(cfg: &castor::config::Config, golden_raw: &str) -> Value {
    let probe_shape = probe_shape_sha256(cfg);
    let split_hashes = castor::mcp::dgi::golden_split_hashes_from_value(
        &serde_json::from_str::<Value>(golden_raw).unwrap(),
    )
    .unwrap();
    let mut registry = default_registry();
    let mut rec = valid_record("calibrated-model", 0.75, &probe_shape);
    rec["split_hashes"] = serde_json::to_value(&split_hashes).unwrap();
    registry["records"] = json!([rec]);
    registry
}

#[test]
fn synthetic_registry_matches_current_identity_and_resolves() {
    let root = repo_root();
    let golden_raw =
        std::fs::read_to_string(root.join(GOLDEN_SET_PATH)).expect("golden set exists");
    let cfg = default_test_config();
    let registry = current_identity_registry(&cfg, &golden_raw);
    let raw = serde_json::to_string(&registry).unwrap();
    validate_calibration_registry_json(&raw).expect("synthetic registry validates");
    validate_calibration_registry_for_config(&raw, &golden_raw, &cfg)
        .expect("synthetic registry matches current identity");
    let resolved =
        resolve_calibration_from_json(&raw, &golden_raw, &cfg, "calibrated-model")
            .expect("matching model record resolves");
    assert_eq!(resolved.margin, 0.75);
    assert_eq!(resolved.source, "calibration_record");
    let err = resolve_calibration_from_json(&raw, &golden_raw, &cfg, "other-model")
        .expect_err("foreign model must not borrow calibrated-model's margin");
    assert!(err.is_missing_record(), "{err}");
    assert!(err.to_string().contains("no matching DGI calibration record"));
}

#[test]
fn stale_registry_records_are_skipped_loudly_and_rejected_by_validation() {
    let root = repo_root();
    let golden_raw =
        std::fs::read_to_string(root.join(GOLDEN_SET_PATH)).expect("golden set exists");
    let cfg = default_test_config();
    let base = current_identity_registry(&cfg, &golden_raw);

    for field in [
        "rubric_sha256",
        "probe_shape_sha256",
        "split_hashes.calibration",
        "split_hashes.holdout",
    ] {
        let mut stale = base.clone();
        match field {
            "rubric_sha256" => {
                stale["records"][0]["rubric_sha256"] = json!("f".repeat(64));
            }
            "probe_shape_sha256" => {
                stale["records"][0]["probe_shape_sha256"] = json!("e".repeat(64));
            }
            "split_hashes.calibration" => {
                stale["records"][0]["split_hashes"]["calibration"] = json!("d".repeat(64));
            }
            "split_hashes.holdout" => {
                stale["records"][0]["split_hashes"]["holdout"] = json!("c".repeat(64));
            }
            other => panic!("unexpected mutation field {other}"),
        }
        let raw = serde_json::to_string(&stale).unwrap();
        // Structurally valid (64-hex), but stale against the current identity.
        validate_calibration_registry_json(&raw)
            .expect("stale record is still structurally valid");
        let validation_err = validate_calibration_registry_for_config(&raw, &golden_raw, &cfg)
            .expect_err("identity validation must reject a stale record");
        assert!(
            validation_err.contains("stale")
                && validation_err.contains("calibrated-model")
                && validation_err.contains(field),
            "{field}: {validation_err}"
        );
        let err = resolve_calibration_from_json(&raw, &golden_raw, &cfg, "calibrated-model")
            .expect_err("stale record must never be applied");
        assert!(err.is_missing_record(), "{field}: {err}");
        let msg = err.to_string();
        assert!(
            msg.contains("no matching DGI calibration record")
                && msg.contains("stale calibration record")
                && msg.contains("calibrated-model"),
            "{field}: {msg}"
        );
        match err {
            CalibrationError::NoMatchingRecord(m) => {
                assert!(m.contains("stale calibration record for model `calibrated-model`"));
            }
            other => panic!("expected NoMatchingRecord, got {other:?}"),
        }
    }

    // A current matching record still resolves alongside a stale sibling.
    let mut mixed = base.clone();
    let mut stale = valid_record("stale-model", 9.5, &"0".repeat(64));
    stale["split_hashes"] = json!({
        "calibration": "0".repeat(64),
        "holdout": "0".repeat(64),
    });
    mixed["records"].as_array_mut().unwrap().push(stale);
    let raw = serde_json::to_string(&mixed).unwrap();
    let resolved =
        resolve_calibration_from_json(&raw, &golden_raw, &cfg, "calibrated-model")
            .expect("matching record resolves even when another record is stale");
    assert_eq!(resolved.margin, 0.75);
    let err = resolve_calibration_from_json(&raw, &golden_raw, &cfg, "stale-model")
        .expect_err("stale model must not resolve");
    assert!(err.to_string().contains("stale calibration record"));
}

#[test]
fn malformed_registry_is_an_invalid_registry_error_not_a_missing_record() {
    let root = repo_root();
    let golden_raw =
        std::fs::read_to_string(root.join(GOLDEN_SET_PATH)).expect("golden set exists");
    let cfg = default_test_config();
    let malformed_cases = [
        "{not json".to_string(),
        "{}".to_string(),
        json!({
            "schema_version": 2,
            "golden_set": GOLDEN_SET_PATH,
            "selection_policy": {
                "fit_split": "holdout",
                "eval_split": "holdout",
                "max_false_reject_rate": 0.05,
                "criterion": "calibration"
            },
            "records": []
        })
        .to_string(),
    ];
    for raw in malformed_cases {
        let err = resolve_calibration_from_json(&raw, &golden_raw, &cfg, "any-model")
            .expect_err("malformed registry must fail");
        assert!(
            matches!(err, CalibrationError::InvalidRegistry(_)),
            "expected InvalidRegistry, got {err:?}"
        );
        assert!(
            !err.is_missing_record(),
            "malformed registry must not be treated as policy-controlled missing record"
        );
        assert!(
            err.to_string().contains("calibration registry"),
            "unexpected message: {err}"
        );
    }
}

#[test]
fn write_validated_record_checks_selection_margin_and_writes_atomically() {
    use std::ffi::OsString;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("calibration_results.json");
    let mut probes = Vec::new();
    for i in 0..10 {
        probes.push(make_probe(&format!("a{i}"), "ADMIT", -1.0));
    }
    for i in 0..5 {
        probes.push(make_probe(&format!("o{i}"), "OVERLOADED", 1.0));
    }
    let refs: Vec<&ProbeRecord> = probes.iter().collect();
    let selection = Selection::at(&refs, 0.5);
    validate_selection(&selection).expect("selection is valid");

    let sentinel = format!(
        "{}\n",
        serde_json::to_string_pretty(&default_registry()).unwrap()
    );
    std::fs::write(&path, &sentinel).unwrap();

    let mismatch = valid_record("model-a", 0.75, &"a".repeat(64));
    let err = write_validated_record(&path, &selection, mismatch, "model-a")
        .expect_err("a record whose selected_margin differs from Selection must not write");
    assert!(
        err.contains("selected_margin") && err.contains("does not equal"),
        "unexpected error: {err}"
    );
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        sentinel,
        "mismatched record must leave the registry untouched"
    );

    let good = valid_record("model-a", selection.margin, &"a".repeat(64));
    write_validated_record(&path, &selection, good, "model-a").expect("matching record writes");
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(doc["records"][0]["selected_margin"], json!(0.5));
    assert_eq!(doc["records"][0]["selection"]["confusion"]["margin"], json!(0.5));

    // Atomic tempfile + rename leaves no temporary files behind.
    let entries: Vec<OsString> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(entries, vec![OsString::from("calibration_results.json")]);
}

#[test]
fn generator_and_runtime_split_hashes_match() {
    let root = repo_root();
    let golden_path = root.join(GOLDEN_SET_PATH);
    let golden_doc = load_golden_doc(&golden_path);
    let rust_hashes =
        golden_split_hashes_from_value(&golden_doc).expect("rust split hashes from disk golden");
    let embedded = golden_split_hashes().expect("embedded split hashes");
    assert_eq!(
        rust_hashes, embedded,
        "embedded golden split hashes must match disk golden_set.json"
    );
    for split in [CALIBRATION_FIT_SPLIT, CALIBRATION_EVAL_SPLIT] {
        assert!(
            rust_hashes.contains_key(split),
            "golden set must pin split {split}"
        );
        assert_eq!(
            golden_doc["splits"][split]["sha256"].as_str(),
            Some(rust_hashes[split].as_str()),
            "generator-pinned split hash for {split} must match rust digest"
        );
    }

    // Run the Python generator's check mode: it rebuilds the golden set from
    // sources and compares it (including hashes) against the tracked file.
    let output = Command::new("python")
        .args(["-I", "scripts/gen_dgi_golden.py", "--check"])
        .current_dir(&root)
        .output()
        .expect("python must be available to run gen_dgi_golden.py --check");
    assert!(
        output.status.success(),
        "generator check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn golden_splits_have_roles_and_enough_real_overloaded_holdout() {
    let doc = load_golden_doc(&repo_root().join(GOLDEN_SET_PATH));
    assert_eq!(
        doc["splits"][CALIBRATION_FIT_SPLIT]["role"],
        json!("fitting: threshold selection only")
    );
    assert_eq!(
        doc["splits"][CALIBRATION_EVAL_SPLIT]["role"],
        json!("evaluation/reporting only; never used for threshold selection")
    );
    assert_eq!(
        doc["split_algorithm"]["fit_split"],
        json!(CALIBRATION_FIT_SPLIT)
    );
    assert_eq!(
        doc["split_algorithm"]["eval_split"],
        json!(CALIBRATION_EVAL_SPLIT)
    );
    let calibration = &doc["splits"][CALIBRATION_FIT_SPLIT];
    let holdout = &doc["splits"][CALIBRATION_EVAL_SPLIT];
    assert!(
        calibration["label_counts"]["ADMIT"].as_u64().unwrap() >= MIN_SAMPLES_PER_LABEL as u64
    );
    assert!(
        calibration["label_counts"]["OVERLOADED"].as_u64().unwrap()
            >= MIN_SAMPLES_PER_LABEL as u64
    );
    assert!(
        holdout["label_counts"]["OVERLOADED"].as_u64().unwrap()
            >= MIN_SAMPLES_PER_LABEL as u64,
        "holdout must contain enough real OVERLOADED examples for evaluation"
    );
    // Exact-prompt label conflicts are excluded, not silently resolved.
    let conflicts = doc["excluded"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| {
            e["reasons"]
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r == "label_conflict")
        })
        .count();
    assert!(conflicts > 0, "generator must record excluded label conflicts");
    let golden_shas: std::collections::BTreeSet<_> = doc["examples"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["sha256"].as_str().unwrap().to_string())
        .collect();
    for excluded in doc["excluded"].as_array().unwrap() {
        assert!(
            !golden_shas.contains(excluded["sha256"].as_str().unwrap()),
            "excluded conflict must not appear in golden examples"
        );
    }
}

#[tokio::test]
#[ignore = "live-engine sweep: requires a configured serving engine (cargo test --test dgi_calibration -- --ignored --nocapture)"]
async fn live_dgi_calibration_sweep() {
    let root = repo_root();
    let golden_path = root.join(GOLDEN_SET_PATH);
    let golden_doc = load_golden_doc(&golden_path);
    let examples = examples_from_golden(&golden_doc);
    let disk_split_hashes =
        golden_split_hashes_from_value(&golden_doc).expect("golden set split hashes");
    let split_hashes = golden_split_hashes().expect("embedded golden set split hashes");
    assert_eq!(
        split_hashes, disk_split_hashes,
        "embedded golden_set.json differs from the working tree file"
    );
    let calibration_count = examples
        .iter()
        .filter(|e| e.split == CALIBRATION_FIT_SPLIT)
        .count();
    let holdout_count = examples
        .iter()
        .filter(|e| e.split == CALIBRATION_EVAL_SPLIT)
        .count();
    assert_eq!(calibration_count + holdout_count, examples.len());
    assert!(calibration_count > 0 && holdout_count > 0);
    let calibration_positives = examples
        .iter()
        .filter(|e| e.split == CALIBRATION_FIT_SPLIT && e.label == "OVERLOADED")
        .count();
    let calibration_negatives = calibration_count - calibration_positives;
    assert!(
        calibration_positives >= MIN_SAMPLES_PER_LABEL
            && calibration_negatives >= MIN_SAMPLES_PER_LABEL,
        "calibration split (fit/selection) must contain both labels with enough samples"
    );
    let holdout_positives = examples
        .iter()
        .filter(|e| e.split == CALIBRATION_EVAL_SPLIT && e.label == "OVERLOADED")
        .count();
    let holdout_negatives = holdout_count - holdout_positives;
    assert!(
        holdout_positives >= MIN_SAMPLES_PER_LABEL && holdout_negatives >= MIN_SAMPLES_PER_LABEL,
        "holdout split (evaluation) must contain both labels with enough samples"
    );

    println!(
        "loaded {} golden examples (calibration/fit={}, holdout/eval={})",
        examples.len(),
        calibration_count,
        holdout_count
    );

    let (mut cfg, model, base_url) = discover_target().await;
    cfg.model = Some(model.clone());
    cfg.base_url = Some(base_url.clone());
    cfg.dgi_fail_open = false;
    cfg.dgi_admit_cache_size = 0;
    // The calibration sweep records raw margins at a neutral probe margin;
    // per-threshold verdicts are derived from those margins afterwards.
    cfg.dgi_reject_margin = PROBE_MARGIN;
    cfg.dgi_reject_margin_explicit = true;

    let rubric = rubric_sha256();
    let probe_shape = probe_shape_sha256(&cfg);
    println!("effective model: {model}");
    println!("effective base_url: {base_url}");
    println!("reasoning effort: {}", cfg.dgi_reasoning_effort);
    println!("rubric_sha256: {rubric}");
    println!("probe_shape_sha256: {probe_shape}");
    println!("split_hashes: {split_hashes:?}");
    println!("probing {} golden prompts...", examples.len());

    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(120))
        .build()
        .expect("reqwest client");
    let records = probe_all(&cfg, &model, &http, &examples).await;

    let cal_refs: Vec<&ProbeRecord> = records
        .iter()
        .filter(|r| r.split == CALIBRATION_FIT_SPLIT)
        .collect();
    let holdout_refs: Vec<&ProbeRecord> = records
        .iter()
        .filter(|r| r.split == CALIBRATION_EVAL_SPLIT)
        .collect();

    print_sweep_table("calibration (fit/selection)", &cal_refs);
    print_sweep_table("holdout (untouched evaluation only)", &holdout_refs);

    // Threshold selection uses ONLY the calibration fitting split.
    let selected = select_margin_on_calibration(&cal_refs)
        .unwrap_or_else(|e| panic!("calibration selection failed: {e}"));
    validate_selection(&selected).expect("selected threshold must pass validation");
    let holdout_selected = Selection::at(&holdout_refs, selected.margin);
    println!(
        "\n=== selected_margin {:.2} (calibration/fit: TP={} FP={} TN={} FN={} recall={} frr={}) ===",
        selected.margin,
        selected.confusion.tp,
        selected.confusion.fp,
        selected.confusion.tn,
        selected.confusion.fn_,
        fmt3(selected.recall),
        fmt3(selected.false_reject_rate),
    );
    println!(
        "holdout evaluation at selected margin (reported only, never used for selection): \
         TP={} FP={} TN={} FN={} recall={} frr={}",
        holdout_selected.confusion.tp,
        holdout_selected.confusion.fp,
        holdout_selected.confusion.tn,
        holdout_selected.confusion.fn_,
        fmt3(holdout_selected.recall),
        fmt3(holdout_selected.false_reject_rate),
    );

    let mut latencies: Vec<u64> = records.iter().map(|r| r.latency_ms).collect();
    let (p50_ms, p95_ms, min_ms) = median_p95(&mut latencies);

    let record = json!({
        "model_id": model,
        "base_url": base_url,
        "rubric_sha256": rubric,
        "probe_shape_sha256": probe_shape,
        "split_hashes": split_hashes,
        "selected_margin": selected.margin,
        "selection": {
            "fit_split": CALIBRATION_FIT_SPLIT,
            "max_false_reject_rate": MAX_FALSE_REJECT_RATE,
            "criterion": SELECTION_CRITERION,
            "confusion": confusion_row(CALIBRATION_FIT_SPLIT, &selected),
        },
        "confusion": {
            "calibration": {
                "at_selected_margin": confusion_row(CALIBRATION_FIT_SPLIT, &selected),
                "sweep": sweep_rows(CALIBRATION_FIT_SPLIT, &cal_refs),
            },
            "holdout": {
                "at_selected_margin": confusion_row(CALIBRATION_EVAL_SPLIT, &holdout_selected),
                "sweep": sweep_rows(CALIBRATION_EVAL_SPLIT, &holdout_refs),
            },
        },
        "ambiguous_examples": records.iter().filter(|r| r.is_ambiguous()).count(),
        "latency_ms": {"p50": p50_ms, "p95": p95_ms, "min": min_ms, "n": records.len()},
        "date": chrono::Utc::now().to_rfc3339(),
        "dgi_reasoning_effort": cfg.dgi_reasoning_effort,
        "dgi_fail_open": cfg.dgi_fail_open,
        "per_example": records
            .iter()
            .map(|r| record_json(r, selected.margin))
            .collect::<Vec<_>>(),
    });

    let out_path = root.join(CALIBRATION_RESULTS_PATH);
    // Persist only after selection passed validation; on any error the file
    // is untouched.
    write_validated_record(&out_path, &selected, record, &model)
        .unwrap_or_else(|e| panic!("calibration record was not written: {e}"));
    println!(
        "\nwrote {} (model {model}, {} probes)",
        out_path.display(),
        records.len()
    );
    println!(
        "latency: p50 {p50_ms} ms, p95 {p95_ms} ms (min {min_ms} ms) over {} probes",
        records.len()
    );
    assert!(
        selected.false_reject_rate <= MAX_FALSE_REJECT_RATE + 1e-12,
        "selected threshold must satisfy the false-reject constraint: {selected:?}"
    );
    // Sanity: every example was probed exactly once.
    assert_eq!(records.len(), examples.len());
}
