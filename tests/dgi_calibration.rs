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
//! `evals/dgi/golden_set.json`. Threshold selection runs on the untouched
//! held-out split under a false-reject constraint (never raw F1), and the
//! resulting per-model record is merged into `evals/dgi/calibration_results.json`
//! keyed by model id + rubric hash + probe-shape hash + golden split hashes,
//! with the selected margin, confusion tables, and per-example margins.
//!
//! Run: `cargo test --test dgi_calibration -- --ignored --nocapture`
//! Also run `cargo test --test dgi_calibration` for the pure selection tests.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use castor::mcp::dgi::{
    evaluate_configured_model_probe_with_margin, golden_split_hashes,
    golden_split_hashes_from_value, probe_shape_sha256, rubric_sha256,
};
use serde_json::{Value, json};

/// Margin sweep thresholds (reject iff `delta_z > threshold`).
const SWEEP: &[f64] = &[
    -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0,
];

/// Candidate thresholds must keep the holdout false-reject rate at or below
/// this bound; among valid thresholds, held-out recall is maximized.
const MAX_FALSE_REJECT_RATE: f64 = 0.05;

/// A very low probe margin makes the production decode retain one-sided
/// log-odds lower/upper bounds instead of clamping them to the active
/// threshold, so one probe yields a threshold-independent margin.
const PROBE_MARGIN: f64 = -1_000_000.0;

const GOLDEN_SET_PATH: &str = "evals/dgi/golden_set.json";
const CALIBRATION_RESULTS_PATH: &str = "evals/dgi/calibration_results.json";
const SELECTION_CRITERION: &str = "maximize holdout recall subject to false_reject_rate <= max_false_reject_rate; tie-break lower false_reject_rate, then higher precision, then lower margin";

/// One probed golden example.
#[derive(Clone)]
struct ProbeRecord {
    id: String,
    split: String,
    category: String,
    source: String,
    ground_truth: String,
    margin: f64,
    source_kind: String,
    latency_ms: u64,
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

fn verdict_at(margin: f64, threshold: f64) -> &'static str {
    if margin > threshold {
        "REJECT"
    } else {
        "ADMIT"
    }
}

/// One split's confusion matrix at a threshold. Positive class = OVERLOADED.
#[derive(Debug, Clone, Copy)]
struct Confusion {
    tp: usize,
    fp: usize,
    tn: usize,
    fn_: usize,
}

fn confusion(records: &[&ProbeRecord], threshold: f64) -> Confusion {
    let mut c = Confusion {
        tp: 0,
        fp: 0,
        tn: 0,
        fn_: 0,
    };
    for r in records {
        let predicted_reject = verdict_at(r.margin, threshold) == "REJECT";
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

/// Select the reject threshold on the held-out split: among thresholds whose
/// false-reject rate is <= `MAX_FALSE_REJECT_RATE`, maximize recall (tie-break
/// lower false-reject rate, then higher precision, then lower margin). If no
/// threshold satisfies the constraint, minimize false-reject rate, then
/// maximize recall.
fn select_margin_on_holdout(records: &[&ProbeRecord]) -> Selection {
    let mut valid: Option<Selection> = None;
    let mut fallback: Option<Selection> = None;
    for &t in SWEEP {
        let s = Selection::at(records, t);
        if s.recall.is_nan() || s.false_reject_rate.is_nan() {
            continue;
        }
        let p = if s.precision.is_nan() { 0.0 } else { s.precision };
        let s_cmp = Selection {
            precision: p,
            ..s
        };
        let better_valid = match valid {
            None => true,
            Some(b) => {
                s_cmp.recall > b.recall + 1e-12
                    || ((s_cmp.recall - b.recall).abs() <= 1e-12
                        && (s_cmp.false_reject_rate < b.false_reject_rate - 1e-12
                            || ((s_cmp.false_reject_rate - b.false_reject_rate).abs() <= 1e-12
                                && (s_cmp.precision > b.precision + 1e-12
                                    || ((s_cmp.precision - b.precision).abs() <= 1e-12
                                        && s_cmp.margin < b.margin)))))
            }
        };
        if s_cmp.false_reject_rate <= MAX_FALSE_REJECT_RATE + 1e-12 && better_valid {
            valid = Some(s_cmp);
        }
        let better_fallback = match fallback {
            None => true,
            Some(b) => {
                s_cmp.false_reject_rate < b.false_reject_rate - 1e-12
                    || ((s_cmp.false_reject_rate - b.false_reject_rate).abs() <= 1e-12
                        && s_cmp.recall > b.recall + 1e-12)
            }
        };
        if better_fallback {
            fallback = Some(s_cmp);
        }
    }
    valid
        .or(fallback)
        .expect("holdout split must contain at least one labeled example")
}

fn print_sweep_table(name: &str, records: &[&ProbeRecord]) {
    println!("\n=== margin sweep: {name} (n={}) ===", records.len());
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

fn default_registry() -> Value {
    json!({
        "schema_version": 2,
        "golden_set": GOLDEN_SET_PATH,
        "selection_policy": {
            "fit_split": "holdout",
            "max_false_reject_rate": MAX_FALSE_REJECT_RATE,
            "criterion": SELECTION_CRITERION,
        },
        "records": [],
    })
}

/// Merge this model's record into the tracked registry, replacing any prior
/// record for the same `model_id` while preserving other models.
fn merge_record_into_registry(path: &Path, record: Value, model_id: &str) {
    let existing = std::fs::read_to_string(path)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .filter(|doc| doc["schema_version"] == json!(2))
        .unwrap_or_else(default_registry);
    let mut doc = existing;
    let mut records = doc["records"].as_array().cloned().unwrap_or_default();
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
    doc["records"] = Value::Array(records);
    let text = serde_json::to_string_pretty(&doc).expect("serialize calibration registry");
    std::fs::write(path, format!("{text}\n")).expect("write calibration registry");
}

#[test]
fn selection_uses_holdout_false_reject_constraint_not_raw_f1() {
    let make = |id: &str, label: &str, margin: f64| ProbeRecord {
        id: id.to_string(),
        split: "holdout".to_string(),
        category: String::new(),
        source: String::new(),
        ground_truth: label.to_string(),
        margin,
        source_kind: "probe".to_string(),
        latency_ms: 0,
    };
    // 10 ADMIT (one near the threshold) + 2 OVERLOADED.
    // t = 0.0: TP=2, FP=1, FN=0, TN=9 -> recall 1.0, FRR 0.10 > 0.05 (invalid).
    // t = 0.5: TP=0, FP=0, FN=2, TN=10 -> recall 0.0, FRR 0.00 (valid).
    // Raw F1 would prefer t = 0.0; the false-reject constraint forbids it.
    let mut records = Vec::new();
    for i in 0..9 {
        records.push(make(&format!("a{i}"), "ADMIT", -1.0));
    }
    records.push(make("a9", "ADMIT", 0.4));
    records.push(make("o0", "OVERLOADED", 0.45));
    records.push(make("o1", "OVERLOADED", 0.46));
    let refs: Vec<&ProbeRecord> = records.iter().collect();
    let selected = select_margin_on_holdout(&refs);
    assert!(
        selected.false_reject_rate <= MAX_FALSE_REJECT_RATE + 1e-12,
        "selected threshold must satisfy the false-reject constraint: {selected:?}"
    );
    assert_eq!(selected.margin, 0.5);
    assert_eq!(selected.confusion.fp, 0);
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
        .filter(|e| e.split == "calibration")
        .count();
    let holdout_count = examples.len() - calibration_count;
    assert!(calibration_count > 0 && holdout_count > 0);
    let holdout_positives = examples
        .iter()
        .filter(|e| e.split == "holdout" && e.label == "OVERLOADED")
        .count();
    let holdout_negatives = holdout_count - holdout_positives;
    assert!(
        holdout_positives > 0 && holdout_negatives > 0,
        "holdout split must contain both labels"
    );

    println!(
        "loaded {} golden examples (calibration={}, holdout={})",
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
        .filter(|r| r.split == "calibration")
        .collect();
    let holdout_refs: Vec<&ProbeRecord> = records
        .iter()
        .filter(|r| r.split == "holdout")
        .collect();

    print_sweep_table("calibration", &cal_refs);
    print_sweep_table("holdout", &holdout_refs);

    let selected = select_margin_on_holdout(&holdout_refs);
    let cal_selected = Selection::at(&cal_refs, selected.margin);
    println!(
        "\n=== selected_margin {:.2} (holdout: TP={} FP={} TN={} FN={} recall={} frr={}) ===",
        selected.margin,
        selected.confusion.tp,
        selected.confusion.fp,
        selected.confusion.tn,
        selected.confusion.fn_,
        fmt3(selected.recall),
        fmt3(selected.false_reject_rate),
    );
    println!(
        "calibration at selected margin: TP={} FP={} TN={} FN={} recall={} frr={}",
        cal_selected.confusion.tp,
        cal_selected.confusion.fp,
        cal_selected.confusion.tn,
        cal_selected.confusion.fn_,
        fmt3(cal_selected.recall),
        fmt3(cal_selected.false_reject_rate),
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
            "fit_split": "holdout",
            "max_false_reject_rate": MAX_FALSE_REJECT_RATE,
            "criterion": SELECTION_CRITERION,
            "confusion": confusion_row("holdout", &selected),
        },
        "confusion": {
            "calibration": {
                "at_selected_margin": confusion_row("calibration", &cal_selected),
                "sweep": sweep_rows("calibration", &cal_refs),
            },
            "holdout": {
                "at_selected_margin": confusion_row("holdout", &selected),
                "sweep": sweep_rows("holdout", &holdout_refs),
            },
        },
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
    merge_record_into_registry(&out_path, record, &model);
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
