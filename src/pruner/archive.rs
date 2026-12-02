//! Archive (never delete) stale state artifacts.
//!
//! Moves non-ledger debris out of the hot state directories into
//! `<state>/archive/<epoch-ms>/` so the operational surface stays small while
//! every byte remains recoverable. Session and task *result* ledgers are never
//! touched: they are the telemetry authority.

use std::fs;
use std::path::{Path, PathBuf};

/// Default age for log / scratch debris (14 days).
const RETENTION_MS: u64 = 14 * 86_400_000;

fn move_entry(src: &Path, dst_dir: &Path, out: &mut Vec<String>) -> Result<(), String> {
    if !src.exists() {
        return Ok(());
    }
    fs::create_dir_all(dst_dir)
        .map_err(|e| format!("archive: mkdir {}: {e}", dst_dir.display()))?;
    let name = src
        .file_name()
        .map(|n| n.to_owned())
        .ok_or_else(|| format!("archive: {} has no file name", src.display()))?;
    let mut dst = dst_dir.join(&name);
    let mut n = 1u32;
    while dst.exists() {
        dst = dst_dir.join(format!("{}.{n}", name.to_string_lossy()));
        n += 1;
    }
    fs::rename(src, &dst)
        .or_else(|_| {
            // Cross-volume fallback: copy then remove.
            if src.is_dir() {
                copy_dir(src, &dst).map(|_| ()).and_then(|_| {
                    fs::remove_dir_all(src).map_err(|e| {
                        std::io::Error::new(e.kind(), format!("{}: {e}", src.display()))
                    })
                })
            } else {
                fs::copy(src, &dst)
                    .map(|_| ())
                    .and_then(|_| fs::remove_file(src))
            }
        })
        .map_err(|e| format!("archive: move {}: {e}", src.display()))?;
    out.push(format!("archived {} -> {}", src.display(), dst.display()));
    Ok(())
}

fn copy_dir(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let target = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

fn older_than(path: &Path, now: u64, max_age: u64) -> bool {
    fs::metadata(path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| now.saturating_sub(d.as_millis() as u64) > max_age)
        .unwrap_or(false)
}

/// A JobSpec is a dispatch request, not a task outcome: it has `task_id` and
/// no `status`. Result records always carry `status`.
fn is_job_spec(path: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    v.get("task_id").is_some() && v.get("status").is_none()
}

/// Archive stale state debris. Returns one human-readable line per move.
pub fn archive_state(root: &Path) -> Result<Vec<String>, String> {
    let now = crate::platform::now_epoch_ms();
    let dest = root.join("archive").join(now.to_string());
    let mut out = Vec::new();

    // 1. Dispatch JobSpecs mixed into the task result directory.
    let jobs_dir = root.join("tasks");
    if let Ok(rd) = fs::read_dir(&jobs_dir) {
        let jobs_dest = dest.join("tasks").join("jobs");
        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if is_job_spec(&path) {
                move_entry(&path, &jobs_dest, &mut out)?;
            }
        }
    }

    // 2. Stale engine / proxy logs.
    let logs_dir = root.join("logs");
    if let Ok(rd) = fs::read_dir(&logs_dir) {
        let logs_dest = dest.join("logs");
        for entry in rd.flatten() {
            let path = entry.path();
            if path.is_file() && older_than(&path, now, RETENTION_MS) {
                move_entry(&path, &logs_dest, &mut out)?;
            }
        }
    }

    // 3. Stale scratch artifacts.
    let scratch = root.join(".scratch");
    if let Ok(rd) = fs::read_dir(&scratch) {
        let scratch_dest = dest.join("scratch");
        for entry in rd.flatten() {
            let path = entry.path();
            if older_than(&path, now, RETENTION_MS) {
                move_entry(&path, &scratch_dest, &mut out)?;
            }
        }
    }

    // 4. Superseded telemetry artifacts.
    let telemetry = root.join("telemetry");
    if let Ok(rd) = fs::read_dir(&telemetry) {
        let telemetry_dest = dest.join("telemetry");
        for entry in rd.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if path.is_file()
                && (name == "turns.jsonl"
                    || name == "stats.json.tmp"
                    || name.starts_with("stats.json.tmp.")
                    || name.starts_with(".stats_cache.json.tmp"))
            {
                move_entry(&path, &telemetry_dest, &mut out)?;
            }
        }
    }

    // 5. The manually supplied archived baseline lives beside the derivations,
    //    not inside the live telemetry root. `--include-archive` reads it from
    //    the archive directory.
    let baseline = telemetry.join("archived_baseline.json");
    if baseline.exists() {
        let archive_dest = telemetry.join("archive");
        fs::create_dir_all(&archive_dest)
            .map_err(|e| format!("archive: mkdir {}: {e}", archive_dest.display()))?;
        let target = archive_dest.join("archived_baseline.json");
        if !target.exists() {
            fs::rename(&baseline, &target)
                .map_err(|e| format!("archive: move {}: {e}", baseline.display()))?;
            out.push(format!(
                "archived {} -> {}",
                baseline.display(),
                target.display()
            ));
        }
    }

    Ok(out)
}

/// Best-effort directory size in bytes (for the CLI summary).
pub fn dir_size(path: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(path) else {
        return 0;
    };
    rd.flatten()
        .map(|e| {
            let p: PathBuf = e.path();
            if p.is_dir() {
                dir_size(&p)
            } else {
                fs::metadata(&p).map(|m| m.len()).unwrap_or(0)
            }
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "castor_archive_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn jobspecs_move_but_task_results_stay() {
        let root = tmp();
        let tasks = root.join("tasks");
        fs::create_dir_all(&tasks).unwrap();
        fs::write(
            tasks.join("job_x.json"),
            r#"{"task_id":"t1","prompt":"p","cwd":"c","session_id":"s"}"#,
        )
        .unwrap();
        fs::write(
            tasks.join("task_x.json"),
            r#"{"id":"t1","status":"completed","startedAt":1,"finishedAt":2}"#,
        )
        .unwrap();

        let lines = archive_state(&root).unwrap();
        assert!(lines.iter().any(|l| l.contains("job_x.json")));
        assert!(!tasks.join("job_x.json").exists());
        assert!(tasks.join("task_x.json").exists());
    }

    #[test]
    fn baseline_moves_beside_derivations() {
        let root = tmp();
        let telemetry = root.join("telemetry");
        fs::create_dir_all(&telemetry).unwrap();
        fs::write(
            telemetry.join("archived_baseline.json"),
            r#"{"sessions":3}"#,
        )
        .unwrap();
        archive_state(&root).unwrap();
        assert!(telemetry.join("archive/archived_baseline.json").exists());
        assert!(!telemetry.join("archived_baseline.json").exists());
    }
}
