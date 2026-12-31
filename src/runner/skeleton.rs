//! Tool output spilling and deterministic workspace skeleton generation.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::scratch::is_link_or_reparse;

/// Default tool-output spill threshold (16 KiB). The `read_file` tool keeps
/// its output at or below `tools::fs::MAX_TOTAL_READ_BYTES` (12 KiB), so a
/// read can never be the trigger for a middle-deleting spill.
pub const SPILL_THRESHOLD_BYTES: usize = 16_384;

/// Spill one oversized tool output to disk and return the in-conversation
/// pointer text. `spill_scope` namespaces the spill file (the session id):
/// tool-call ids are only unique within a session, so two sessions replaying
/// the same id never overwrite each other's spill file.
pub fn spill_tool_output(
    output: &str,
    spill_scope: &str,
    tool_call_id: &str,
    workspace_root: Option<&Path>,
    threshold: Option<usize>,
) -> (String, Option<(usize, PathBuf)>) {
    let threshold = threshold.unwrap_or(SPILL_THRESHOLD_BYTES);
    let bytes = output.len();
    if bytes <= threshold {
        return (output.to_string(), None);
    }

    let sanitize = |raw: &str| -> String {
        let safe: String = raw
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .take(64)
            .collect();
        if safe.is_empty() {
            "out".to_string()
        } else {
            safe
        }
    };
    let safe_scope = sanitize(spill_scope);
    let safe_id = sanitize(tool_call_id);

    // Single scratch root: the workspace's own `.scratch/`. There is no
    // temp-dir fallback; without a workspace root - or when `.scratch` is a
    // symlink/reparse point - the output stays inline and nothing is written.
    let Some(base) = workspace_root else {
        return (output.to_string(), None);
    };
    let Some(scratch_dir) = crate::scratch::safe_scratch_dir(base, true) else {
        return (output.to_string(), None);
    };
    let file_path = scratch_dir.join(format!("tool_out_{safe_scope}_{safe_id}.txt"));
    // Leaf safety: never write through an existing symlink / reparse point
    // at the target leaf (the `.scratch` root itself was already validated
    // by `safe_scratch_dir`). Keep the payload inline, like an unsafe root.
    if let Ok(meta) = fs::symlink_metadata(&file_path)
        && is_link_or_reparse(&meta)
    {
        return (output.to_string(), None);
    }

    // Atomic temp-file + rename write: breaks any pre-existing hardlink at
    // `file_path` so an outside inode is never truncated or overwritten.
    static SPILL_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tmp_path = scratch_dir.join(format!(
        ".spill.{safe_scope}.{safe_id}.{}.{}.tmp",
        std::process::id(),
        SPILL_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let write_res = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut f = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp_path)?;
        f.write_all(output.as_bytes())?;
        drop(f);
        // Re-check right before rename so a symlink/reparse planted during
        // the write is never accepted.
        if let Ok(meta) = fs::symlink_metadata(&file_path)
            && is_link_or_reparse(&meta)
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "target leaf is a symlink or reparse point",
            ));
        }
        fs::rename(&tmp_path, &file_path)
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }

    match write_res {
        Ok(()) => {
            let reported = dunce::canonicalize(&file_path).unwrap_or(file_path);
            let head: String = output.chars().take(1024).collect();
            let tail: String = output
                .chars()
                .rev()
                .take(1024)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            let pointer = format!(
                "[Tool output spilled to disk. Full payload saved to: {}]\n\n\
--- Head preview ---\n{head}\n\
... [content elided] ...\n\
--- Tail preview ---\n{tail}\n\n\
Hint: use read_file with start_line/end_line or search_code to inspect specific regions of {}.",
                reported.display(),
                reported.display()
            );
            (pointer, Some((bytes, reported)))
        }
        Err(e) => {
            let head: String = output.chars().take(2048).collect();
            let truncated = format!(
                "[ToolOutputSpillError: could not write to {}: {e}]\n\n{head}\n\n... [remaining content truncated] ...",
                file_path.display()
            );
            (truncated, None)
        }
    }
}

/// Age threshold for pruning entries under `<workspace>/.scratch/tmp`.
const SCRATCH_TMP_MAX_AGE: Duration = Duration::from_secs(24 * 60 * 60);
/// Age threshold for pruning Castor-owned scratch artifacts
/// (`tool_out_*` / `salvage_*`) directly under `<workspace>/.scratch`.
const SCRATCH_ARTIFACT_MAX_AGE: Duration = Duration::from_secs(7 * 24 * 60 * 60);

fn is_stale(meta: &fs::Metadata, max_age: Duration) -> bool {
    meta.modified()
        .ok()
        .and_then(|mtime| mtime.elapsed().ok())
        .is_some_and(|age| age > max_age)
}

/// Recursively prune stale regular files under `dir`, never following
/// symlinks/reparse points and only removing directories once empty.
fn prune_stale_tree(dir: &Path, max_age: Duration) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if is_link_or_reparse(&meta) {
            continue;
        }
        if meta.is_dir() {
            prune_stale_tree(&path, max_age);
            let _ = fs::remove_dir(&path);
        } else if meta.is_file() && is_stale(&meta, max_age) {
            let _ = fs::remove_file(&path);
        }
    }
}

/// Prepare `<workspace>/.scratch`: create it with a self-ignoring
/// `.gitignore` (`*`) so scratch artifacts never dirty git status, and prune
/// stale Castor-owned entries (tmp children older than 24h, `tool_out_*` /
/// `salvage_*` artifacts older than 7d). Symlinks/reparse points are never
/// followed and active files are left untouched.
pub fn prepare_scratch(workspace: &Path) {
    // One safe resolver: never create or write through a linked/reparse
    // `.scratch` (or prune through a linked `.scratch/tmp`).
    let Some(scratch) = crate::scratch::safe_scratch_dir(workspace, true) else {
        return;
    };
    let gitignore = scratch.join(".gitignore");
    let gitignore_ok = fs::symlink_metadata(&gitignore)
        .map(|meta| !is_link_or_reparse(&meta))
        .unwrap_or(true);
    if gitignore_ok && !gitignore.exists() {
        let _ = fs::write(&gitignore, "*\n");
    }
    if let Some(tmp) = crate::scratch::safe_scratch_tmp_dir(workspace, false) {
        prune_stale_tree(&tmp, SCRATCH_TMP_MAX_AGE);
    }
    if let Ok(entries) = fs::read_dir(&scratch) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if !(name.starts_with("tool_out_") || name.starts_with("salvage_")) {
                continue;
            }
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if !is_link_or_reparse(&meta) && meta.is_file() && is_stale(&meta, SCRATCH_ARTIFACT_MAX_AGE)
            {
                let _ = fs::remove_file(&path);
            }
        }
    }
}

const WORKSPACE_SKELETON_MAX_ENTRIES: usize = 40;

const WORKSPACE_SKELETON_IGNORED: &[&str] = &[".git", "target", "node_modules", ".scratch"];

const WORKSPACE_SKELETON_MANIFESTS: &[&str] = &[
    "Cargo.toml",
    "package.json",
    "pyproject.toml",
    "AGENTS.md",
    "README.md",
];

pub fn build_workspace_skeleton(workspace: &Path) -> String {
    let mut out = String::from("[Workspace Skeleton]\n");
    let mut dirs: Vec<String> = Vec::new();
    let mut files: Vec<String> = Vec::new();
    if let Ok(iter) = fs::read_dir(workspace) {
        for entry in iter.filter_map(|e| e.ok()) {
            let name = entry.file_name().to_string_lossy().into_owned();
            let is_hidden = name.starts_with('.');
            let is_dir = entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false);
            if is_dir {
                if !is_hidden && !WORKSPACE_SKELETON_IGNORED.contains(&name.as_str()) {
                    dirs.push(name);
                }
            } else if WORKSPACE_SKELETON_MANIFESTS.contains(&name.as_str()) {
                files.push(name);
            }
        }
    }
    dirs.sort();
    dirs.dedup();
    files.sort();
    files.dedup();
    for d in dirs.iter().take(WORKSPACE_SKELETON_MAX_ENTRIES) {
        out.push_str(&format!("- {d}/\n"));
    }
    let more_dirs = dirs.len().saturating_sub(WORKSPACE_SKELETON_MAX_ENTRIES);
    for f in &files {
        out.push_str(&format!("- {f}\n"));
    }
    if more_dirs > 0 {
        out.push_str(&format!("({more_dirs} more…)\n"));
    }
    out
}

/// Hard character cap for the CPG/PPR prompt-retrieved context block.
pub const CPG_CONTEXT_CHAR_CAP: usize = 10_000;

/// Retrieve top relevant code symbols using the Code Property Graph & PageRank
/// and format them into a bounded prompt context block (hard-capped at
/// [`CPG_CONTEXT_CHAR_CAP`] characters).
///
/// `cache_enabled` gates the process-local graph cache: when false the graph
/// is rebuilt from the live tree on every call and nothing is cached.
#[cfg(feature = "ast")]
pub fn build_prompt_retrieved_context(
    workspace: &Path,
    prompt: &str,
    cache_enabled: bool,
) -> String {
    let graph = if cache_enabled {
        crate::tools::graph::CodePropertyGraph::build_from_workspace_for_prompt(
            workspace, 120, prompt,
        )
    } else {
        // Bypass: build directly from the live tree, never consulting or
        // populating the process-local cache.
        crate::tools::graph::CodePropertyGraph::build_from_workspace_for_prompt_uncached(
            workspace, 120, prompt,
        )
    };
    let relevant = graph.retrieve_relevant_symbols(prompt, 8);
    crate::tools::graph::render_graph_context(&relevant, CPG_CONTEXT_CHAR_CAP)
}

#[cfg(not(feature = "ast"))]
pub fn build_prompt_retrieved_context(
    _workspace: &Path,
    _prompt: &str,
    _cache_enabled: bool,
) -> String {
    String::new()
}

/// Build workspace skeleton augmented with PageRank-retrieved code context
/// when a prompt is provided.
pub fn build_workspace_skeleton_with_prompt(
    workspace: &Path,
    prompt: Option<&str>,
    cpg_cache_enabled: bool,
) -> String {
    let mut base = build_workspace_skeleton(workspace);
    if let Some(p) = prompt {
        let ctx = build_prompt_retrieved_context(workspace, p, cpg_cache_enabled);
        if !ctx.is_empty() {
            base.push('\n');
            base.push_str(&ctx);
        }
    }
    base
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With the cache disabled the graph is rebuilt from the live tree on
    /// every call: the retrieved context always reflects the current file
    /// contents, and the shared cache stays untouched.
    #[cfg(feature = "ast")]
    #[test]
    fn cpg_cache_disabled_bypasses_and_sees_live_edits() {
        let tmp = tempfile::tempdir().unwrap();
        fs::write(
            tmp.path().join("a.rs"),
            "pub fn cache_probe_original() {}\n",
        )
        .unwrap();
        let prompt = "cache_probe_original";

        let first = build_prompt_retrieved_context(tmp.path(), prompt, false);
        assert!(first.contains("cache_probe_original"), "{first}");

        fs::write(tmp.path().join("a.rs"), "pub fn cache_probe_renamed() {}\n").unwrap();
        let second = build_prompt_retrieved_context(tmp.path(), prompt, false);
        assert!(
            second.contains("cache_probe_renamed"),
            "a disabled cache must reflect the live tree: {second}"
        );
        assert!(
            !second.contains("cache_probe_original"),
            "the stale symbol must not survive a disabled-cache rebuild: {second}"
        );
    }

    #[test]
    fn tool_output_spill_below_threshold_returns_unchanged() {
        let (out, spilled) = spill_tool_output("short", "sess", "id1", None, Some(100));
        assert_eq!(out, "short");
        assert!(spilled.is_none());
    }

    #[test]
    fn tool_output_spill_above_threshold_spills_to_scratch() {
        let tmp = tempfile::tempdir().unwrap();
        let payload = "x".repeat(200);
        let (out, spilled) =
            spill_tool_output(&payload, "sess", "call_123", Some(tmp.path()), Some(100));
        assert!(out.contains("[Tool output spilled to disk"));
        assert!(spilled.is_some());
        let (bytes, path) = spilled.unwrap();
        assert_eq!(bytes, 200);
        assert!(path.exists());
        let scratch = dunce::canonicalize(tmp.path()).unwrap().join(".scratch");
        assert!(path.starts_with(scratch));
        assert_eq!(fs::read_to_string(path).unwrap(), payload);
    }

    /// Without a workspace root there is no temp-dir fallback: oversized output
    /// stays inline and nothing is spilled.
    #[test]
    fn tool_output_spill_without_workspace_stays_inline() {
        let payload = "x".repeat(200);
        let (out, spilled) = spill_tool_output(&payload, "sess", "call_none", None, Some(100));
        assert_eq!(out, payload);
        assert!(spilled.is_none());
    }

    fn age_file(path: &Path, age: Duration) {
        let file = fs::OpenOptions::new().write(true).open(path).unwrap();
        file.set_modified(std::time::SystemTime::now() - age).unwrap();
    }

    #[test]
    fn prepare_scratch_creates_self_ignoring_gitignore_and_is_idempotent() {
        let tmp = tempfile::tempdir().unwrap();
        prepare_scratch(tmp.path());
        let scratch = tmp.path().join(".scratch");
        assert!(scratch.is_dir());
        assert_eq!(
            fs::read_to_string(scratch.join(".gitignore")).unwrap(),
            "*\n"
        );
        // Idempotent: a second call leaves the directory and ignore file intact.
        prepare_scratch(tmp.path());
        assert!(scratch.is_dir());
        assert_eq!(
            fs::read_to_string(scratch.join(".gitignore")).unwrap(),
            "*\n"
        );
        // An existing user-owned .gitignore is preserved verbatim.
        fs::write(scratch.join(".gitignore"), "custom\n").unwrap();
        prepare_scratch(tmp.path());
        assert_eq!(
            fs::read_to_string(scratch.join(".gitignore")).unwrap(),
            "custom\n"
        );
    }

    #[test]
    fn prepare_scratch_does_not_clobber_regular_file() {
        let blocked = tempfile::tempdir().unwrap();
        fs::write(blocked.path().join(".scratch"), "not a dir").unwrap();
        prepare_scratch(blocked.path());
        assert!(blocked.path().join(".scratch").is_file());
        assert_eq!(
            fs::read_to_string(blocked.path().join(".scratch")).unwrap(),
            "not a dir"
        );
    }

    #[test]
    fn prepare_scratch_prunes_stale_and_keeps_fresh_or_unowned_entries() {
        let tmp = tempfile::tempdir().unwrap();
        let scratch = tmp.path().join(".scratch");
        let tmp_dir = scratch.join("tmp");
        fs::create_dir_all(tmp_dir.join("old_dir")).unwrap();
        fs::create_dir_all(&scratch).unwrap();

        let old_tmp = tmp_dir.join("old.txt");
        let fresh_tmp = tmp_dir.join("fresh.txt");
        let nested_old = tmp_dir.join("old_dir").join("nested.txt");
        let nested_fresh = tmp_dir.join("old_dir").join("fresh.txt");
        let artifact_old = scratch.join("tool_out_sess_old.txt");
        let artifact_fresh = scratch.join("tool_out_sess_fresh.txt");
        let salvage_old = scratch.join("salvage_sess.md");
        let salvage_fresh = scratch.join("salvage_sess_fresh.md");
        let user_old = scratch.join("user_notes.txt");
        for p in [
            &old_tmp,
            &fresh_tmp,
            &nested_old,
            &nested_fresh,
            &artifact_old,
            &artifact_fresh,
            &salvage_old,
            &salvage_fresh,
            &user_old,
        ] {
            fs::write(p, "x").unwrap();
        }
        age_file(&old_tmp, Duration::from_secs(2 * 24 * 60 * 60));
        age_file(&nested_old, Duration::from_secs(2 * 24 * 60 * 60));
        age_file(&artifact_old, Duration::from_secs(8 * 24 * 60 * 60));
        age_file(&salvage_old, Duration::from_secs(8 * 24 * 60 * 60));
        age_file(&user_old, Duration::from_secs(8 * 24 * 60 * 60));

        prepare_scratch(tmp.path());

        assert!(!old_tmp.exists(), "stale tmp file must be pruned");
        assert!(fresh_tmp.exists(), "fresh tmp file must be preserved");
        assert!(!nested_old.exists(), "stale nested tmp file must be pruned");
        assert!(
            nested_fresh.exists(),
            "fresh nested tmp file must be preserved"
        );
        assert!(
            !artifact_old.exists(),
            "stale tool_out artifact must be pruned"
        );
        assert!(
            artifact_fresh.exists(),
            "fresh tool_out artifact must be preserved"
        );
        assert!(!salvage_old.exists(), "stale salvage artifact must be pruned");
        assert!(
            salvage_fresh.exists(),
            "fresh salvage artifact must be preserved"
        );
        assert!(
            user_old.exists(),
            "unowned user scratch files must never be pruned"
        );
        assert!(
            fs::read_to_string(scratch.join(".gitignore"))
                .unwrap()
                .contains('*'),
            "pruning must not disturb the self-ignoring gitignore"
        );
    }

    #[test]
    fn prepare_scratch_skips_symlinked_or_reparse_scratch_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let workspace = tmp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();

        // A symlinked `.scratch` is left untouched: no `.gitignore` is written
        // into the link target, and existing target content is never pruned.
        let target = tmp.path().join("target");
        fs::create_dir_all(&target).unwrap();
        let target_file = target.join("old.txt");
        fs::write(&target_file, "keep").unwrap();
        crate::scratch::require_dir_link(&workspace.join(".scratch"), &target);
        prepare_scratch(&workspace);
        assert!(
            !target.join(".gitignore").exists(),
            "must not write through a symlinked .scratch"
        );
        assert!(
            target_file.exists(),
            "must not prune through a symlinked .scratch"
        );
        assert!(
            !target.join("tmp").exists(),
            "must not create tmp through a symlinked .scratch"
        );

        // A link inside `.scratch/tmp` is skipped by prune_stale_tree: its
        // target's old file must survive and the link itself must remain.
        let tmp_ws = tmp.path().join("workspace2");
        fs::create_dir_all(&tmp_ws).unwrap();
        prepare_scratch(&tmp_ws);
        let outside = tmp.path().join("outside_tmp");
        fs::create_dir_all(&outside).unwrap();
        let outside_old = outside.join("old.txt");
        fs::write(&outside_old, "keep").unwrap();
        age_file(&outside_old, Duration::from_secs(2 * 24 * 60 * 60));
        let link = tmp_ws.join(".scratch").join("tmp").join("linked");
        crate::scratch::require_dir_link(&link, &outside);
        prepare_scratch(&tmp_ws);
        assert!(
            outside_old.exists(),
            "pruning must never follow a symlink/reparse-point target"
        );
        assert!(
            fs::symlink_metadata(&link).is_ok(),
            "the link itself must not be removed by pruning"
        );

        // A linked `.scratch/tmp` root is refused entirely: nothing is pruned
        // through it.
        let tmp_ws2 = tmp.path().join("workspace3");
        fs::create_dir_all(tmp_ws2.join(".scratch")).unwrap();
        let outside2 = tmp.path().join("outside_tmp2");
        fs::create_dir_all(&outside2).unwrap();
        let outside_old2 = outside2.join("old.txt");
        fs::write(&outside_old2, "keep").unwrap();
        age_file(&outside_old2, Duration::from_secs(2 * 24 * 60 * 60));
        crate::scratch::require_dir_link(&tmp_ws2.join(".scratch").join("tmp"), &outside2);
        prepare_scratch(&tmp_ws2);
        assert!(
            outside_old2.exists(),
            "must not prune through a linked .scratch/tmp"
        );
    }

    #[test]
    fn spill_tool_output_refuses_linked_scratch_and_keeps_payload_inline() {
        let tmp = tempfile::tempdir().unwrap();
        let workspace = tmp.path().join("ws");
        let target = tmp.path().join("target");
        fs::create_dir_all(&workspace).unwrap();
        fs::create_dir_all(&target).unwrap();
        crate::scratch::require_dir_link(&workspace.join(".scratch"), &target);

        let payload = "x".repeat(200);
        let (out, spilled) =
            spill_tool_output(&payload, "sess", "call_link", Some(&workspace), Some(100));
        assert_eq!(
            out, payload,
            "spill must stay inline when .scratch is a symlink/reparse point"
        );
        assert!(spilled.is_none());
        assert!(
            fs::read_dir(&target).unwrap().next().is_none(),
            "nothing may be written through a linked .scratch"
        );
    }

    #[test]
    fn spill_tool_output_refuses_symlinked_leaf_and_keeps_payload_inline() {
        let tmp = tempfile::tempdir().unwrap();
        let workspace = tmp.path().join("ws");
        let outside = tmp.path().join("outside.txt");
        fs::create_dir_all(&workspace).unwrap();
        fs::create_dir_all(workspace.join(".scratch")).unwrap();
        fs::write(&outside, "keep").unwrap();
        let leaf = workspace
            .join(".scratch")
            .join("tool_out_sess_call_leaf.txt");
        let link_ok = {
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(&outside, &leaf).is_ok()
            }
            #[cfg(windows)]
            {
                std::os::windows::fs::symlink_file(&outside, &leaf).is_ok()
            }
            #[cfg(not(any(unix, windows)))]
            {
                false
            }
        };
        if !link_ok {
            return; // Platform cannot create file symlinks; leaf check is untestable here.
        }
        let payload = "y".repeat(200);
        let (out, spilled) =
            spill_tool_output(&payload, "sess", "call_leaf", Some(&workspace), Some(100));
        assert_eq!(out, payload, "symlinked leaf must stay inline: {out:?}");
        assert!(spilled.is_none());
        assert_eq!(
            fs::read_to_string(&outside).unwrap(),
            "keep",
            "must not write through a symlinked leaf"
        );
    }

    #[test]
    fn build_workspace_skeleton_is_deterministic_sorted_and_excludes_build_state() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("target")).unwrap();
        fs::create_dir_all(root.join(".git")).unwrap();
        fs::write(root.join("Cargo.toml"), "[package]").unwrap();
        fs::write(root.join("random_output.mp4"), "binary").unwrap();

        let skeleton = build_workspace_skeleton(root);
        assert!(skeleton.contains("- src/\n"));
        assert!(!skeleton.contains("- target/"));
        assert!(!skeleton.contains("- .git/"));
        assert!(skeleton.contains("- Cargo.toml\n"));
        assert!(!skeleton.contains("random_output.mp4"));
    }
}
