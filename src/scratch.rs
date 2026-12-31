//! Safe workspace scratch-root resolution.
//!
//! Every scratch writer (tool-output spilling, salvage reports, shell/code-mode
//! temp dirs, jobs, and `prepare_scratch`) goes through this one resolver. It
//! refuses a `.scratch` or `.scratch/tmp` component that is a symlink, junction,
//! reparse point, or non-directory, so Castor never creates or writes through a
//! linked scratch root into an arbitrary target.

use std::fs;
use std::path::{Path, PathBuf};

/// Whether metadata describes a symlink or (on Windows) a reparse point
/// (including junctions).
pub fn is_link_or_reparse(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x0400 != 0 {
            return true;
        }
    }
    false
}

/// `true` when `path` is absent or is a real directory (never a link/reparse
/// point or a regular file).
fn is_safe_or_missing_dir(path: &Path) -> bool {
    match fs::symlink_metadata(path) {
        Ok(meta) => meta.is_dir() && !is_link_or_reparse(&meta),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
        Err(_) => false,
    }
}

fn is_safe_existing_dir(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|meta| meta.is_dir() && !is_link_or_reparse(&meta))
        .unwrap_or(false)
}

fn resolve(workspace: &Path, want_tmp: bool, create: bool) -> Option<PathBuf> {
    let scratch = workspace.join(".scratch");
    if !is_safe_or_missing_dir(&scratch) {
        return None;
    }
    let target = if want_tmp {
        let tmp = scratch.join("tmp");
        if !is_safe_or_missing_dir(&tmp) {
            return None;
        }
        tmp
    } else {
        scratch.clone()
    };
    if create {
        if fs::create_dir_all(&target).is_err() {
            return None;
        }
        // Re-check both components after creation: a racing or pre-existing
        // link must never be accepted just because create_dir_all succeeded.
        if !is_safe_existing_dir(&scratch) {
            return None;
        }
        if want_tmp && !is_safe_existing_dir(&target) {
            return None;
        }
    }
    Some(target)
}

/// Resolve `<workspace>/.scratch`, rejecting a linked/reparse or non-directory
/// component. When `create` is true, creates the directory only after the
/// pre-check and re-validates it afterwards.
pub fn safe_scratch_dir(workspace: &Path, create: bool) -> Option<PathBuf> {
    resolve(workspace, false, create)
}

/// Resolve `<workspace>/.scratch/tmp`, rejecting a linked/reparse or
/// non-directory `.scratch` or `.scratch/tmp` component. When `create` is
/// true, creates the directories only after the pre-check and re-validates
/// both components afterwards.
pub fn safe_scratch_tmp_dir(workspace: &Path, create: bool) -> Option<PathBuf> {
    resolve(workspace, true, create)
}

/// Error message used by writers that refuse an unsafe scratch root.
pub fn unsafe_scratch_message(path: &Path) -> String {
    format!(
        "refusing to use scratch path '{}': it or its .scratch component is a symlink/reparse point or not a directory",
        path.display()
    )
}

/// Create a directory symlink (or on Windows a junction as fallback).
/// Returns false only when the platform refuses every mechanism.
#[cfg(test)]
pub(crate) fn create_dir_link(link: &Path, target: &Path) -> bool {
    if let Some(parent) = link.parent() {
        let _ = fs::create_dir_all(parent);
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link).is_ok()
    }
    #[cfg(windows)]
    {
        if std::os::windows::fs::symlink_dir(target, link).is_ok() {
            return true;
        }
        std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(link)
            .arg(target)
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (link, target);
        false
    }
}

/// Unconditional test helper: the test platforms (Unix, Windows junction) can
/// always create a directory link, so failure is a hard test failure rather
/// than a silently skipped assertion.
#[cfg(test)]
pub(crate) fn require_dir_link(link: &Path, target: &Path) {
    assert!(
        create_dir_link(link, target),
        "failed to create a directory symlink/junction from '{}' to '{}' on this platform",
        link.display(),
        target.display()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_scratch_dir_creates_and_resolves_real_dirs() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path().join("ws");
        fs::create_dir_all(&ws).unwrap();
        let scratch = safe_scratch_dir(&ws, true).expect("safe scratch");
        assert_eq!(scratch, ws.join(".scratch"));
        assert!(scratch.is_dir());
        let scratch_tmp = safe_scratch_tmp_dir(&ws, true).expect("safe scratch tmp");
        assert_eq!(scratch_tmp, ws.join(".scratch").join("tmp"));
        assert!(scratch_tmp.is_dir());
    }

    #[test]
    fn safe_scratch_rejects_linked_scratch_and_never_creates_through_it() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path().join("ws");
        let target = tmp.path().join("target");
        fs::create_dir_all(&ws).unwrap();
        fs::create_dir_all(&target).unwrap();
        require_dir_link(&ws.join(".scratch"), &target);

        assert!(safe_scratch_dir(&ws, false).is_none());
        assert!(safe_scratch_dir(&ws, true).is_none());
        assert!(safe_scratch_tmp_dir(&ws, false).is_none());
        assert!(safe_scratch_tmp_dir(&ws, true).is_none());
        assert!(
            fs::read_dir(&target).unwrap().next().is_none(),
            "resolver must never create anything inside a linked .scratch target"
        );
    }

    #[test]
    fn safe_scratch_tmp_rejects_linked_tmp_and_never_creates_through_it() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path().join("ws");
        let target = tmp.path().join("target");
        fs::create_dir_all(ws.join(".scratch")).unwrap();
        fs::create_dir_all(&target).unwrap();
        require_dir_link(&ws.join(".scratch").join("tmp"), &target);

        assert!(safe_scratch_dir(&ws, false).is_some());
        assert!(safe_scratch_tmp_dir(&ws, false).is_none());
        assert!(safe_scratch_tmp_dir(&ws, true).is_none());
        assert!(
            fs::read_dir(&target).unwrap().next().is_none(),
            "resolver must never create anything inside a linked .scratch/tmp target"
        );
    }

    #[test]
    fn safe_scratch_rejects_regular_file() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path().join("ws");
        fs::create_dir_all(&ws).unwrap();
        fs::write(ws.join(".scratch"), "not a dir").unwrap();
        assert!(safe_scratch_dir(&ws, false).is_none());
        assert!(safe_scratch_dir(&ws, true).is_none());
        assert!(safe_scratch_tmp_dir(&ws, true).is_none());
        assert_eq!(fs::read_to_string(ws.join(".scratch")).unwrap(), "not a dir");
    }
}
