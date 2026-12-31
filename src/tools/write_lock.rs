//! Lightweight advisory write lock keyed by canonical target path.
//!
//! Every `write_file` / `edit_file` / `ast_replace` mutation holds one of
//! these for the duration of its read-modify-write, so two tasks (in the
//! same process or in separate processes sharing a state dir) never clobber
//! or tear each other's writes on the same file. Built on [`Locks`] (O_EXCL
//! lockfile with dead-pid reclaim, TTL expiry, and ownership-checked
//! release), so a crashed writer's lock is reclaimed immediately rather than
//! stranding the file for the full TTL.
//!
//! Lock files live under `<state>/locks/` in production (passed down from
//! the loaded config through [`crate::tools::CompositeExecutor`]); callers
//! without a state dir (eval replay, unit tests) fall back to a shared
//! temp-dir lock namespace. The lock name is a stable FNV-1a hash of the
//! canonical, platform-normalized path, so aliases (`./a`, `a`, Windows
//! case variants, symlinked parents) map to the same lock.

use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use crate::state::{AcquireResult, Locks};

/// Lock TTL (ms): a live crash is reclaimed immediately via PID liveness,
/// and this bounds a wedged-but-alive holder.
pub const WRITE_LOCK_TTL_MS: u64 = 60_000;
/// Default bounded wait (ms) for a contended path before surfacing a clear
/// conflict error instead of hanging indefinitely.
pub const WRITE_LOCK_WAIT_MS: u64 = 5_000;
/// Poll cadence (ms) while waiting on a contended path.
const WRITE_LOCK_POLL_MS: u64 = 10;

#[derive(Debug, thiserror::Error)]
pub enum WriteLockError {
    #[error(
        "PathLockedError: path '{path}' is locked by another writer (pid {holder_pid}) \
         after waiting {waited_ms} ms; retry after the concurrent write finishes"
    )]
    Busy {
        path: String,
        holder_pid: u32,
        waited_ms: u64,
    },
    #[error("write lock IO error for '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
}

/// Configuration for path write locks: lock directory, bounded wait, TTL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathLockConfig {
    pub dir: PathBuf,
    pub wait_ms: u64,
    pub ttl_ms: u64,
}

impl Default for PathLockConfig {
    fn default() -> Self {
        Self::new(default_lock_dir())
    }
}

impl PathLockConfig {
    /// Config rooted at `dir` with the default bounded wait and TTL.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            wait_ms: WRITE_LOCK_WAIT_MS,
            ttl_ms: WRITE_LOCK_TTL_MS,
        }
    }

    /// Override the bounded wait (ms).
    pub fn with_wait_ms(mut self, wait_ms: u64) -> Self {
        self.wait_ms = wait_ms;
        self
    }

    /// Override the lock TTL (ms).
    pub fn with_ttl_ms(mut self, ttl_ms: u64) -> Self {
        self.ttl_ms = ttl_ms;
        self
    }
}

/// Shared fallback lock directory for callers without a configured state dir.
pub fn default_lock_dir() -> PathBuf {
    std::env::temp_dir().join("castor-write-locks")
}

/// Normalize the filesystem path into a stable comparison key: resolve the
/// existing prefix through the OS (symlinks, 8.3 names, device spelling)
/// and fold case on Windows.
pub fn canonical_lock_path(path: &Path) -> PathBuf {
    let host = crate::platform::to_host_path(path);
    if let Ok(canon) = dunce::canonicalize(&host) {
        return normalize_key(&canon);
    }

    let mut norm = PathBuf::new();
    for comp in host.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !norm.pop() {
                    norm.push(comp);
                }
            }
            other => norm.push(other),
        }
    }

    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = norm.as_path();
    while let Some(name) = cur.file_name() {
        tail.push(name.to_os_string());
        let parent = cur
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if let Ok(canon_parent) = dunce::canonicalize(parent) {
            let mut out = normalize_key(&canon_parent);
            for seg in tail.into_iter().rev() {
                #[cfg(windows)]
                let seg = std::ffi::OsString::from(seg.to_string_lossy().to_ascii_lowercase());
                out.push(seg);
            }
            return out;
        }
        cur = parent;
    }
    normalize_key(&norm)
}

fn normalize_key(path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        PathBuf::from(path.to_string_lossy().to_ascii_lowercase())
    }
    #[cfg(not(windows))]
    {
        path.to_path_buf()
    }
}

/// Stable lock name for `path`: `write_<fnv1a64(canonical path)>`.
pub fn lock_name_for_path(path: &Path) -> String {
    let canonical = canonical_lock_path(path);
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in canonical.to_string_lossy().as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("write_{hash:016x}")
}

/// An RAII advisory lock for one target path. Dropping it releases the
/// lockfile (also on panic unwind); the ownership-checked release never
/// removes another process's lock.
#[derive(Debug)]
pub struct PathWriteLock {
    locks: Locks,
    name: String,
    canonical_path: PathBuf,
}

impl PathWriteLock {
    pub fn lock_name(&self) -> &str {
        &self.name
    }

    pub fn canonical_path(&self) -> &Path {
        &self.canonical_path
    }

    /// Explicit release (idempotent via `Drop`).
    pub fn release(mut self) {
        let _ = self.locks.release(&self.name);
        self.name.clear();
    }
}

impl Drop for PathWriteLock {
    fn drop(&mut self) {
        if !self.name.is_empty() {
            let _ = self.locks.release(&self.name);
        }
    }
}

/// Acquire the advisory write lock for `path`, waiting up to
/// `config.wait_ms` while another writer holds it. Returns a clear
/// [`WriteLockError::Busy`] conflict error on timeout instead of hanging.
pub fn acquire_path_write_lock(
    config: &PathLockConfig,
    path: &Path,
) -> Result<PathWriteLock, WriteLockError> {
    let locks = Locks::new(&config.dir);
    let canonical_path = canonical_lock_path(path);
    let name = lock_name_for_path(&canonical_path);
    let started = Instant::now();
    loop {
        match locks.acquire(&name, config.ttl_ms) {
            Ok(AcquireResult::Acquired) => {
                return Ok(PathWriteLock {
                    locks,
                    name,
                    canonical_path,
                });
            }
            Ok(AcquireResult::HeldBy { pid }) => {
                let elapsed = started.elapsed();
                let waited_ms = elapsed.as_millis().min(u128::from(u64::MAX)) as u64;
                if waited_ms >= config.wait_ms {
                    return Err(WriteLockError::Busy {
                        path: canonical_path.display().to_string(),
                        holder_pid: pid,
                        waited_ms,
                    });
                }
                let remaining = config.wait_ms.saturating_sub(waited_ms);
                std::thread::sleep(Duration::from_millis(
                    WRITE_LOCK_POLL_MS.min(remaining.max(1)),
                ));
            }
            Err(source) => {
                return Err(WriteLockError::Io {
                    path: canonical_path.display().to_string(),
                    source,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::{Arc, Barrier};
    use std::time::Duration;

    fn tmp_dir(tag: &str) -> (PathBuf, crate::platform::TempDirGuard) {
        let guard = crate::platform::TempDirGuard::new(&format!("castor_write_lock_{tag}"));
        (guard.path().to_path_buf(), guard)
    }

    #[test]
    fn lock_name_is_stable_and_alias_insensitive() {
        let (dir, _guard) = tmp_dir("alias");
        let file = dir.join("Target.TXT");
        fs::write(&file, "x").unwrap();
        let a = lock_name_for_path(&file);
        let b = lock_name_for_path(&dir.join(".").join("Target.TXT"));
        assert_eq!(a, b);
        #[cfg(windows)]
        {
            let c = lock_name_for_path(&dir.join("target.txt"));
            assert_eq!(a, c, "Windows case variants must share one lock");
        }
        assert!(a.starts_with("write_"));
        // A not-yet-created sibling gets a distinct, deterministic name.
        let missing = dir.join("new.txt");
        assert_eq!(lock_name_for_path(&missing), lock_name_for_path(&missing));
        assert_ne!(a, lock_name_for_path(&missing));
    }

    #[test]
    fn lock_is_exclusive_and_released_on_drop() {
        let (dir, _guard) = tmp_dir("exclusive");
        let locks = dir.join("locks");
        let target = dir.join("file.txt");
        let cfg = PathLockConfig::new(&locks).with_wait_ms(150);

        let first = acquire_path_write_lock(&cfg, &target).unwrap();
        let err = acquire_path_write_lock(&cfg, &target).unwrap_err();
        assert!(matches!(err, WriteLockError::Busy { .. }), "{err}");
        assert!(err.to_string().contains("PathLockedError"), "{err}");
        assert!(
            locks.join(format!("{}.lock", first.lock_name())).exists(),
            "lockfile must exist while held"
        );
        // Distinct paths are independent.
        let other = acquire_path_write_lock(&cfg, &dir.join("other.txt"));
        assert!(other.is_ok());
        drop(other);
        let first_name = first.lock_name().to_string();
        drop(first);
        assert!(
            !locks.join(format!("{first_name}.lock")).exists(),
            "drop must release the lockfile"
        );
        let again = acquire_path_write_lock(&cfg, &target);
        assert!(again.is_ok(), "reacquire after release must succeed");
    }

    #[test]
    fn lock_is_released_on_panic_unwind() {
        let (dir, _guard) = tmp_dir("panic");
        let locks = dir.join("locks");
        let target = dir.join("file.txt");
        let cfg = PathLockConfig::new(&locks).with_wait_ms(150);
        let result = std::panic::catch_unwind(|| {
            let _lock = acquire_path_write_lock(&cfg, &target).unwrap();
            panic!("simulated writer panic");
        });
        assert!(result.is_err());
        let again = acquire_path_write_lock(&cfg, &target);
        assert!(again.is_ok(), "panic unwind must release the lock: {again:?}");
    }

    #[test]
    fn stale_dead_pid_lock_is_reclaimed() {
        let (dir, _guard) = tmp_dir("stale");
        let locks = dir.join("locks");
        fs::create_dir_all(&locks).unwrap();
        let target = dir.join("file.txt");
        let name = lock_name_for_path(&target);
        // A lock record left by a dead pid with an unexpired TTL.
        let raw = serde_json::json!({
            "pid": 4_000_000_000u32,
            "held_at": crate::platform::now_epoch_ms(),
            "ttl": WRITE_LOCK_TTL_MS,
            "scope": crate::platform::host_scope(),
        })
        .to_string();
        fs::write(locks.join(format!("{name}.lock")), raw).unwrap();
        let cfg = PathLockConfig::new(&locks).with_wait_ms(100);
        let guard = acquire_path_write_lock(&cfg, &target)
            .expect("dead-pid lock must be reclaimed immediately, not waited out");
        assert_eq!(guard.lock_name(), name);
        assert!(
            !crate::platform::pid_alive(4_000_000_000u32),
            "test pid must not be alive"
        );
    }

    #[test]
    fn foreign_live_pid_lock_blocks_then_dead_pid_is_reclaimed() {
        let (dir, _guard) = tmp_dir("live_pid");
        let locks = dir.join("locks");
        fs::create_dir_all(&locks).unwrap();
        let target = dir.join("file.txt");
        let name = lock_name_for_path(&target);
        // A well-known live process other than this test process.
        #[cfg(windows)]
        let foreign_pid = 4u32; // System
        #[cfg(unix)]
        let foreign_pid = 1u32; // init
        if crate::platform::pid_alive(foreign_pid) {
            let raw = serde_json::json!({
                "pid": foreign_pid,
                "held_at": crate::platform::now_epoch_ms(),
                "ttl": WRITE_LOCK_TTL_MS,
                "scope": crate::platform::host_scope(),
            })
            .to_string();
            fs::write(locks.join(format!("{name}.lock")), raw).unwrap();
            let cfg = PathLockConfig::new(&locks).with_wait_ms(80);
            let err = acquire_path_write_lock(&cfg, &target).unwrap_err();
            match err {
                WriteLockError::Busy { holder_pid, .. } => {
                    assert_eq!(holder_pid, foreign_pid, "conflict must name the holder pid");
                }
                other => panic!("expected Busy, got {other}"),
            }
        }
        // A dead pid's lock is reclaimed immediately.
        let raw = serde_json::json!({
            "pid": 4_000_000_000u32,
            "held_at": crate::platform::now_epoch_ms(),
            "ttl": WRITE_LOCK_TTL_MS,
            "scope": crate::platform::host_scope(),
        })
        .to_string();
        fs::write(locks.join(format!("{name}.lock")), raw).unwrap();
        let cfg = PathLockConfig::new(&locks).with_wait_ms(80);
        let guard = acquire_path_write_lock(&cfg, &target)
            .expect("a dead foreign process's lock must be reclaimed");
        assert_eq!(guard.lock_name(), name);
    }

    #[test]
    fn concurrent_writers_serialize_on_one_path() {
        let (dir, _guard) = tmp_dir("serialize");
        let locks = dir.join("locks");
        let target = dir.join("file.txt");
        let cfg = PathLockConfig::new(&locks).with_wait_ms(2_000);
        let max_active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(8));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let cfg = cfg.clone();
            let target = target.clone();
            let max_active = max_active.clone();
            let barrier = barrier.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                let _lock = acquire_path_write_lock(&cfg, &target).unwrap();
                let now = max_active.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                assert_eq!(
                    now, 1,
                    "two writers must never hold the same path lock at once"
                );
                std::thread::sleep(Duration::from_millis(20));
                max_active.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }
}
