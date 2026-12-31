//! Cross-process per-session lease: one active task per `session_id`.
//!
//! Reuses [`Locks::acquire`] (O_EXCL + dead-PID reclaim). Distinct sessions
//! may share a working directory, so this is deliberately *not* a workspace
//! lease — only the canonical `session_id` serializes.

use std::time::Duration;

use thiserror::Error;

use crate::state::{AcquireResult, Locks, StateDir};

/// Lease TTL (ms): long enough for a real turn, short enough that a crashed
/// holder is reclaimed even before its PID is probed as dead. A live worker
/// refreshes the lease on its heartbeat cadence so a long task never loses it.
pub const SESSION_LEASE_TTL_MS: u64 = 600_000;
/// Poll cadence while queued behind another session holder.
const POLL: Duration = Duration::from_millis(25);

#[derive(Debug, Error)]
pub enum SessionLeaseError {
    #[error("session lease acquisition cancelled")]
    Cancelled,
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

/// RAII per-session lease. Dropping it releases the underlying lockfile
/// (ownership-checked, so a reclaimed lease is never stolen back).
pub struct SessionLease {
    locks: Locks,
    name: String,
    session_id: String,
    ttl_ms: u64,
}

impl SessionLease {
    /// Non-blocking attempt. `Ok(None)` when another process holds the lease.
    pub fn try_acquire(state: &StateDir, session_id: &str) -> Result<Option<Self>, SessionLeaseError> {
        Self::try_acquire_with_ttl(state, session_id, SESSION_LEASE_TTL_MS)
    }

    /// Non-blocking attempt with an explicit TTL (tests and focused callers).
    pub fn try_acquire_with_ttl(
        state: &StateDir,
        session_id: &str,
        ttl_ms: u64,
    ) -> Result<Option<Self>, SessionLeaseError> {
        let locks = Locks::from_state(state);
        let name = lock_name(session_id);
        match locks.acquire(&name, ttl_ms)? {
            AcquireResult::Acquired => Ok(Some(Self {
                locks,
                name,
                session_id: session_id.to_string(),
                ttl_ms,
            })),
            AcquireResult::HeldBy { .. } => Ok(None),
        }
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn lock_name(&self) -> &str {
        &self.name
    }

    pub fn ttl_ms(&self) -> u64 {
        self.ttl_ms
    }

    /// Refresh the lease's held-at timestamp and TTL so a long-running task
    /// keeps exclusive ownership of its session. Returns `Ok(false)` if this
    /// process no longer owns the lockfile.
    pub fn refresh(&self) -> std::io::Result<bool> {
        self.locks.refresh(&self.name, self.ttl_ms)
    }

    /// Explicit release (idempotent via `Drop`).
    pub fn release(mut self) {
        let _ = self.locks.release(&self.name);
        self.name.clear();
    }
}

impl Drop for SessionLease {
    fn drop(&mut self) {
        if !self.name.is_empty() {
            let _ = self.locks.release(&self.name);
        }
    }
}

/// Lockfile key: a readable slug plus a stable FNV-1a hash of the canonical
/// `session_id`, so distinct ids that slugify alike never collide and
/// path-unsafe ids never reach the filesystem.
pub fn lock_name(session_id: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in session_id.as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let slug: String = session_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(24)
        .flat_map(|c| c.to_ascii_lowercase().to_string().into_bytes())
        .map(char::from)
        .collect();
    let slug = if slug.is_empty() { "session".to_string() } else { slug };
    format!("session_{slug}_{hash:016x}")
}

/// Queue for the session lease until it is free, the holder releases, or
/// `cancel` reports true. `cancel` is checked on every poll.
pub async fn acquire_session_lease<F: Fn() -> bool>(
    state: &StateDir,
    session_id: &str,
    cancel: Option<&F>,
) -> Result<SessionLease, SessionLeaseError> {
    loop {
        if let Some(lease) = SessionLease::try_acquire(state, session_id)? {
            return Ok(lease);
        }
        if cancel.is_some_and(|f| f()) {
            return Err(SessionLeaseError::Cancelled);
        }
        tokio::time::sleep(POLL).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_state(tag: &str) -> (StateDir, crate::platform::TempDirGuard) {
        let guard = crate::platform::TempDirGuard::new(&format!("castor_session_{tag}"));
        let state = StateDir::new(guard.path().to_path_buf());
        state.ensure().unwrap();
        (state, guard)
    }

    #[test]
    fn lock_name_is_stable_and_safe() {
        assert_eq!(lock_name("s/1"), lock_name("s/1"));
        assert!(!lock_name("s/1").contains('/'));
        assert_ne!(lock_name("abc"), lock_name("abd"));
        assert_ne!(lock_name("a b"), lock_name("ab"));
    }

    #[test]
    fn mutual_exclusion_and_raii_drop_release() {
        let (state, _guard) = tmp_state("mutex");
        let first = SessionLease::try_acquire(&state, "sess-1").unwrap().unwrap();
        assert!(SessionLease::try_acquire(&state, "sess-1")
            .unwrap()
            .is_none(), "second holder must be excluded");
        assert!(SessionLease::try_acquire(&state, "sess-2")
            .unwrap()
            .is_some(), "distinct sessions are independent");
        drop(first);
        assert!(SessionLease::try_acquire(&state, "sess-1")
            .unwrap()
            .is_some(), "drop must release");
    }

    #[tokio::test]
    async fn second_caller_queues_until_first_drops() {
        let (state, _guard) = tmp_state("queue");
        let first = SessionLease::try_acquire(&state, "sess-q").unwrap().unwrap();
        let waiter = tokio::spawn({
            let state = state.clone();
            async move { acquire_session_lease(&state, "sess-q", None::<&fn() -> bool>).await }
        });
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(!waiter.is_finished(), "waiter must queue behind the holder");
        drop(first);
        let lease = tokio::time::timeout(Duration::from_secs(5), waiter)
            .await
            .expect("waiter wakes on release")
            .unwrap()
            .unwrap();
        assert_eq!(lease.session_id(), "sess-q");
    }

    #[tokio::test]
    async fn long_lived_lease_refresh_keeps_session_exclusive_past_ttl() {
        let (state, _guard) = tmp_state("refresh");
        let ttl_ms = 150;
        let lease = SessionLease::try_acquire_with_ttl(&state, "sess-long", ttl_ms)
            .unwrap()
            .unwrap();
        // Refresh inside the TTL, then outlive the original TTL from acquire.
        tokio::time::sleep(Duration::from_millis(90)).await;
        assert!(lease.refresh().unwrap(), "owned lease must refresh");
        tokio::time::sleep(Duration::from_millis(90)).await;
        assert!(
            SessionLease::try_acquire_with_ttl(&state, "sess-long", ttl_ms)
                .unwrap()
                .is_none(),
            "refresh must keep the lease exclusive past the original TTL"
        );
        drop(lease);
        assert!(
            SessionLease::try_acquire_with_ttl(&state, "sess-long", ttl_ms)
                .unwrap()
                .is_some(),
            "drop must release the refreshed lease"
        );
    }

    #[tokio::test]
    async fn unrefreshed_lease_expires_after_ttl() {
        let (state, _guard) = tmp_state("expire");
        let ttl_ms = 80;
        let lease = SessionLease::try_acquire_with_ttl(&state, "sess-exp", ttl_ms)
            .unwrap()
            .unwrap();
        tokio::time::sleep(Duration::from_millis(140)).await;
        assert!(
            SessionLease::try_acquire_with_ttl(&state, "sess-exp", ttl_ms)
                .unwrap()
                .is_some(),
            "an expired live lease may be reclaimed"
        );
        drop(lease);
    }

    #[tokio::test]
    async fn cancelled_waiter_aborts_without_acquiring() {
        let (state, _guard) = tmp_state("cancel");
        let _first = SessionLease::try_acquire(&state, "sess-c").unwrap().unwrap();
        let cancelled = true;
        let err = acquire_session_lease(&state, "sess-c", Some(&|| cancelled)).await;
        assert!(matches!(err, Err(SessionLeaseError::Cancelled)));
    }
}
