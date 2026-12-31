//! Task model and lifecycle.
//!
//! Sub-modules:
//! - [`preflight`]: pre-spawn prompt lint for verification contradictions.
//! - [`registry`]: in-memory + disk-mirrored task records with terminal-event
//!   idempotence and orphan reaping.
//! - [`semaphore`]: cross-process FIFO slot gate with PID-liveness stale
//!   reclaim and cancel-aware queued waiting, plus the AIMD KV-pressure
//!   controller over `tasks/aimd.json`.
//! - [`session_lease`]: cross-process per-`session_id` RAII lease.
//! - [`trace`]: the local execution trace viewer (HTTP UI + task polling).
//! - [`wait`]: long-poll task completion and the status HTTP server.

pub mod preflight;
pub mod registry;
pub mod semaphore;
pub mod session_lease;
pub mod trace;
pub mod verification;
pub mod wait;
