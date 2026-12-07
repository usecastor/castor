//! Task model and lifecycle.
//!
//! Sub-modules:
//! - [`registry`]: in-memory + disk-mirrored task records with terminal-event
//!   idempotence, orphan reaping, and elastic budget extension.
//! - [`semaphore`]: cross-process FIFO slot gate with PID-liveness stale
//!   reclaim and cancel-aware queued waiting.

pub mod registry;
pub mod semaphore;
pub mod trace;
pub mod wait;
