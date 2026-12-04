//! Engine orchestration: one OpenAI-compatible wire contract plus lifecycle.

pub mod backend;
pub mod lifecycle;
pub mod provider;
pub mod sanitize;


pub use backend::{EngineProfile, KvPoolBudget};
pub use lifecycle::{EngineLifecycle, LifecycleError};
pub use provider::{
    ChatOptions, Completion, EngineClient, EngineError, EngineTiming, Message, Metrics,
    TimingSource, ToolCall, ToolSchema,
};
pub use sanitize::{Repetition, RepetitionDetector};
