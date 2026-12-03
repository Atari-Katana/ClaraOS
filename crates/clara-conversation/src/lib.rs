//! Conversation and interruption handling (`clara-conversation`, Stage 11).

pub mod error;
pub mod notifications;
pub mod session;
pub mod store;

pub use error::{ConversationError, Result};
pub use notifications::{NotificationDispatcher, SpontaneousNotice};
pub use session::{
    assemble_prompt_with_budget, assemble_prompt_with_budget_with_summaries,
    estimate_message_tokens, estimate_prompt_tokens, ActiveWorkContext, ChatReply, ChatResponder,
    ConversationCoordinator, ExactTokenCounter, InferChatResponder, PromptBudgetConfig,
    StreamingCheckpointer, DEFAULT_STREAM_CHECKPOINT_BYTE_THRESHOLD,
    DEFAULT_STREAM_CHECKPOINT_INTERVAL,
};
pub use store::{
    OutboxItem, OutboxStatus, SessionRecord, SessionStatus, SessionStore, SessionSummaryRecord,
    TurnRecord, TurnStatus,
};
