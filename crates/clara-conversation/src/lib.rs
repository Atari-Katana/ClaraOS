//! Conversation and interruption handling (`clara-conversation`, Stage 11).

pub mod error;
pub mod notifications;
pub mod session;

pub use error::{ConversationError, Result};
pub use notifications::{NotificationDispatcher, SpontaneousNotice};
pub use session::{
    ActiveWorkContext, ChatResponder, ConversationCoordinator, DreadnoughtChatResponder,
};
