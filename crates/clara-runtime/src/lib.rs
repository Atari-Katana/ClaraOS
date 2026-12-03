//! Clara OS unified runtime crate (`clara-runtime`).
//!
//! Provides the OS-backed namespace lock, single shared runtime ownership,
//! streaming scheduler integration, project evaluation, stop/resume lifecycle,
//! durable session orchestration, and Unix-domain socket IPC server & client.

pub mod client;
pub mod context;
pub mod download;
pub mod emotion_store;
pub mod error;
pub mod learning;
pub mod lock;
pub mod protocol;
pub mod runtime;
pub mod server;

pub use client::{EventSubscription, RuntimeClient};
pub use context::{ContextBuilder, ContextSelectionTrace};
pub use download::{execute_resumable_download, DownloadProgress};
pub use emotion_store::EmotionStore;
pub use error::{Result, RuntimeError};
pub use learning::process_learning_outbox_batch;
pub use lock::NamespaceLock;
pub use protocol::{
    ContextStatusSnapshot, IpcRequest, IpcResponse, LibraryStatusSnapshot, RuntimeEvent,
    RuntimeEventEnvelope, RuntimeOp, RuntimePayload, RuntimeStatus, PROTOCOL_VERSION,
};
pub use runtime::{CancellationRegistry, ChatDispatch, ClaraRuntime};
pub use server::RuntimeServer;
