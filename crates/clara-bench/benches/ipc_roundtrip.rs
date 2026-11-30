use std::sync::Arc;

use clara_core::{ClaraConfig, ClaraPaths};
use clara_inference::{
    ChatMessage, GenerateRequest, GenerateResponse, InferenceBackend, InferencePriority,
    TokenCountMethod,
};
use clara_runtime::{ClaraRuntime, RuntimeClient, RuntimeOp, RuntimeServer};
use criterion::{criterion_group, criterion_main, Criterion};
use tempfile::TempDir;
use tokio::sync::{mpsc, watch};

struct StubBackend;

impl InferenceBackend for StubBackend {
    fn generate<'a>(
        &'a self,
        _req: &'a GenerateRequest,
        _cancel_rx: watch::Receiver<bool>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = clara_inference::Result<GenerateResponse>> + Send + 'a>,
    > {
        Box::pin(async {
            Ok(GenerateResponse {
                content: "ok".to_string(),
                finish_reason: Some("stop".to_string()),
                usage: Default::default(),
                ttft_ms: 0.1,
                total_ms: 0.1,
                decode_tps: 0.0,
                backend_ttft_ms: None,
                scheduler_queue_wait_ms: 0.0,
                end_to_end_tps: None,
                engine_decode_tps: None,
                reasoning_tokens: 0,
                token_count_method: TokenCountMethod::Unavailable,
                cancellation_delay_ms: None,
            })
        })
    }

    fn generate_stream<'a>(
        &'a self,
        req: &'a GenerateRequest,
        cancel_rx: watch::Receiver<bool>,
        _on_delta: mpsc::Sender<String>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = clara_inference::Result<GenerateResponse>> + Send + 'a>,
    > {
        self.generate(req, cancel_rx)
    }
}

fn test_paths(root: &std::path::Path) -> ClaraPaths {
    ClaraPaths {
        config_dir: root.join("config"),
        data_dir: root.join("data"),
        state_dir: root.join("state"),
        cache_dir: root.join("cache"),
        config_file: root.join("config/clara.toml"),
    }
}

fn bench_ipc_roundtrip(c: &mut Criterion) {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");

    let tmp = TempDir::new().expect("tempdir");
    let paths = test_paths(tmp.path());
    let cfg = ClaraConfig::default();
    let stub: Arc<dyn InferenceBackend> = Arc::new(StubBackend);

    let (_server_handle, _runtime, client) = rt.block_on(async {
        let runtime = ClaraRuntime::start_with_backend(paths.clone(), cfg, Some(Arc::clone(&stub)))
            .expect("start runtime");
        let server = RuntimeServer::bind(&paths.state_dir, Arc::clone(&runtime)).expect("bind server");
        let sock_path = server.sock_path().to_path_buf();
        let handle = server.spawn();
        let client = RuntimeClient::connect(&sock_path)
            .await
            .expect("connect client");
        (handle, runtime, client)
    });

    c.bench_function("ipc_unix_ping_roundtrip", |b| {
        b.iter(|| {
            rt.block_on(async {
                let _ = client.call(RuntimeOp::Ping).await.expect("ping ok");
            });
        });
    });

    let msgs = vec![ChatMessage::user("hello")];
    let _req = GenerateRequest {
        priority: InferencePriority::Normal,
        ..Default::default()
    };

    c.bench_function("inference_trait_context_window_dispatch", |b| {
        b.iter(|| std::hint::black_box(stub.context_window()));
    });

    c.bench_function("inference_trait_count_tokens_dispatch", |b| {
        b.iter(|| {
            rt.block_on(async {
                let _ = stub.count_chat_tokens(&msgs).await.expect("count");
            });
        });
    });
}

criterion_group!(benches, bench_ipc_roundtrip);
criterion_main!(benches);
