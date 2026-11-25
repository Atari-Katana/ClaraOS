use std::time::{Duration, Instant};

use clara_inference::{ChatMessage, GenerateRequest, InferenceError, LlamaCppBackend};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::watch;

async fn stalled_server() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = [0u8; 4096];
        let _ = socket.read(&mut request).await;
        tokio::time::sleep(Duration::from_millis(600)).await;
    });
    format!("http://{addr}")
}

fn request(timeout: Duration) -> GenerateRequest {
    GenerateRequest {
        messages: vec![ChatMessage::user("hello")],
        max_tokens: 8,
        timeout,
        ..GenerateRequest::default()
    }
}

#[tokio::test]
async fn stream_timeout_covers_wait_for_response_headers() {
    let backend = LlamaCppBackend::connect_existing(stalled_server().await, 2048);
    let (_tx, rx) = watch::channel(false);
    let started = Instant::now();
    let result = backend
        .generate_stream(&request(Duration::from_millis(80)), rx, |_| {})
        .await;
    assert!(matches!(result, Err(InferenceError::Timeout(_))));
    assert!(started.elapsed() < Duration::from_millis(400));
}

#[tokio::test]
async fn stream_cancel_covers_wait_for_response_headers() {
    let backend = LlamaCppBackend::connect_existing(stalled_server().await, 2048);
    let (tx, rx) = watch::channel(false);
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(40)).await;
        let _ = tx.send(true);
    });
    let started = Instant::now();
    let result = backend
        .generate_stream(&request(Duration::from_secs(1)), rx, |_| {})
        .await;
    assert!(matches!(result, Err(InferenceError::Cancelled)));
    assert!(started.elapsed() < Duration::from_millis(400));
}

#[tokio::test]
async fn stream_preserves_utf8_split_across_network_chunks() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = [0u8; 4096];
        let _ = socket.read(&mut request).await;
        socket
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
            .await
            .unwrap();
        let frame =
            "data: {\"choices\":[{\"delta\":{\"content\":\"café\"},\"finish_reason\":null}]}\n\n";
        let bytes = frame.as_bytes();
        let split = bytes.iter().position(|&b| b == 0xC3).unwrap() + 1;
        for part in [&bytes[..split], &bytes[split..]] {
            socket
                .write_all(format!("{:X}\r\n", part.len()).as_bytes())
                .await
                .unwrap();
            socket.write_all(part).await.unwrap();
            socket.write_all(b"\r\n").await.unwrap();
        }
        socket.write_all(b"0\r\n\r\n").await.unwrap();
    });
    let backend = LlamaCppBackend::connect_existing(format!("http://{addr}"), 2048);
    let (_tx, rx) = watch::channel(false);
    let mut deltas = String::new();
    let response = backend
        .generate_stream(&request(Duration::from_secs(1)), rx, |delta| {
            deltas.push_str(&delta.text);
        })
        .await
        .unwrap();
    assert_eq!(deltas, "café");
    assert_eq!(response.content, "café");
}
