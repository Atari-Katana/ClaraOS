use std::time::Duration;

use clara_inference::{ChatMessage, LlamaCppBackend};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

#[tokio::test]
async fn count_chat_tokens_reads_effective_engine_capacity() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        // 1. /apply-template
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = [0u8; 4096];
        let n = socket.read(&mut request).await.unwrap();
        let request = String::from_utf8_lossy(&request[..n]);
        assert!(request.starts_with("POST /apply-template"));
        let body = br#"{"prompt":"<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"}"#;
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        socket.write_all(header.as_bytes()).await.unwrap();
        socket.write_all(body).await.unwrap();

        // 2. /tokenize
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = [0u8; 4096];
        let n = socket.read(&mut request).await.unwrap();
        let request = String::from_utf8_lossy(&request[..n]);
        assert!(request.starts_with("POST /tokenize"));
        let body = br#"{"tokens":[1,2,3,4,5]}"#;
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        socket.write_all(header.as_bytes()).await.unwrap();
        socket.write_all(body).await.unwrap();
    });
    let backend = LlamaCppBackend::connect_existing(format!("http://{addr}"), 2048);
    let count = backend
        .count_chat_tokens(&[ChatMessage::user("hello")], Duration::from_secs(1))
        .await
        .unwrap();
    assert_eq!(count.prompt_tokens, 5);
    assert_eq!(count.max_context_tokens, 2048);
    server.await.unwrap();
}
