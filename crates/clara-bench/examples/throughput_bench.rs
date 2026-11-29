//! Matched throughput benchmark for the `ClaraOS` adapter and `Dreadnought` HTTP API.

use std::fmt::Write as _;
use std::time::{Duration, Instant};

use clara_inference::{ChatMessage, DreadnoughtBackend, GenerateRequest, InferencePriority};
use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::watch;

const OUTPUT_TOKENS: usize = 64;
const RUNS: usize = 10;
const PROMPT: &str =
    "Write exactly 50 words explaining why Rust is useful for systems programming.";

#[derive(Debug)]
struct Sample {
    path: &'static str,
    run: usize,
    warmup: bool,
    ttft_ms: f64,
    total_ms: f64,
    completion_tokens: usize,
    decode_tps: f64,
    error: Option<String>,
}

impl Sample {
    fn json_line(&self) -> String {
        json!({
            "path": self.path,
            "run": self.run,
            "warmup": self.warmup,
            "ttft_ms": self.ttft_ms,
            "total_ms": self.total_ms,
            "completion_tokens": self.completion_tokens,
            "decode_tps": self.decode_tps,
            "error": self.error,
            "prompt": PROMPT,
            "output_ceiling": OUTPUT_TOKENS,
            "temperature": 0.0,
        })
        .to_string()
    }
}

fn decode_tps(tokens: usize, ttft_ms: f64, total_ms: f64) -> f64 {
    let decode_seconds = ((total_ms - ttft_ms) / 1000.0).max(0.000_001);
    f64::from(u32::try_from(tokens.saturating_sub(1)).unwrap_or(u32::MAX)) / decode_seconds
}

async fn direct_sample(client: &reqwest::Client, endpoint: &str, run: usize) -> Sample {
    let started = Instant::now();
    let result = client
        .post(format!("{endpoint}/v1/chat/completions"))
        .json(&json!({
            "model": "default",
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": OUTPUT_TOKENS,
            "temperature": 0.0,
            "stream": true,
            "stream_options": {"include_usage": true}
        }))
        .send()
        .await;
    let Ok(response) = result else {
        return failed(
            "dreadnought_direct",
            run,
            started,
            result.unwrap_err().to_string(),
        );
    };
    if !response.status().is_success() {
        return failed(
            "dreadnought_direct",
            run,
            started,
            format!("HTTP {}", response.status()),
        );
    }
    let mut stream = response.bytes_stream();
    let mut buffer = Vec::new();
    let mut ttft_ms = None;
    let mut completion_tokens = 0usize;
    while let Some(item) = stream.next().await {
        let Ok(bytes) = item else {
            return failed(
                "dreadnought_direct",
                run,
                started,
                item.unwrap_err().to_string(),
            );
        };
        buffer.extend_from_slice(&bytes);
        while let Some(pos) = buffer.iter().position(|&byte| byte == b'\n') {
            let line = String::from_utf8_lossy(&buffer[..pos]).trim().to_string();
            buffer.drain(..=pos);
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                continue;
            }
            if let Ok(frame) = serde_json::from_str::<Value>(data) {
                let frame_tokens = frame["usage"]["completion_tokens"]
                    .as_u64()
                    .or_else(|| frame["completion_tokens"].as_u64())
                    .and_then(|value| usize::try_from(value).ok())
                    .unwrap_or(0);
                completion_tokens = completion_tokens.max(frame_tokens);
                let content = frame["choices"][0]["delta"]["content"]
                    .as_str()
                    .unwrap_or("");
                if ttft_ms.is_none() && !content.is_empty() {
                    ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                }
            }
        }
    }
    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let ttft_ms = ttft_ms.unwrap_or(total_ms);
    Sample {
        path: "dreadnought_direct",
        run,
        warmup: run == 0,
        ttft_ms,
        total_ms,
        completion_tokens,
        decode_tps: decode_tps(completion_tokens, ttft_ms, total_ms),
        error: None,
    }
}

async fn full_stack_sample(backend: &DreadnoughtBackend, run: usize) -> Sample {
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let request = GenerateRequest {
        model: "default".to_string(),
        messages: vec![ChatMessage::user(PROMPT)],
        max_tokens: OUTPUT_TOKENS,
        temperature: 0.0,
        stop_token_ids: Vec::new(),
        priority: InferencePriority::UserInterrupt,
        timeout: Duration::from_secs(180),
    };
    let started = Instant::now();
    match backend.generate_stream(&request, cancel_rx, |_| {}).await {
        Ok(response) => Sample {
            path: "claraos_plus_dreadnought",
            run,
            warmup: run == 0,
            ttft_ms: response.ttft_ms,
            total_ms: response.total_ms,
            completion_tokens: response.usage.completion_tokens,
            decode_tps: response.decode_tps,
            error: None,
        },
        Err(error) => failed("claraos_plus_dreadnought", run, started, error.to_string()),
    }
}

async fn clara_pipeline_samples() -> Vec<Sample> {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        for _ in 0..RUNS {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = vec![0u8; 16 * 1024];
            let _ = socket.read(&mut request).await;
            let mut body = String::new();
            for token in 1..=OUTPUT_TOKENS {
                let _ = write!(
                    body,
                    "data: {{\"choices\":[{{\"delta\":{{\"content\":\"x\"}},\"finish_reason\":null}}],\"completion_tokens\":{token}}}\n\n"
                );
            }
            body.push_str("data: [DONE]\n\n");
            let headers = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            socket.write_all(headers.as_bytes()).await.unwrap();
            socket.write_all(body.as_bytes()).await.unwrap();
        }
    });
    let backend = DreadnoughtBackend::connect_existing(endpoint, 2048);
    let mut samples = Vec::with_capacity(RUNS);
    for run in 0..RUNS {
        let mut sample = full_stack_sample(&backend, run).await;
        sample.path = "claraos_pipeline_fixture";
        samples.push(sample);
    }
    server.await.unwrap();
    samples
}

fn failed(path: &'static str, run: usize, started: Instant, error: String) -> Sample {
    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    Sample {
        path,
        run,
        warmup: run == 0,
        ttft_ms: total_ms,
        total_ms,
        completion_tokens: 0,
        decode_tps: 0.0,
        error: Some(error),
    }
}

#[tokio::main]
async fn main() {
    let endpoint =
        std::env::var("DREADNOUGHT_URL").unwrap_or_else(|_| "http://127.0.0.1:18089".to_string());
    let mut samples = clara_pipeline_samples().await;
    let client = reqwest::Client::new();
    let backend = DreadnoughtBackend::connect_existing(&endpoint, 2048);
    for run in 0..RUNS {
        samples.push(direct_sample(&client, &endpoint, run).await);
        samples.push(full_stack_sample(&backend, run).await);
    }
    let lines: Vec<String> = samples.iter().map(Sample::json_line).collect();
    for line in &lines {
        println!("{line}");
    }
    if let Ok(path) = std::env::var("CLARA_BENCH_OUTPUT") {
        std::fs::write(path, format!("{}\n", lines.join("\n"))).expect("write benchmark output");
    }
    let failures: Vec<&Sample> = samples
        .iter()
        .filter(|s| s.error.is_some() || s.completion_tokens == 0)
        .collect();
    if !failures.is_empty() {
        eprintln!(
            "throughput_bench failed: {} sample(s) had errors or 0 completion tokens",
            failures.len()
        );
        std::process::exit(1);
    }
}
