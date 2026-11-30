use clara_core::{atomic_write_bytes, ClaraConfig};
use criterion::{criterion_group, criterion_main, Criterion};
use tempfile::TempDir;

fn bench_state_persistence(c: &mut Criterion) {
    let tmp = TempDir::new().expect("tempdir");
    let state_path = tmp.path().join("state.json");
    let cfg_path = tmp.path().join("clara.toml");
    let cfg = ClaraConfig::default();
    let payload = br#"{"status":"ok","turn":42}"#;

    c.bench_function("atomic_write_bytes_small", |b| {
        b.iter(|| {
            atomic_write_bytes(&state_path, payload).expect("atomic_write_bytes");
        });
    });

    c.bench_function("clara_config_atomic_save", |b| {
        b.iter(|| {
            cfg.save_to(&cfg_path).expect("save_to");
        });
    });
}

criterion_group!(benches, bench_state_persistence);
criterion_main!(benches);
