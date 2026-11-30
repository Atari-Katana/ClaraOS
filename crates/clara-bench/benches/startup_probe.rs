use clara_core::{probe_hardware, recommend_model};
use criterion::{criterion_group, criterion_main, Criterion};

fn bench_startup_probe(c: &mut Criterion) {
    c.bench_function("hardware_vram_ram_probe", |b| {
        b.iter(|| {
            let profile = probe_hardware();
            let rec = recommend_model(&profile);
            std::hint::black_box((profile, rec));
        });
    });
}

criterion_group!(benches, bench_startup_probe);
criterion_main!(benches);
