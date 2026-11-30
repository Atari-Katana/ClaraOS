use clara_voice::ClauseChunker;
use criterion::{criterion_group, criterion_main, Criterion};

fn bench_cadence_chunker(c: &mut Criterion) {
    let deltas = [
        "Dr. ",
        "Smith ",
        "measured ",
        "3.",
        "14 ",
        "ms ",
        "yesterday. ",
        "Next, ",
        "we ",
        "stream ",
        "audio ",
        "immediately!",
    ];

    c.bench_function("cadence_chunker_token_to_clause", |b| {
        b.iter(|| {
            let mut chunker = ClauseChunker::default();
            let mut count = 0usize;
            for d in &deltas {
                count += chunker.push_delta(d).len();
            }
            if chunker.flush().is_some() {
                count += 1;
            }
            std::hint::black_box(count);
        });
    });
}

criterion_group!(benches, bench_cadence_chunker);
criterion_main!(benches);
