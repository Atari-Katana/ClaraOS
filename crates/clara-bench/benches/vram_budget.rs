use std::time::Duration;

use clara_inference::{ModelCategory, VramBudgetTracker};
use criterion::{criterion_group, criterion_main, Criterion};

fn bench_vram_budget(c: &mut Criterion) {
    let tracker = VramBudgetTracker::new(8192, 512).with_idle_grace(Duration::ZERO);
    let _ = tracker.register_allocation("llm-main", ModelCategory::Llm, 5500, false);
    let _ = tracker.register_allocation("embed-bge", ModelCategory::Embedding, 1024, true);
    let _ = tracker.register_allocation("voice-tts", ModelCategory::VoiceTts, 900, true);
    let _ = tracker.register_allocation("voice-stt", ModelCategory::VoiceStt, 600, true);

    c.bench_function("vram_budget_evaluate_eviction", |b| {
        b.iter(|| {
            let decision = tracker
                .evaluate_eviction(1024, ModelCategory::Llm)
                .expect("evaluate_eviction");
            std::hint::black_box(decision);
        });
    });
}

criterion_main!(benches);
criterion_group!(benches, bench_vram_budget);
