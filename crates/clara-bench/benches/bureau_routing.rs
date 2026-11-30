use clara_bureau::{BureauRole, HandoffContract, ToolCapability, TransitionGuard};
use criterion::{criterion_group, criterion_main, Criterion};

fn bench_bureau_routing(c: &mut Criterion) {
    let contracts = [
        HandoffContract {
            from_role: BureauRole::Researcher,
            to_role: BureauRole::Engineer,
            turn_index: 0,
            max_turns: 8,
            goal_summary: "gather requirements and implement handler".to_string(),
            required_capabilities: vec![ToolCapability::ReadMemory],
        },
        HandoffContract {
            from_role: BureauRole::Engineer,
            to_role: BureauRole::Verifier,
            turn_index: 1,
            max_turns: 8,
            goal_summary: "verify handler correctness".to_string(),
            required_capabilities: vec![ToolCapability::ComputeDigest],
        },
        HandoffContract {
            from_role: BureauRole::Verifier,
            to_role: BureauRole::Critic,
            turn_index: 2,
            max_turns: 8,
            goal_summary: "review final output".to_string(),
            required_capabilities: vec![],
        },
    ];

    c.bench_function("bureau_transition_and_cycle_check", |b| {
        b.iter(|| {
            let mut guard = TransitionGuard::new(8);
            for contract in &contracts {
                let _ = std::hint::black_box(guard.try_transition(contract));
            }
        });
    });
}

criterion_group!(benches, bench_bureau_routing);
criterion_main!(benches);
