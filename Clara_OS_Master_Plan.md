# Clara OS — Antigravity Master Engineering Plan

**Version:** 1.1 (Consolidated, including Amendment 001)  
**Status:** Engineering directive; implementation not yet verified  
**Scope:** Independent personal project, one persona (Clara Pennington), one portrait  
**Primary language:** Rust; no Python runtime, build scripts, or first-party application code  
**Target:** Linux desktop initially; portable, location-agnostic configuration

## 1. Mission and non-negotiable requirements

Build Clara OS as a persistent autonomous cognitive system, **not** a feature of Archive-AI. Archive-AI is released and feature-frozen; do not modify its repository, databases, or running services. Clara OS may study permitted designs but must maintain independent code, storage, deployment, and lifecycle.

Clara maintains an enduring identity, memories, self-directed interests, projects, and activities independently of conversational turns. A lightweight event-driven Rust supervisor runs continuously; a real local inference model is invoked only when useful. Clara can initiate conversations, suspend work to speak, and resume afterward. Open-ended curiosity and measurable, unanticipated behaviors are research goals, **not claims of consciousness**.

Clara may choose her own projects, including subjects neither she nor the user previously discussed, and may abandon projects or remain idle. She must never spend money, access paid APIs, perform unauthorized destructive actions, or modify protected host resources. These restrictions must be technically enforced, not merely prompted.

### Integrity rules

- No fabricated benchmarks, fake agent execution, scripted demonstrations represented as autonomy, production stubs, placeholders presented as working functionality, suppressed failures, or assertions of completion without test evidence.
- Legitimate deterministic fixtures, unit-test doubles, fault injection, virtual clocks, and sandboxed tests are permitted when identified as **tests**; never present them as production behavior or real-world endurance evidence.
- All first-party application code, orchestration, UI, benchmarking harnesses, and runtime components must be Rust. Compiled native dependencies (e.g., C/C++ inference libraries) are permissible through Rust bindings if justified, license-audited, and free of Python runtime/build requirements. Port Python-only algorithms to Rust with compatibility verification where necessary.
- Use XDG conventions, configurable paths, environment variables, and relative workspace paths. No hardcoded usernames, home paths, checkout directories, or GPU identifiers. Test three installation locations, including spaces and Unicode.
- Every stage reports changed files, commands executed, pass/fail/not-run tests, measured metrics, regressions, security findings, unfinished work, and reproduction instructions.
- Never proceed over a failed critical correctness, security, or performance gate. Escalate architectural or permission changes requiring user approval.

## 2. Agentic development team

Antigravity must coordinate dynamic specialist engineering agents, parallelizing only independent tasks and preventing simultaneous conflicting edits. Roles: Systems Architect; Rust Systems Engineer; Inference Engineer; Cognitive Architecture Engineer; Memory Engineer; Agent and Tool Engineer; Security Engineer; Performance Engineer; Test Engineer; Behavioral Research Engineer; Interface Engineer; Documentation and Release Engineer.

Every work item has an owner, dependencies, measurable acceptance criteria, test plan, benchmark impact, security review, and evidence. Security and Test review all external-action features; Performance reviews inference, scheduling, memory, and resource changes. Merge only after gates pass.

## 3. Technical foundation and decision process

Evaluate, verify licensing and maintenance, benchmark, and document architecture decision records for:

| Component | Candidates / requirements |
|---|---|
| Runtime | Rust stable, Tokio |
| GUI | Iced or Slint; native Rust, accessible, responsive |
| Durable state | SQLite via rusqlite or SQLx; transactions and migrations |
| Graph memory | Rust-native persistent graph or justified native graph engine |
| Vector retrieval | USearch or other validated native index |
| Inference | **Dreadnought (mandatory)**, integrated through an audited native Rust interface; verify its actual dependencies, supported formats and GPU compatibility |
| Networking/tools | reqwest, hyper, axum as appropriate |
| Observability | tracing, OpenTelemetry where useful |
| Testing | Rust unit/integration tests, proptest, Loom where applicable, Criterion or equivalent |
| Isolation | Linux namespaces, Bubblewrap, seccomp, cgroups v2, filesystem/network policy |
| Desktop control | Wayland portals/accessibility interfaces where available; isolated session |

Choose the best proven solution for functionality, safety, and measured performance—not the easiest API. Avoid gratuitous infrastructure. Never assume speculative decoding, GGUF, GPU offload, or other backend support without real tests.

## 4. System architecture

### 4.1 Clara: single executive identity

Clara alone forms and selects goals, maintains identity, evaluates results, and determines whether to continue or abandon work. Agents are tools and task-specific execution contexts, **not additional personas**. Persona identity is persistent but memory records are revisable and attributable.

### 4.2 Continuous Cognitive Supervisor

An event-driven Rust daemon maintains durable lifecycle states: Initializing, Idle, Evaluating, Reasoning, Executing, Awaiting Resources, Suspended, Recovering, Shutting Down. It manages inference requests, work queues, resource budgets, checkpoints, cancellation, restart recovery, and emergency stop. It must function without a loaded LLM.

### 4.3 Inference runtime

Backend-neutral Rust API for actual local model load/unload, streaming, cancellation, timeout, context management, token accounting, priority scheduling, health, and VRAM/RAM telemetry. Agents share scheduled inference instead of loading one model each unless benchmarks demonstrate otherwise.

### 4.4 Memory and identity

Working, episodic, semantic, project, identity, and reflective memory; provenance, timestamps, uncertainty, versioning, correction, deletion, contradiction handling, retrieval, consolidation, backups and migrations. Do not promote unverified model speculation into facts.

### 4.5 Curiosity and autonomous projects

Knowledge-gap detection, novelty and relevance assessment, conceptual association, candidate interests, persistent investigation, project formation, revision, abandonment, and bounded inactivity. Projects have goals, task graph, budgets, checkpoints, artifact storage, safety classification, and termination conditions. Avoid random topic generation masquerading as curiosity or perpetual self-prompt loops.

### 4.6 The Bureau: native Rust agentic runtime

Clara owns goals; the Bureau executes delegated research, engineering, librarian, computer-operator, critic, and verification tasks. Dynamic agents have stable IDs, role, bounded context, explicit task, tool capabilities, budgets, deadlines, durable state, audit trails, and structured results. Lifecycle: Created → Validated → Queued → Running → Verifying → Completed, with Suspended, Cancelled, Failed, Recovering, Awaiting Authorization branches. Agents can suggest subtasks but cannot grant themselves capabilities or rewrite Clara's identity and priorities. Rust policy engine enforces restrictions. Bureau results must be verified before incorporation into durable factual memory.

### 4.7 Unified Temporal Orchestrator (UTO)

**One authoritative scheduling model with three interwoven views**, all editable by the user and Clara within policy:

1. **TODO / Task List:** One-time or unscheduled tasks, subtasks, dependencies, priorities, due dates, tags, project links, estimates, progress, assignments, reminders, recoverable deletion.
2. **Calendar:** Time-specific and all-day events, recurring events, time zones, locations, reminders, conflict detection, task links, reservations, exceptions, rescheduling.
3. **Daily Routine:** Daily, weekday, weekend and custom recurring patterns; preferred windows, fixed/flexible execution, duration bounds, skip/pause/exception handling, per-occurrence completion, history, and Clara-created routines.

Implement typed entities: Task, CalendarEvent, RoutineDefinition, RoutineOccurrence, Project, Dependency, Reminder, ExecutionRecord, Actor, Permission, AuditEvent. Each record has stable ID, timestamps, creator/last editor, revision, status, ownership/permissions, audit history, and project links where relevant. Use transactional writes, referential integrity, optimistic concurrency or equivalent conflict control, idempotent dispatch/reconciliation, and recoverable changes.

Internal modules: Temporal Store, Recurrence Engine (IANA time zones, UTC instants, local recurrence semantics, RFC 5545 where suitable), Conflict Resolver, Scheduling Optimizer, Execution Dispatcher, Reminder/Notification Engine, Audit/History.

**Link, do not duplicate:** A TODO can gain a calendar reservation without duplicating the task. A daily routine generates occurrences referencing existing project tasks where appropriate; completing an occurrence does not automatically complete the project. Calendar conflicts may move Clara's flexible work, but must not silently move protected user appointments. An interrupted task checkpoints, pauses, and later resumes or reschedules. Clara may create and discontinue her own routines based on actual observed value.

Both actors use the **same typed Rust APIs and validation rules** through UI or agent tools. Clara can freely manage her own tasks/routines, propose edits to user-owned protected commitments, and edit shared records only within granted capabilities. The user can inspect and manage all Clara OS records. All changes have actor, before/after, timestamp, and reason where available. Quiet hours and notification throttling are mandatory.

### 4.8 Secure computer interaction

Capability-based, default-deny filesystem, process, application, and network access. Isolated desktop/workspace first; expand host permissions only by explicit approval. Prevent unauthorized purchases and billable access through absent credentials, network restrictions, and tool policies. Enforce CPU/GPU/RAM/storage/time limits; log actions; provide independent emergency stop. Prompt injection in documents/webpages/tool output must never confer authority.

### 4.9 Emergence Observatory

Independent append-only/auditable observation of autonomous decisions, interest formation, goal shifts, cross-domain discoveries, repeated loops, project outcomes, user intervention, and resource costs. Distinguish scripted behavior, stochastic variation, autonomous choices, and emergent higher-order patterns. Do not reward performed emotion or claims of sentience. Record actual evidence, including idle periods and failures.

### 4.10 Conversation, UI, and optional voice

Conversation interrupts work only at safe checkpoints, preserving context and task state; afterward Clara can resume or reschedule. Clara may initiate meaningful conversations subject to quiet hours. Native Rust UI: one portrait, chat, current activity, TODO, Calendar, Daily Routine, projects, memory inspection, observatory, resource/permissions panel, emergency stop. Voice is optional and last; it must not compromise cognition or require Python/paid APIs.

## 5. Staged implementation and mandatory gates

Every stage includes real functional/integration tests, adversarial and recovery tests where relevant, baseline and repeatable throughput/latency/resource benchmarks, an evidence report, and a strict go/no-go decision. Use fixed workloads and record hardware, compiler, model, configuration, sample sizes, medians, p95, variability, cold/warm results. Never claim unrun tests passed.

### Stage 0 — Repository, architecture, baselines

Create independent Cargo workspace, CI, fmt/clippy, dependency/license audits, ADRs, threat model, benchmark harness, reporting template. Test clean/offline-after-fetch builds, three install paths, startup/shutdown, absence of Python runtime and Archive-AI mutations. Benchmark clean/incremental builds, startup, binary size, idle CPU/RAM.

**Gate:** Reproducible portable Rust foundation.

### Stage 1 — Persistent Cognitive Supervisor

Implement event queue, lifecycle machine, checkpoints, recovery, cancellation, quotas, durable scheduling primitives to support future UTO. Test 24-hour operation, forced termination, restart mid-work, event deduplication, ordering, concurrency, deadlocks, leak detection. Benchmark dispatch throughput/latency, checkpoint writes, restart recovery, idle resources.

**Gate:** Supervisor operates and recovers without a model.

### Stage 2 — Native inference integration

**Use Dreadnought as the required inference engine.** Audit its real source, API, dependencies, model support, build/runtime requirements and hardware compatibility before integration. Do not replace it with llama.cpp or another engine as the production inference path. Test load/unload, streaming, cancellation, repeated runs, long context, queue priority, OOM, token accounting, GPU cleanup, recovery. Benchmark TTFT, prompt tok/s, decode tok/s, cold/warm load, p95 latency, peak VRAM/RAM, sustained throughput and long-context degradation. If a Dreadnought dependency violates the Rust-only requirement, implement and verify a native Rust replacement or stop and report the blocker; do not silently switch engines.

**Gate:** Verified stable inference backend.

### Stage 3 — Persistent memory and identity

Implement storage, graph/semantic retrieval, provenance, correction, deletion, consolidation, migrations. Test temporal contradictions, rollback, concurrency, corruption, backup/restore, interrupted writes. Benchmark retrieval precision/recall and p50/p95 latency, write throughput, index growth and consolidation at 1k/10k/100k/1m records where feasible.

**Gate:** Durable, correctable, evidence-attributed memory.

### Stage 4 — Continuous cognition

Connect supervisor, inference and memory in bounded Observe → Evaluate → Retrieve → Reason → Decide → Persist → Schedule cycles. Test autonomous wakeups, purposeful action, idle restraint, cancellation, no runaway loops, crash recovery, budgets. Benchmark cycles/hour, useful results per token, cycle latency, idle/sustained resources, 24-hour operation.

**Gate:** Meaningful bounded activity without chat prompts.

### Stage 5 — Native Rust Bureau and dynamic agents

Implement shared-inference dynamic agent pool, delegation, tool execution, structured results, verification, permission enforcement, checkpoints and lifecycle. Test real multi-agent task from delegation through error detection, correction and verified memory update; cancellation, crashes, resource contention, malicious tool outputs, escalation attempts. Benchmark creation/delegation latency, tasks/minute, token overhead/task, inference queue time, concurrent throughput, peak VRAM/RAM, recovery and verified success rate. Compare single vs multi-agent on identical workloads.

**Gate:** Clara delegates real work and verifies results through functioning Rust agents.

### Stage 6 — Unified Temporal Orchestrator

Implement shared task/calendar/routine schema and APIs, recurrence, conflict handling, scheduling, reminders, actor permissions, UI-ready data interfaces and Bureau dispatch. Tests: CRUD, revision conflicts, transactional rollback, referential integrity, duplicate prevention, backup/restore, DST, leap years, cross-midnight, recurrence exceptions, missed events, dependency cycles, concurrent edits, audit history, unauthorized edits, Clara/user synchronization, resumption after interruption. Benchmarks: task create/update p50/p95, event queries, recurrence occurrences/s, dense conflict latency, reminder delay, dispatch latency, concurrent TPS, recovery, memory/storage growth. Test 1k/10k/100k tasks, 10k events, 1k recurrence definitions. Run real 24h/72h/7d scheduling endurance when practical; virtual clocks test date logic only, not wall-clock endurance.

**Gate:** User and Clara can reliably create, edit, and coordinate all three scheduling views through the same underlying records.

### Stage 7 — Autonomous interest formation

Develop and compare actual knowledge-gap, novelty, association and goal-selection mechanisms. Test self-initiated interests, exploration beyond initial persona, cross-domain development, persistence, abandonment, loop prevention, safety. Benchmark distinct interests, persistence, diversity, repeated-topic rate, depth, verified findings per token and multi-day behavior.

**Gate:** Sustained self-selected investigations not hardcoded as demonstrations.

### Stage 8 — Autonomous project execution

Implement independent project proposal, task graph, scheduling through UTO, Bureau delegation, artifacts, checkpoints, revision, completion and abandonment. Test dependencies, failures, multi-project contention, resumability, resource policy and actual artifacts. Benchmark task success/hour, project startup, wasted work, recovery and resource cost.

**Gate:** Real safe self-selected project completed and inspectable.

### Stage 9 — Secure computer autonomy

Implement isolated desktop, restricted file/browser/application/process tools, host authorization, emergency stop. Test filesystem escapes, network restrictions, no paid access, process quotas, injection resistance, tool cancellation, privilege escalation, crash recovery and audit. Benchmark tool latency, app launch, desktop actions, sandbox overhead and real task completion.

**Gate:** Authorized computer tasks succeed; prohibited actions fail by technical enforcement.

### Stage 10 — Emergence Observatory

Implement independently auditable behavior/event records, longitudinal reports and analysis. Test chronology, attribution, project/interest history, loop detection, tamper detection, export and noninterference. Benchmark ingestion/s, queries, storage and cognitive overhead.

**Gate:** Decisions and behavior reconstructible from actual records.

### Stage 11 — Conversation and interruption handling

Implement live chat, spontaneous notifications, checkpoint/pause/resume, task-aware conversations and quiet hours. Test interruptions during inference and tools, no duplicate notices, memory continuity, correct resumption, user cancellation. Benchmark response latency, suspension/resume times, memory and autonomous-throughput impact.

**Gate:** Conversation does not reset or corrupt ongoing work.

### Stage 12 — Native Rust desktop interface

Implement one-persona portrait UI with chat, three synchronized schedules, activity/projects, observatory, memory, permissions and emergency stop. Test usability, keyboard navigation, resizing, high DPI, live synchronization, error reporting, stop control. Benchmark launch, frame time, idle CPU/RAM, responsiveness during inference.

**Gate:** Responsive UI accurately reflects real state.

### Stage 13 — Optional voice (requires user authorization)

Evaluate local native STT/TTS and Rust bindings. Test interruptions, streaming, natural pacing, memory/context continuity, no paid/Python dependency. Benchmark transcription latency, speech latency, real-time factor, VRAM and impact on main model. Skip without blocking text-first release if not authorized.

### Stage 14 — Long-duration autonomous evaluation

Run actual wall-clock 24h, 72h, 7d and 30d trials, logging hardware/runtime conditions, project and interest changes, memory correctness, task/calendar/routine behavior, Bureau execution, security, loops, resource stability and failures. **Do not replace endurance with simulated time.** Report all findings and limitations.

**Gate:** Documented, repeatable long-running stability with verified safety and meaningful autonomous capability.

## 6. Regression policy

Performance gates apply **at every stage**, not only final optimization. Initial investigation triggers (calibrate against variance): inference throughput drop >5%; TTFT, retrieval, supervisor dispatch, startup, tool latency increase >10%; idle RAM >10%; idle CPU >10% relative **and** meaningful absolute change; any significant error-rate increase. Zero tolerance for unauthorized access, spending, data loss or corruption.

When triggered: stop promotion; reproduce; bisect/profile; determine correctness/security trade-off; fix or request explicit approval; rerun affected and integration tests; document. Never hide regressions by changing workloads or weakening tests.

## 7. Mandatory end-to-end acceptance scenario

Without a hardcoded scripted sequence, Clara must: discover an interest; create a project; make TODOs; estimate work; consult Calendar; reserve work sessions; create a Daily Routine when useful; delegate to Bureau; execute authorized tools; verify results; record findings; update task and event state; pause for a user conversation; resume; reconsider priority; complete/suspend/abandon; preserve artifacts/history; and explain findings. The Observatory must independently record the real workflow. User edits to any schedule must be reflected in Clara's decisions, and Clara's authorized edits must appear in the same UI and database.

## 8. Documentation and release evidence

Maintain architecture, ADRs, API contracts, memory schema, cognition/curiosity algorithms, Bureau roles, scheduling schema and recurrence semantics, permissions/threat model, inference config, benchmark methodology/history, test procedures, install/config/recovery guides, known limitations and Observatory methodology.

A stage is complete **only** when its real implementation, tests, benchmark evidence, security review, and documentation pass. Mark blocked or untested work honestly. No fake code, placeholder functionality, fabricated numbers, or deceptive completion claims.

## 9. Antigravity execution order

1. Start with Stage 0. Inspect actual environment and verify Archive-AI isolation.
2. Create architecture/dependency graph and technology evaluation records; design temporal data primitives early.
3. Assign specialist agents by independent tasks with clear file ownership.
4. Implement stages in order, with parallel work only when dependencies permit.
5. Stop on critical regression or failure, investigate and correct before advancing.
6. Obtain approval before expanding privileges, allowing paid resources, changing protected commitments policy, or adding optional voice.
7. Deliver per-stage evidence reports and a final real end-to-end demonstration.

**Final design principle:** Build the system that makes autonomous behavior possible. Do not script the appearance of autonomy.

**BEGIN STAGE 0.**

---

# Amendment 002 — Clara Memory Engine (mandatory)

**Status:** Approved architectural addition. Integrate into Stage 3 (Persistent Memory and Identity), Stage 4 (Continuous Cognition), Stage 7 (Autonomous Interest Formation), and Stage 14 (Long-Duration Evaluation). Preserve all previous requirements and stage numbering.

## A. Technology decisions and verification

- **SQLite + `rusqlite`** is the durable transactional source of truth for memory records, identity history, provenance, revisions, and state transitions. Enable and test WAL mode, foreign keys, integrity checks, migrations, backups, and recovery. Never treat a vector index as authoritative storage.
- **USearch** is the preferred candidate for local vector similarity search, subject to verification of its Rust API, licensing, index persistence, and current compatibility. Maintain a rebuildable mapping from vector IDs to SQLite records. Evaluate another native index if evidence shows USearch is unsuitable; record the decision.
- **`petgraph`** is the preferred Rust graph computation library for traversing and analyzing relationships. Persist graph nodes and edges in SQLite (or another explicitly approved durable store); `petgraph` alone is not a persistent database.
- **Candle**, or a verified native inference backend, should generate local embeddings. Choose an actual compatible embedding model after measuring retrieval quality, throughput, memory consumption, and licensing. Do not claim embedding support until tested on target hardware.
- Implement temporal reasoning, memory consolidation, autobiographical continuity, and retrieval policy in **first-party Rust**, drawing conceptual inspiration from Letta/MemGPT without introducing its Python runtime.
- Keep memory model-independent: changing the conversation model must not erase memory or invalidate the durable record. Embedding model changes require versioned vectors and a tested reindex/migration process.

## B. Interconnected memory systems

1. **Working memory:** Bounded current task context, active goals, recent observations, and interruption checkpoints. Persist essential resumable state; avoid indiscriminate transcript accumulation.
2. **Episodic memory:** Timestamped interactions, tool outcomes, discoveries, decisions, and autonomous experiences, with actor/source attribution.
3. **Semantic memory:** Facts, concepts, entities, relationships, evidence, and uncertainty, including temporal validity and supersession.
4. **Autobiographical memory:** Clara's durable persona continuity, interest trajectories, projects, decisions, and interactions. Separate immutable persona foundations from revisable learned interpretations.
5. **Reflective/project memory:** Derived summaries, hypotheses, lessons, unresolved questions, and artifact references. Clearly distinguish inference from verified observation.

## C. Memory record contract

Each durable memory must carry a stable ID, type, content or reference, creator/actor, source provenance, creation/observation time, optional validity interval, confidence/uncertainty, verification status, privacy/access classification, revision lineage, embedding version, and links to relevant projects or events. Use append-only audit history for changes while supporting user-requested correction and deletion, including index cleanup and defined backup-retention behavior.

Provide atomic writes and idempotency keys for memory events emitted by the Bureau, Cognitive Supervisor, and Temporal Orchestrator. Enforce access policy before retrieval or writes. Protect against prompt injection and untrusted text being promoted to trusted instructions or autobiographical fact.

## D. Active memory participation

The Memory Engine must do more than passively answer searches. It should detect relevant prior work, contradictions, unfinished questions, and meaningful conceptual connections, then publish **bounded, provenance-linked candidate signals** to the Cognitive Supervisor. The supervisor decides whether to schedule reflection, retrieval, or curiosity work. Memory signals must not bypass safety policy, silently rewrite Clara's goals, or trigger unbounded recursive inference.

Implement bounded consolidation, deduplication, relevance/recency scoring, evidence-weighted contradiction handling, and explicit forgetting/retention policies. Preserve original source records when creating summaries unless an authorized retention policy requires removal. Make user inspection, correction, export, and deletion available through the eventual interface and typed APIs.

## E. Dedicated Memory Benchmark Suite

Run reproducible unit, property, integration, recovery, and real-model end-to-end tests covering:

- Exact, semantic, episodic, temporal, autobiographical, and project-linked recall.
- Retrieval precision/recall and ranking quality against a labeled evaluation corpus; report the corpus construction and limitations.
- Contradictory claims, stale facts, uncertainty, source attribution, and superseded knowledge.
- Memory correction/deletion propagation through SQLite, graph relationships, vector indexes, summaries, and caches.
- Crash during write, corrupted index, interrupted migration, concurrent updates, backup/restore, and restart continuity.
- Embedding model replacement, vector reindexing, model-independent identity persistence, and cross-session project resumption.
- Malicious retrieved documents, untrusted tool output, and unauthorized memory reads/writes.
- Active memory signals: useful cross-domain links versus noise, repeated triggers, and inference budget consumption.

Benchmark at 1,000 / 10,000 / 100,000 / 1,000,000 records where hardware permits. Measure p50/p95/p99 retrieval latency, sustained write/read throughput, indexing and reindexing speed, vector recall quality, graph traversal cost, consolidation duration, storage growth, RAM/VRAM use, and cold/warm start behavior. Track long-session drift and retrieval degradation during 24-hour, 72-hour, 7-day, and 30-day endurance runs. Report actual measurements only; mark unrun scales honestly.

**Regression gate:** Apply the master plan's regression thresholds to memory operations. Any material recall-quality regression, integrity failure, provenance loss, unauthorized access, or data loss blocks stage completion regardless of throughput improvements. Investigate slowdowns immediately; never weaken evaluation workloads to conceal them.

## F. Acceptance criteria

Stage 3 is not complete until all four core memory classes are durable, queryable, provenance-aware, correctable, and demonstrably retained across process and inference-model restarts. Active memory signals must be implemented and verified by Stage 4; curiosity integration must be verified by Stage 7. Stage 14 must demonstrate long-duration continuity with actual recorded events. Do not claim human-like remembering or emergent cognition on the basis of a passing retrieval benchmark alone.

**Antigravity instruction:** Treat Amendment 002 as binding, update the architecture decision records, dependency graph, schemas, test plans, and benchmark gates, and continue execution without substituting mock implementations for working memory functionality.


---

# Amendment 003 — Dreadnought Mandatory Inference Engine

**Status: Binding architectural requirement.** This amendment supersedes any earlier suggestion to select llama.cpp, Candle, or another runtime as Clara OS's primary conversational/reasoning inference engine. Candle may still be evaluated for *embedding generation* only; it must not silently replace Dreadnought for Clara's generative inference.

## A. Engine identity and independence

- **Dreadnought is the sole required production inference engine for Clara OS's generative language-model workloads**, including Clara's conversations, continuous cognition, curiosity, project planning, and Bureau agents. Bureau agents should share Dreadnought through bounded request scheduling.
- Inspect the actual Dreadnought source at the user-authorized repository or local checkout, if available. Record its version/commit, licensing, architecture, native interfaces, model formats, GPU backends, draft/speculative-decoding support, and dependencies. **Do not assume support for any model or draft configuration without testing it.**
- Clara OS must remain a separate project. Do not modify or couple to Archive-AI's deployed runtime. If Dreadnought is currently bundled with another project, extract or package it as an independently versioned dependency only when licensing and integration permit; otherwise propose a clean Rust-native adapter and obtain any necessary approval.
- The Clara OS application, orchestration, adapter, deployment, tests, and benchmarks must be Rust. Audit Dreadnought's build and runtime dependencies against the original no-Python requirement. If incompatible, port or replace the incompatible portions with tested Rust equivalents; **do not claim compliance while retaining a hidden Python dependency**. Native compiled dependencies are allowed under the original policy.

## B. Required Dreadnought integration

Provide a real Rust integration supporting model discovery, configuration, load/unload, streaming tokens, request cancellation, bounded concurrency, token accounting, context-length enforcement, error propagation, health checks, restart recovery, and accurate RAM/VRAM telemetry. Support draft/speculative decoding only when Dreadnought and the actual selected models demonstrably support it.

The supervisor owns inference priorities and resource budgets. The Bureau must not spawn uncontrolled engine instances or bypass the queue. Persist requests and task checkpoints without pretending that in-flight GPU execution can always resume at an exact token.

## C. Stage 2 acceptance and performance gates

- Build and run Dreadnought from a clean, location-agnostic Clara OS checkout.
- Execute real inference through the Rust integration, including conversation, a cognitive cycle, and at least one delegated Bureau task when that subsystem becomes available.
- Test model load/unload, stream ordering, cancellations, context limits, timeouts, error handling, model failures, OOM, restart, repeated cycles, and GPU memory reclamation.
- Benchmark real Dreadnought TTFT, prompt-processing tok/s, decode tok/s, p50/p95 latency, cold/warm model loads, sustained concurrency, memory consumption, and speculative-decoding speedup or slowdown **if actually supported**. Use reproducible prompts, measured token counts, fixed model settings, warmups and repeated runs.
- Establish Dreadnought-specific performance baselines and enforce the master plan's immediate regression-investigation thresholds throughout all subsequent stages. No silent fallback to a different engine to conceal a failure or slowdown.

**Stage 2 cannot be marked complete unless Dreadnought is demonstrably working as the actual inference engine.** If integration is blocked, report the exact blocker, tests run, and corrective options; do not substitute another runtime and claim completion.

**Antigravity instruction:** Update all architecture diagrams, dependency decisions, build scripts, configuration defaults, integration tests, release documentation, and benchmark suites to name **Dreadnought** as the mandatory inference engine. Preserve Amendments 001 and 002 and all other existing requirements.
