# ADR 0004: Early Unified Temporal Orchestrator (UTO) Primitives

- **Status:** Accepted
- **Context:** TODOs, Calendar events, and Daily Routines must share one authoritative scheduling model ("link, do not duplicate") with optimistic concurrency, actor permissions, and append-only audit history.
- **Decision:** Define `RecordId` (UUIDv7), `Revision`, `Actor`, `Ownership`, `RecordStatus`, `RecordMeta`, `AuditEvent`, `Task`, `CalendarEvent`, `RoutineDefinition`, `RoutineOccurrence`, `Project`, `Dependency`, `Reminder`, and `ExecutionRecord` in `clara-core::temporal` in Stage 0. Enforce `Ownership::ProtectedUser` vs `Shared` / `ClaraOwned` at the type/policy boundary.
- **Consequences:** Stage 1 supervisor checkpoints, Stage 3 memory links, Stage 5 Bureau dispatch, and Stage 6 UTO storage all build on identical typed primitives.
