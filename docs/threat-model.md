# Clara OS Threat Model (Stage 0 Baseline)

## 1. Assets & Boundaries
- **Executive Identity & Memory:** Clara Pennington's persona principles, episodic/semantic/autobiographical records, and SQLite source-of-truth.
- **User Protected Commitments:** User-owned calendar appointments and protected schedule records (`Ownership::ProtectedUser`).
- **Host System & Archive-AI:** Local filesystem, network, credentials, and the feature-frozen Archive-AI installation.
- **Financial & External Resources:** Zero-spend invariant; no paid APIs, no purchases, no unauthorized external mutations.

## 2. Threat Categories & Technical Controls

| Threat | Technical Control | Stage Enforced |
|---|---|---|
| Accidental or unauthorized mutation of Archive-AI | Independent workspace, XDG paths, no Archive-AI DB/service access | Stage 0+ |
| Paid API usage or financial spend | `allow_paid_apis = false` validated in `ClaraConfig`; absent credentials; network deny-by-default | Stage 0, 9 |
| Prompt injection promoting untrusted text to instructions/facts | Provenance & verification status on all memory records; Bureau cannot mutate identity or protected schedule | Stage 3, 5 |
| Clara or Bureau agent overwriting user's protected calendar | `Ownership::ProtectedUser` enforced in `RecordMeta::check_mutation` / `can_mutate`; typed UTO APIs | Stage 0, 6 |
| Runaway inference / infinite self-prompt loops | Supervisor resource budgets, bounded cycles, `max_queued_requests`, emergency stop | Stage 1, 4 |
| Host filesystem/process escape by autonomous tools | Linux namespaces, Bubblewrap (`bwrap`), seccomp, cgroups v2, default-deny capability policy | Stage 9 |
| Hidden Python runtime/build dependency | CI `check-no-python` gate, pure-Rust Cargo workspace, audited native bindings only | Stage 0+ |
