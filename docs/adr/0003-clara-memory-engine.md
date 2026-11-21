# ADR 0003: Clara Memory Engine Storage, Graph & Vector Stack

- **Status:** Accepted (Binding per Amendment 002)
- **Context:** Clara OS requires durable, provenance-aware, correctable memory across working, episodic, semantic, autobiographical, and reflective/project subsystems.
- **Decision:**
  - **Source of Truth:** SQLite via `rusqlite` in WAL mode with foreign keys, migrations, and integrity checks.
  - **Graph Computation:** `petgraph` for in-memory relationship traversal backed by durable SQLite node/edge tables.
  - **Vector Retrieval:** USearch (subject to Stage 3 Rust API/license/persistence verification) with rebuildable mapping from vector IDs to SQLite record IDs.
  - **Embeddings:** Candle (or verified native Rust backend) for local embedding generation only, with versioned vectors and tested reindex migrations.
- **Consequences:** Memory remains model-independent; vector indexes are never treated as authoritative storage.
