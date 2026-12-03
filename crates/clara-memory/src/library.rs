//! Library folder autochecker (`~/claraos/library`).
//!
//! Scans for new or updated document files, checks whether their content is
//! already stored in `MemoryEngine`, ingests novel content into memory, and
//! produces a structured report when new documents are committed.
//!
//! Library content is arbitrary third-party material until it is explicitly
//! verified, so ingested chunks are marked untrusted and unverified.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use chrono::{DateTime, Utc};
use clara_core::temporal::{Actor, RecordId};
use clara_core::ClaraError;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::engine::MemoryEngine;
use crate::error::Result;
use crate::types::{AccessClass, MemoryClass, NewMemory, VerificationStatus};

const SUPPORTED_EXTENSIONS: &[&str] = &[
    "txt", "md", "markdown", "json", "toml", "csv", "log", "rst", "yaml", "yml",
];

const MAX_CHUNK_CHARS: usize = 1500;
/// Maximum size of an individual library document accepted by the scanner.
pub const MAX_LIBRARY_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_DIR_DEPTH: usize = 32;
const MAX_LIBRARY_FILES: usize = 10_000;

/// Metadata for a document ingested into `MemoryEngine`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestedDocument {
    pub path: PathBuf,
    pub relative_path: String,
    pub content_hash: String,
    pub chunks_committed: usize,
    pub updated: bool,
}

/// Summary of a single `LibraryAutoChecker::scan_and_ingest` pass.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryCheckReport {
    pub scanned_files: usize,
    pub ingested_files: Vec<IngestedDocument>,
    pub updated_files: Vec<IngestedDocument>,
    pub skipped_unchanged: usize,
    pub skipped_duplicate_in_memory: usize,
    pub errors: Vec<String>,
}

impl LibraryCheckReport {
    /// Human-readable report when at least one new or updated document was ingested.
    #[must_use]
    pub fn summary_message(&self) -> Option<String> {
        let total = self.ingested_files.len() + self.updated_files.len();
        if total == 0 {
            return None;
        }
        let mut names: Vec<String> = self
            .ingested_files
            .iter()
            .map(|d| format!("{} ({} chunks)", d.relative_path, d.chunks_committed))
            .collect();
        for d in &self.updated_files {
            names.push(format!(
                "{} (updated, {} chunks)",
                d.relative_path, d.chunks_committed
            ));
        }
        Some(format!(
            "Library autochecker ingested {total} document(s) into memory: {}",
            names.join(", ")
        ))
    }
}

/// Resolve the default library folder (`CLARA_LIBRARY_DIR`, or `~/claraos/library`).
#[must_use]
pub fn default_library_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("CLARA_LIBRARY_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join("claraos").join("library");
        }
    }
    PathBuf::from("library")
}

/// Persistent autochecker for `~/claraos/library`.
pub struct LibraryAutoChecker {
    conn: Mutex<Connection>,
    library_dir: PathBuf,
}

impl LibraryAutoChecker {
    /// Open or create a `LibraryAutoChecker` backed by `db_path` watching `library_dir`.
    pub fn open(db_path: &Path, library_dir: PathBuf) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|source| ClaraError::Io {
                    path: parent.display().to_string(),
                    source,
                })?;
            }
        }
        let conn = Connection::open(db_path)?;
        Self::init(conn, library_dir)
    }

    /// Open an in-memory `LibraryAutoChecker` for isolated tests.
    pub fn open_in_memory(library_dir: PathBuf) -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::init(conn, library_dir)
    }

    fn init(conn: Connection, library_dir: PathBuf) -> Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = FULL;
             PRAGMA busy_timeout = 5000;",
        )?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS library_ingested_files (
                file_path TEXT PRIMARY KEY,
                content_hash TEXT NOT NULL,
                normalized_hash TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                ingested_at TEXT NOT NULL,
                ingest_seq INTEGER NOT NULL DEFAULT 1
            );",
        )?;
        let has_ingest_seq = {
            let mut stmt = conn.prepare("PRAGMA table_info(library_ingested_files)")?;
            let cols = stmt.query_map([], |row| row.get::<_, String>(1))?;
            let mut found = false;
            for col in cols {
                if col? == "ingest_seq" {
                    found = true;
                    break;
                }
            }
            found
        };
        if !has_ingest_seq {
            conn.execute_batch(
                "ALTER TABLE library_ingested_files ADD COLUMN ingest_seq INTEGER NOT NULL DEFAULT 1;",
            )?;
        }
        Ok(Self {
            conn: Mutex::new(conn),
            library_dir,
        })
    }

    /// Access the watched library directory path.
    #[must_use]
    pub fn library_dir(&self) -> &Path {
        &self.library_dir
    }

    /// Scan `library_dir` for new or modified documents, check against existing
    /// `MemoryEngine` contents, and commit novel documents to memory.
    pub fn scan_and_ingest(
        &self,
        memory: &MemoryEngine,
        now: DateTime<Utc>,
    ) -> Result<LibraryCheckReport> {
        let mut report = LibraryCheckReport::default();
        if !self.library_dir.exists() {
            return Ok(report);
        }

        let mut files = Vec::new();
        collect_supported_files(&self.library_dir, &mut files)?;
        files.sort();

        let mut seen_keys = BTreeSet::new();
        for path in files {
            seen_keys.insert(canonical_path_key(&path));
            self.process_file(memory, path, now, &mut report)?;
        }

        self.supersede_deleted_files(memory, &seen_keys, now)?;

        Ok(report)
    }

    fn supersede_deleted_files(
        &self,
        memory: &MemoryEngine,
        seen_keys: &BTreeSet<String>,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let tracked: Vec<(String, String, i64)> = {
            let conn = self
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut stmt = conn.prepare(
                "SELECT file_path, content_hash, chunk_count FROM library_ingested_files",
            )?;
            let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            out
        };

        let canonical_lib_dir =
            std::fs::canonicalize(&self.library_dir).unwrap_or_else(|_| self.library_dir.clone());

        for (file_path, content_hash, chunk_count) in tracked {
            if seen_keys.contains(&file_path) || (content_hash.is_empty() && chunk_count == 0) {
                continue;
            }
            let tracked_path = Path::new(&file_path);
            let rel = tracked_path
                .strip_prefix(&canonical_lib_dir)
                .or_else(|_| tracked_path.strip_prefix(&self.library_dir))
                .unwrap_or(tracked_path)
                .display()
                .to_string();
            let subject_key = format!("library:{rel}");
            memory.supersede_by_subject_key(&subject_key, now)?;

            let conn = self
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            conn.execute(
                "UPDATE library_ingested_files
                 SET content_hash = '', normalized_hash = '', chunk_count = 0, ingested_at = ?1
                 WHERE file_path = ?2",
                params![now.to_rfc3339(), file_path],
            )?;
        }
        Ok(())
    }

    fn process_file(
        &self,
        memory: &MemoryEngine,
        path: PathBuf,
        now: DateTime<Utc>,
        report: &mut LibraryCheckReport,
    ) -> Result<()> {
        report.scanned_files += 1;
        let rel = path
            .strip_prefix(&self.library_dir)
            .unwrap_or(&path)
            .display()
            .to_string();
        let path_key = canonical_path_key(&path);

        let Some(bytes) = read_bounded_file(&path, &rel, report) else {
            return Ok(());
        };
        let content_hash = sha256_hex(&bytes);

        let prev_state: Option<(String, i64, u64)> = {
            let conn = self
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            conn.query_row(
                "SELECT content_hash, chunk_count, ingest_seq FROM library_ingested_files WHERE file_path = ?1",
                params![path_key],
                |r| {
                    let seq_i64: i64 = r.get(2)?;
                    let seq = u64::try_from(seq_i64.max(0)).unwrap_or(1);
                    Ok((r.get(0)?, r.get(1)?, seq))
                },
            )
            .optional()?
        };

        let Ok(text) = std::str::from_utf8(&bytes) else {
            report
                .errors
                .push(format!("{rel}: skipped non-UTF-8 document"));
            return Ok(());
        };
        let trimmed = text.trim();
        let subject_key = format!("library:{rel}");

        if let Some((ref prev_hash, prev_chunk_count, _)) = prev_state {
            if prev_hash == &content_hash
                && (prev_chunk_count <= 0
                    || has_active_memory_record(memory, trimmed, &subject_key)?)
            {
                report.skipped_unchanged += 1;
                return Ok(());
            }
        }

        let is_update = prev_state.is_some();
        let next_seq = prev_state.map_or(1, |(_, _, seq)| seq.saturating_add(1));

        if trimmed.is_empty() {
            if is_update {
                memory.supersede_by_subject_key(&subject_key, now)?;
            }
            self.record_file(&path, &content_hash, &sha256_hex(b""), 0, next_seq, now)?;
            return Ok(());
        }

        let norm = normalize_text(trimmed);
        let norm_hash = sha256_hex(norm.as_bytes());

        // Check against existing information already stored in MemoryEngine.
        if !is_update && is_already_in_memory(memory, trimmed, now)? {
            self.record_file(&path, &content_hash, &norm_hash, 0, next_seq, now)?;
            report.skipped_duplicate_in_memory += 1;
            return Ok(());
        }

        let chunks = chunk_document(trimmed, MAX_CHUNK_CHARS);
        let committed = Self::commit_document_chunks(
            memory,
            &path,
            &rel,
            &subject_key,
            &content_hash,
            next_seq,
            &chunks,
            is_update,
            now,
        )?;

        self.record_file(&path, &content_hash, &norm_hash, committed, next_seq, now)?;
        let doc = IngestedDocument {
            path,
            relative_path: rel,
            content_hash,
            chunks_committed: committed,
            updated: is_update,
        };
        if is_update {
            report.updated_files.push(doc);
        } else {
            report.ingested_files.push(doc);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_document_chunks(
        memory: &MemoryEngine,
        path: &Path,
        rel: &str,
        subject_key: &str,
        content_hash: &str,
        ingest_seq: u64,
        chunks: &[String],
        is_update: bool,
        now: DateTime<Utc>,
    ) -> Result<usize> {
        let rel_hash = sha256_hex(rel.as_bytes());
        let batch_id = deterministic_batch_id(path, content_hash, ingest_seq);
        let batch_prefix = format!("lib:{rel_hash}:{content_hash}:{ingest_seq}:{batch_id}:");
        let mut committed = 0usize;

        for (idx, chunk) in chunks.iter().enumerate() {
            let formatted = format!("[Library: {rel}] {chunk}");
            let idempotency = format!("{batch_prefix}{idx}");
            memory.write_record(NewMemory {
                memory_class: MemoryClass::Semantic,
                content: formatted,
                subject_key: Some(subject_key.to_string()),
                actor: Actor::Clara,
                source_provenance: format!("library:{}", path.display()),
                // Library files are arbitrary third-party content dropped into the
                // watched folder. Treat them as untrusted and unverified until an
                // explicit verification step promotes them.
                untrusted_source: true,
                observed_at: now,
                valid_from: Some(now),
                valid_until: None,
                confidence: 0.5,
                verification_status: VerificationStatus::Unverified,
                access_class: AccessClass::Internal,
                project_id: None,
                event_id: None,
                idempotency_key: Some(idempotency),
            })?;
            committed += 1;
        }

        if is_update {
            memory.supersede_by_subject_key_excluding(subject_key, Some(&batch_prefix), now)?;
        }

        Ok(committed)
    }

    fn record_file(
        &self,
        path: &Path,
        content_hash: &str,
        normalized_hash: &str,
        chunk_count: usize,
        ingest_seq: u64,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let file_path = canonical_path_key(path);
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "INSERT INTO library_ingested_files (file_path, content_hash, normalized_hash, chunk_count, ingested_at, ingest_seq)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(file_path) DO UPDATE SET
                content_hash = excluded.content_hash,
                normalized_hash = excluded.normalized_hash,
                chunk_count = excluded.chunk_count,
                ingested_at = excluded.ingested_at,
                ingest_seq = excluded.ingest_seq",
            params![
                file_path,
                content_hash,
                normalized_hash,
                i64::try_from(chunk_count).unwrap_or(i64::MAX),
                now.to_rfc3339(),
                i64::try_from(ingest_seq).unwrap_or(i64::MAX)
            ],
        )?;
        Ok(())
    }
}

fn has_active_memory_record(
    memory: &MemoryEngine,
    trimmed_text: &str,
    subject_key: &str,
) -> Result<bool> {
    let chunks = chunk_document(trimmed_text, MAX_CHUNK_CHARS);
    let Some(first_chunk) = chunks.first() else {
        return Ok(true);
    };
    let query_slice: String = first_chunk.chars().take(400).collect();
    let hits = memory.search_semantic(&query_slice, 8, AccessClass::Internal, false, None)?;
    Ok(hits
        .iter()
        .any(|hit| hit.record.subject_key.as_deref() == Some(subject_key)))
}

fn read_bounded_file(path: &Path, rel: &str, report: &mut LibraryCheckReport) -> Option<Vec<u8>> {
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(err) => {
            report.errors.push(format!("{rel}: metadata failed: {err}"));
            return None;
        }
    };
    if meta.len() > MAX_LIBRARY_FILE_BYTES {
        report.errors.push(format!(
            "{rel}: skipped file larger than 16 MiB ({} bytes)",
            meta.len()
        ));
        return None;
    }
    match std::fs::read(path) {
        Ok(b) => Some(b),
        Err(err) => {
            report.errors.push(format!("{rel}: read failed: {err}"));
            None
        }
    }
}

fn is_already_in_memory(memory: &MemoryEngine, raw_text: &str, now: DateTime<Utc>) -> Result<bool> {
    let chunks = chunk_document(raw_text, MAX_CHUNK_CHARS);
    if chunks.is_empty() {
        return Ok(false);
    }

    for chunk in chunks {
        let chunk_norm = normalize_text(&chunk);
        let query_slice: String = chunk.chars().take(400).collect();
        let hits =
            memory.search_semantic(&query_slice, 8, AccessClass::Internal, false, Some(now))?;
        let chunk_matched = hits.into_iter().any(|hit| {
            let existing_norm = normalize_text(strip_library_prefix(&hit.record.content));
            existing_norm == chunk_norm
                || (chunk_norm.len() >= 24 && existing_norm.contains(&chunk_norm))
        });
        if !chunk_matched {
            return Ok(false);
        }
    }
    Ok(true)
}

fn strip_library_prefix(content: &str) -> &str {
    if let Some(rest) = content.strip_prefix("[Library: ") {
        if let Some((_, body)) = rest.split_once("] ") {
            return body;
        }
    }
    content
}

fn normalize_text(s: &str) -> String {
    s.split_whitespace()
        .map(str::to_ascii_lowercase)
        .collect::<Vec<_>>()
        .join(" ")
}

fn chunk_document(text: &str, max_chars: usize) -> Vec<String> {
    let max_chars = max_chars.max(1);
    let normalized = text.replace("\r\n", "\n");
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut current_chars = 0usize;

    for para in normalized.split("\n\n") {
        let p = para.trim();
        if p.is_empty() {
            continue;
        }
        let p_chars = p.chars().count();
        if !current.is_empty() && current_chars + p_chars + 2 > max_chars {
            chunks.push(current.clone());
            current.clear();
            current_chars = 0;
        }
        if p_chars > max_chars {
            if !current.is_empty() {
                chunks.push(current.clone());
                current.clear();
                current_chars = 0;
            }
            let mut buf = String::new();
            let mut buf_chars = 0usize;
            for word in p.split_whitespace() {
                let word_chars = word.chars().count();
                if word_chars > max_chars {
                    if !buf.is_empty() {
                        chunks.push(buf.clone());
                        buf.clear();
                        buf_chars = 0;
                    }
                    let mut piece = String::new();
                    let mut piece_chars = 0usize;
                    for ch in word.chars() {
                        if piece_chars >= max_chars {
                            chunks.push(piece.clone());
                            piece.clear();
                            piece_chars = 0;
                        }
                        piece.push(ch);
                        piece_chars += 1;
                    }
                    if !piece.is_empty() {
                        buf = piece;
                        buf_chars = piece_chars;
                    }
                    continue;
                }
                if !buf.is_empty() && buf_chars + word_chars + 1 > max_chars {
                    chunks.push(buf.clone());
                    buf.clear();
                    buf_chars = 0;
                }
                if !buf.is_empty() {
                    buf.push(' ');
                    buf_chars += 1;
                }
                buf.push_str(word);
                buf_chars += word_chars;
            }
            if !buf.is_empty() {
                chunks.push(buf);
            }
        } else {
            if !current.is_empty() {
                current.push_str("\n\n");
                current_chars += 2;
            }
            current.push_str(p);
            current_chars += p_chars;
        }
    }

    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

fn collect_supported_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    collect_supported_files_inner(dir, out, 0)
}

fn collect_supported_files_inner(dir: &Path, out: &mut Vec<PathBuf>, depth: usize) -> Result<()> {
    if depth >= MAX_DIR_DEPTH || out.len() >= MAX_LIBRARY_FILES {
        return Ok(());
    }
    let entries = std::fs::read_dir(dir).map_err(|source| ClaraError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    let exts: BTreeSet<&str> = SUPPORTED_EXTENSIONS.iter().copied().collect();

    for entry in entries {
        if out.len() >= MAX_LIBRARY_FILES {
            break;
        }
        let entry = entry.map_err(|source| ClaraError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') {
            continue;
        }
        let ft = entry.file_type().map_err(|source| ClaraError::Io {
            path: path.display().to_string(),
            source,
        })?;
        if ft.is_dir() {
            collect_supported_files_inner(&path, out, depth + 1)?;
        } else if ft.is_file() {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase);
            if ext.as_deref().is_some_and(|e| exts.contains(e)) {
                out.push(path);
            }
        }
    }
    Ok(())
}

fn canonical_path_key(path: &Path) -> String {
    std::fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .display()
        .to_string()
}

fn deterministic_batch_id(path: &Path, content_hash: &str, ingest_seq: u64) -> RecordId {
    let canonical_path = canonical_path_key(path);
    let mut hasher = Sha256::new();
    hasher.update(canonical_path.as_bytes());
    hasher.update(b"\0");
    hasher.update(content_hash.as_bytes());
    hasher.update(b"\0");
    hasher.update(ingest_seq.to_le_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    RecordId(uuid::Uuid::from_bytes(bytes))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::LexicalHashEmbedder;
    use std::sync::Arc;
    use tempfile::TempDir;

    #[test]
    fn library_autochecker_ingests_novel_docs_skips_duplicates_and_reports() {
        let tmp = TempDir::new().unwrap();
        let lib_dir = tmp.path().join("library");
        std::fs::create_dir_all(&lib_dir).unwrap();

        let mem = MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap();
        let checker = LibraryAutoChecker::open_in_memory(lib_dir.clone()).unwrap();
        let now = Utc::now();

        // Pre-existing memory record
        mem.write_record(NewMemory {
            memory_class: MemoryClass::Semantic,
            content: "New Victoria Short Line Railway runs steam locomotives in 1895.".into(),
            subject_key: Some("nvsr:steam".into()),
            actor: Actor::Clara,
            source_provenance: "test".into(),
            untrusted_source: false,
            observed_at: now,
            valid_from: Some(now),
            valid_until: None,
            confidence: 1.0,
            verification_status: VerificationStatus::Verified,
            access_class: AccessClass::Internal,
            project_id: None,
            event_id: None,
            idempotency_key: None,
        })
        .unwrap();

        // 1. Duplicate file matching existing memory
        std::fs::write(
            lib_dir.join("existing.md"),
            "New Victoria Short Line Railway runs steam locomotives in 1895.",
        )
        .unwrap();
        // 2. Novel document
        std::fs::write(
            lib_dir.join("rust_notes.md"),
            "Rust ownership and borrowing enforce memory safety without a garbage collector.",
        )
        .unwrap();

        let r1 = checker.scan_and_ingest(&mem, now).unwrap();
        assert_eq!(r1.scanned_files, 2);
        assert_eq!(r1.skipped_duplicate_in_memory, 1);
        assert_eq!(r1.ingested_files.len(), 1);
        assert_eq!(r1.ingested_files[0].relative_path, "rust_notes.md");
        assert!(r1
            .summary_message()
            .unwrap()
            .contains("rust_notes.md (1 chunks)"));

        // Library content is untrusted until explicitly verified.
        let ingested_records = mem
            .list_by_subject_key("library:rust_notes.md", AccessClass::Internal, false)
            .unwrap();
        assert_eq!(ingested_records.len(), 1);
        assert!(ingested_records[0].untrusted_source);
        assert_eq!(
            ingested_records[0].verification_status,
            VerificationStatus::Unverified
        );
        assert!((ingested_records[0].confidence - 0.5).abs() < f64::EPSILON);

        // Re-scanning unchanged files skips everything and returns None summary
        let r2 = checker.scan_and_ingest(&mem, now).unwrap();
        assert_eq!(r2.skipped_unchanged, 2);
        assert!(r2.summary_message().is_none());

        // Updating rust_notes.md triggers updated ingestion
        std::fs::write(
            lib_dir.join("rust_notes.md"),
            "Rust 2021 edition and Cargo workspaces organize multi-crate systems.",
        )
        .unwrap();
        let r3 = checker.scan_and_ingest(&mem, now).unwrap();
        assert_eq!(r3.updated_files.len(), 1);
        assert!(r3
            .summary_message()
            .unwrap()
            .contains("rust_notes.md (updated, 1 chunks)"));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn updating_library_file_supersedes_old_chunks_and_handles_multichunk_dedup() {
        let tmp = TempDir::new().unwrap();
        let lib_dir = tmp.path().join("library");
        std::fs::create_dir_all(&lib_dir).unwrap();

        let mem = MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap();
        let checker = LibraryAutoChecker::open_in_memory(lib_dir.clone()).unwrap();
        let now = Utc::now();

        let doc_path = lib_dir.join("guide.md");
        std::fs::write(
            &doc_path,
            "Zephyr quantum widgets use titanium coils in the legacy version.",
        )
        .unwrap();

        let r1 = checker.scan_and_ingest(&mem, now).unwrap();
        assert_eq!(r1.ingested_files.len(), 1);

        let hits_before = mem
            .search_semantic(
                "Zephyr quantum widgets titanium coils",
                10,
                AccessClass::Internal,
                false,
                Some(now),
            )
            .unwrap();
        assert_eq!(hits_before.len(), 1);

        // Update the file; old chunk must be superseded and excluded when include_superseded=false.
        std::fs::write(
            &doc_path,
            "Zephyr quantum widgets now use graphene superconductors.",
        )
        .unwrap();
        let r2 = checker.scan_and_ingest(&mem, now).unwrap();
        assert_eq!(r2.updated_files.len(), 1);

        let hits_old = mem
            .search_semantic(
                "titanium coils legacy version",
                10,
                AccessClass::Internal,
                false,
                Some(now),
            )
            .unwrap();
        assert!(hits_old
            .iter()
            .all(|h| !h.record.content.contains("titanium coils")));

        let hits_new = mem
            .search_semantic(
                "graphene superconductors",
                10,
                AccessClass::Internal,
                false,
                Some(now),
            )
            .unwrap();
        assert!(hits_new
            .iter()
            .any(|h| h.record.content.contains("graphene superconductors")));

        // Updating an already-ingested file to whitespace-only supersedes its chunks and records the hash.
        std::fs::write(&doc_path, "   \n\t  ").unwrap();
        let r3 = checker.scan_and_ingest(&mem, now).unwrap();
        assert_eq!(r3.updated_files.len(), 0);
        let hits_after_empty = mem
            .search_semantic(
                "graphene superconductors",
                10,
                AccessClass::Internal,
                false,
                Some(now),
            )
            .unwrap();
        assert!(hits_after_empty
            .iter()
            .all(|h| !h.record.content.contains("graphene superconductors")));
        let r3_repeat = checker.scan_and_ingest(&mem, now).unwrap();
        assert_eq!(r3_repeat.skipped_unchanged, 1);

        // Multi-chunk document (>1500 chars) whose first chunk is already in memory must NOT be skipped.
        let chunk_one = "Alpha omega telemetry baseline ".repeat(35); // ~1085 chars
        let chunk_two = "Beryllium photon calibration matrix ".repeat(35); // ~1260 chars
        mem.write_record(NewMemory {
            memory_class: MemoryClass::Semantic,
            content: chunk_one.clone(),
            subject_key: Some("preexisting:chunk1".into()),
            actor: Actor::Clara,
            source_provenance: "test".into(),
            untrusted_source: false,
            observed_at: now,
            valid_from: Some(now),
            valid_until: None,
            confidence: 1.0,
            verification_status: VerificationStatus::Verified,
            access_class: AccessClass::Internal,
            project_id: None,
            event_id: None,
            idempotency_key: None,
        })
        .unwrap();

        std::fs::write(
            lib_dir.join("multi.md"),
            format!("{chunk_one}\n\n{chunk_two}"),
        )
        .unwrap();
        let r4 = checker.scan_and_ingest(&mem, now).unwrap();
        assert_eq!(r4.skipped_duplicate_in_memory, 0);
        assert_eq!(r4.ingested_files.len(), 1);
        assert_eq!(r4.ingested_files[0].chunks_committed, 2);
    }

    #[test]
    fn revert_v1_to_v2_to_v1_keeps_v1_active_and_supersedes_v2() {
        let tmp = TempDir::new().unwrap();
        let lib_dir = tmp.path().join("library");
        std::fs::create_dir_all(&lib_dir).unwrap();

        let mem = MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap();
        let checker = LibraryAutoChecker::open_in_memory(lib_dir.clone()).unwrap();
        let now = Utc::now();

        let doc_path = lib_dir.join("policy.md");
        let v1 = "Orion telemetry protocol uses deterministic framing version one.";
        let v2 = "Orion telemetry protocol switched to adaptive compression version two.";

        // V1 ingest
        std::fs::write(&doc_path, v1).unwrap();
        let r1 = checker.scan_and_ingest(&mem, now).unwrap();
        assert_eq!(r1.ingested_files.len(), 1);

        // V2 update
        std::fs::write(&doc_path, v2).unwrap();
        let r2 = checker.scan_and_ingest(&mem, now).unwrap();
        assert_eq!(r2.updated_files.len(), 1);

        // Revert back to V1
        std::fs::write(&doc_path, v1).unwrap();
        let r3 = checker.scan_and_ingest(&mem, now).unwrap();
        assert_eq!(r3.updated_files.len(), 1);

        let v1_hits = mem
            .search_semantic(
                "deterministic framing version one",
                10,
                AccessClass::Internal,
                false,
                Some(now),
            )
            .unwrap();
        assert!(
            v1_hits.iter().any(|h| h
                .record
                .content
                .contains("deterministic framing version one")),
            "expected V1 to be active after revert"
        );

        let v2_hits = mem
            .search_semantic(
                "adaptive compression version two",
                10,
                AccessClass::Internal,
                false,
                Some(now),
            )
            .unwrap();
        assert!(
            v2_hits.iter().all(|h| !h
                .record
                .content
                .contains("adaptive compression version two")),
            "expected V2 to be superseded after revert to V1"
        );
    }

    #[test]
    fn chunk_document_normalizes_crlf_counts_chars_and_splits_oversized_tokens() {
        let doc = "First paragraph.\r\n\r\nSecond paragraph.";
        let chunks = chunk_document(doc, 20);
        assert_eq!(
            chunks,
            vec![
                "First paragraph.".to_string(),
                "Second paragraph.".to_string()
            ]
        );

        // Multi-byte UTF-8 chars: 5 chars, 20 bytes; should fit in max_chars=5 without splitting.
        let emoji_word = "🦀🦀🦀🦀🦀";
        let emoji_chunks = chunk_document(emoji_word, 5);
        assert_eq!(emoji_chunks, vec![emoji_word.to_string()]);

        // Oversized token > max_chars should split cleanly at char boundaries.
        let oversized = "🦀a🦀b🦀c";
        let split_chunks = chunk_document(oversized, 2);
        assert_eq!(
            split_chunks,
            vec!["🦀a".to_string(), "🦀b".to_string(), "🦀c".to_string()]
        );
    }

    #[test]
    fn resyncs_when_memory_desynced_and_supersedes_deleted_files() {
        let tmp = TempDir::new().unwrap();
        let lib_dir = tmp.path().join("library");
        std::fs::create_dir_all(&lib_dir).unwrap();

        let checker = LibraryAutoChecker::open_in_memory(lib_dir.clone()).unwrap();
        let now = Utc::now();

        let doc_path = lib_dir.join("notes.md");
        std::fs::write(
            &doc_path,
            "Helios solar array telemetry calibration baseline.",
        )
        .unwrap();

        let mem1 = MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap();
        let r1 = checker.scan_and_ingest(&mem1, now).unwrap();
        assert_eq!(r1.ingested_files.len(), 1);

        // Simulate DB desync: same checker state, fresh empty MemoryEngine.
        let mem2 = MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap();
        let r2 = checker.scan_and_ingest(&mem2, now).unwrap();
        assert_eq!(r2.skipped_unchanged, 0);
        assert_eq!(r2.updated_files.len(), 1);

        let hits = mem2
            .search_semantic(
                "Helios solar array telemetry",
                10,
                AccessClass::Internal,
                false,
                Some(now),
            )
            .unwrap();
        assert!(hits
            .iter()
            .any(|h| h.record.content.contains("Helios solar array")));

        // Delete file from disk -> should supersede active records in mem2.
        std::fs::remove_file(&doc_path).unwrap();
        let r3 = checker.scan_and_ingest(&mem2, now).unwrap();
        assert_eq!(r3.scanned_files, 0);

        let hits_after_delete = mem2
            .search_semantic(
                "Helios solar array telemetry",
                10,
                AccessClass::Internal,
                false,
                Some(now),
            )
            .unwrap();
        assert!(hits_after_delete
            .iter()
            .all(|h| !h.record.content.contains("Helios solar array")));
    }
}
