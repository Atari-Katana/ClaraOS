//! Library folder autochecker (`~/claraos/library`).
//!
//! Scans for new or updated document files, checks whether their content is
//! already stored in `MemoryEngine`, ingests novel content into memory, and
//! produces a structured report when new documents are committed.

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
const MAX_LIBRARY_FILE_BYTES: u64 = 16 * 1024 * 1024;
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
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;",
        )?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS library_ingested_files (
                file_path TEXT PRIMARY KEY,
                content_hash TEXT NOT NULL,
                normalized_hash TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                ingested_at TEXT NOT NULL
            );",
        )?;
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

        for path in files {
            self.process_file(memory, path, now, &mut report)?;
        }

        Ok(report)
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
        let path_key = path.display().to_string();

        let Some(bytes) = read_bounded_file(&path, &rel, report) else {
            return Ok(());
        };
        let content_hash = sha256_hex(&bytes);

        let prev_hash: Option<String> = {
            let conn = self
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            conn.query_row(
                "SELECT content_hash FROM library_ingested_files WHERE file_path = ?1",
                params![path_key],
                |r| r.get(0),
            )
            .optional()?
        };

        if prev_hash.as_deref() == Some(content_hash.as_str()) {
            report.skipped_unchanged += 1;
            return Ok(());
        }

        let Ok(text) = std::str::from_utf8(&bytes) else {
            report
                .errors
                .push(format!("{rel}: skipped non-UTF-8 document"));
            return Ok(());
        };
        let trimmed = text.trim();
        let subject_key = format!("library:{rel}");
        let is_update = prev_hash.is_some();

        if trimmed.is_empty() {
            if is_update {
                memory.supersede_by_subject_key(&subject_key, now)?;
            }
            self.record_file(&path_key, &content_hash, &sha256_hex(b""), 0, now)?;
            return Ok(());
        }

        let norm = normalize_text(trimmed);
        let norm_hash = sha256_hex(norm.as_bytes());

        // Check against existing information already stored in MemoryEngine.
        if !is_update && is_already_in_memory(memory, trimmed, now)? {
            self.record_file(&path_key, &content_hash, &norm_hash, 0, now)?;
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
            &chunks,
            is_update,
            now,
        )?;

        self.record_file(&path_key, &content_hash, &norm_hash, committed, now)?;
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
        chunks: &[String],
        is_update: bool,
        now: DateTime<Utc>,
    ) -> Result<usize> {
        let rel_hash = sha256_hex(rel.as_bytes());
        let batch_id = deterministic_batch_id(path, content_hash);
        let batch_prefix = format!("lib:{rel_hash}:{content_hash}:{batch_id}:");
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
                untrusted_source: false,
                observed_at: now,
                valid_from: Some(now),
                valid_until: None,
                confidence: 1.0,
                verification_status: VerificationStatus::Verified,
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
        file_path: &str,
        content_hash: &str,
        normalized_hash: &str,
        chunk_count: usize,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "INSERT INTO library_ingested_files (file_path, content_hash, normalized_hash, chunk_count, ingested_at)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(file_path) DO UPDATE SET
                content_hash = excluded.content_hash,
                normalized_hash = excluded.normalized_hash,
                chunk_count = excluded.chunk_count,
                ingested_at = excluded.ingested_at",
            params![
                file_path,
                content_hash,
                normalized_hash,
                i64::try_from(chunk_count).unwrap_or(i64::MAX),
                now.to_rfc3339()
            ],
        )?;
        Ok(())
    }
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
    let mut chunks = Vec::new();
    let mut current = String::new();

    for para in text.split("\n\n") {
        let p = para.trim();
        if p.is_empty() {
            continue;
        }
        if !current.is_empty() && current.len() + p.len() + 2 > max_chars {
            chunks.push(current.clone());
            current.clear();
        }
        if p.len() > max_chars {
            if !current.is_empty() {
                chunks.push(current.clone());
                current.clear();
            }
            let mut buf = String::new();
            for word in p.split_whitespace() {
                if !buf.is_empty() && buf.len() + word.len() + 1 > max_chars {
                    chunks.push(buf.clone());
                    buf.clear();
                }
                if !buf.is_empty() {
                    buf.push(' ');
                }
                buf.push_str(word);
            }
            if !buf.is_empty() {
                chunks.push(buf);
            }
        } else {
            if !current.is_empty() {
                current.push_str("\n\n");
            }
            current.push_str(p);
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

fn deterministic_batch_id(path: &Path, content_hash: &str) -> RecordId {
    let canonical_path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut hasher = Sha256::new();
    hasher.update(canonical_path.to_string_lossy().as_bytes());
    hasher.update(b"\0");
    hasher.update(content_hash.as_bytes());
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
}
