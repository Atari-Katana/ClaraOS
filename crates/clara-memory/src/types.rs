//! Memory record contracts, classes, provenance, and active signals (Amendment 002).

use chrono::{DateTime, Utc};
use clara_core::temporal::{Actor, RecordId, Revision};
use serde::{Deserialize, Serialize};

/// Five interconnected memory classes per Amendment 002 Section B.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryClass {
    Working,
    Episodic,
    Semantic,
    Autobiographical,
    ReflectiveProject,
}

impl MemoryClass {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Working => "working",
            Self::Episodic => "episodic",
            Self::Semantic => "semantic",
            Self::Autobiographical => "autobiographical",
            Self::ReflectiveProject => "reflective_project",
        }
    }

    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "working" => Some(Self::Working),
            "episodic" => Some(Self::Episodic),
            "semantic" => Some(Self::Semantic),
            "autobiographical" => Some(Self::Autobiographical),
            "reflective_project" => Some(Self::ReflectiveProject),
            _ => None,
        }
    }
}

/// Verification status separating unverified speculation/untrusted input from verified fact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationStatus {
    Unverified,
    Verified,
    Disputed,
    Superseded,
    Retracted,
}

impl VerificationStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unverified => "unverified",
            Self::Verified => "verified",
            Self::Disputed => "disputed",
            Self::Superseded => "superseded",
            Self::Retracted => "retracted",
        }
    }

    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "unverified" => Some(Self::Unverified),
            "verified" => Some(Self::Verified),
            "disputed" => Some(Self::Disputed),
            "superseded" => Some(Self::Superseded),
            "retracted" => Some(Self::Retracted),
            _ => None,
        }
    }
}

/// Privacy and access classification enforced before reads/writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessClass {
    Public,
    Internal,
    PrivateUser,
    ImmutableFoundation,
}

impl AccessClass {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::Internal => "internal",
            Self::PrivateUser => "private_user",
            Self::ImmutableFoundation => "immutable_foundation",
        }
    }

    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "public" => Some(Self::Public),
            "internal" => Some(Self::Internal),
            "private_user" => Some(Self::PrivateUser),
            "immutable_foundation" => Some(Self::ImmutableFoundation),
            _ => None,
        }
    }
}

/// Durable memory record stored in `SQLite` (authoritative source of truth).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub id: RecordId,
    pub memory_class: MemoryClass,
    pub content: String,
    pub subject_key: Option<String>,
    pub actor: Actor,
    pub source_provenance: String,
    pub untrusted_source: bool,
    pub observed_at: DateTime<Utc>,
    pub valid_from: Option<DateTime<Utc>>,
    pub valid_until: Option<DateTime<Utc>>,
    pub confidence: f64,
    pub verification_status: VerificationStatus,
    pub access_class: AccessClass,
    pub revision: Revision,
    pub superseded_by: Option<RecordId>,
    pub embedding_version: String,
    pub project_id: Option<RecordId>,
    pub event_id: Option<RecordId>,
    pub idempotency_key: Option<String>,
}

/// Input payload for creating a new durable memory record.
#[derive(Debug, Clone)]
pub struct NewMemory {
    pub memory_class: MemoryClass,
    pub content: String,
    pub subject_key: Option<String>,
    pub actor: Actor,
    pub source_provenance: String,
    pub untrusted_source: bool,
    pub observed_at: DateTime<Utc>,
    pub valid_from: Option<DateTime<Utc>>,
    pub valid_until: Option<DateTime<Utc>>,
    pub confidence: f64,
    pub verification_status: VerificationStatus,
    pub access_class: AccessClass,
    pub project_id: Option<RecordId>,
    pub event_id: Option<RecordId>,
    pub idempotency_key: Option<String>,
}

/// Relationship types between memory nodes in the durable graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeKind {
    RelatedTo,
    Supports,
    Contradicts,
    Supersedes,
    DerivedFrom,
    PartOfProject,
}

impl EdgeKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RelatedTo => "related_to",
            Self::Supports => "supports",
            Self::Contradicts => "contradicts",
            Self::Supersedes => "supersedes",
            Self::DerivedFrom => "derived_from",
            Self::PartOfProject => "part_of_project",
        }
    }

    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "related_to" => Some(Self::RelatedTo),
            "supports" => Some(Self::Supports),
            "contradicts" => Some(Self::Contradicts),
            "supersedes" => Some(Self::Supersedes),
            "derived_from" => Some(Self::DerivedFrom),
            "part_of_project" => Some(Self::PartOfProject),
            _ => None,
        }
    }
}

/// Search hit returned by semantic/hybrid retrieval.
#[derive(Debug, Clone)]
pub struct MemorySearchHit {
    pub record: MemoryRecord,
    pub score: f32,
    pub graph_neighbors: Vec<RecordId>,
}

/// Bounded provenance-linked signal published by active memory participation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemorySignal {
    pub kind: SignalKind,
    pub summary: String,
    pub related_records: Vec<RecordId>,
}

/// Categories of active memory signals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalKind {
    ContradictionDetected,
    UnresolvedQuestion,
    CrossDomainConnection,
}
