//! Evidence-backed verification and fail-closed completion predicates for `clara-bureau`.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Outcome verdict for an individual verification claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationVerdict {
    Supported,
    Refuted,
    Unverified,
}

/// Kind of evidence backing a [`TypedEvidenceRef`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceKind {
    Source,
    Artifact,
    CommandTest,
}

/// Typed, content-addressed reference to a piece of verification evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypedEvidenceRef {
    pub kind: EvidenceKind,
    pub target: String,
    pub content_hash: Option<String>,
    pub excerpt: Option<String>,
    pub metadata_json: Option<String>,
}

/// Structured result of evaluating a single claim against concrete evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimOutcome {
    pub claim: String,
    pub scope: String,
    pub completion_criterion: String,
    pub evidence_refs: Vec<TypedEvidenceRef>,
    pub verdict: VerificationVerdict,
    pub check_performed: String,
    pub result: String,
    pub limitation: Option<String>,
}

/// Captured execution and test-count summary from running a command or test suite.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandCheckResult {
    pub executable: String,
    pub args: Vec<String>,
    pub working_dir: String,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub cancelled: bool,
    pub tests_run: usize,
    pub tests_passed: usize,
    pub tests_failed: usize,
    pub tests_skipped: usize,
    pub stdout_excerpt: String,
    pub stderr_excerpt: String,
    pub duration_ms: u64,
}

/// Predicate that must evaluate to [`VerificationVerdict::Supported`] for completion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompletionPredicate {
    SourceSupported {
        claim: String,
        path: PathBuf,
        required_terms: Vec<String>,
    },
    ArtifactValid {
        claim: String,
        path: PathBuf,
        min_bytes: usize,
        required_substrings: Vec<String>,
    },
    CommandTestPassed {
        claim: String,
        check: CommandCheckResult,
    },
    CustomOutcome(ClaimOutcome),
}

/// Fail-closed verifier for source files, artifacts, and command/test runs.
#[derive(Debug, Default, Clone, Copy)]
pub struct EvidenceVerifier;

impl EvidenceVerifier {
    /// Verify a claim against a source file by hashing its contents and checking
    /// that all `required_terms` appear case-insensitively.
    #[must_use]
    pub fn verify_source_claim(
        claim: &str,
        scope: &str,
        criterion: &str,
        path: &Path,
        required_terms: &[&str],
    ) -> ClaimOutcome {
        let check_performed = format!("read and hash source file {}", path.display());
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(err) => {
                return ClaimOutcome {
                    claim: claim.to_string(),
                    scope: scope.to_string(),
                    completion_criterion: criterion.to_string(),
                    evidence_refs: Vec::new(),
                    verdict: VerificationVerdict::Unverified,
                    check_performed,
                    result: "source file unreadable".to_string(),
                    limitation: Some(format!("failed to read {}: {err}", path.display())),
                };
            }
        };

        let hash = sha256_hex(&bytes);
        let text = String::from_utf8_lossy(&bytes);
        let lower = text.to_ascii_lowercase();
        let missing: Vec<&str> = required_terms
            .iter()
            .copied()
            .filter(|term| !lower.contains(&term.to_ascii_lowercase()))
            .collect();

        let excerpt = extract_matching_line(&text, required_terms);
        let evidence = TypedEvidenceRef {
            kind: EvidenceKind::Source,
            target: path.display().to_string(),
            content_hash: Some(hash),
            excerpt,
            metadata_json: None,
        };

        if missing.is_empty() {
            ClaimOutcome {
                claim: claim.to_string(),
                scope: scope.to_string(),
                completion_criterion: criterion.to_string(),
                evidence_refs: vec![evidence],
                verdict: VerificationVerdict::Supported,
                check_performed,
                result: "all required source terms matched".to_string(),
                limitation: None,
            }
        } else {
            ClaimOutcome {
                claim: claim.to_string(),
                scope: scope.to_string(),
                completion_criterion: criterion.to_string(),
                evidence_refs: vec![evidence],
                verdict: VerificationVerdict::Unverified,
                check_performed,
                result: "required source terms missing".to_string(),
                limitation: Some(format!("missing required terms: {}", missing.join(", "))),
            }
        }
    }

    /// Verify a generated artifact exists, meets `min_bytes`, and contains all
    /// `required_substrings`. File existence alone never certifies external tests/research.
    #[must_use]
    pub fn verify_artifact_claim(
        claim: &str,
        scope: &str,
        criterion: &str,
        path: &Path,
        min_bytes: usize,
        required_substrings: &[&str],
    ) -> ClaimOutcome {
        let check_performed = format!(
            "read, hash, and validate artifact {} (min_bytes={min_bytes})",
            path.display()
        );
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(err) => {
                return ClaimOutcome {
                    claim: claim.to_string(),
                    scope: scope.to_string(),
                    completion_criterion: criterion.to_string(),
                    evidence_refs: Vec::new(),
                    verdict: VerificationVerdict::Unverified,
                    check_performed,
                    result: "artifact missing or unreadable".to_string(),
                    limitation: Some(format!("failed to read {}: {err}", path.display())),
                };
            }
        };

        let hash = sha256_hex(&bytes);
        let text = String::from_utf8_lossy(&bytes);
        let excerpt = extract_matching_line(&text, required_substrings);
        let metadata_json = serde_json::json!({ "bytes": bytes.len() }).to_string();
        let evidence = TypedEvidenceRef {
            kind: EvidenceKind::Artifact,
            target: path.display().to_string(),
            content_hash: Some(hash),
            excerpt,
            metadata_json: Some(metadata_json),
        };

        if bytes.len() < min_bytes {
            return ClaimOutcome {
                claim: claim.to_string(),
                scope: scope.to_string(),
                completion_criterion: criterion.to_string(),
                evidence_refs: vec![evidence],
                verdict: VerificationVerdict::Unverified,
                check_performed,
                result: format!("artifact too small ({} < {min_bytes} bytes)", bytes.len()),
                limitation: Some(format!(
                    "artifact size {} bytes is below minimum {min_bytes} bytes",
                    bytes.len()
                )),
            };
        }

        let missing: Vec<&str> = required_substrings
            .iter()
            .copied()
            .filter(|sub| !text.contains(sub))
            .collect();

        if missing.is_empty() {
            ClaimOutcome {
                claim: claim.to_string(),
                scope: scope.to_string(),
                completion_criterion: criterion.to_string(),
                evidence_refs: vec![evidence],
                verdict: VerificationVerdict::Supported,
                check_performed,
                result: format!("artifact valid ({} bytes)", bytes.len()),
                limitation: None,
            }
        } else {
            ClaimOutcome {
                claim: claim.to_string(),
                scope: scope.to_string(),
                completion_criterion: criterion.to_string(),
                evidence_refs: vec![evidence],
                verdict: VerificationVerdict::Unverified,
                check_performed,
                result: "required artifact substrings missing".to_string(),
                limitation: Some(format!(
                    "missing required substrings: {}",
                    missing.join(", ")
                )),
            }
        }
    }

    /// Verify a command/test execution result. Fails closed on timeouts, cancellations,
    /// zero executed tests, or all-skipped test suites; refutes on non-zero exit or test failures.
    #[must_use]
    pub fn verify_command_test_claim(
        claim: &str,
        scope: &str,
        criterion: &str,
        check: &CommandCheckResult,
    ) -> ClaimOutcome {
        let target = if check.args.is_empty() {
            check.executable.clone()
        } else {
            format!("{} {}", check.executable, check.args.join(" "))
        };
        let check_performed = format!("command check `{target}` in {}", check.working_dir);
        let excerpt = if !check.stderr_excerpt.trim().is_empty() {
            Some(check.stderr_excerpt.clone())
        } else if !check.stdout_excerpt.trim().is_empty() {
            Some(check.stdout_excerpt.clone())
        } else {
            None
        };
        let metadata_json = serde_json::json!({
            "working_dir": check.working_dir,
            "exit_code": check.exit_code,
            "timed_out": check.timed_out,
            "cancelled": check.cancelled,
            "tests_run": check.tests_run,
            "tests_passed": check.tests_passed,
            "tests_failed": check.tests_failed,
            "tests_skipped": check.tests_skipped,
            "duration_ms": check.duration_ms,
        })
        .to_string();

        let evidence = TypedEvidenceRef {
            kind: EvidenceKind::CommandTest,
            target,
            content_hash: None,
            excerpt,
            metadata_json: Some(metadata_json),
        };

        let (verdict, result, limitation) = if check.timed_out {
            (
                VerificationVerdict::Unverified,
                "command timed out".to_string(),
                Some(format!("command timed out after {} ms", check.duration_ms)),
            )
        } else if check.cancelled {
            (
                VerificationVerdict::Unverified,
                "command cancelled".to_string(),
                Some("command execution was cancelled".to_string()),
            )
        } else if check.exit_code != Some(0) || check.tests_failed > 0 {
            (
                VerificationVerdict::Refuted,
                format!(
                    "command failed (exit_code={:?}, tests_failed={})",
                    check.exit_code, check.tests_failed
                ),
                Some(format!(
                    "exit_code={:?}, tests_failed={}",
                    check.exit_code, check.tests_failed
                )),
            )
        } else if check.tests_run == 0 {
            (
                VerificationVerdict::Unverified,
                "zero tests executed".to_string(),
                Some("tests_run == 0".to_string()),
            )
        } else if check.tests_passed == 0 {
            (
                VerificationVerdict::Unverified,
                "zero tests passed (all skipped)".to_string(),
                Some(format!(
                    "tests_run={}, tests_passed=0, tests_skipped={}",
                    check.tests_run, check.tests_skipped
                )),
            )
        } else {
            (
                VerificationVerdict::Supported,
                format!(
                    "passed {}/{} tests in {} ms",
                    check.tests_passed, check.tests_run, check.duration_ms
                ),
                None,
            )
        };

        ClaimOutcome {
            claim: claim.to_string(),
            scope: scope.to_string(),
            completion_criterion: criterion.to_string(),
            evidence_refs: vec![evidence],
            verdict,
            check_performed,
            result,
            limitation,
        }
    }

    /// Evaluate a slice of [`CompletionPredicate`]s. Returns `(true, outcomes)` ONLY
    /// if `predicates` is non-empty and every predicate resolves to [`VerificationVerdict::Supported`].
    #[must_use]
    pub fn evaluate_completion(predicates: &[CompletionPredicate]) -> (bool, Vec<ClaimOutcome>) {
        if predicates.is_empty() {
            return (false, Vec::new());
        }

        let outcomes: Vec<ClaimOutcome> = predicates
            .iter()
            .map(|pred| match pred {
                CompletionPredicate::SourceSupported {
                    claim,
                    path,
                    required_terms,
                } => {
                    let refs: Vec<&str> = required_terms.iter().map(String::as_str).collect();
                    Self::verify_source_claim(claim, "source", "source_supported", path, &refs)
                }
                CompletionPredicate::ArtifactValid {
                    claim,
                    path,
                    min_bytes,
                    required_substrings,
                } => {
                    let refs: Vec<&str> = required_substrings.iter().map(String::as_str).collect();
                    Self::verify_artifact_claim(
                        claim,
                        "artifact",
                        "artifact_valid",
                        path,
                        *min_bytes,
                        &refs,
                    )
                }
                CompletionPredicate::CommandTestPassed { claim, check } => {
                    Self::verify_command_test_claim(
                        claim,
                        "command_test",
                        "command_test_passed",
                        check,
                    )
                }
                CompletionPredicate::CustomOutcome(outcome) => outcome.clone(),
            })
            .collect();

        let all_supported = outcomes
            .iter()
            .all(|outcome| outcome.verdict == VerificationVerdict::Supported);
        (all_supported, outcomes)
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

fn extract_matching_line(text: &str, terms: &[&str]) -> Option<String> {
    let lower_terms: Vec<String> = terms.iter().map(|t| t.to_ascii_lowercase()).collect();
    let line = if lower_terms.is_empty() {
        text.lines().find(|l| !l.trim().is_empty())
    } else {
        text.lines()
            .find(|l| {
                let lower_line = l.to_ascii_lowercase();
                lower_terms.iter().any(|t| lower_line.contains(t))
            })
            .or_else(|| text.lines().find(|l| !l.trim().is_empty()))
    }?;
    let trimmed = line.trim();
    if trimmed.len() <= 240 {
        Some(trimmed.to_string())
    } else {
        let mut end = 240;
        while !trimmed.is_char_boundary(end) {
            end -= 1;
        }
        Some(format!("{}...", &trimmed[..end]))
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use tempfile::NamedTempFile;

    use super::*;

    fn passing_check() -> CommandCheckResult {
        CommandCheckResult {
            executable: "cargo".to_string(),
            args: vec!["test".to_string()],
            working_dir: ".".to_string(),
            exit_code: Some(0),
            timed_out: false,
            cancelled: false,
            tests_run: 5,
            tests_passed: 5,
            tests_failed: 0,
            tests_skipped: 0,
            stdout_excerpt: "test result: ok. 5 passed".to_string(),
            stderr_excerpt: String::new(),
            duration_ms: 120,
        }
    }

    #[test]
    fn command_check_zero_tests_all_skipped_timeout_nonzero_never_supported() {
        let zero = CommandCheckResult {
            tests_run: 0,
            tests_passed: 0,
            ..passing_check()
        };
        assert_eq!(
            EvidenceVerifier::verify_command_test_claim("zero", "test", "pass", &zero).verdict,
            VerificationVerdict::Unverified
        );

        let all_skipped = CommandCheckResult {
            tests_run: 4,
            tests_passed: 0,
            tests_skipped: 4,
            ..passing_check()
        };
        assert_eq!(
            EvidenceVerifier::verify_command_test_claim("skipped", "test", "pass", &all_skipped)
                .verdict,
            VerificationVerdict::Unverified
        );

        let timed_out = CommandCheckResult {
            timed_out: true,
            ..passing_check()
        };
        assert_eq!(
            EvidenceVerifier::verify_command_test_claim("timeout", "test", "pass", &timed_out)
                .verdict,
            VerificationVerdict::Unverified
        );

        let cancelled = CommandCheckResult {
            cancelled: true,
            ..passing_check()
        };
        assert_eq!(
            EvidenceVerifier::verify_command_test_claim("cancelled", "test", "pass", &cancelled)
                .verdict,
            VerificationVerdict::Unverified
        );

        let nonzero = CommandCheckResult {
            exit_code: Some(1),
            ..passing_check()
        };
        assert_eq!(
            EvidenceVerifier::verify_command_test_claim("nonzero", "test", "pass", &nonzero)
                .verdict,
            VerificationVerdict::Refuted
        );

        let ok =
            EvidenceVerifier::verify_command_test_claim("ok", "test", "pass", &passing_check());
        assert_eq!(ok.verdict, VerificationVerdict::Supported);
    }

    #[test]
    fn missing_artifact_and_unsupported_source_never_supported() {
        let missing_path = PathBuf::from("/tmp/definitely_missing_clara_bureau_artifact_12345.bin");
        let missing_art = EvidenceVerifier::verify_artifact_claim(
            "artifact exists",
            "artifact",
            "valid",
            &missing_path,
            10,
            &[],
        );
        assert_eq!(missing_art.verdict, VerificationVerdict::Unverified);
        assert!(missing_art.limitation.is_some());

        let tmp = NamedTempFile::new().unwrap();
        std::fs::write(tmp.path(), b"hello world").unwrap();
        let too_small = EvidenceVerifier::verify_artifact_claim(
            "min bytes",
            "artifact",
            "valid",
            tmp.path(),
            64,
            &[],
        );
        assert_eq!(too_small.verdict, VerificationVerdict::Unverified);

        let missing_src_term = EvidenceVerifier::verify_source_claim(
            "has needle",
            "source",
            "supported",
            tmp.path(),
            &["HELLO", "missing_needle"],
        );
        assert_eq!(missing_src_term.verdict, VerificationVerdict::Unverified);
        assert!(missing_src_term
            .limitation
            .as_deref()
            .unwrap()
            .contains("missing_needle"));

        let supported_src = EvidenceVerifier::verify_source_claim(
            "has hello",
            "source",
            "supported",
            tmp.path(),
            &["HELLO"],
        );
        assert_eq!(supported_src.verdict, VerificationVerdict::Supported);
        assert!(supported_src.evidence_refs[0].content_hash.is_some());
    }

    #[test]
    fn evaluate_completion_requires_non_empty_all_supported() {
        let (ok, outcomes) = EvidenceVerifier::evaluate_completion(&[]);
        assert!(!ok);
        assert!(outcomes.is_empty());

        let tmp = NamedTempFile::new().unwrap();
        std::fs::write(tmp.path(), b"artifact payload with OK marker").unwrap();

        let (ok_all, outcomes_all) = EvidenceVerifier::evaluate_completion(&[
            CompletionPredicate::SourceSupported {
                claim: "source".to_string(),
                path: tmp.path().to_path_buf(),
                required_terms: vec!["PAYLOAD".to_string()],
            },
            CompletionPredicate::ArtifactValid {
                claim: "artifact".to_string(),
                path: tmp.path().to_path_buf(),
                min_bytes: 10,
                required_substrings: vec!["OK marker".to_string()],
            },
            CompletionPredicate::CommandTestPassed {
                claim: "tests".to_string(),
                check: passing_check(),
            },
        ]);
        assert!(ok_all);
        assert_eq!(outcomes_all.len(), 3);
    }
}
