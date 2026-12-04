//! Streaming clause chunker for natural TTS pacing without robotic mid-number pauses.

/// Pure-Rust streaming clause chunker with abbreviation and decimal guards.
#[derive(Debug, Clone)]
pub struct ClauseChunker {
    buf: String,
    min_soft_clause_chars: usize,
}

impl Default for ClauseChunker {
    fn default() -> Self {
        Self {
            buf: String::new(),
            min_soft_clause_chars: 28,
        }
    }
}

impl ClauseChunker {
    /// Push a streaming token delta and return any completed natural clauses.
    pub fn push_delta(&mut self, delta: &str) -> Vec<String> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        while let Some(split_idx) = self.find_boundary() {
            let clause = self.buf[..split_idx].trim().to_string();
            self.buf.drain(..split_idx);
            if !clause.is_empty() {
                out.push(clause);
            }
        }
        out
    }

    /// Flush any remaining buffered text at end-of-stream.
    pub fn flush(&mut self) -> Option<String> {
        let rem = self.buf.trim().to_string();
        self.buf.clear();
        if rem.is_empty() {
            None
        } else {
            Some(rem)
        }
    }

    fn find_boundary(&self) -> Option<usize> {
        let bytes = self.buf.as_bytes();
        for (idx, ch) in self.buf.char_indices() {
            let next_idx = idx + ch.len_utf8();
            let at_end = next_idx >= bytes.len();
            let followed_by_space = !at_end && bytes[next_idx].is_ascii_whitespace();
            if !followed_by_space && !at_end {
                continue;
            }
            match ch {
                '!' | '?' | '\n' => return Some(next_idx),
                '.' => {
                    // Guard decimals (e.g. "3.14") and common abbreviations ("Dr.", "e.g.")
                    if !at_end && bytes[next_idx].is_ascii_digit() {
                        continue;
                    }
                    if at_end && idx > 0 && bytes[idx - 1].is_ascii_digit() {
                        continue;
                    }
                    let prefix = &self.buf[..=idx];
                    if is_abbreviation(prefix) {
                        continue;
                    }
                    return Some(next_idx);
                }
                ',' | ';' | ':' if idx >= self.min_soft_clause_chars => {
                    return Some(next_idx);
                }
                _ => {}
            }
        }
        None
    }
}

fn is_abbreviation(prefix: &str) -> bool {
    let honorifics = ["Dr.", "Mr.", "Mrs.", "Ms.", "Prof."];
    if honorifics.iter().any(|h| prefix.ends_with(h)) {
        return true;
    }
    ["e.g.", "i.e.", "vs.", "v1."].iter().any(|abbr| {
        prefix
            .len()
            .checked_sub(abbr.len())
            .and_then(|start| prefix.get(start..))
            .is_some_and(|tail| tail.eq_ignore_ascii_case(abbr))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_clauses_with_decimal_and_abbreviation_guards() {
        let mut chunker = ClauseChunker::default();
        let clauses = chunker.push_delta("Dr. Smith measured 3.14 ms. Next, ");
        assert_eq!(clauses, vec!["Dr. Smith measured 3.14 ms."]);
        assert_eq!(chunker.flush().as_deref(), Some("Next,"));
    }

    #[test]
    fn does_not_split_trailing_digit_dot_across_deltas() {
        let mut chunker = ClauseChunker::default();
        assert!(chunker.push_delta("Pi is 3.").is_empty());
        assert!(chunker.push_delta("14.").is_empty());
        assert_eq!(chunker.flush().as_deref(), Some("Pi is 3.14."));
    }
}
