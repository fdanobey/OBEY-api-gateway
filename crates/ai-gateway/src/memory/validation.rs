//! Content rules shared by every memory write path.
//!
//! Administrative create and edit, consolidation merges, and extraction all
//! apply [`validate_memory_content`]. The SQLite store enforces only the
//! character bounds so legacy rows that predate the word rule still load and
//! can be repaired, superseded, or deleted.

use std::sync::LazyLock;

use regex::Regex;

/// Minimum characters (Unicode scalar values) in stored memory content.
pub(crate) const MIN_MEMORY_CHARS: usize = 5;
/// Maximum characters (Unicode scalar values) in stored memory content.
pub(crate) const MAX_MEMORY_CHARS: usize = 4_096;
/// Minimum whitespace-separated words. Single words and bare paths carry no
/// reusable meaning on their own.
pub(crate) const MIN_MEMORY_WORDS: usize = 3;

/// An extraction model that found nothing worth keeping sometimes answers
/// the extraction prompt with a prose refusal wrapped in candidate JSON
/// (e.g. `[{"content":"No durable information could be extracted ...",
/// "memory_type":"fact"}]`). The shape passes the length and word rules,
/// so the statement itself would be persisted and re-injected as a
/// "memory". These patterns recognize such no-value meta statements; the
/// check is anchored at the start of the content and case-insensitive.
static NO_VALUE_META_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^\s*(?:no|nothing|none)\b.{0,160}?\b(?:durable|reusable|extractable|extracted|worth (?:remembering|saving|persisting)|memor(?:y|ies)|information|facts?)\b.{0,160}?\b(?:could be|can be|to be|was|were|found|extracted|identified)\b",
    )
    .expect("no-value meta-statement regex must compile")
});

/// Why memory content was rejected; `Display` is the client-facing message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub(crate) enum MemoryContentError {
    #[error("content must be at least {min} characters")]
    TooShort { length: usize, min: usize },
    #[error("content must be at most {max} characters")]
    TooLong { length: usize, max: usize },
    #[error("content must be at least {min} words")]
    TooFewWords { words: usize, min: usize },
    #[error("content is a no-value meta statement, not a memory")]
    NoValueMeta,
}

/// Check the character bounds first, then the word count, then the
/// no-value meta-statement rule.
///
/// Characters are counted with `chars()` and words with `split_whitespace()`;
/// callers decide whether to trim before calling.
pub(crate) fn validate_memory_content(content: &str) -> Result<(), MemoryContentError> {
    let length = content.chars().count();
    if length < MIN_MEMORY_CHARS {
        return Err(MemoryContentError::TooShort {
            length,
            min: MIN_MEMORY_CHARS,
        });
    }
    if length > MAX_MEMORY_CHARS {
        return Err(MemoryContentError::TooLong {
            length,
            max: MAX_MEMORY_CHARS,
        });
    }
    let words = content.split_whitespace().count();
    if words < MIN_MEMORY_WORDS {
        return Err(MemoryContentError::TooFewWords {
            words,
            min: MIN_MEMORY_WORDS,
        });
    }
    // A model that found nothing sometimes emits the refusal itself as a
    // candidate; it must never be stored or re-injected as a memory.
    if is_no_value_meta_statement(content) {
        return Err(MemoryContentError::NoValueMeta);
    }
    Ok(())
}

/// Whether `content` is a "nothing was extracted" meta statement rather
/// than an actual memory. Exported so consolidation can recognize and
/// prune legacy rows that were stored before this rule existed.
pub(crate) fn is_no_value_meta_statement(content: &str) -> bool {
    NO_VALUE_META_RE.is_match(content)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn character_bounds_are_inclusive() {
        assert_eq!(
            validate_memory_content("a b c"),
            Ok(()),
            "5 characters and 3 words is the smallest valid content"
        );
        assert_eq!(
            validate_memory_content("a bc"),
            Err(MemoryContentError::TooShort { length: 4, min: 5 })
        );
        let at_max = format!("{} b c", "a".repeat(MAX_MEMORY_CHARS - 4));
        assert_eq!(at_max.chars().count(), 4_096);
        assert_eq!(validate_memory_content(&at_max), Ok(()));
        let over_max = format!("{} b c", "a".repeat(MAX_MEMORY_CHARS - 3));
        assert_eq!(
            validate_memory_content(&over_max),
            Err(MemoryContentError::TooLong {
                length: 4_097,
                max: 4_096
            })
        );
    }

    #[test]
    fn characters_are_counted_as_unicode_scalars() {
        assert_eq!(
            validate_memory_content("界界界界"),
            Err(MemoryContentError::TooShort { length: 4, min: 5 }),
            "multi-byte characters count once"
        );
        assert_eq!(validate_memory_content("界 界 界"), Ok(()));
    }

    #[test]
    fn word_count_boundary_and_mixed_whitespace() {
        assert_eq!(
            validate_memory_content("hello world"),
            Err(MemoryContentError::TooFewWords { words: 2, min: 3 })
        );
        assert_eq!(validate_memory_content("hello big world"), Ok(()));
        assert_eq!(validate_memory_content("hello\tbig\nworld"), Ok(()));
        assert_eq!(
            validate_memory_content("hello\t\t\n  world  "),
            Err(MemoryContentError::TooFewWords { words: 2, min: 3 }),
            "runs of tabs, newlines and spaces separate words once"
        );
        assert_eq!(
            validate_memory_content("Hello"),
            Err(MemoryContentError::TooFewWords { words: 1, min: 3 })
        );
    }

#[test]
fn length_is_checked_before_words() {
    assert!(matches!(
        validate_memory_content("tiny"),
        Err(MemoryContentError::TooShort { .. })
    ));
    assert!(matches!(
        validate_memory_content(&"x".repeat(MAX_MEMORY_CHARS + 1)),
        Err(MemoryContentError::TooLong { .. })
    ));
}

#[test]
fn no_value_meta_statements_are_rejected() {
    // The exact shape reported from the wild: an extraction model
    // answering with the refusal wrapped in candidate JSON content.
    for junk in [
        "No durable information could be extracted from the provided conversation; only transient task state was discussed.",
        "No durable information could be extracted from this conversation.",
        "Nothing worth remembering was found in the provided conversation.",
        "No reusable memories could be extracted from the exchange.",
        "no facts were extracted",
        "  No durable information could be extracted from the provided conversation.",
    ] {
        assert_eq!(
            validate_memory_content(junk),
            Err(MemoryContentError::NoValueMeta),
            "{junk:?} must be rejected"
        );
        assert!(is_no_value_meta_statement(junk), "{junk:?}");
    }
}

#[test]
fn real_memories_are_not_rejected_as_meta_statements() {
    for memory in [
        "The deploy target is fly.io eu-west",
        "No database migrations run at startup; all schema changes are applied manually",
        "Nothing in the CI pipeline deploys on Fridays; releases wait for Monday",
        "The team decided no durable queues are needed because the router is single-binary",
        "Extracted facts are reviewed weekly by the data steward",
    ] {
        assert_eq!(validate_memory_content(memory), Ok(()), "{memory:?}");
        assert!(!is_no_value_meta_statement(memory), "{memory:?}");
    }
}

    #[test]
    fn display_strings_are_the_client_messages() {
        assert_eq!(
            MemoryContentError::TooShort { length: 1, min: 5 }.to_string(),
            "content must be at least 5 characters"
        );
        assert_eq!(
            MemoryContentError::TooLong {
                length: 5_000,
                max: 4_096
            }
            .to_string(),
            "content must be at most 4096 characters"
        );
    assert_eq!(
        MemoryContentError::TooFewWords { words: 1, min: 3 }.to_string(),
        "content must be at least 3 words"
    );
    assert_eq!(
        MemoryContentError::NoValueMeta.to_string(),
        "content is a no-value meta statement, not a memory"
    );
}
}
