//! Content rules shared by every memory write path.
//!
//! Administrative create and edit, consolidation merges, and extraction all
//! apply [`validate_memory_content`]. The SQLite store enforces only the
//! character bounds so legacy rows that predate the word rule still load and
//! can be repaired, superseded, or deleted.

/// Minimum characters (Unicode scalar values) in stored memory content.
pub(crate) const MIN_MEMORY_CHARS: usize = 5;
/// Maximum characters (Unicode scalar values) in stored memory content.
pub(crate) const MAX_MEMORY_CHARS: usize = 4_096;
/// Minimum whitespace-separated words. Single words and bare paths carry no
/// reusable meaning on their own.
pub(crate) const MIN_MEMORY_WORDS: usize = 3;

/// Why memory content was rejected; `Display` is the client-facing message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub(crate) enum MemoryContentError {
    #[error("content must be at least {min} characters")]
    TooShort { length: usize, min: usize },
    #[error("content must be at most {max} characters")]
    TooLong { length: usize, max: usize },
    #[error("content must be at least {min} words")]
    TooFewWords { words: usize, min: usize },
}

/// Check the character bounds first, then the word count.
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
    Ok(())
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
    }
}
