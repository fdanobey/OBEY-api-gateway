//! Budget-aware retrieval and request injection for persistent memories.

use std::collections::HashMap;
use std::sync::Arc;

use chrono::{DateTime, Utc};
use serde_json::Value;
use uuid::Uuid;

use crate::compression::token_counter::TokenCounter;
use crate::models::openai::{Message, OpenAIRequest};

use super::metrics::MemoryMetrics;
use super::scoring::ranked_score;
use super::vector::MemoryVectorTier;
use super::{
    InjectionResult, InjectionStrategy, MemoryEntry, MemoryError, MemoryStore, MemoryType,
    ResolvedNamespace, ScoredMemory,
};

const RECALLED_MEMORIES_HEADER: &str = "[Recalled memories]";
const RECALLED_MEMORIES_FOOTER: &str = "[End memories]";
const DEFAULT_OUTPUT_RESERVE_DIVISOR: u32 = 4;
/// Hybrid candidates whose combined score falls below this are dropped.
const MIN_COMBINED_SCORE: f64 = 0.1;
/// Candidates kept after a hybrid merge.
const MAX_MERGED_CANDIDATES: usize = 50;

/// Retrieves, selects, and injects memories into OpenAI-compatible requests.
///
/// The store is shared across request handlers. Token counting is deterministic
/// and uses the same model-aware tokenizer as request compression.
pub struct MemoryInjector {
    store: Arc<MemoryStore>,
    token_counter: TokenCounter,
    metrics: Arc<MemoryMetrics>,
}

impl MemoryInjector {
    pub fn new(store: Arc<MemoryStore>, token_counter: TokenCounter) -> Self {
        Self::with_metrics(store, token_counter, Arc::new(MemoryMetrics::new()))
    }

    pub(crate) fn with_metrics(
        store: Arc<MemoryStore>,
        token_counter: TokenCounter,
        metrics: Arc<MemoryMetrics>,
    ) -> Self {
        Self {
            store,
            token_counter,
            metrics,
        }
    }

    pub fn store(&self) -> &Arc<MemoryStore> {
        &self.store
    }

    pub fn retrieve_lexical(
        &self,
        namespace: &ResolvedNamespace,
        query: &str,
        minimum_relevance_threshold: Option<f64>,
    ) -> Result<Vec<ScoredMemory>, MemoryError> {
        self.store.retrieve(
            &namespace.user_scope,
            namespace.context_scope.as_deref(),
            query,
            minimum_relevance_threshold,
        )
    }

    /// Retrieve relevant memories and inject the highest-scoring set that fits.
    ///
    /// `post_truncation_tokens` must describe the request immediately before
    /// memory injection. The output reserve is the smaller of a configured
    /// output limit and 25% of the context window; when no output limit is
    /// configured, 25% is reserved. Access metadata is updated transactionally
    /// only after selection and successful request mutation.
    #[allow(clippy::too_many_arguments)]
    pub fn inject(
        &self,
        request: &mut OpenAIRequest,
        namespace: &ResolvedNamespace,
        query: &str,
        strategy: InjectionStrategy,
        model_context_window: u32,
        post_truncation_tokens: u32,
        max_injection_tokens: u32,
        minimum_relevance_threshold: Option<f64>,
    ) -> Result<InjectionResult, MemoryError> {
        let budget = available_budget(
            request,
            model_context_window,
            post_truncation_tokens,
            max_injection_tokens,
        );
        if budget == 0 {
            return Ok(InjectionResult::default());
        }

        let candidates = self.store.retrieve(
            &namespace.user_scope,
            namespace.context_scope.as_deref(),
            query,
            minimum_relevance_threshold,
        )?;
        let selected = self.select_within_budget(&request.model, candidates, budget);
        let Some(formatted) = format_memories(&selected) else {
            return Ok(InjectionResult::default());
        };
        let injection_tokens = self.token_counter.count_text(&request.model, &formatted);
        debug_assert!(injection_tokens <= budget);

        inject_formatted(request, strategy, formatted);
        let selected_ids = selected
            .iter()
            .map(|memory| memory.entry.id)
            .collect::<Vec<_>>();
        self.store
            .update_access_metadata(&selected_ids, Utc::now())?;
        self.metrics
            .record_injection_tokens(u64::from(injection_tokens));

        Ok(InjectionResult {
            memories_injected: selected.len().min(u32::MAX as usize) as u32,
            injection_tokens,
            ..InjectionResult::default()
        })
    }

    /// Injects the highest-ranked candidates that fit the token budget.
    ///
    /// Returns the injection metadata, the ids of the injected memories and
    /// the injected envelope (`None` when nothing was injected). No SQLite
    /// work happens here: the caller updates access metadata for the
    /// returned ids on the blocking pool.
    pub fn inject_candidates(
        &self,
        request: &mut OpenAIRequest,
        candidates: Vec<ScoredMemory>,
        strategy: InjectionStrategy,
        model_context_window: u32,
        post_truncation_tokens: u32,
        max_injection_tokens: u32,
    ) -> (InjectionResult, Vec<Uuid>, Option<String>) {
        let budget = available_budget(
            request,
            model_context_window,
            post_truncation_tokens,
            max_injection_tokens,
        );
        if budget == 0 {
            return (InjectionResult::default(), Vec::new(), None);
        }
        let selected = self.select_within_budget(&request.model, candidates, budget);
        let Some(formatted) = format_memories(&selected) else {
            return (InjectionResult::default(), Vec::new(), None);
        };
        let injection_tokens = self.token_counter.count_text(&request.model, &formatted);
        inject_formatted(request, strategy, formatted.clone());
        let selected_ids = selected
            .iter()
            .map(|memory| memory.entry.id)
            .collect::<Vec<_>>();
        self.metrics
            .record_injection_tokens(u64::from(injection_tokens));
        (
            InjectionResult {
                memories_injected: selected.len().min(u32::MAX as usize) as u32,
                injection_tokens,
                ..InjectionResult::default()
            },
            selected_ids,
            Some(formatted),
        )
    }

    pub(crate) fn select_within_budget(
        &self,
        model: &str,
        mut candidates: Vec<ScoredMemory>,
        budget: u32,
    ) -> Vec<ScoredMemory> {
        candidates.sort_by(|left, right| right.final_score.total_cmp(&left.final_score));
        let mut selected = Vec::new();

        for mut candidate in candidates {
            let line = format_memory_line(&candidate);
            candidate.estimated_tokens = self.token_counter.count_text(model, &line);

            selected.push(candidate);
            let formatted_tokens = format_memories(&selected)
                .map(|block| self.token_counter.count_text(model, &block))
                .unwrap_or(0);
            if formatted_tokens > budget {
                selected.pop();
            }
        }

        selected
    }
}

/// Merges lexical candidates with vector matches into one ranking.
///
/// Each candidate's relevance is `fts_share × lexical_score + vector_share ×
/// similarity`, with the weights normalized to sum to 1. Both inputs are
/// absolute: `lexical_score` is the candidate's own relative-bm25 × coverage
/// value and vector similarities already passed `similarity_threshold`, so a
/// weak match is never inflated by being the best of a weak set. The
/// relevance is multiplied by the importance × recency × scope factor used
/// for lexical ranking ([`ranked_score`]); candidates below 0.1 are dropped
/// and the best 50 kept. Invalid weights return `lexical` unchanged.
pub fn merge_retrieval_scores(
    lexical: Vec<ScoredMemory>,
    vector_entries: Vec<(MemoryEntry, f32)>,
    fts_weight: f32,
    vector_weight: f32,
    context_scope: Option<&str>,
    now: DateTime<Utc>,
) -> Vec<ScoredMemory> {
    let weight_sum = f64::from(fts_weight) + f64::from(vector_weight);
    if !weight_sum.is_finite() || weight_sum <= 0.0 {
        return lexical;
    }
    let fts_share = f64::from(fts_weight) / weight_sum;
    let vector_share = f64::from(vector_weight) / weight_sum;
    let mut merged: HashMap<Uuid, ScoredMemory> = HashMap::new();
    for candidate in lexical {
        merged.insert(candidate.entry.id, candidate);
    }
    for (entry, similarity) in vector_entries {
        let similarity = f64::from(similarity);
        let similarity = if similarity.is_finite() {
            similarity.clamp(0.0, 1.0)
        } else {
            0.0
        };
        merged
            .entry(entry.id)
            .and_modify(|existing| existing.vector_score = existing.vector_score.max(similarity))
            .or_insert(ScoredMemory {
                entry,
                final_score: 0.0,
                lexical_score: 0.0,
                vector_score: similarity,
                estimated_tokens: 0,
            });
    }
    let mut result = merged
        .into_values()
        .filter_map(|mut candidate| {
            let relevance =
                fts_share * candidate.lexical_score + vector_share * candidate.vector_score;
            candidate.final_score = ranked_score(
                relevance,
                candidate.entry.relevance_score,
                candidate.entry.last_accessed_at,
                now,
                context_scope == Some(candidate.entry.namespace.as_str()),
            );
            (candidate.final_score >= MIN_COMBINED_SCORE).then_some(candidate)
        })
        .collect::<Vec<_>>();
    result.sort_by(|left, right| {
        right
            .final_score
            .total_cmp(&left.final_score)
            .then_with(|| left.entry.id.cmp(&right.entry.id))
    });
    result.truncate(MAX_MERGED_CANDIDATES);
    result
}

/// The embedding query for vector retrieval: the leading `max_chars`
/// characters of the lexical retrieval query (`0` keeps all of it). The
/// lexical query lists the newest user message first, so the cut keeps the
/// most recent intent. Always ends on a character boundary.
pub(crate) fn embedding_query(query: &str, max_chars: usize) -> &str {
    if max_chars == 0 {
        return query;
    }
    match query.char_indices().nth(max_chars) {
        Some((index, _)) => &query[..index],
        None => query,
    }
}

/// Hybrid retrieval: vector matches limited to the caller's namespace pair
/// (server-side filter), revalidated against SQLite, merged with `lexical`.
/// SQLite is the authority: entries that are missing (deleted), superseded
/// or outside `namespace` are dropped even when the tier returns them.
#[allow(clippy::too_many_arguments)]
pub async fn retrieve_with_vector_fallback(
    store: Arc<MemoryStore>,
    tier: &dyn MemoryVectorTier,
    namespace: &ResolvedNamespace,
    query: &str,
    lexical: Vec<ScoredMemory>,
    fts_weight: f32,
    vector_weight: f32,
    timeout: std::time::Duration,
) -> Vec<ScoredMemory> {
    let mut scopes = vec![namespace.user_scope.clone()];
    if let Some(context_scope) = namespace.context_scope.as_ref() {
        if *context_scope != namespace.user_scope {
            scopes.push(context_scope.clone());
        }
    }
    let matches = match tokio::time::timeout(timeout, tier.search(query, &scopes, 50)).await {
        Ok(Ok(matches)) => matches,
        Ok(Err(error)) => {
            tracing::warn!(error = %error, "memory vector retrieval failed; using FTS5 results");
            return lexical;
        }
        Err(_) => {
            tracing::warn!(
                timeout_ms = timeout.as_millis() as u64,
                "memory vector retrieval timed out; using FTS5 results"
            );
            return lexical;
        }
    };
    let scores = matches
        .into_iter()
        .filter(|matched| matched.score.is_finite())
        // A payload namespace outside the request is never loaded.
        .filter(|matched| {
            matched
                .namespace
                .as_ref()
                .is_none_or(|payload| scopes.contains(payload))
        })
        .map(|matched| (matched.id, matched.score))
        .collect::<HashMap<_, _>>();
    let ids = scores.keys().copied().collect::<Vec<_>>();
    // A blocking SQLite read: keep it off the async workers.
    let loaded = if ids.is_empty() {
        Ok(Vec::new())
    } else {
        super::spawn_store_task(move || store.get_entries_by_ids(&ids)).await
    };
    let entries = match loaded {
        Ok(entries) => entries,
        Err(error) => {
            tracing::warn!(error = %error, "memory vector candidates could not be loaded; using FTS5 results");
            return lexical;
        }
    };
    let vector_entries = entries
        .into_iter()
        .filter(|entry| {
            entry.namespace == namespace.user_scope
                || namespace.context_scope.as_deref() == Some(entry.namespace.as_str())
        })
        .filter_map(|entry| scores.get(&entry.id).map(|score| (entry, *score)))
        .collect();
    merge_retrieval_scores(
        lexical,
        vector_entries,
        fts_weight,
        vector_weight,
        namespace.context_scope.as_deref(),
        Utc::now(),
    )
}

/// Calculate the safe memory budget for a post-truncation request.
///
/// All arithmetic saturates, so an overcommitted context returns zero rather
/// than wrapping. The result never exceeds `max_injection_tokens`.
pub fn available_budget(
    request: &OpenAIRequest,
    model_context_window: u32,
    post_truncation_tokens: u32,
    max_injection_tokens: u32,
) -> u32 {
    if max_injection_tokens == 0 {
        return 0;
    }

    let default_reserve = model_context_window / DEFAULT_OUTPUT_RESERVE_DIVISOR;
    let output_reserve = configured_output_limit(request)
        .map(|configured| configured.min(default_reserve))
        .unwrap_or(default_reserve);
    model_context_window
        .saturating_sub(post_truncation_tokens)
        .saturating_sub(output_reserve)
        .min(max_injection_tokens)
}

/// Format memories using the gateway-authored injection envelope.
///
/// Empty input produces `None`; non-empty input uses exactly one tagged line
/// per memory and no trailing newline after the footer.
pub fn format_memories(memories: &[ScoredMemory]) -> Option<String> {
    if memories.is_empty() {
        return None;
    }

    let mut block = String::from(RECALLED_MEMORIES_HEADER);
    for memory in memories {
        block.push('\n');
        block.push_str(&format_memory_line(memory));
    }
    block.push('\n');
    block.push_str(RECALLED_MEMORIES_FOOTER);
    Some(block)
}

/// Remove only one complete gateway-authored, single-memory representation.
///
/// Accepted input is either one exact `- [type] content` line or a three-line
/// wrapper containing exactly that one line between the exact header/footer.
/// Multi-memory wrappers, partial wrappers, surrounding text, unknown tags,
/// and delimiter text appearing inside memory content are returned unchanged.
pub fn strip_formatting(content: &str) -> String {
    if let Some(stripped) = strip_tagged_line(content) {
        return stripped.to_owned();
    }

    let mut lines = content.split('\n');
    let Some(header) = lines.next() else {
        return content.to_owned();
    };
    let Some(memory_line) = lines.next() else {
        return content.to_owned();
    };
    let Some(footer) = lines.next() else {
        return content.to_owned();
    };
    if lines.next().is_none()
        && header == RECALLED_MEMORIES_HEADER
        && footer == RECALLED_MEMORIES_FOOTER
    {
        if let Some(stripped) = strip_tagged_line(memory_line) {
            return stripped.to_owned();
        }
    }

    content.to_owned()
}

/// The recalled-memory envelope as it stands in `request` now (for example
/// after a guardrail pre-call pass redacted part of it): the text from
/// `[Recalled memories]` through `[End memories]`.
///
/// Injection always starts a system message with the header (system-prompt
/// prefix or synthetic message), so the first system message whose text
/// starts with the header line holds it; the envelope ends at the first line
/// that is exactly the footer. Callers check that this request had memories
/// injected, so client text that merely starts with the header is not
/// mistaken for recall.
pub fn extract_injected_block(request: &OpenAIRequest) -> Option<String> {
    let (index, end) = injected_block_span(request)?;
    match &request.messages[index].content {
        Value::String(content) => Some(content[..end].to_owned()),
        _ => None,
    }
}

/// Removes the recalled-memory envelope located as in
/// [`extract_injected_block`] and returns it. A system prefix is stripped
/// with its blank-line separator; a message that held only the envelope is
/// removed, which restores the message layout the client sent.
pub fn remove_injected_block(request: &mut OpenAIRequest) -> Option<String> {
    let (index, end) = injected_block_span(request)?;
    let Value::String(content) = &mut request.messages[index].content else {
        return None;
    };
    let block = content[..end].to_owned();
    let rest = &content[end..];
    let rest = rest.strip_prefix("\n\n").unwrap_or(rest).to_owned();
    if rest.is_empty() {
        request.messages.remove(index);
    } else {
        *content = rest;
    }
    Some(block)
}

/// Message index and byte end of the injected envelope.
fn injected_block_span(request: &OpenAIRequest) -> Option<(usize, usize)> {
    request
        .messages
        .iter()
        .enumerate()
        .find_map(|(index, message)| {
            if message.role != "system" {
                return None;
            }
            let Value::String(content) = &message.content else {
                return None;
            };
            let mut lines = content.split_inclusive('\n');
            let header = lines.next()?;
            if header.strip_suffix('\n')? != RECALLED_MEMORIES_HEADER {
                return None;
            }
            let mut end = header.len();
            for line in lines {
                let text = line.strip_suffix('\n').unwrap_or(line);
                if text == RECALLED_MEMORIES_FOOTER {
                    return Some((index, end + text.len()));
                }
                end += line.len();
            }
            None
        })
}

fn configured_output_limit(request: &OpenAIRequest) -> Option<u32> {
    [
        request.max_tokens,
        json_u32(request.extra.get("max_output_tokens")),
        json_u32(request.extra.get("max_completion_tokens")),
    ]
    .into_iter()
    .flatten()
    .min()
}

fn json_u32(value: Option<&Value>) -> Option<u32> {
    value
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
}

fn format_memory_line(memory: &ScoredMemory) -> String {
    format!(
        "- [{}] {}",
        memory_type_tag(memory.entry.memory_type),
        memory.entry.content
    )
}

fn memory_type_tag(memory_type: MemoryType) -> &'static str {
    match memory_type {
        MemoryType::Preference => "preference",
        MemoryType::Fact => "fact",
        MemoryType::Context => "context",
        MemoryType::Decision => "decision",
    }
}

fn strip_tagged_line(content: &str) -> Option<&str> {
    ["preference", "fact", "context", "decision"]
        .into_iter()
        .find_map(|tag| content.strip_prefix(&format!("- [{tag}] ")))
}

fn inject_formatted(request: &mut OpenAIRequest, strategy: InjectionStrategy, formatted: String) {
    match strategy {
        InjectionStrategy::SystemPromptPrefix => inject_system_prompt_prefix(request, formatted),
        InjectionStrategy::SyntheticMessage => insert_before_first_user(request, formatted),
    }
}

fn inject_system_prompt_prefix(request: &mut OpenAIRequest, formatted: String) {
    if let Some(system_index) = request
        .messages
        .iter()
        .position(|message| message.role == "system")
    {
        if let Value::String(existing) = &mut request.messages[system_index].content {
            if existing.is_empty() {
                *existing = formatted;
            } else {
                *existing = format!("{formatted}\n\n{existing}");
            }
            return;
        }

        request
            .messages
            .insert(system_index, system_message(formatted));
        return;
    }

    request.messages.insert(0, system_message(formatted));
}

fn insert_before_first_user(request: &mut OpenAIRequest, formatted: String) {
    let insertion_index = request
        .messages
        .iter()
        .position(|message| message.role == "user")
        .unwrap_or(request.messages.len());
    request
        .messages
        .insert(insertion_index, system_message(formatted));
}

fn system_message(content: String) -> Message {
    Message {
        role: "system".to_owned(),
        content: Value::String(content),
        extra: Default::default(),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use chrono::{TimeZone, Utc};
    use serde_json::{json, Map};
    use uuid::Uuid;

    use super::*;
    use crate::memory::{MemoryEntry, NewMemoryEntry};

    fn request(messages: Vec<Message>) -> OpenAIRequest {
        OpenAIRequest {
            model: "gpt-4o-mini".to_owned(),
            messages,
            stream: false,
            temperature: None,
            max_tokens: None,
            extra: Map::new(),
        }
    }

    fn message(role: &str, content: Value) -> Message {
        Message {
            role: role.to_owned(),
            content,
            extra: Map::new(),
        }
    }

    fn scored(id: u128, memory_type: MemoryType, content: &str, score: f64) -> ScoredMemory {
        let timestamp = Utc
            .with_ymd_and_hms(2026, 7, 31, 12, 0, 0)
            .single()
            .expect("fixed timestamp must be valid");
        ScoredMemory {
            entry: MemoryEntry {
                id: Uuid::from_u128(id),
                namespace: "user::default".to_owned(),
                content: content.to_owned(),
                memory_type,
                relevance_score: 0.5,
                created_at: timestamp,
                last_accessed_at: timestamp,
                access_count: 0,
                source_request_id: None,
                updated_at: None,
                superseded_by: None,
            },
            final_score: score,
            lexical_score: 0.0,
            vector_score: 0.0,
            estimated_tokens: 0,
        }
    }

fn injector() -> MemoryInjector {
        MemoryInjector::new(
            Arc::new(MemoryStore::new(Path::new(":memory:")).expect("store must open")),
            TokenCounter::new(),
        )
    }

    #[test]
    fn budget_underflow_saturates_to_zero() {
        let request = request(Vec::new());

        assert_eq!(available_budget(&request, 100, 101, 500), 0);
        assert_eq!(available_budget(&request, 100, 90, 500), 0);
    }

    #[test]
    fn configured_output_uses_smaller_reserve_and_max_injection_cap() {
        let mut request = request(Vec::new());
        request.max_tokens = Some(10);

        assert_eq!(available_budget(&request, 100, 20, 500), 70);
        assert_eq!(available_budget(&request, 100, 20, 12), 12);
        request.max_tokens = Some(80);
        assert_eq!(available_budget(&request, 100, 20, 500), 55);
    }

    #[test]
    fn greedy_selection_skips_oversized_and_continues() {
        let injector = injector();
        let oversized = scored(1, MemoryType::Fact, &"oversized ".repeat(200), 3.0);
        let fitting = scored(2, MemoryType::Decision, "Use stable Rust.", 2.0);
        let fitting_tokens = injector.token_counter.count_text(
            "gpt-4o-mini",
            &format_memories(std::slice::from_ref(&fitting)).unwrap(),
        );

        let selected = injector.select_within_budget(
            "gpt-4o-mini",
            vec![fitting.clone(), oversized],
            fitting_tokens,
        );

        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].entry.id, fitting.entry.id);
        assert!(selected[0].estimated_tokens > 0);
    }

    #[test]
    fn formatting_preserves_delimiter_text_inside_content() {
        let memory = scored(
            1,
            MemoryType::Context,
            "Keep [End memories] and [Recalled memories] literally.",
            1.0,
        );
        let formatted = format_memories(std::slice::from_ref(&memory)).unwrap();

        assert_eq!(
            formatted,
            "[Recalled memories]\n- [context] Keep [End memories] and [Recalled memories] literally.\n[End memories]"
        );
        assert_eq!(strip_formatting(&formatted), memory.entry.content);
        assert_eq!(
            strip_formatting("prefix [Recalled memories]\ntext\n[End memories] suffix"),
            "prefix [Recalled memories]\ntext\n[End memories] suffix"
        );
        assert_eq!(
            strip_formatting("[Recalled memories]\n- [fact] one\n- [decision] two\n[End memories]"),
            "[Recalled memories]\n- [fact] one\n- [decision] two\n[End memories]"
        );
    }

    /// D04: the envelope and both placements exactly as documented in
    /// `wiki/Persistent-Memory.md` ("Injection"), highest rank first.
    #[test]
    fn documented_envelope_matches_a_two_memory_fixture() {
        let selected = injector().select_within_budget(
            "gpt-4o-mini",
            vec![
                scored(
                    1,
                    MemoryType::Fact,
                    "The deployment target is Kubernetes 1.30.",
                    1.0,
                ),
                scored(
                    2,
                    MemoryType::Preference,
                    "User prefers TypeScript over JavaScript.",
                    2.0,
                ),
            ],
            10_000,
        );
        let block = format_memories(&selected).unwrap();
        assert_eq!(
            block,
            "[Recalled memories]\n- [preference] User prefers TypeScript over JavaScript.\n- [fact] The deployment target is Kubernetes 1.30.\n[End memories]"
        );

        let mut prefixed = request(vec![
            message("system", json!("You are a helpful coding assistant.")),
            message("user", json!("Question")),
        ]);
        inject_formatted(
            &mut prefixed,
            InjectionStrategy::SystemPromptPrefix,
            block.clone(),
        );
        assert_eq!(prefixed.messages.len(), 2);
        assert_eq!(
            prefixed.messages[0].content,
            json!(format!("{block}\n\nYou are a helpful coding assistant."))
        );

        let mut synthetic = request(vec![message("user", json!("Question"))]);
        inject_formatted(
            &mut synthetic,
            InjectionStrategy::SyntheticMessage,
            block.clone(),
        );
        assert_eq!(synthetic.messages[0].role, "system");
        assert_eq!(synthetic.messages[0].content, json!(block));
        assert_eq!(synthetic.messages[1].role, "user");
    }

    #[test]
    fn system_prefix_prepends_strings_and_preserves_array_content() {
        let block = format_memories(&[scored(1, MemoryType::Fact, "Remember this.", 1.0)]).unwrap();
        let mut string_request = request(vec![message("system", json!("Existing."))]);
        inject_formatted(
            &mut string_request,
            InjectionStrategy::SystemPromptPrefix,
            block.clone(),
        );
        assert_eq!(
            string_request.messages[0].content,
            Value::String(format!("{block}\n\nExisting."))
        );

        let array = json!([{"type": "text", "text": "Existing."}]);
        let mut array_request = request(vec![
            message("system", array.clone()),
            message("user", json!("Question")),
        ]);
        inject_formatted(
            &mut array_request,
            InjectionStrategy::SystemPromptPrefix,
            block.clone(),
        );
        assert_eq!(array_request.messages.len(), 3);
        assert_eq!(array_request.messages[0].content, Value::String(block));
        assert_eq!(array_request.messages[1].content, array);
    }

    #[test]
    fn synthetic_message_is_inserted_before_first_user() {
        let block = format_memories(&[scored(1, MemoryType::Fact, "Remember this.", 1.0)]).unwrap();
        let mut request = request(vec![
            message("system", json!("Existing.")),
            message("assistant", json!("Earlier.")),
            message("user", json!("Question")),
        ]);

        inject_formatted(
            &mut request,
            InjectionStrategy::SyntheticMessage,
            block.clone(),
        );

        assert_eq!(request.messages[2].role, "system");
        assert_eq!(request.messages[2].content, Value::String(block));
        assert_eq!(request.messages[3].role, "user");
    }

    #[test]
    fn zero_budget_is_a_no_op_without_access_update() {
        let store = Arc::new(MemoryStore::new(Path::new(":memory:")).expect("store must open"));
        let entry = store
            .store_entry(
                NewMemoryEntry {
                    namespace: "user::default".to_owned(),
                    content: "Remember alpha project conventions.".to_owned(),
                    memory_type: MemoryType::Fact,
                    source_request_id: None,
                },
                None,
            )
            .unwrap();
        let injector = MemoryInjector::new(store.clone(), TokenCounter::new());
        let mut request = request(vec![message("user", json!("alpha project"))]);
        let original = serde_json::to_value(&request).unwrap();

        let result = injector
            .inject(
                &mut request,
                &ResolvedNamespace {
                    user_scope: "user::default".to_owned(),
                    context_scope: None,
                },
                "alpha project",
                InjectionStrategy::SystemPromptPrefix,
                128_000,
                100,
                0,
                Some(0.0),
            )
            .unwrap();

        assert_eq!(result, InjectionResult::default());
        assert_eq!(serde_json::to_value(&request).unwrap(), original);
        let unchanged = store.get_entry_by_id(entry.id).unwrap().unwrap();
        assert_eq!(unchanged.access_count, 0);
        assert_eq!(unchanged.relevance_score, 1.0);
    }

    #[test]
    fn successful_injection_updates_access_count_and_boosts_relevance() {
        let store = Arc::new(MemoryStore::new(Path::new(":memory:")).expect("store must open"));
        let mut entry = scored(
            10,
            MemoryType::Decision,
            "Use alpha project stable Rust conventions.",
            1.0,
        )
        .entry;
        entry.relevance_score = 0.5;
        let stored = store.store_entry(entry, None).unwrap();
        let injector = MemoryInjector::new(store.clone(), TokenCounter::new());
        let mut request = request(vec![message("user", json!("alpha project Rust"))]);

        let result = injector
            .inject(
                &mut request,
                &ResolvedNamespace {
                    user_scope: "user::default".to_owned(),
                    context_scope: None,
                },
                "alpha project Rust",
                InjectionStrategy::SyntheticMessage,
                128_000,
                100,
                500,
                Some(0.0),
            )
            .unwrap();

        assert_eq!(result.memories_injected, 1);
        assert!(result.injection_tokens <= 500);
        let updated = store.get_entry_by_id(stored.id).unwrap().unwrap();
        assert_eq!(updated.access_count, 1);
        assert_eq!(updated.relevance_score, 0.6);
        assert!(updated.last_accessed_at >= stored.last_accessed_at);
    }

    fn timestamp() -> chrono::DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 7, 31, 12, 0, 0)
            .single()
            .expect("fixed timestamp must be valid")
    }

    /// A candidate last accessed `days` before [`timestamp`].
    fn ranked(id: u128, lexical_score: f64, relevance: f64, days: i64) -> ScoredMemory {
        let mut memory = scored(id, MemoryType::Fact, &format!("merge fixture {id}"), 0.0);
        memory.lexical_score = lexical_score;
        memory.entry.relevance_score = relevance;
        memory.entry.last_accessed_at = timestamp() - chrono::Duration::days(days);
        memory
    }

    #[test]
    fn hybrid_merge_combines_absolute_relevance_and_drops_weak_candidates() {
        let now = timestamp();
        let strong = ranked(1, 1.0, 1.0, 0);
        let weak_lexical = ranked(2, 0.2, 1.0, 0);
        let vector_only = ranked(3, 0.0, 1.0, 0).entry;
        let decayed_vector = ranked(4, 0.0, 0.1, 365).entry;
        let old_vector = ranked(5, 0.0, 1.0, 365).entry;
        let merged = merge_retrieval_scores(
            vec![strong.clone(), weak_lexical],
            vec![
                (strong.entry.clone(), 0.9),
                (vector_only.clone(), 0.8),
                (decayed_vector, 0.75),
                (old_vector.clone(), 0.75),
            ],
            0.4,
            0.6,
            None,
            now,
        );
        // Weights 0.4 / 0.6; factor = importance × (0.5 + 0.5 / (1 + 0.1 d)):
        // strong       (0.4 × 1.0 + 0.6 × 0.9) × 1.0          = 0.94
        // vector-only  (0.6 × 0.8)             × 1.0          = 0.48
        // old vector   (0.6 × 0.75)            × 0.51333      ≈ 0.231
        // weak lexical (0.4 × 0.2)             × 1.0          = 0.08   < 0.1
        // decayed      (0.6 × 0.75)            × 0.1 × 0.5133 ≈ 0.023  < 0.1
        let year = 0.5 + 0.5 / 37.5;
        let expected = [
            (strong.entry.id, 0.94),
            (vector_only.id, 0.48),
            (old_vector.id, 0.45 * year),
        ];
        assert_eq!(merged.len(), expected.len());
        for (candidate, (id, score)) in merged.iter().zip(expected) {
            assert_eq!(candidate.entry.id, id);
            // f32 similarities widen to f64 with ~1e-8 error.
            assert!((candidate.final_score - score).abs() < 1e-6, "{candidate:?}");
        }
        assert_eq!(merged[0].lexical_score, 1.0);
        assert!((merged[0].vector_score - 0.9).abs() < 1e-6);

        // A weak lexical-only set is not rescaled to the set maximum.
        let alone = merge_retrieval_scores(
            vec![ranked(2, 0.2, 1.0, 0)],
            Vec::new(),
            0.4,
            0.6,
            None,
            now,
        );
        assert!(alone.is_empty());
        // Context-scope candidates keep the 1.5 boost.
        let boosted = merge_retrieval_scores(
            vec![strong.clone()],
            Vec::new(),
            0.4,
            0.6,
            Some(strong.entry.namespace.as_str()),
            now,
        );
        assert!((boosted[0].final_score - 0.4 * 1.5).abs() < 1e-6);
        // Invalid weights keep the lexical ranking untouched.
        assert_eq!(
            merge_retrieval_scores(vec![strong.clone()], Vec::new(), 0.0, 0.0, None, now),
            vec![strong]
        );
    }

    struct FixedVectorTier(Vec<crate::memory::VectorMatch>);

    #[async_trait::async_trait]
    impl MemoryVectorTier for FixedVectorTier {
        async fn index(&self, _entry: &MemoryEntry) -> Result<(), MemoryError> {
            Ok(())
        }

        async fn search(
            &self,
            _query: &str,
            _namespaces: &[String],
            _limit: usize,
        ) -> Result<Vec<crate::memory::VectorMatch>, MemoryError> {
            Ok(self.0.clone())
        }
    }

    /// Behaves like Qdrant with the namespace filter: keeps points whose
    /// namespace is requested, best score first, `limit` at most. Records
    /// the requested namespaces.
    struct FilteringVectorTier {
        points: Vec<(Uuid, String, f32)>,
        requested: std::sync::Mutex<Vec<Vec<String>>>,
    }

    #[async_trait::async_trait]
    impl MemoryVectorTier for FilteringVectorTier {
        async fn index(&self, _entry: &MemoryEntry) -> Result<(), MemoryError> {
            Ok(())
        }

        async fn search(
            &self,
            _query: &str,
            namespaces: &[String],
            limit: usize,
        ) -> Result<Vec<crate::memory::VectorMatch>, MemoryError> {
            self.requested.lock().unwrap().push(namespaces.to_vec());
            let mut hits = self
                .points
                .iter()
                .filter(|(_, namespace, _)| namespaces.contains(namespace))
                .map(|(id, namespace, score)| crate::memory::VectorMatch {
                    id: *id,
                    score: *score,
                    namespace: Some(namespace.clone()),
                })
                .collect::<Vec<_>>();
            hits.sort_by(|left, right| right.score.total_cmp(&left.score));
            hits.truncate(limit);
            Ok(hits)
        }
    }

    fn fact(store: &MemoryStore, namespace: &str, content: &str) -> MemoryEntry {
        store
            .store_entry(
                NewMemoryEntry {
                    namespace: namespace.to_owned(),
                    content: content.to_owned(),
                    memory_type: MemoryType::Fact,
                    source_request_id: None,
                },
                None,
            )
            .unwrap()
    }

    #[tokio::test]
    async fn vector_search_is_scoped_to_the_namespace_pair_and_foreign_hits_cannot_starve_it() {
        let store = Arc::new(MemoryStore::new(Path::new(":memory:")).unwrap());
        let mine = fact(&store, "user::vk-alpha", "Releases go out gradually to a small cohort");
        let project = fact(
            &store,
            "project::vk-alpha::repo",
            "The repository uses the canary pipeline for deploys",
        );
        // 100 better-scoring foreign points would fill a top-50 unfiltered search.
        let mut points = (0..100)
            .map(|index| (Uuid::new_v4(), format!("user::vk-other-{index}"), 0.99))
            .collect::<Vec<_>>();
        points.push((mine.id, mine.namespace.clone(), 0.8));
        points.push((project.id, project.namespace.clone(), 0.75));
        let tier = FilteringVectorTier {
            points,
            requested: std::sync::Mutex::new(Vec::new()),
        };
        let namespace = ResolvedNamespace {
            user_scope: "user::vk-alpha".to_owned(),
            context_scope: Some("project::vk-alpha::repo".to_owned()),
        };

        let merged = retrieve_with_vector_fallback(
            Arc::clone(&store),
            &tier,
            &namespace,
            "gradual release",
            Vec::new(),
            0.4,
            0.6,
            std::time::Duration::from_secs(5),
        )
        .await;

        assert_eq!(
            *tier.requested.lock().unwrap(),
            vec![vec![
                "user::vk-alpha".to_owned(),
                "project::vk-alpha::repo".to_owned()
            ]]
        );
        let mut ids = merged.iter().map(|memory| memory.entry.id).collect::<Vec<_>>();
        ids.sort();
        let mut expected = vec![mine.id, project.id];
        expected.sort();
        assert_eq!(ids, expected);
    }

    #[tokio::test]
    async fn deleted_superseded_and_foreign_ids_from_the_tier_are_never_injected() {
        let store = Arc::new(MemoryStore::new(Path::new(":memory:")).unwrap());
        let eligible = fact(&store, "user::vk-alpha", "Deploys use the canary pipeline first");
        let deleted = fact(&store, "user::vk-alpha", "Deploys used the legacy pipeline before");
        assert!(store.delete_entry(deleted.id).unwrap());
        let superseded = fact(&store, "user::vk-alpha", "Deploys go straight to production");
        store.mark_superseded(&[superseded.id], eligible.id).unwrap();
        let foreign = fact(&store, "user::vk-other", "Another tenant deploys with the canary pipeline");
        let foreign_payload = fact(&store, "user::vk-other", "Another tenant keeps canary notes");
        let matched = |id: Uuid, namespace: Option<&str>| crate::memory::VectorMatch {
            id,
            score: 0.9,
            namespace: namespace.map(str::to_owned),
        };
        // A misbehaving or legacy index that ignores the filter.
        let tier = FixedVectorTier(vec![
            matched(eligible.id, Some("user::vk-alpha")),
            matched(deleted.id, Some("user::vk-alpha")),
            matched(superseded.id, Some("user::vk-alpha")),
            matched(foreign.id, None),
            matched(foreign_payload.id, Some("user::vk-other")),
            matched(Uuid::new_v4(), Some("user::vk-alpha")),
        ]);
        let namespace = ResolvedNamespace {
            user_scope: "user::vk-alpha".to_owned(),
            context_scope: None,
        };

        let merged = retrieve_with_vector_fallback(
            Arc::clone(&store),
            &tier,
            &namespace,
            "canary pipeline",
            Vec::new(),
            0.4,
            0.6,
            std::time::Duration::from_secs(5),
        )
        .await;

        assert_eq!(
            merged.iter().map(|memory| memory.entry.id).collect::<Vec<_>>(),
            vec![eligible.id]
        );
    }

    #[tokio::test]
    async fn hybrid_and_vector_only_retrieval_rank_through_a_fake_tier() {
        let store = Arc::new(MemoryStore::new(Path::new(":memory:")).expect("store must open"));
        let new_entry = |namespace: &str, content: &str| {
            store
                .store_entry(
                    NewMemoryEntry {
                        namespace: namespace.to_owned(),
                        content: content.to_owned(),
                        memory_type: MemoryType::Fact,
                        source_request_id: None,
                    },
                    None,
                )
                .unwrap()
        };
        let lexical_hit = new_entry("user::hybrid", "Deploys use the canary pipeline first");
        let semantic = new_entry("user::hybrid", "Releases go out gradually to a small cohort");
        let foreign = new_entry("user::other", "Canary pipeline secrets for another tenant");
        let namespace = ResolvedNamespace {
            user_scope: "user::hybrid".to_owned(),
            context_scope: None,
        };
        let matches = |pairs: &[(Uuid, f32)]| {
            FixedVectorTier(
                pairs
                    .iter()
                    .map(|(id, score)| crate::memory::VectorMatch {
                        id: *id,
                        score: *score,
                        namespace: None,
                    })
                    .collect(),
            )
        };

        // Hybrid: the lexical hit matches 2 of 3 terms (lexical 1.0 × 0.8333).
        let lexical = store
            .retrieve("user::hybrid", None, "canary pipeline rollout", None)
            .unwrap();
        assert_eq!(lexical.len(), 1);
        let tier = matches(&[(semantic.id, 0.82), (lexical_hit.id, 0.74), (foreign.id, 0.95)]);
        let merged = retrieve_with_vector_fallback(
            Arc::clone(&store),
            &tier,
            &namespace,
            "canary pipeline rollout",
            lexical,
            0.4,
            0.6,
            std::time::Duration::from_secs(5),
        )
        .await;
        // Fresh entries at full importance: factor ≈ 1.0.
        // lexical hit: 0.4 × 0.8333 + 0.6 × 0.74 ≈ 0.7773; semantic: 0.6 × 0.82 = 0.492.
        // The other namespace's vector match is dropped.
        assert_eq!(
            merged.iter().map(|memory| memory.entry.id).collect::<Vec<_>>(),
            vec![lexical_hit.id, semantic.id]
        );
        assert!((merged[0].final_score - (0.4 * (5.0 / 6.0) + 0.6 * 0.74)).abs() < 1e-4);
        assert!((merged[1].final_score - 0.6 * 0.82).abs() < 1e-4);

        // Vector-only: no lexical candidates; similarity alone ranks.
        let tier = matches(&[(lexical_hit.id, 0.74), (semantic.id, 0.82)]);
        let vector_only = retrieve_with_vector_fallback(
            Arc::clone(&store),
            &tier,
            &namespace,
            "gradual release",
            Vec::new(),
            0.4,
            0.6,
            std::time::Duration::from_secs(5),
        )
        .await;
        assert_eq!(
            vector_only.iter().map(|memory| memory.entry.id).collect::<Vec<_>>(),
            vec![semantic.id, lexical_hit.id]
        );
        assert!(vector_only.iter().all(|memory| memory.lexical_score == 0.0));
    }

    #[test]
    fn embedding_query_keeps_leading_characters_on_char_boundaries() {
        assert_eq!(embedding_query("newest\nolder", 0), "newest\nolder");
        assert_eq!(embedding_query("newest\nolder", 6), "newest");
        assert_eq!(embedding_query("界界界", 2), "界界");
        assert_eq!(embedding_query("界界界", 10), "界界界");
        assert_eq!(embedding_query("", 3), "");
    }

    #[test]
    fn injected_block_is_extracted_and_removed_for_every_placement() {
        let block = format_memories(&[
            scored(1, MemoryType::Fact, "Keep [End memories] literally.", 1.0),
            scored(2, MemoryType::Decision, "The release ships on Tuesday.", 0.9),
        ])
        .unwrap();
        let layouts = [
            (
                InjectionStrategy::SystemPromptPrefix,
                vec![message("system", json!("Existing.")), message("user", json!("Question"))],
            ),
            (
                InjectionStrategy::SystemPromptPrefix,
                vec![message("user", json!("Question"))],
            ),
            (
                InjectionStrategy::SystemPromptPrefix,
                vec![
                    message("system", json!([{"type": "text", "text": "Existing."}])),
                    message("user", json!("Question")),
                ],
            ),
            (
                InjectionStrategy::SyntheticMessage,
                vec![
                    message("system", json!("Existing.")),
                    message("assistant", json!("Earlier.")),
                    message("user", json!("Question")),
                ],
            ),
        ];
        for (strategy, messages) in layouts {
            let original = request(messages);
            let mut injected = original.clone();
            inject_formatted(&mut injected, strategy, block.clone());
            assert_eq!(extract_injected_block(&injected), Some(block.clone()));
            assert_eq!(remove_injected_block(&mut injected), Some(block.clone()));
            assert_eq!(
                serde_json::to_value(&injected.messages).unwrap(),
                serde_json::to_value(&original.messages).unwrap()
            );
            assert_eq!(extract_injected_block(&injected), None);
        }
    }

    #[test]
    fn injected_block_reflects_later_rewrites_and_ignores_other_messages() {
        let block = format_memories(&[scored(1, MemoryType::Fact, "Card 4111 expires soon.", 1.0)])
            .unwrap();
        let mut injected = request(vec![
            message("user", json!("[Recalled memories]\n- [fact] user text\n[End memories]")),
            message("system", json!("[Recalled memories] without a footer")),
            message("system", json!(format!("{block}\n\nExisting."))),
        ]);
        // A guardrail pass rewrote part of the envelope.
        injected.messages[2].content =
            json!("[Recalled memories]\n- [fact] Card <<PII_1>> expires soon.\n[End memories]\n\nExisting.");
        assert_eq!(
            extract_injected_block(&injected).as_deref(),
            Some("[Recalled memories]\n- [fact] Card <<PII_1>> expires soon.\n[End memories]")
        );
        assert!(remove_injected_block(&mut injected).is_some());
        assert_eq!(injected.messages.len(), 3);
        assert_eq!(injected.messages[2].content, json!("Existing."));
        assert_eq!(extract_injected_block(&request(vec![message("user", json!("Hi"))])), None);
    }
}
