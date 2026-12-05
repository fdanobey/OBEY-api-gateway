//! Serde request/response types for the Codex Search feature.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Arguments for the `codex_search` tool.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CodexSearchArgs {
    pub q: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domains: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recency: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_length: Option<ResponseLength>,
}

/// Arguments for the `codex_web` tool.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CodexWebArgs {
 #[serde(default, skip_serializing_if = "Option::is_none")]
 pub session_id: Option<String>,
 #[serde(default, skip_serializing_if = "Option::is_none")]
 pub commands: Option<CodexWebCommands>,
 #[serde(default, skip_serializing_if = "Option::is_none")]
 pub response_length: Option<ResponseLength>,
 /// Gateway-unknown command keys captured during normalization
 /// (see [`normalize_web_args`]); forwarded verbatim upstream, never
 /// part of the wire format.
 #[serde(default, skip_serializing)]
 pub unknown_commands: Option<serde_json::Map<String, Value>>,
}

/// Command object for `codex_web`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CodexWebCommands {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_query: Option<Vec<SearchQueryCommand>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open: Option<Vec<OpenCommand>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub find: Option<Vec<FindCommand>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub click: Option<Vec<ClickCommand>>,
}

/// A single search-query command.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SearchQueryCommand {
    pub q: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domains: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recency: Option<u32>,
}

/// An open command referencing a result by `ref_id`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OpenCommand {
    pub ref_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lineno: Option<u32>,
}

/// A find-in-page command.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FindCommand {
    pub ref_id: String,
    pub pattern: String,
}

/// A click command referencing a result by `ref_id`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ClickCommand {
    pub ref_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<u32>,
}

/// Response length hint for `codex_web`. Known values are `short`, `medium`,
/// `long`. Unknown string values are preserved verbatim for forward
/// compatibility.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResponseLength(String);

impl ResponseLength {
    pub fn short() -> Self {
        Self("short".to_string())
    }
    pub fn medium() -> Self {
        Self("medium".to_string())
    }
    #[allow(dead_code)]
    pub fn long() -> Self {
        Self("long".to_string())
    }
    #[allow(dead_code)]
    pub fn as_str(&self) -> &str {
        &self.0
    }
    #[allow(dead_code)]
    pub fn from_string(s: String) -> Self {
        Self(s)
    }
}

impl Serialize for ResponseLength {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for ResponseLength {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        Ok(Self(s))
    }
}

/// Upstream search API request body.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CodexSearchRequest {
    pub id: String,
    pub model: String,
    pub commands: CodexSearchRequestCommands,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Commands for the upstream search request.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CodexSearchRequestCommands {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_query: Option<Vec<SearchQueryCommand>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open: Option<Vec<OpenCommand>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub find: Option<Vec<FindCommand>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub click: Option<Vec<ClickCommand>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_length: Option<ResponseLength>,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Upstream search response (opaque, untrusted).
#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CodexSearchResponse {
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Result returned by the search executor.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolResult {
 pub content: String,
 pub is_error: bool,
 #[serde(default, skip_serializing_if = "Option::is_none")]
 pub session_id: Option<String>,
}

/// Top-level argument keys that are not commands.
const NON_COMMAND_KEYS: [&str; 3] = ["session_id", "commands", "response_length"];

/// Merge top-level command fields into nested `commands` per-field
/// (nested wins on conflict, None takes the other side).
fn merge_commands(nested: CodexWebCommands, top_level: CodexWebCommands) -> CodexWebCommands {
 CodexWebCommands {
 search_query: nested.search_query.or(top_level.search_query),
 open: nested.open.or(top_level.open),
 find: nested.find.or(top_level.find),
 click: nested.click.or(top_level.click),
 }
}

/// Parse a JSON object (a nested `commands` object, or the whole
/// argument object in the canonical top-level form) into known command
/// fields, collecting every other key into `unknown` verbatim.
/// `path_prefix` seeds field paths in error messages ("commands." for
/// the nested form, "" for the top level).
fn parse_commands_object(
 object: &serde_json::Map<String, Value>,
 path_prefix: &str,
 skip_filled: Option<&CodexWebCommands>,
) -> Result<(CodexWebCommands, serde_json::Map<String, Value>), String> {
 let mut commands = CodexWebCommands {
 search_query: None,
 open: None,
 find: None,
 click: None,
 };
 if let Some(pre) = skip_filled {
 commands.search_query = pre.search_query.clone();
 commands.open = pre.open.clone();
 commands.find = pre.find.clone();
 commands.click = pre.click.clone();
 }
 let mut unknown = serde_json::Map::new();
 for (key, value) in object {
 match key.as_str() {
 "search_query" if commands.search_query.is_none() => {
 commands.search_query =
 parse_command_vec::<SearchQueryCommand>(value, path_prefix, "search_query")?;
 }
 "open" if commands.open.is_none() => {
 commands.open = parse_command_vec::<OpenCommand>(value, path_prefix, "open")?;
 }
 "find" if commands.find.is_none() => {
 commands.find = parse_command_vec::<FindCommand>(value, path_prefix, "find")?;
 }
 "click" if commands.click.is_none() => {
 commands.click = parse_command_vec::<ClickCommand>(value, path_prefix, "click")?;
 }
 "search_query" | "open" | "find" | "click" => {}
 _ => {
 unknown.insert(key.clone(), value.clone());
 }
 }
 }
 Ok((commands, unknown))
}

/// Deserialize one command array, naming the field path and element
/// index in errors. JSON null parses to None, matching
/// `Option<Vec<_>>` semantics.
fn parse_command_vec<T: serde::de::DeserializeOwned>(
 value: &Value,
 path_prefix: &str,
 key: &str,
) -> Result<Option<Vec<T>>, String> {
 match value {
 Value::Null => Ok(None),
 Value::Array(items) => {
 let mut parsed = Vec::with_capacity(items.len());
 for (index, item) in items.iter().enumerate() {
 let command: T = serde_json::from_value(item.clone())
 .map_err(|e| format!("{}{}[{}]: {}", path_prefix, key, index, e))?;
 parsed.push(command);
 }
 Ok(Some(parsed))
 }
 other => Err(format!(
 "{}{}: {}",
 path_prefix,
 key,
 invalid_type(other, "a sequence")
 )),
 }
}

/// True when any known command field is present.
fn has_any_command(commands: &CodexWebCommands) -> bool {
 commands.search_query.is_some()
 || commands.open.is_some()
 || commands.find.is_some()
 || commands.click.is_some()
}

/// Normalize `codex_web` tool arguments from the JSON value the model
/// provided. Accepts the nested `commands: {...}` form and the canonical
/// Codex `web.run` top-level form (`search_query`/`open`/`find`/`click`
/// at the top level), merges both when both are present (nested wins),
/// and captures gateway-unknown command keys in
/// [`CodexWebArgs::unknown_commands`] for verbatim forwarding.
/// An argument object with no commands of any form normalizes to
/// `commands: None, unknown_commands: None`; empty-commands rejection
/// stays the executor's job.
pub fn normalize_web_args(value: &Value) -> Result<CodexWebArgs, String> {
 let object = match value {
 Value::Object(map) => map,
 _ => return Err("arguments: expected object".to_string()),
 };

 // Nested form first (today's wire behavior).
 if let Ok(mut args) = serde_json::from_value::<CodexWebArgs>(value.clone()) {
 return match object.get("commands") {
 Some(Value::Object(commands_object)) => {
 // Nested form parsed; scan the top level for command keys and
 // merge (nested fields win, None takes the other side).
 let (nested_commands, nested_unknown) =
 parse_commands_object(commands_object, "commands.", None)?;
 let (top_commands, mut top_unknown) =
 parse_commands_object(object, "", Some(&nested_commands))?;
 for key in NON_COMMAND_KEYS {
 top_unknown.remove(key);
 }
 let merged = merge_commands(nested_commands, top_commands);
 args.commands = if has_any_command(&merged) {
 Some(merged)
 } else {
 None
 };
 let mut unknown = nested_unknown;
 for (key, value) in top_unknown {
 unknown.entry(key).or_insert(value);
 }
 args.unknown_commands = if unknown.is_empty() { None } else { Some(unknown) };
 Ok(args)
 }
 // `commands` absent or null: scan the top level for command keys.
 _ => normalize_web_args_top_level(&args, object),
 };
 }

 // The nested form failed: `commands` is not an object, a known
 // command field is malformed, or `session_id`/`response_length` are
 // junk. Surface the offending field where possible; the top-level
 // scan still runs so canonical top-level calls are not blocked.
 match object.get("commands") {
 Some(Value::Object(commands_object)) => {
 let (commands, nested_unknown) = parse_commands_object(commands_object, "commands.", None)?;
 let base = CodexWebArgs {
 session_id: None,
 commands: Some(commands),
 response_length: None,
 unknown_commands: if nested_unknown.is_empty() {
 None
 } else {
 Some(nested_unknown)
 },
 };
 let mut filtered = object.clone();
 if parse_optional_field::<String>(object, "session_id").is_err() {
 filtered.remove("session_id");
 }
 if parse_optional_field::<ResponseLength>(object, "response_length").is_err() {
 filtered.remove("response_length");
 }
 normalize_web_args_top_level(&base, &filtered)
 }
 Some(non_object) => Err(format!("commands: {}", invalid_value_type(non_object))),
 None => normalize_web_args_top_level(
 &CodexWebArgs {
 session_id: None,
 commands: None,
 response_length: None,
 unknown_commands: None,
 },
 object,
 ),
 }
}

/// See [`normalize_web_args`]; scans top-level command keys and merges
/// them over `base` (nested fields, when present, win).
fn normalize_web_args_top_level(
 base: &CodexWebArgs,
 object: &serde_json::Map<String, Value>,
) -> Result<CodexWebArgs, String> {
 let (top_commands, mut unknown) = parse_commands_object(object, "", base.commands.as_ref())?;
 for key in NON_COMMAND_KEYS {
 unknown.remove(key);
 }
 let session_id = parse_optional_field::<String>(object, "session_id")?;
 let response_length = parse_optional_field::<ResponseLength>(object, "response_length")?;
 let merged = match &base.commands {
 Some(nested) => merge_commands(nested.clone(), top_commands),
 None => top_commands,
 };
 unknown.extend(base.unknown_commands.clone().unwrap_or_default());
 Ok(CodexWebArgs {
 session_id: base.session_id.clone().or(session_id),
 commands: if has_any_command(&merged) {
 Some(merged)
 } else {
 None
 },
 response_length: base.response_length.clone().or(response_length),
 unknown_commands: if unknown.is_empty() { None } else { Some(unknown) },
 })
}

/// Deserialize an optional top-level field, naming it in errors.
fn parse_optional_field<T: serde::de::DeserializeOwned>(
 object: &serde_json::Map<String, Value>,
 key: &str,
) -> Result<Option<T>, String> {
 match object.get(key) {
 None | Some(Value::Null) => Ok(None),
 Some(value) => serde_json::from_value(value.clone())
 .map(Some)
 .map_err(|e| format!("{}: {}", key, e)),
 }
}

/// serde-style type description for a JSON value that was expected to
/// be `expected`.
fn invalid_type(value: &Value, expected: &str) -> String {
 let found = match value {
 Value::Null => "null",
 Value::Bool(_) => "boolean",
 Value::Number(_) => "integer",
 Value::String(_) => "string",
 Value::Array(_) => "sequence",
 Value::Object(_) => "map",
 };
 format!("invalid type: {}, expected {}", found, expected)
}

/// serde-style type description for a non-object `commands` value.
fn invalid_value_type(value: &Value) -> String {
 match value {
 Value::Object(_) => "invalid type: map, expected a map".to_string(),
 other => invalid_type(other, "a map"),
 }
}

#[cfg(test)]
mod property_tests {
    use super::*;
    use proptest::collection::vec;
    use proptest::option;
    use proptest::prelude::*;

    fn nonempty_id() -> impl Strategy<Value = String> {
        "[a-zA-Z0-9_\\-]{1,64}"
    }

    fn query_text() -> impl Strategy<Value = String> {
        "[a-z0-9 .,!?]{1,200}"
    }

    fn domains_strategy() -> impl Strategy<Value = Vec<String>> {
        vec(nonempty_id(), 0..5)
    }

    fn search_query_command_strategy() -> impl Strategy<Value = SearchQueryCommand> {
        (
            query_text(),
            option::of(domains_strategy()),
            option::of(0u32..10000),
        )
            .prop_map(|(q, domains, recency)| SearchQueryCommand {
                q,
                domains,
                recency,
            })
    }

fn open_command_strategy() -> impl Strategy<Value = OpenCommand> {
    (nonempty_id(), option::of(0u32..10000))
        .prop_map(|(ref_id, lineno)| OpenCommand { ref_id, lineno })
}

    fn find_command_strategy() -> impl Strategy<Value = FindCommand> {
        (nonempty_id(), query_text()).prop_map(|(ref_id, pattern)| FindCommand { ref_id, pattern })
    }

fn click_command_strategy() -> impl Strategy<Value = ClickCommand> {
    (nonempty_id(), option::of(0u32..10000))
        .prop_map(|(ref_id, id)| ClickCommand { ref_id, id })
}

    fn response_length_strategy() -> impl Strategy<Value = ResponseLength> {
        any::<String>().prop_map(ResponseLength::from_string)
    }

    fn search_request_commands_strategy() -> impl Strategy<Value = CodexSearchRequestCommands> {
        (
            option::of(vec(search_query_command_strategy(), 0..4)),
            option::of(vec(open_command_strategy(), 0..4)),
            option::of(vec(find_command_strategy(), 0..4)),
            option::of(vec(click_command_strategy(), 0..4)),
            option::of(response_length_strategy()),
        )
            .prop_map(|(search_query, open, find, click, response_length)| {
                CodexSearchRequestCommands {
                    search_query,
                    open,
                    find,
                    click,
                    response_length,
                    extra: serde_json::Map::new(),
                }
            })
    }

fn search_request_strategy() -> impl Strategy<Value = CodexSearchRequest> {
    (
        nonempty_id(),
        nonempty_id(),
        search_request_commands_strategy(),
    )
    .prop_map(|(id, model, commands)| CodexSearchRequest {
        id,
        model,
        commands,
        extra: serde_json::Map::new(),
    })
}

    fn json_value_strategy() -> impl Strategy<Value = serde_json::Value> {
        prop_oneof![
            any::<String>().prop_map(serde_json::Value::String),
            any::<bool>().prop_map(serde_json::Value::Bool),
            any::<i64>().prop_map(|n| serde_json::Value::Number(serde_json::Number::from(n))),
            any::<f64>().prop_map(|n| {
                serde_json::Number::from_f64(n)
                    .map(serde_json::Value::Number)
                    .unwrap_or(serde_json::Value::Null)
            }),
        ]
    }

    fn json_object_strategy(
        max_depth: u32,
    ) -> impl Strategy<Value = serde_json::Map<String, serde_json::Value>> {
        prop_oneof![
            json_value_strategy().prop_map(|v| {
                let mut m = serde_json::Map::new();
                m.insert("k".to_string(), v);
                m
            }),
            if max_depth == 0 {
                json_value_strategy()
                    .prop_map(|v| {
                        let mut m = serde_json::Map::new();
                        m.insert("k".to_string(), v);
                        m
                    })
                    .boxed()
            } else {
                json_object_strategy(max_depth - 1)
                    .prop_map(|inner| {
                        let mut m = serde_json::Map::new();
                        m.insert("nested".to_string(), serde_json::Value::Object(inner));
                        m
                    })
                    .boxed()
            },
        ]
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(100))]

        // Feature: codex-search, Property 1: Request serialization round-trip
        #[test]
        fn prop_request_round_trip(req in search_request_strategy()) {
            let json = serde_json::to_value(&req).unwrap();
            let back: CodexSearchRequest = serde_json::from_value(json).unwrap();
            prop_assert_eq!(req, back);
        }

        // Feature: codex-search, Property 2: Response JSON round-trip
        #[test]
        fn prop_response_round_trip(obj in json_object_strategy(3)) {
            let original = serde_json::Value::Object(obj.clone());
            let resp: CodexSearchResponse = serde_json::from_value(original).unwrap();
            let serialized = serde_json::to_value(&resp).unwrap();
            if let serde_json::Value::Object(serialized_obj) = serialized {
                for (key, value) in &obj {
                    prop_assert!(
                        serialized_obj.contains_key(key),
                        "missing key: {}",
                        key
                    );
                    prop_assert_eq!(serialized_obj.get(key), Some(value));
                }
            } else {
                prop_assert!(false, "serialized response is not an object");
            }
        }

        // Feature: codex-search, Property 8: Absent optional fields remain absent
        #[test]
        fn prop_absent_optional_fields(q in query_text()) {
    let args = CodexSearchArgs {
        q,
        domains: None,
        recency: None,
        response_length: None,
    };
            let json = serde_json::to_value(&args).unwrap();
            if let serde_json::Value::Object(map) = &json {
                prop_assert!(
                    !map.contains_key("domains"),
                    "domains should be absent when None"
                );
                prop_assert!(
                    !map.contains_key("recency"),
                    "recency should be absent when None"
                );
            } else {
                prop_assert!(false, "serialized args is not an object");
            }
        }

 // Feature: codex-search, Property 9: Unknown enum values survive round-trip
 #[test]
 fn prop_unknown_enum_values(s in "[a-zA-Z0-9_\\-]{1,40}") {
 let rl = ResponseLength::from_string(s.clone());
 let json = serde_json::to_value(&rl).unwrap();
 let back: ResponseLength = serde_json::from_value(json).unwrap();
 prop_assert_eq!(back.as_str(), s);
 }

 // Feature: codex-web, Property 1: top-level form round-trips
 #[test]
 fn prop_web_args_top_level_round_trip(
 session_id in option::of(nonempty_id()),
 search_query in option::of(vec(query_text(), 1..4)),
 response_length in option::of(response_length_strategy()),
 ) {
 let mut object = serde_json::Map::new();
 if let Some(session_id) = &session_id {
 object.insert(
 "session_id".to_string(),
 serde_json::Value::String(session_id.clone()),
 );
 }
 if let Some(queries) = &search_query {
 object.insert(
 "search_query".to_string(),
 serde_json::json!(queries
 .iter()
 .map(|q| serde_json::json!({"q": q}))
 .collect::<Vec<_>>()),
 );
 }
 if let Some(rl) = &response_length {
 object.insert("response_length".to_string(), serde_json::json!(rl.as_str()));
 }
 let args = normalize_web_args(&serde_json::Value::Object(object)).unwrap();
 prop_assert_eq!(args.session_id, session_id);
 prop_assert_eq!(
 args.commands.as_ref().and_then(|c| c.search_query.as_ref().map(|v| {
 v.iter().map(|cmd| cmd.q.clone()).collect::<Vec<_>>()
 })),
 search_query.clone()
 );
 prop_assert_eq!(
 args.response_length.as_ref().map(|rl| rl.as_str().to_string()),
 response_length.map(|rl| rl.as_str().to_string())
 );
 prop_assert!(args.unknown_commands.is_none());
 }

 // Feature: codex-web, Property 2: nested form round-trips
 #[test]
 fn prop_web_args_nested_round_trip(
 session_id in option::of(nonempty_id()),
 search_query in option::of(vec(query_text(), 1..4)),
 response_length in option::of(response_length_strategy()),
 ) {
 let mut object = serde_json::Map::new();
 if let Some(session_id) = &session_id {
 object.insert(
 "session_id".to_string(),
 serde_json::Value::String(session_id.clone()),
 );
 }
 let mut commands = serde_json::Map::new();
 if let Some(queries) = &search_query {
 commands.insert(
 "search_query".to_string(),
 serde_json::json!(queries
 .iter()
 .map(|q| serde_json::json!({"q": q}))
 .collect::<Vec<_>>()),
 );
 }
 object.insert(
 "commands".to_string(),
 serde_json::Value::Object(commands),
 );
 if let Some(rl) = &response_length {
 object.insert("response_length".to_string(), serde_json::json!(rl.as_str()));
 }
 let args = normalize_web_args(&serde_json::Value::Object(object)).unwrap();
 prop_assert_eq!(args.session_id, session_id);
 prop_assert_eq!(
 args.commands.as_ref().and_then(|c| c.search_query.as_ref().map(|v| {
 v.iter().map(|cmd| cmd.q.clone()).collect::<Vec<_>>()
 })),
 search_query.clone()
 );
 prop_assert_eq!(
 args.response_length.as_ref().map(|rl| rl.as_str().to_string()),
 response_length.map(|rl| rl.as_str().to_string())
 );
 prop_assert!(args.unknown_commands.is_none());
 }
 }
}

#[cfg(test)]
mod normalize_web_args_tests {
 use super::*;

 fn search_query(q: &str) -> CodexWebCommands {
 CodexWebCommands {
 search_query: Some(vec![SearchQueryCommand {
 q: q.to_string(),
 domains: None,
 recency: None,
 }]),
 open: None,
 find: None,
 click: None,
 }
 }

 #[test]
 fn nested_form_parses_unchanged() {
 let value = serde_json::json!({
 "session_id": "sess-1",
 "commands": {"search_query": [{"q": "rust async"}]},
 "response_length": "short"
 });
 let args = normalize_web_args(&value).unwrap();
 assert_eq!(args.session_id.as_deref(), Some("sess-1"));
 assert_eq!(args.commands, Some(search_query("rust async")));
 assert_eq!(args.response_length, Some(ResponseLength::short()));
 assert!(args.unknown_commands.is_none());
 }

 #[test]
 fn top_level_form_parses_like_nested() {
 let value = serde_json::json!({
 "session_id": "sess-2",
 "search_query": [{"q": "tokio select"}],
 "response_length": "medium"
 });
 let args = normalize_web_args(&value).unwrap();
 assert_eq!(args.session_id.as_deref(), Some("sess-2"));
 assert_eq!(
 args.commands,
 Some(CodexWebCommands {
 search_query: Some(vec![SearchQueryCommand {
 q: "tokio select".to_string(),
 domains: None,
 recency: None,
 }]),
 open: None,
 find: None,
 click: None,
 })
 );
 assert_eq!(args.response_length, Some(ResponseLength::medium()));
 assert!(args.unknown_commands.is_none());
 }

 #[test]
 fn both_forms_merge_with_nested_precedence() {
 let value = serde_json::json!({
 "commands": {
 "search_query": [{"q": "nested wins"}],
 "open": [{"ref_id": "9"}]
 },
 "search_query": [{"q": "top loses"}],
 "find": [{"ref_id": "2", "pattern": "nested absent so top used"}]
 });
 let args = normalize_web_args(&value).unwrap();
 let commands = args.commands.unwrap();
 assert_eq!(
 commands.search_query.map(|v| v[0].q.clone()),
 Some("nested wins".to_string())
 );
 assert_eq!(commands.open.as_ref().map(|v| v.len()), Some(1));
 assert_eq!(
 commands.find.as_ref().map(|v| v[0].pattern.clone()),
 Some("nested absent so top used".to_string())
 );
 assert!(commands.click.is_none());
 assert!(args.unknown_commands.is_none());
 }

 #[test]
 fn empty_object_normalizes_to_no_commands() {
 let args = normalize_web_args(&serde_json::json!({})).unwrap();
 assert!(args.commands.is_none());
 assert!(args.unknown_commands.is_none());
 assert!(args.session_id.is_none());
 assert!(args.response_length.is_none());
 }

 #[test]
 fn non_object_arguments_rejected() {
 let err = normalize_web_args(&serde_json::json!("nope")).unwrap_err();
 assert_eq!(err, "arguments: expected object");
 }

 #[test]
 fn string_commands_rejected_with_field_name() {
 let value = serde_json::json!({"commands": "oops"});
 let err = normalize_web_args(&value).unwrap_err();
 assert!(err.starts_with("commands:"), "got: {}", err);
 }

 #[test]
 fn junk_session_id_rejected_with_field_name() {
 let value = serde_json::json!({"session_id": 42, "search_query": [{"q": "x"}]});
 let err = normalize_web_args(&value).unwrap_err();
 assert!(err.starts_with("session_id:"), "got: {}", err);
 }

 #[test]
 fn junk_command_entry_rejected_with_field_path() {
 let value = serde_json::json!({
 "commands": {"search_query": [{"q": 7}]}
 });
 let err = normalize_web_args(&value).unwrap_err();
 assert!(
 err.starts_with("commands.search_query[0]:"),
 "got: {}",
 err
 );
 }

 #[test]
 fn junk_top_level_command_entry_rejected_with_field_name() {
 let value = serde_json::json!({"search_query": [{"q": 7}]});
 let err = normalize_web_args(&value).unwrap_err();
 assert!(err.starts_with("search_query[0]:"), "got: {}", err);
 }

 #[test]
 fn unknown_top_level_keys_captured() {
 let value = serde_json::json!({
 "session_id": "s",
 "search_query": [{"q": "rust"}],
 "finance": {"ticker": "AAPL"}
 });
 let args = normalize_web_args(&value).unwrap();
 assert_eq!(args.commands, Some(search_query("rust")));
 let unknown = args.unknown_commands.unwrap();
 assert_eq!(unknown.get("finance"), Some(&serde_json::json!({"ticker": "AAPL"})));
 }

 #[test]
 fn unknown_nested_command_keys_captured() {
 let value = serde_json::json!({
 "commands": {
 "search_query": [{"q": "rust"}],
 "weather": {"city": "Oslo"}
 }
 });
 let args = normalize_web_args(&value).unwrap();
 assert_eq!(args.commands, Some(search_query("rust")));
 let unknown = args.unknown_commands.unwrap();
 assert_eq!(
 unknown.get("weather"),
 Some(&serde_json::json!({"city": "Oslo"}))
 );
 }

 #[test]
 fn unknown_keys_from_both_forms_merged() {
 let value = serde_json::json!({
 "commands": {"sports": {"league": "NFL"}},
 "finance": {"ticker": "AAPL"}
 });
 let args = normalize_web_args(&value).unwrap();
 let unknown = args.unknown_commands.unwrap();
 assert_eq!(
 unknown.get("sports"),
 Some(&serde_json::json!({"league": "NFL"}))
 );
 assert_eq!(
 unknown.get("finance"),
 Some(&serde_json::json!({"ticker": "AAPL"}))
 );
 }

 #[test]
 fn unknown_only_produces_commands_none() {
 let value = serde_json::json!({"finance": {"ticker": "AAPL"}});
 let args = normalize_web_args(&value).unwrap();
 assert!(args.commands.is_none());
 assert!(args.unknown_commands.unwrap().contains_key("finance"));
 }

 #[test]
 fn round_trip_unchanged_when_unknown_commands_none() {
 let args = CodexWebArgs {
 session_id: Some("sess-rt".to_string()),
 commands: Some(search_query("round trip")),
 response_length: Some(ResponseLength::short()),
 unknown_commands: None,
 };
 let json = serde_json::to_value(&args).unwrap();
 assert_eq!(
 json,
 serde_json::json!({
 "session_id": "sess-rt",
 "commands": {"search_query": [{"q": "round trip"}]},
 "response_length": "short"
 })
 );
 let back = normalize_web_args(&json).unwrap();
 assert_eq!(back, args);
 }

#[test]
fn string_commands_errors_even_with_top_level_commands() {
 // A non-object `commands` is a parse failure (naming the field),
 // even when canonical top-level command keys accompany it.
 let value = serde_json::json!({
 "commands": "oops",
 "search_query": [{"q": "blocked by junk commands"}]
 });
 let err = normalize_web_args(&value).unwrap_err();
 assert!(err.starts_with("commands:"), "got: {}", err);
}

#[test]
fn unknown_key_collision_nested_wins() {
 let value = serde_json::json!({
 "commands": {
 "search_query": [{"q": "nested"}],
 "finance": {"a": 1}
 },
 "finance": {"b": 2}
 });
 let args = normalize_web_args(&value).unwrap();
 assert_eq!(args.commands, Some(search_query("nested")));
 let unknown = args.unknown_commands.unwrap();
 assert_eq!(unknown.get("finance"), Some(&serde_json::json!({"a": 1})));
}

#[test]
fn fallback_path_preserves_nested_unknown_keys() {
 let value = serde_json::json!({
 "session_id": 42,
 "commands": {
 "search_query": [{"q": "x"}],
 "finance": {"a": 1}
 }
 });
 let args = normalize_web_args(&value).unwrap();
 assert_eq!(args.commands, Some(search_query("x")));
 let unknown = args.unknown_commands.unwrap();
 assert_eq!(unknown.get("finance"), Some(&serde_json::json!({"a": 1})));
}

#[test]
fn malformed_top_level_command_ignored_when_nested_wins() {
 let value = serde_json::json!({
 "commands": {"search_query": [{"q": "x"}]},
 "search_query": "junk"
 });
 let args = normalize_web_args(&value).unwrap();
 let commands = args.commands.unwrap();
 assert_eq!(
 commands.search_query.map(|v| v[0].q.clone()),
 Some("x".to_string())
 );
}

#[test]
fn malformed_top_level_command_ignored_when_nested_wins_in_fallback() {
 let value = serde_json::json!({
 "session_id": 42,
 "commands": {"search_query": [{"q": "x"}]},
 "search_query": "junk"
 });
 let args = normalize_web_args(&value).unwrap();
 let commands = args.commands.unwrap();
 assert_eq!(
 commands.search_query.map(|v| v[0].q.clone()),
 Some("x".to_string())
 );
 }
}
