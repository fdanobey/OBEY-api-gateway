//! Executable checks for the YAML examples in `wiki/Persistent-Memory.md`
//! (ledger D09).
//!
//! Every ```yaml block that mentions `memory:` must parse, keep every key
//! at a known top-level position (a mis-indented memory key would show up
//! as an unknown root key), deserialize into `MemoryConfig`
//! (`deny_unknown_fields`) and pass its validation. Blocks with other
//! sections are also parsed as a full `Config` and validated.

use ai_gateway::config::Config;
use ai_gateway::memory::MemoryConfig;
use serde_yaml::{Mapping, Value};

const WIKI: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../wiki/Persistent-Memory.md"
));

const KNOWN_ROOT_KEYS: [&str; 5] = [
    "memory",
    "providers",
    "model_groups",
    "guardrails",
    "virtual_keys",
];

/// `(first line number, block text)` of every ```yaml block containing `memory:`.
fn memory_yaml_blocks(markdown: &str) -> Vec<(usize, String)> {
    let mut blocks = Vec::new();
    let mut current: Option<(usize, String)> = None;
    for (index, line) in markdown.lines().enumerate() {
        match current.as_mut() {
            None if line.trim() == "```yaml" => current = Some((index + 2, String::new())),
            None => {}
            Some(_) if line.trim() == "```" => {
                let (start, text) = current.take().expect("block is open");
                if text.contains("memory:") {
                    blocks.push((start, text));
                }
            }
            Some((_, text)) => {
                text.push_str(line);
                text.push('\n');
            }
        }
    }
    assert!(current.is_none(), "unterminated ```yaml block in the wiki");
    blocks
}

fn validate_full_config(line: usize, root: &Mapping) {
    let mut config = root.clone();
    let key = |name: &str| Value::String(name.to_owned());
    if !config.contains_key(key("server")) {
        let mut server = Mapping::new();
        server.insert(key("host"), key("127.0.0.1"));
        server.insert(key("port"), Value::Number(8080.into()));
        config.insert(key("server"), Value::Mapping(server));
    }
    // A fragment that shows only `memory` and `guardrails` still needs the
    // provider and model group every gateway config must have.
    let fixtures = [
        (
            "providers",
            "- {name: docs-fixture, type: openai, base_url: 'https://api.openai.com/v1'}",
        ),
        (
            "model_groups",
            "- {name: docs-fixture, models: [{provider: docs-fixture, model: gpt-4.1-mini}]}",
        ),
    ];
    for (section, fixture) in fixtures {
        if !config.contains_key(key(section)) {
            config.insert(key(section), serde_yaml::from_str(fixture).unwrap());
        }
    }
    let config: Config = serde_yaml::from_value(Value::Mapping(config))
        .unwrap_or_else(|error| panic!("wiki block at line {line} is not a valid Config: {error}"));
    if let Err(errors) = config.validate() {
        panic!("wiki block at line {line} fails Config validation: {errors:?}");
    }
}

#[test]
fn every_wiki_memory_yaml_example_parses_and_validates() {
    let blocks = memory_yaml_blocks(WIKI);
    assert!(
        blocks.len() >= 6,
        "expected the wiki's memory YAML examples, found {}",
        blocks.len()
    );
    let mut memory_sections = 0;
    for (line, text) in &blocks {
        let value: Value = serde_yaml::from_str(text)
            .unwrap_or_else(|error| panic!("wiki block at line {line} is not YAML: {error}"));
        let root = value
            .as_mapping()
            .unwrap_or_else(|| panic!("wiki block at line {line} is not a mapping"));
        for root_key in root.keys() {
            let name = root_key.as_str().unwrap_or_default();
            assert!(
                KNOWN_ROOT_KEYS.contains(&name),
                "wiki block at line {line} has unexpected top-level key {root_key:?}; is a memory key mis-indented?"
            );
        }
        if let Some(memory) = root.get("memory") {
            memory_sections += 1;
            let memory: MemoryConfig =
                serde_yaml::from_value(memory.clone()).unwrap_or_else(|error| {
                    panic!("wiki block at line {line}: invalid memory section: {error}")
                });
            if let Err(errors) = memory.validate() {
                panic!("wiki block at line {line}: memory section fails validation: {errors:?}");
            }
        }
        if root.keys().any(|key| key.as_str() != Some("memory")) {
            validate_full_config(*line, root);
        }
    }
    assert!(
        memory_sections >= 5,
        "found {memory_sections} memory sections"
    );
}

#[test]
fn block_scanner_rejects_mis_indented_memory_keys() {
    let markdown = "```yaml\nmemory:\n  enabled: true\nauto_extract_min_turns: 4\n```\n";
    let blocks = memory_yaml_blocks(markdown);
    assert_eq!(blocks.len(), 1);
    let value: Value = serde_yaml::from_str(&blocks[0].1).unwrap();
    let unknown = value
        .as_mapping()
        .unwrap()
        .keys()
        .filter_map(Value::as_str)
        .filter(|key| !KNOWN_ROOT_KEYS.contains(key))
        .collect::<Vec<_>>();
    assert_eq!(unknown, ["auto_extract_min_turns"]);
}
