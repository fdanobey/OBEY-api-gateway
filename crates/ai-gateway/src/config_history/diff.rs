use serde::{Deserialize, Serialize};
use serde_json::Value;

const MAX_DIFF_ENTRIES: usize = 200;
const MAX_PATH_DEPTH: usize = 24;
const REDACTED_MARKER: &str = "[redacted]";
const CONFIGURED_MARKER: &str = "[configured]";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangeKind {
    Added,
    Removed,
    Changed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RedactedValue {
    Value(Value),
    Redacted,
    Unset,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfigDiffEntry {
    pub path: String,
    pub change: ChangeKind,
    pub old: RedactedValue,
    pub new: RedactedValue,
}

struct DiffState {
    entries: Vec<ConfigDiffEntry>,
    dropped: usize,
}

impl DiffState {
    fn is_full(&self) -> bool {
        self.entries.len() >= MAX_DIFF_ENTRIES
    }

    fn push(&mut self, entry: ConfigDiffEntry) {
        if self.is_full() {
            self.dropped += 1;
            return;
        }
        self.entries.push(entry);
    }

    fn finish(mut self) -> Vec<ConfigDiffEntry> {
        if self.dropped > 0 {
            self.entries.push(ConfigDiffEntry {
                path: "(truncated)".to_string(),
                change: ChangeKind::Changed,
                old: RedactedValue::Value(Value::from(self.dropped)),
                new: RedactedValue::Value(Value::Null),
            });
        }
        self.entries
    }
}

fn is_marker(v: &Value) -> bool {
    v.as_str()
        .map(|s| s == REDACTED_MARKER || s == CONFIGURED_MARKER)
        .unwrap_or(false)
}

fn to_redacted(v: &Value) -> RedactedValue {
    if v.is_null() {
        RedactedValue::Unset
    } else if is_marker(v) {
        RedactedValue::Redacted
    } else {
        RedactedValue::Value(v.clone())
    }
}

fn diff_pair(path: String, old: &Value, new: &Value, state: &mut DiffState) {
    if state.is_full() {
        state.dropped += 1;
        return;
    }

    let old_missing = old.is_null();
    let new_missing = new.is_null();
    let old_marker = is_marker(old);
    let new_marker = is_marker(new);

    let effective_old = if old_missing && new.is_object() {
        &Value::Object(serde_json::Map::new())
    } else if old_missing && new.is_array() {
        &Value::Array(Vec::new())
    } else {
        old
    };
    let effective_new = if new_missing && old.is_object() {
        &Value::Object(serde_json::Map::new())
    } else if new_missing && old.is_array() {
        &Value::Array(Vec::new())
    } else {
        new
    };

    let old_obj = effective_old.is_object();
    let new_obj = effective_new.is_object();
    let old_arr = effective_old.is_array();
    let new_arr = effective_new.is_array();

    if old_obj && new_obj {
        let depth = path.split(|c: char| c == '.' || c == '[').count();
        if depth > MAX_PATH_DEPTH {
            state.push(ConfigDiffEntry {
                path,
                change: ChangeKind::Changed,
                old: to_redacted(old),
                new: to_redacted(new),
            });
            return;
        }
        let old_map = effective_old.as_object().unwrap();
        let new_map = effective_new.as_object().unwrap();
        let mut keys: Vec<&String> = old_map.keys().chain(new_map.keys()).collect();
        keys.sort();
        keys.dedup();
        for key in keys {
            let child_path = if path.is_empty() {
                key.to_string()
            } else {
                format!("{}.{}", path, key)
            };
            let ov = old_map.get(key).cloned().unwrap_or(Value::Null);
            let nv = new_map.get(key).cloned().unwrap_or(Value::Null);
            diff_pair(child_path, &ov, &nv, state);
        }
        return;
    }

    if old_arr && new_arr {
        let depth = path.split(|c: char| c == '.' || c == '[').count();
        if depth > MAX_PATH_DEPTH {
            state.push(ConfigDiffEntry {
                path,
                change: ChangeKind::Changed,
                old: to_redacted(old),
                new: to_redacted(new),
            });
            return;
        }
        let old_arr = effective_old.as_array().unwrap();
        let new_arr = effective_new.as_array().unwrap();
        let max_idx = old_arr.len().max(new_arr.len());
        for i in 0..max_idx {
            let child_path = format!("{}[{}]", path, i);
            let ov = old_arr.get(i).cloned().unwrap_or(Value::Null);
            let nv = new_arr.get(i).cloned().unwrap_or(Value::Null);
            diff_pair(child_path, &ov, &nv, state);
        }
        return;
    }

    if old_marker || new_marker {
        if old_missing && !new_missing {
            state.push(ConfigDiffEntry {
                path,
                change: ChangeKind::Added,
                old: RedactedValue::Unset,
                new: if new_marker {
                    RedactedValue::Redacted
                } else {
                    RedactedValue::Value(new.clone())
                },
            });
        } else if new_missing && !old_missing {
            state.push(ConfigDiffEntry {
                path,
                change: ChangeKind::Removed,
                old: if old_marker {
                    RedactedValue::Redacted
                } else {
                    RedactedValue::Value(old.clone())
                },
                new: RedactedValue::Unset,
            });
        } else if !old_missing && !new_missing {
            let old_type = if old_marker { "marker" } else { "plain" };
            let new_type = if new_marker { "marker" } else { "plain" };
            if old_type != new_type && old_type == "plain" {
                state.push(ConfigDiffEntry {
                    path,
                    change: ChangeKind::Changed,
                    old: RedactedValue::Value(old.clone()),
                    new: RedactedValue::Redacted,
                });
            } else if old_type != new_type && new_type == "plain" {
                state.push(ConfigDiffEntry {
                    path,
                    change: ChangeKind::Changed,
                    old: RedactedValue::Redacted,
                    new: RedactedValue::Value(new.clone()),
                });
            }
        }
        return;
    }

    if old_missing && !new_missing {
        state.push(ConfigDiffEntry {
            path,
            change: ChangeKind::Added,
            old: RedactedValue::Unset,
            new: RedactedValue::Value(new.clone()),
        });
    } else if new_missing && !old_missing {
        state.push(ConfigDiffEntry {
            path,
            change: ChangeKind::Removed,
            old: RedactedValue::Value(old.clone()),
            new: RedactedValue::Unset,
        });
    } else if old_missing && new_missing {
    } else if old != new {
        state.push(ConfigDiffEntry {
            path,
            change: ChangeKind::Changed,
            old: RedactedValue::Value(old.clone()),
            new: RedactedValue::Value(new.clone()),
        });
    }
}

pub fn diff_configs(old_json: &Value, new_json: &Value) -> Vec<ConfigDiffEntry> {
    let mut state = DiffState {
        entries: Vec::new(),
        dropped: 0,
    };
    diff_pair(String::new(), old_json, new_json, &mut state);
    state.finish()
}

pub fn summarize(entries: &[ConfigDiffEntry]) -> String {
    if entries.is_empty() {
        return "no changes".to_string();
    }

    let mut by_kind: [std::collections::BTreeSet<String>; 3] = [
        std::collections::BTreeSet::new(),
        std::collections::BTreeSet::new(),
        std::collections::BTreeSet::new(),
    ];

    for entry in entries {
        if entry.path == "(truncated)" {
            continue;
        }
        let section = entry
            .path
            .split(|c| c == '.' || c == '[')
            .next()
            .unwrap_or("");
        match entry.change {
            ChangeKind::Added => {
                by_kind[0].insert(section.to_string());
            }
            ChangeKind::Removed => {
                by_kind[1].insert(section.to_string());
            }
            ChangeKind::Changed => {
                by_kind[2].insert(section.to_string());
            }
        }
    }

    let mut parts = Vec::new();
    let labels = ["added", "removed", "changed"];
    for (i, kind_set) in by_kind.iter().enumerate() {
        if kind_set.is_empty() {
            continue;
        }
        let count = kind_set.len();
        let sections: Vec<&str> = kind_set.iter().map(|s| s.as_str()).collect();
        let sections_str = if sections.len() == 1 {
            format!(" in {}", sections[0])
        } else {
            format!(" in {}", sections.join(", "))
        };
        parts.push(format!("{} {}{}", count, labels[i], sections_str));
    }

    if parts.is_empty() {
        "no changes".to_string()
    } else {
        parts.join("; ")
    }
}

pub fn redact_form(config: &crate::config::Config) -> serde_json::Value {
    crate::admin::redact_config_for_response(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use serde_json::json;

    #[test]
    fn identical_empty() {
        let a = json!({});
        let b = json!({});
        assert!(diff_configs(&a, &b).is_empty());

        let a2 = json!({"x": 1, "y": [1, 2]});
        assert!(diff_configs(&a2, &a2).is_empty());

        let s = summarize(&[]);
        assert_eq!(s, "no changes");
    }

    #[test]
    fn direction_symmetry() {
        let a = json!({"x": 1, "z": 3});
        let b = json!({"x": 2, "y": 5});

        let ab = diff_configs(&a, &b);
        let ba = diff_configs(&b, &a);

        assert_eq!(ab.len(), ba.len());
        for (e_ab, e_ba) in ab.iter().zip(ba.iter()) {
            assert_eq!(e_ab.path, e_ba.path);
            assert_eq!(e_ab.old, e_ba.new);
            assert_eq!(e_ab.new, e_ba.old);
            match (&e_ab.change, &e_ba.change) {
                (ChangeKind::Added, ChangeKind::Removed) => {}
                (ChangeKind::Removed, ChangeKind::Added) => {}
                (ChangeKind::Changed, ChangeKind::Changed) => {}
                _ => panic!("change kinds not mirror-symmetric"),
            }
        }
    }

    #[test]
    fn type_change() {
        let a = json!({"x": 1});
        let b = json!({"x": "hello"});
        let d = diff_configs(&a, &b);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].change, ChangeKind::Changed);
        assert_eq!(d[0].path, "x");
        assert_eq!(d[0].old, RedactedValue::Value(json!(1)));
        assert_eq!(d[0].new, RedactedValue::Value(json!("hello")));
    }

    #[test]
    fn nested_add_remove_and_array_path() {
        let a = json!({});
        let b = json!({"providers": [{"base_url": "https://api.example.com"}]});

        let d = diff_configs(&a, &b);
        assert!(d.iter().any(|e| e.path == "providers[0].base_url" && e.change == ChangeKind::Added));

        let back = diff_configs(&b, &a);
        assert!(back.iter().any(|e| e.path == "providers[0].base_url" && e.change == ChangeKind::Removed));
    }

    #[test]
    fn marker_presence() {
        let a = json!({"key": "[redacted]"});
        let b = json!({"key": "[redacted]"});
        assert!(diff_configs(&a, &b).is_empty());

        let c = json!({});
        let d = diff_configs(&a, &c);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].change, ChangeKind::Removed);
        assert_eq!(d[0].old, RedactedValue::Redacted);
        assert_eq!(d[0].new, RedactedValue::Unset);

        let e = diff_configs(&c, &a);
        assert_eq!(e.len(), 1);
        assert_eq!(e[0].change, ChangeKind::Added);
        assert_eq!(e[0].old, RedactedValue::Unset);
        assert_eq!(e[0].new, RedactedValue::Redacted);
    }

    #[test]
    fn marker_vs_plain_no_entry() {
        let a = json!({"key": "[configured]"});
        let b = json!({"key": "[redacted]"});
        assert!(diff_configs(&a, &b).is_empty());
    }

    #[test]
    fn marker_plain_swap_changed() {
        let a = json!({"key": "[configured]"});
        let b = json!({"key": "actual-value"});
        let d = diff_configs(&a, &b);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].change, ChangeKind::Changed);
        assert_eq!(d[0].old, RedactedValue::Redacted);
        assert_eq!(d[0].new, RedactedValue::Value(json!("actual-value")));

        let d2 = diff_configs(&b, &a);
        assert_eq!(d2[0].old, RedactedValue::Value(json!("actual-value")));
        assert_eq!(d2[0].new, RedactedValue::Redacted);
    }

    #[test]
    fn summarize_test() {
        let entries = vec![
            ConfigDiffEntry {
                path: "providers[0].base_url".to_string(),
                change: ChangeKind::Changed,
                old: RedactedValue::Value(json!("a")),
                new: RedactedValue::Value(json!("b")),
            },
            ConfigDiffEntry {
                path: "streaming.chunk_timeout".to_string(),
                change: ChangeKind::Changed,
                old: RedactedValue::Value(json!(1)),
                new: RedactedValue::Value(json!(2)),
            },
            ConfigDiffEntry {
                path: "providers[1]".to_string(),
                change: ChangeKind::Added,
                old: RedactedValue::Unset,
                new: RedactedValue::Value(json!({})),
            },
            ConfigDiffEntry {
                path: "webhooks.endpoints[0]".to_string(),
                change: ChangeKind::Removed,
                old: RedactedValue::Value(json!({})),
                new: RedactedValue::Unset,
            },
        ];

    let s = summarize(&entries);
    assert!(
        s.contains("2 changed in providers, streaming"),
        "got: {}",
        s
    );
    assert!(
        s.contains("1 added in providers"),
        "got: {}",
        s
    );
    assert!(
        s.contains("1 removed in webhooks"),
        "got: {}",
        s
    );
}

    #[test]
    fn truncation_cap() {
        let mut a = serde_json::Map::new();
        let mut b = serde_json::Map::new();
        for i in 0..300 {
            a.insert(format!("k{}", i), json!(i));
            b.insert(format!("k{}", i), json!(i + 1));
        }
        let d = diff_configs(&Value::Object(a), &Value::Object(b));
        assert!(d.len() <= MAX_DIFF_ENTRIES + 1);
        assert!(d.iter().any(|e| e.path == "(truncated)"));
    }

    #[test]
    fn depth_cap() {
        fn build(depth: usize) -> Value {
            if depth == 0 {
                return json!("leaf");
            }
            json!({"nested": build(depth - 1)})
        }
        let a = build(MAX_PATH_DEPTH + 5);
        let b = build(MAX_PATH_DEPTH + 5);
        let d = diff_configs(&a, &b);
        assert!(d.iter().all(|e| e.path.split('.').count() <= MAX_PATH_DEPTH + 1 || e.path.is_empty()));
    }

    fn arb_json_value() -> impl Strategy<Value = Value> {
        let leaf = prop_oneof![
            Just(Value::Null),
            any::<bool>().prop_map(Value::Bool),
            any::<i64>().prop_map(Value::from),
            any::<f64>().prop_map(|f| {
                if f.is_finite() {
                    serde_json::Number::from_f64(f)
                        .map(Value::Number)
                        .unwrap_or(Value::Null)
                } else {
                    Value::Null
                }
            }),
            "[a-z]{0,8}".prop_map(|s| Value::String(s)),
        ];
        leaf.prop_recursive(4, 8, 16, |inner| {
            prop_oneof![
                inner
                    .clone()
                    .prop_map(|v| Value::Array(vec![v])),
                prop::collection::vec(("[a-z]{0,3}", inner.clone()), 0..4).prop_map(|pairs| {
                    Value::Object(pairs.into_iter().collect())
                }),
                inner,
            ]
        })
    }

    proptest! {
        #[test]
        fn diff_identical_empty(v in arb_json_value()) {
            prop_assert!(diff_configs(&v, &v).is_empty());
        }

        #[test]
        fn diff_no_panic(a in arb_json_value(), b in arb_json_value()) {
            let _ = diff_configs(&a, &b);
        }
    }
}