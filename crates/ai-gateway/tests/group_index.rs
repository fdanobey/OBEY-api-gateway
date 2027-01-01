//! Model-group resolution index (routing-failover-remediation, F-15).
//!
//! The router resolves a requested model to its model group through a
//! name→group / model→group HashMap index instead of a per-request
//! linear scan over `config.model_groups`. The index is rebuilt on
//! construction and on config hot-reload; ambiguity semantics are
//! unchanged: a member model listed by more than one group is still a
//! hard error.

use ai_gateway::{
    config::Config,
    gateway::{apply_runtime_config_update, GatewayServer},
};

use crate::common;

fn base_config() -> Config {
    let mut config: Config = serde_yaml::from_str(
        "server:\n  host: 127.0.0.1\n  port: 8080\nproviders:\n  - name: p1\n    type: openai\n    base_url: http://localhost\n    timeout_seconds: 30\n  - name: p2\n    type: openai\n    base_url: http://localhost\n    timeout_seconds: 30\nmodel_groups:\n  - name: chat\n    models:\n      - provider: p1\n        model: chat-model\n  - name: code\n    models:\n      - provider: p2\n        model: code-model\n",
    )
    .unwrap();
    common::isolate_databases(&mut config);
    config
}

#[tokio::test]
async fn index_resolves_group_name_and_member_model() {
    let server = GatewayServer::new(base_config(), None).await.unwrap();

    let by_name = server.state.router.find_model_group("chat").await.unwrap();
    assert_eq!(by_name.name, "chat");

    let by_model = server
        .state
        .router
        .find_model_group("code-model")
        .await
        .unwrap();
    assert_eq!(by_model.name, "code");
    assert_eq!(by_model.models.len(), 1);
    assert_eq!(by_model.models[0].model, "code-model");
}

fn member(provider: &str, model: &str) -> ai_gateway::config::ProviderModel {
    ai_gateway::config::ProviderModel {
        weight: 1,
        provider: provider.to_string(),
        model: model.to_string(),
        cost_per_million_input_tokens: 0.0,
        cost_per_million_output_tokens: 0.0,
        cache_support: None,
        cache_min_tokens: None,
        priority: 100,
        structured_output_passthrough: None,
        tier: None,
        context_window: 0,
        specializations: vec![],
        cost_per_million_cache_read_input_tokens: None,
        cost_per_million_cache_creation_input_tokens: None,
        cost_per_million_reasoning_tokens: None,
        reasoning_family: None,
        reasoning_parameter: None,
        accepted_efforts: None,
        deprecation_date: None,
        replacement_model: None,
    }
}

#[tokio::test]
async fn ambiguous_model_still_errors() {
    let mut config = base_config();
    config.model_groups[1].models.push(member("p2", "chat-model"));
    let server = GatewayServer::new(config, None).await.unwrap();

    let error = server
        .state
        .router
        .find_model_group("chat-model")
        .await
        .expect_err("ambiguous member model must still error");
    let message = error.to_string();
    assert!(
        message.contains("ambiguous across model groups"),
        "expected ambiguity error, got: {message}"
    );
    assert!(
        message.contains("chat") && message.contains("code"),
        "ambiguity error must name both candidate groups, got: {message}"
    );
}

#[tokio::test]
async fn unknown_model_still_errors() {
    let server = GatewayServer::new(base_config(), None).await.unwrap();

    let error = server
        .state
        .router
        .find_model_group("no-such-model")
        .await
        .expect_err("unknown model must error");
    assert!(
        error.to_string().contains("not found in any model group"),
        "expected not-found error, got: {error}"
    );
}

#[tokio::test]
async fn index_is_rebuilt_on_hot_reload() {
    let server = GatewayServer::new(base_config(), None).await.unwrap();
    assert!(
        server
            .state
            .router
            .find_model_group("reload-model")
            .await
            .is_err(),
        "model must be unknown before the reload"
    );

    let mut updated = base_config();
    updated.model_groups.push(ai_gateway::config::ModelGroup {
        strategy: Default::default(),
        name: "reloaded".to_string(),
        version_fallback_enabled: false,
        compression: None,
        memory: None,
        structured_output: None,
        max_output_tokens: None,
        models: vec![member("p1", "reload-model")],
    });

    apply_runtime_config_update(&server.state, updated)
        .await
        .expect("reload applies");

    let group = server
        .state
        .router
        .find_model_group("reload-model")
        .await
        .expect("index must resolve the group added by the reload");
    assert_eq!(group.name, "reloaded");
    let by_name = server
        .state
        .router
        .find_model_group("reloaded")
        .await
        .expect("index must resolve the new group by name");
    assert_eq!(by_name.name, "reloaded");
}
