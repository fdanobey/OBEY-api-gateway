//! Optional Qdrant-backed semantic retrieval for persistent memory.
//!
//! Connection semantics: the client speaks gRPC. `qdrant.qdrant_url` is an
//! `http://` or `https://` URL (`https` uses TLS). Only the exact REST
//! default port 6333 is rewritten to the gRPC port 6334; every other port,
//! and a URL without a port (the scheme default), is used as given. A
//! resolved API key is sent in the `api-key` request header on every call.
//! Every search carries a server-side `namespace` filter; SQLite stays the
//! authority for eligibility (deleted, superseded, foreign namespace).

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use qdrant_client::config::QdrantConfig;
use qdrant_client::qdrant::point_id::PointIdOptions;
use qdrant_client::qdrant::r#match::MatchValue;
use qdrant_client::qdrant::{
    vectors_config, Condition, CreateCollectionBuilder, CreateFieldIndexCollectionBuilder,
    DeletePointsBuilder, Distance, FieldType, Filter, PayloadIncludeSelector, PointId,
    PointStruct, PointsIdsList, ScrollPointsBuilder, SearchPoints, SearchPointsBuilder,
    UpsertPointsBuilder, VectorParamsBuilder,
};
use qdrant_client::{Qdrant, QdrantError};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::config::Provider;

use super::{MemoryEntry, MemoryError, MemoryQdrantConfig};

pub(crate) const VECTOR_INDEX_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// Payload key holding the owning memory namespace of every point.
const NAMESPACE_PAYLOAD_KEY: &str = "namespace";
/// Qdrant REST default port; the gRPC client needs [`QDRANT_GRPC_PORT`].
const QDRANT_REST_PORT: u16 = 6333;
const QDRANT_GRPC_PORT: u16 = 6334;

// gRPC status codes (`tonic::Code` discriminants) used for classification.
const GRPC_CANCELLED: i32 = 1;
const GRPC_DEADLINE_EXCEEDED: i32 = 4;
const GRPC_NOT_FOUND: i32 = 5;
const GRPC_ALREADY_EXISTS: i32 = 6;
const GRPC_PERMISSION_DENIED: i32 = 7;
const GRPC_INTERNAL: i32 = 13;
const GRPC_UNAVAILABLE: i32 = 14;
const GRPC_UNAUTHENTICATED: i32 = 16;

/// Fixed, content-safe text for Qdrant authentication failures: the server
/// text is dropped so neither credentials nor server detail reach logs or
/// admin responses.
const QDRANT_AUTH_FAILED_MESSAGE: &str = "Qdrant rejected the credentials (authentication failed); check memory.qdrant.api_key_env or store a new API key";

#[derive(Debug, Clone, PartialEq)]
pub struct VectorMatch {
    pub id: Uuid,
    pub score: f32,
    /// Namespace from the point payload (`None` for points written without
    /// one). Advisory only: SQLite decides eligibility.
    pub namespace: Option<String>,
}

/// Failure class of a vector-tier operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorErrorClass {
    /// Server unreachable, overloaded or timed out.
    Unavailable,
    /// Missing, wrong or insufficient API key.
    AuthFailed,
    /// Collection or point missing.
    NotFound,
    /// Collection vector size differs from the embedding model.
    DimensionMismatch,
    /// URL, key or other configuration cannot be used.
    InvalidConfig,
    Other,
}

impl VectorErrorClass {
    /// `true` for failures retrying cannot fix (credentials, collection
    /// dimension, configuration); the connection supervisor stops on them.
    pub fn is_persistent(self) -> bool {
        matches!(
            self,
            Self::AuthFailed | Self::DimensionMismatch | Self::InvalidConfig
        )
    }
}

/// A classified, content-safe failure: the class decides retrying, the
/// text is for logs and admin responses.
pub type VectorFailure = (VectorErrorClass, String);

/// One stored point as seen by reconciliation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorPoint {
    /// The memory entry id (`memory_id` payload, else the point id).
    pub id: Uuid,
    /// The `namespace` payload, `None` when the point has none.
    pub namespace: Option<String>,
}

/// One page of [`MemoryVectorTier::scroll_point_ids`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VectorPointPage {
    pub points: Vec<VectorPoint>,
    /// Offset of the next page; `None` after the last page.
    pub next_offset: Option<Uuid>,
}

/// Builds a ready vector tier. The connection supervisor calls `connect`
/// until it succeeds or fails with a persistent class.
#[async_trait]
pub trait VectorTierConnector: Send + Sync {
    async fn connect(&self) -> Result<Arc<dyn MemoryVectorTier>, VectorFailure>;

    /// Delete the configured collection (a missing one is not an error).
    /// Default no-op for connectors without a collection.
    async fn delete_collection(&self) -> Result<(), VectorFailure> {
        Ok(())
    }
}

#[async_trait]
pub trait MemoryVectorTier: Send + Sync {
    async fn index(&self, entry: &MemoryEntry) -> Result<(), MemoryError>;
    /// Nearest entries within `namespaces` (the caller's SQLite namespace
    /// pair). An empty list returns no results; there is no unfiltered
    /// search.
    async fn search(
        &self,
        query: &str,
        namespaces: &[String],
        limit: usize,
    ) -> Result<Vec<VectorMatch>, MemoryError>;

    /// Remove one entry's point. Default no-op so non-Qdrant tiers are unchanged.
    async fn delete_entry(&self, _id: Uuid) -> Result<(), MemoryError> {
        Ok(())
    }

    /// Remove every point in a namespace. Default no-op so non-Qdrant tiers are unchanged.
    async fn delete_namespace(&self, _namespace: &str) -> Result<(), MemoryError> {
        Ok(())
    }

    /// One page of stored points, starting at `offset`, for reconciliation.
    /// Default: no points (nothing to reconcile).
    async fn scroll_point_ids(
        &self,
        _offset: Option<Uuid>,
        _limit: usize,
    ) -> Result<VectorPointPage, MemoryError> {
        Ok(VectorPointPage::default())
    }
}

pub struct QdrantMemoryVectorTier {
    qdrant: Arc<Qdrant>,
    http: Client,
    collection: String,
    similarity_threshold: f32,
    embedding_provider: String,
    embedding_model: String,
    embedding_base_url: String,
    embedding_api_key: String,
    vector_dimension_override: Option<u64>,
}

impl QdrantMemoryVectorTier {
    pub async fn new(
        config: &MemoryQdrantConfig,
        provider: &Provider,
    ) -> Result<Self, MemoryError> {
        Self::connect(config, provider)
            .await
            .map_err(|(_, message)| MemoryError::Qdrant(message))
    }

    /// [`Self::new`] with the failure class the connection supervisor needs.
    pub(crate) async fn connect(
        config: &MemoryQdrantConfig,
        provider: &Provider,
    ) -> Result<Self, VectorFailure> {
        if provider.auth_method.as_deref() == Some("oauth") {
            return Err((
                VectorErrorClass::InvalidConfig,
                "OAuth embedding providers are unsupported for direct memory indexing".to_owned(),
            ));
        }
        if provider.provider_type == "bedrock" {
            return Err((
                VectorErrorClass::InvalidConfig,
                "Bedrock embedding providers are unsupported by the OpenAI-compatible memory adapter"
                    .to_owned(),
            ));
        }
        let base_url = provider
            .base_url
            .as_deref()
            .map(normalize_embedding_base_url)
            .filter(|url| !url.is_empty())
            .ok_or_else(|| {
                (
                    VectorErrorClass::InvalidConfig,
                    format!("embedding provider '{}' has no HTTP base URL", provider.name),
                )
            })?;
        let api_key = provider.resolve_api_key().unwrap_or_default();
        let qdrant = build_qdrant_client(config).await?;
        let tier = Self {
            qdrant: Arc::new(qdrant),
            http: Client::builder()
                .pool_max_idle_per_host(10)
                .build()
                .map_err(|error| {
                    (
                        VectorErrorClass::Other,
                        format!("embedding HTTP client build failed: {error}"),
                    )
                })?,
            collection: config.qdrant_collection.clone(),
            similarity_threshold: config.similarity_threshold,
            embedding_provider: provider.name.clone(),
            embedding_model: config.embedding_model.clone(),
            embedding_base_url: base_url,
            embedding_api_key: api_key,
            vector_dimension_override: config.vector_dimension,
        };
        tier.ensure_collection().await?;
        Ok(tier)
    }

    async fn ensure_collection(&self) -> Result<(), VectorFailure> {
        // Resolve dimension first (three-tier: override → lookup → probe)
        let dimension = if let Some(d) = self.vector_dimension_override {
            tracing::info!("Using manual vector_dimension override: {d}");
            d
        } else if let Some(d) = vector_dimension_for_model(&self.embedding_model) {
            d
        } else {
            tracing::warn!("Model not in lookup table, falling back to probe embedding");
            self.probe_dimension().await?
        };

        let exists = self
            .qdrant
            .collection_exists(&self.collection)
            .await
            .map_err(|error| classified_qdrant_failure("collection check", &error))?;

        if exists {
            // Validate existing collection's vector dimension against resolved dimension
            let info = self
                .qdrant
                .collection_info(&self.collection)
                .await
                .map_err(|error| classified_qdrant_failure("collection info query", &error))?;

            let existing_dimension = info
                .result
                .and_then(|ci| ci.config)
                .and_then(|cfg| cfg.params)
                .and_then(|params| params.vectors_config)
                .and_then(|vc| vc.config)
                .and_then(|config| match config {
                    vectors_config::Config::Params(params) => Some(params.size),
                    vectors_config::Config::ParamsMap(_) => None,
                });

            if let Some(existing) = existing_dimension {
                if existing != dimension {
                    return Err((
                        VectorErrorClass::DimensionMismatch,
                        format!(
                            "Qdrant collection '{}' has vector dimension {} but the configured embedding model produces dimension {}. Recreate the collection or set vector_dimension = {} in config.",
                            self.collection, existing, dimension, dimension
                        ),
                    ));
                }
            }
        } else {
            self.qdrant
                .create_collection(
                    CreateCollectionBuilder::new(&self.collection)
                        .vectors_config(VectorParamsBuilder::new(dimension, Distance::Cosine)),
                )
                .await
                .map_err(|error| classified_qdrant_failure("collection creation", &error))?;
        }
        self.ensure_namespace_index().await
    }

    /// Keyword payload index on `namespace`, so filtered searches stay fast.
    /// Idempotent: run on every startup, it also migrates collections created
    /// before the index existed (points keep their data; points without a
    /// `namespace` payload never match a search filter).
    async fn ensure_namespace_index(&self) -> Result<(), VectorFailure> {
        let request = CreateFieldIndexCollectionBuilder::new(
            &self.collection,
            NAMESPACE_PAYLOAD_KEY,
            FieldType::Keyword,
        )
        .wait(true);
        match self.qdrant.create_field_index(request).await {
            Ok(_) => Ok(()),
            Err(error) if is_already_exists(&error) => Ok(()),
            Err(error) => Err(classified_qdrant_failure(
                "namespace payload index creation",
                &error,
            )),
        }
    }

    async fn probe_dimension(&self) -> Result<u64, VectorFailure> {
        let embedding = self.embed_classified("dimension probe").await?;
        let dimension = embedding.len() as u64;
        tracing::info!(
            dimension,
            model = %self.embedding_model,
            "Probed embedding dimension for unrecognized model"
        );
        Ok(dimension)
    }

    async fn embed(&self, text: &str) -> Result<Vec<f32>, MemoryError> {
        self.embed_classified(text)
            .await
            .map_err(|(_, message)| MemoryError::Qdrant(message))
    }

    async fn embed_classified(&self, text: &str) -> Result<Vec<f32>, VectorFailure> {
        let url = format!("{}/embeddings", self.embedding_base_url);
        let mut request = self.http.post(url).json(&serde_json::json!({
            "model": self.embedding_model,
            "input": text,
        }));
        if !self.embedding_api_key.is_empty() {
            request = request.bearer_auth(&self.embedding_api_key);
        }
        let response = request.send().await.map_err(|error| {
            (
                VectorErrorClass::Unavailable,
                format!(
                    "embedding request to provider '{}' failed: {error}",
                    self.embedding_provider
                ),
            )
        })?;
        let status = response.status();
        if !status.is_success() {
            return Err((
                class_for_embedding_status(status.as_u16()),
                format!(
                    "embedding provider '{}' returned HTTP {}",
                    self.embedding_provider,
                    status.as_u16()
                ),
            ));
        }
        let response: EmbeddingResponse = response.json().await.map_err(|error| {
            (
                VectorErrorClass::Other,
                format!(
                    "embedding response from '{}' was invalid: {error}",
                    self.embedding_provider
                ),
            )
        })?;
        response
            .data
            .into_iter()
            .next()
            .map(|item| item.embedding)
            .filter(|embedding| !embedding.is_empty())
            .ok_or_else(|| {
                (
                    VectorErrorClass::Other,
                    format!(
                        "embedding response from '{}' contained no vector",
                        self.embedding_provider
                    ),
                )
            })
    }
}

/// Production connector: the authenticated Qdrant client plus the embedding
/// provider entry, both taken from the current configuration.
pub struct QdrantConnector {
    config: MemoryQdrantConfig,
    provider: Option<Provider>,
}

impl QdrantConnector {
    /// `provider` is the entry named by `config.embedding_provider`; `None`
    /// when no such provider exists (connecting then fails as invalid
    /// configuration).
    pub fn new(config: MemoryQdrantConfig, provider: Option<Provider>) -> Self {
        Self { config, provider }
    }
}

#[async_trait]
impl VectorTierConnector for QdrantConnector {
    async fn connect(&self) -> Result<Arc<dyn MemoryVectorTier>, VectorFailure> {
        let Some(provider) = self.provider.as_ref() else {
            return Err((
                VectorErrorClass::InvalidConfig,
                format!(
                    "embedding provider '{}' is not configured",
                    self.config.embedding_provider
                ),
            ));
        };
        let tier = QdrantMemoryVectorTier::connect(&self.config, provider).await?;
        Ok(Arc::new(tier))
    }

    async fn delete_collection(&self) -> Result<(), VectorFailure> {
        let qdrant = build_qdrant_client(&self.config).await?;
        let collection = &self.config.qdrant_collection;
        let exists = qdrant
            .collection_exists(collection)
            .await
            .map_err(|error| classified_qdrant_failure("collection check", &error))?;
        if exists {
            qdrant
                .delete_collection(collection)
                .await
                .map_err(|error| classified_qdrant_failure("collection delete", &error))?;
        }
        Ok(())
    }
}

/// [`qdrant_client`] on the blocking pool: the client build runs a
/// synchronous health check that can take seconds against an unreachable
/// server, which must not hold an async worker.
async fn build_qdrant_client(config: &MemoryQdrantConfig) -> Result<Qdrant, VectorFailure> {
    let config = config.clone();
    tokio::task::spawn_blocking(move || qdrant_client(&config))
        .await
        .map_err(|error| {
            (
                VectorErrorClass::Other,
                format!("Qdrant client build task failed: {error}"),
            )
        })?
}

/// Class of an embedding HTTP error status: credentials are persistent,
/// throttling and server errors are temporary.
fn class_for_embedding_status(status: u16) -> VectorErrorClass {
    match status {
        401 | 403 => VectorErrorClass::AuthFailed,
        408 | 429 | 500..=599 => VectorErrorClass::Unavailable,
        _ => VectorErrorClass::Other,
    }
}

#[async_trait]
impl MemoryVectorTier for QdrantMemoryVectorTier {
    async fn index(&self, entry: &MemoryEntry) -> Result<(), MemoryError> {
        let embedding = self.embed(&entry.content).await?;
        let mut payload: HashMap<String, serde_json::Value> = HashMap::new();
        payload.insert("memory_id".to_owned(), entry.id.to_string().into());
        payload.insert(NAMESPACE_PAYLOAD_KEY.to_owned(), entry.namespace.clone().into());
        self.qdrant
            .upsert_points(
                UpsertPointsBuilder::new(
                    &self.collection,
                    vec![PointStruct::new(entry.id.to_string(), embedding, payload)],
                )
                .wait(true),
            )
        .await
        .map_err(|error| qdrant_failure("upsert", &error))?;
        Ok(())
    }

    async fn delete_entry(&self, id: Uuid) -> Result<(), MemoryError> {
        self.qdrant
            .delete_points(
                DeletePointsBuilder::new(&self.collection)
                    .points(PointsIdsList {
                        ids: vec![id.to_string().into()],
                    })
                    .wait(true),
            )
            .await
            .map_err(|error| qdrant_failure("delete", &error))?;
        Ok(())
    }

    async fn delete_namespace(&self, namespace: &str) -> Result<(), MemoryError> {
        self.qdrant
            .delete_points(
                DeletePointsBuilder::new(&self.collection)
                    .points(namespace_delete_filter(namespace))
                    .wait(true),
            )
            .await
            .map_err(|error| qdrant_failure("namespace delete", &error))?;
        Ok(())
    }

    async fn scroll_point_ids(
        &self,
        offset: Option<Uuid>,
        limit: usize,
    ) -> Result<VectorPointPage, MemoryError> {
        let mut request = ScrollPointsBuilder::new(&self.collection)
            .limit(u32::try_from(limit).unwrap_or(u32::MAX))
            .with_payload(PayloadIncludeSelector::new(vec![
                "memory_id".to_owned(),
                NAMESPACE_PAYLOAD_KEY.to_owned(),
            ]))
            .with_vectors(false);
        if let Some(offset) = offset {
            request = request.offset(offset.to_string());
        }
        let response = self
            .qdrant
            .scroll(request)
            .await
            .map_err(|error| qdrant_failure("scroll", &error))?;
        let points = response
            .result
            .into_iter()
            .filter_map(|point| {
                let id = point
                    .payload
                    .get("memory_id")
                    .and_then(|value| value.as_str())
                    .and_then(|value| Uuid::parse_str(value).ok())
                    .or_else(|| point.id.as_ref().and_then(point_uuid))?;
                let namespace = point
                    .payload
                    .get(NAMESPACE_PAYLOAD_KEY)
                    .and_then(|value| value.as_str())
                    .map(|value| value.to_string());
                Some(VectorPoint { id, namespace })
            })
            .collect();
        Ok(VectorPointPage {
            points,
            next_offset: response.next_page_offset.as_ref().and_then(point_uuid),
        })
    }

    async fn search(
        &self,
        query: &str,
        namespaces: &[String],
        limit: usize,
    ) -> Result<Vec<VectorMatch>, MemoryError> {
        // No namespace means nothing the caller may see: no embedding call,
        // no Qdrant call, and never an unfiltered search.
        let Some(filter) = namespace_filter(namespaces) else {
            return Ok(Vec::new());
        };
        if limit == 0 {
            return Ok(Vec::new());
        }
        let embedding = self.embed(query).await?;
        let result = self
            .qdrant
            .search_points(search_request(
                &self.collection,
                embedding,
                filter,
                limit,
                self.similarity_threshold,
            ))
            .await
            .map_err(|error| qdrant_failure("search", &error))?;
        Ok(result
            .result
            .into_iter()
            .filter_map(|point| {
                let id = point
                    .payload
                    .get("memory_id")
                    .and_then(|value| value.as_str())
                    .and_then(|value| Uuid::parse_str(value).ok())?;
                let namespace = point
                    .payload
                    .get(NAMESPACE_PAYLOAD_KEY)
                    .and_then(|value| value.as_str())
                    .map(|value| value.to_string());
                Some(VectorMatch {
                    id,
                    score: point.score,
                    namespace,
                })
            })
            .collect())
    }
}

/// Server-side namespace filter: a point matches when its `namespace`
/// payload equals one of `namespaces` (keyword match). `None` when no
/// namespace is given; callers then skip the search instead of querying
/// unfiltered.
pub(crate) fn namespace_filter(namespaces: &[String]) -> Option<Filter> {
    let conditions = namespaces
        .iter()
        .filter(|namespace| !namespace.is_empty())
        .map(|namespace| {
            Condition::matches(NAMESPACE_PAYLOAD_KEY, MatchValue::Keyword(namespace.clone()))
        })
        .collect::<Vec<_>>();
    (!conditions.is_empty()).then(|| Filter::should(conditions))
}

/// Points of exactly `namespace` (keyword match on the payload): a clear
/// never touches neighbouring namespaces such as `<namespace>::child`.
pub(crate) fn namespace_delete_filter(namespace: &str) -> Filter {
    Filter::must([Condition::matches(
        NAMESPACE_PAYLOAD_KEY,
        MatchValue::Keyword(namespace.to_owned()),
    )])
}

fn point_uuid(id: &PointId) -> Option<Uuid> {
    match id.point_id_options.as_ref()? {
        PointIdOptions::Uuid(value) => Uuid::parse_str(value).ok(),
        PointIdOptions::Num(_) => None,
    }
}

/// The search request sent to Qdrant; the filter is always set.
fn search_request(
    collection: &str,
    embedding: Vec<f32>,
    filter: Filter,
    limit: usize,
    score_threshold: f32,
) -> SearchPoints {
    SearchPointsBuilder::new(collection, embedding, limit as u64)
        .filter(filter)
        .score_threshold(score_threshold)
        .with_payload(true)
        .build()
}

/// Client settings for `config`: normalized URL and the resolved API key.
/// Fails with an actionable, key-free error for an unusable URL or key.
pub(crate) fn qdrant_client_config(config: &MemoryQdrantConfig) -> Result<QdrantConfig, MemoryError> {
    let url = normalize_qdrant_url(&config.qdrant_url)?;
    let api_key = config.resolve_api_key();
    match api_key.as_deref() {
        Some(key) => {
            if reqwest::header::HeaderValue::from_str(key).is_err() {
                return Err(MemoryError::Config(
                    "memory.qdrant API key contains characters that cannot be sent in a request header; store the key again"
                        .to_owned(),
                ));
            }
            if url.starts_with("http://") && !is_loopback_url(&url) {
                tracing::warn!(
                    "memory Qdrant API key is sent without TLS; use an https:// qdrant_url for remote servers"
                );
            }
        }
        None if config.has_api_key_configured() => tracing::warn!(
            "memory Qdrant API key is configured but could not be resolved (unset environment variable or unreadable stored key); connecting without authentication"
        ),
        None => {}
    }
    Ok(Qdrant::from_url(&url).api_key(api_key))
}

/// The authenticated Qdrant client for `config`, shared by the vector tier
/// and the collection-recreate path. Blocking (health check): call it
/// through [`build_qdrant_client`].
fn qdrant_client(config: &MemoryQdrantConfig) -> Result<Qdrant, VectorFailure> {
    qdrant_client_config(config)
        .map_err(|error| (VectorErrorClass::InvalidConfig, error.to_string()))?
        .build()
        .map_err(|error| classified_qdrant_failure("client build", &error))
}

fn is_loopback_url(url: &str) -> bool {
    let Some(host) = reqwest::Url::parse(url)
        .ok()
        .and_then(|parsed| parsed.host_str().map(str::to_owned))
    else {
        return false;
    };
    host.eq_ignore_ascii_case("localhost")
        || host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .parse::<std::net::IpAddr>()
            .is_ok_and(|address| address.is_loopback())
}

/// Classify a Qdrant client error. Authentication failures
/// (`Unauthenticated`, `PermissionDenied`) are [`VectorErrorClass::AuthFailed`].
pub(crate) fn classify_qdrant_error(error: &QdrantError) -> VectorErrorClass {
    match error {
        QdrantError::ResponseError { status } => {
            class_for_grpc_status(i32::from(status.code()), status.message())
        }
        QdrantError::ResourceExhaustedError { .. } | QdrantError::Io(_) => {
            VectorErrorClass::Unavailable
        }
        QdrantError::InvalidUri(_) => VectorErrorClass::InvalidConfig,
        _ => VectorErrorClass::Other,
    }
}

/// qdrant-client reports a failed TCP/TLS connect as gRPC `Internal` with
/// this message prefix (`channel_pool.rs`); it is a connectivity failure.
const QDRANT_CONNECT_FAILURE_PREFIX: &str = "Failed to connect to";

fn class_for_grpc_status(code: i32, message: &str) -> VectorErrorClass {
    if code == GRPC_INTERNAL && message.starts_with(QDRANT_CONNECT_FAILURE_PREFIX) {
        return VectorErrorClass::Unavailable;
    }
    class_for_grpc_code(code)
}

fn class_for_grpc_code(code: i32) -> VectorErrorClass {
    match code {
        GRPC_UNAUTHENTICATED | GRPC_PERMISSION_DENIED => VectorErrorClass::AuthFailed,
        GRPC_NOT_FOUND => VectorErrorClass::NotFound,
        GRPC_UNAVAILABLE | GRPC_DEADLINE_EXCEEDED | GRPC_CANCELLED => {
            VectorErrorClass::Unavailable
        }
        _ => VectorErrorClass::Other,
    }
}

/// Content-safe description of a Qdrant error for logs and admin responses.
pub(crate) fn describe_qdrant_error(error: &QdrantError) -> String {
    content_safe_detail(classify_qdrant_error(error), error)
}

fn content_safe_detail(class: VectorErrorClass, detail: &dyn std::fmt::Display) -> String {
    match class {
        VectorErrorClass::AuthFailed => QDRANT_AUTH_FAILED_MESSAGE.to_owned(),
        _ => detail.to_string(),
    }
}

fn qdrant_failure(operation: &str, error: &QdrantError) -> MemoryError {
    MemoryError::Qdrant(classified_qdrant_failure(operation, error).1)
}

fn classified_qdrant_failure(operation: &str, error: &QdrantError) -> VectorFailure {
    (
        classify_qdrant_error(error),
        format!("Qdrant {operation} failed: {}", describe_qdrant_error(error)),
    )
}

fn is_already_exists(error: &QdrantError) -> bool {
    match error {
        QdrantError::ResponseError { status } => {
            i32::from(status.code()) == GRPC_ALREADY_EXISTS
                || status.message().to_ascii_lowercase().contains("already exists")
        }
        _ => false,
    }
}

#[derive(Debug, Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingData>,
}

#[derive(Debug, Deserialize)]
struct EmbeddingData {
    embedding: Vec<f32>,
}

fn normalize_embedding_base_url(url: &str) -> String {
    let mut url = url.trim_end_matches('/').to_owned();
    if !url.ends_with("/v1") {
        url.push_str("/v1");
    }
    url
}

/// Effective gRPC endpoint for `qdrant.qdrant_url`. The URL is parsed, not
/// pattern-matched: `http`/`https` with a host are required; only a port of
/// exactly 6333 (the REST default) becomes 6334 (the gRPC port this client
/// needs), logged at info. Every other URL is returned unchanged.
pub(crate) fn normalize_qdrant_url(url: &str) -> Result<String, MemoryError> {
    let trimmed = url.trim();
    let invalid = |reason: &str| {
        MemoryError::Config(format!(
            "memory.qdrant.qdrant_url {reason}; expected http(s)://host[:port], for example http://localhost:6334 or https://<cluster>.cloud.qdrant.io:6334"
        ))
    };
    let mut parsed = reqwest::Url::parse(trimmed)
        .map_err(|error| invalid(&format!("is not a valid URL ({error})")))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(invalid("must use the http or https scheme"));
    }
    if parsed.host_str().is_none_or(str::is_empty) {
        return Err(invalid("has no host"));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(invalid(
            "must not contain credentials; set memory.qdrant.api_key_env or store an API key instead",
        ));
    }
    if parsed.port() != Some(QDRANT_REST_PORT) {
        return Ok(trimmed.to_owned());
    }
    parsed
        .set_port(Some(QDRANT_GRPC_PORT))
        .map_err(|()| invalid("has a port that cannot be rewritten"))?;
    // `Url` serializes an empty path as "/"; keep the operator's form.
    let bare_root = !trimmed.ends_with('/')
        && parsed.path() == "/"
        && parsed.query().is_none()
        && parsed.fragment().is_none();
    let mut normalized = String::from(parsed);
    if bare_root {
        normalized.pop();
    }
    tracing::info!(
        "memory Qdrant URL uses the REST port {QDRANT_REST_PORT}; connecting to the gRPC port {QDRANT_GRPC_PORT}"
    );
    Ok(normalized)
}

fn vector_dimension_for_model(model: &str) -> Option<u64> {
    match model {
        "text-embedding-3-large" => Some(3072),
        "text-embedding-3-small" | "text-embedding-ada-002" => Some(1536),
        "nomic-embed-text" => Some(768),
        "all-MiniLM-L6-v2" => Some(384),
        "bge-small-en-v1.5" => Some(384),
        "bge-base-en-v1.5" => Some(768),
        "bge-large-en-v1.5" => Some(1024),
        "mxbai-embed-large-v1" => Some(1024),
        "e5-mistral-7b-instruct" => Some(4096),
        "voyage-large-2" => Some(1536),
        "voyage-code-2" => Some(1536),
        "embed-english-v3.0" => Some(1024),
        "embed-multilingual-v3.0" => Some(1024),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn normalizes_transport_urls() {
        assert_eq!(
            normalize_embedding_base_url("http://localhost:8080"),
            "http://localhost:8080/v1"
        );
        assert_eq!(
            normalize_embedding_base_url("http://localhost:8080/v1/"),
            "http://localhost:8080/v1"
        );
    }

    #[test]
    fn qdrant_url_rewrites_only_the_exact_rest_port() {
        for (input, expected) in [
            ("http://localhost:6333", "http://localhost:6334"),
            ("http://localhost:6333/", "http://localhost:6334/"),
            ("https://qdrant.example.com:6333", "https://qdrant.example.com:6334"),
            ("http://[::1]:6333", "http://[::1]:6334"),
            ("http://localhost:6334", "http://localhost:6334"),
            ("http://localhost:63330", "http://localhost:63330"),
            ("http://localhost:16333", "http://localhost:16333"),
            ("http://qdrant.internal:9999", "http://qdrant.internal:9999"),
            ("http://qdrant.internal", "http://qdrant.internal"),
            ("https://qdrant.example.com", "https://qdrant.example.com"),
            (
                "https://abc-123.eu-central.aws.cloud.qdrant.io:6334",
                "https://abc-123.eu-central.aws.cloud.qdrant.io:6334",
            ),
            ("http://[::1]:6334", "http://[::1]:6334"),
            ("  http://localhost:6333  ", "http://localhost:6334"),
        ] {
            assert_eq!(
                normalize_qdrant_url(input).expect(input),
                expected,
                "input {input:?}"
            );
        }
    }

    #[test]
    fn malformed_qdrant_urls_give_actionable_errors() {
        for input in [
            "",
            "localhost:6334",
            "qdrant.example.com",
            "grpc://localhost:6334",
            "http://",
            "http://localhost:99999",
            "http://user:secret-pass@localhost:6334",
        ] {
            let error = normalize_qdrant_url(input).expect_err(input).to_string();
            assert!(error.contains("memory.qdrant.qdrant_url"), "{input:?}: {error}");
            assert!(error.contains("expected http(s)://host[:port]"), "{input:?}: {error}");
            assert!(!error.contains("secret-pass"), "{input:?}: {error}");
        }
    }

    #[test]
    fn namespace_filter_is_a_should_of_keyword_matches() {
        use qdrant_client::qdrant::condition::ConditionOneOf;

        assert_eq!(namespace_filter(&[]), None);
        assert_eq!(namespace_filter(&[String::new()]), None);

        let namespaces = vec!["user::vk-alpha".to_owned(), "project::vk-alpha::repo".to_owned()];
        let filter = namespace_filter(&namespaces).expect("filter for two namespaces");
        assert!(filter.must.is_empty());
        assert!(filter.must_not.is_empty());
        assert!(filter.min_should.is_none());
        let matched = filter
            .should
            .iter()
            .map(|condition| match condition.condition_one_of.as_ref() {
                Some(ConditionOneOf::Field(field)) => {
                    assert_eq!(field.key, "namespace");
                    match field.r#match.as_ref().and_then(|m| m.match_value.as_ref()) {
                        Some(MatchValue::Keyword(value)) => value.clone(),
                        other => panic!("expected a keyword match, got {other:?}"),
                    }
                }
                other => panic!("expected a field condition, got {other:?}"),
            })
            .collect::<Vec<_>>();
        assert_eq!(matched, namespaces);
    }

    #[test]
    fn search_request_always_carries_the_namespace_filter() {
        let namespaces = vec!["user::vk-alpha".to_owned()];
        let filter = namespace_filter(&namespaces).unwrap();
        let request = search_request("obey_memories", vec![0.1, 0.2], filter.clone(), 50, 0.7);
        assert_eq!(request.collection_name, "obey_memories");
        assert_eq!(request.limit, 50);
        assert_eq!(request.score_threshold, Some(0.7));
        assert_eq!(request.filter, Some(filter));
    }

    #[test]
    fn namespace_delete_filter_is_one_exact_keyword_match() {
        use qdrant_client::qdrant::condition::ConditionOneOf;

        for namespace in ["user::vk-alpha", "project::vk-alpha::repo", "user::with space"] {
            let filter = namespace_delete_filter(namespace);
            assert!(filter.should.is_empty() && filter.must_not.is_empty());
            assert_eq!(filter.must.len(), 1, "{namespace}");
            match filter.must[0].condition_one_of.as_ref() {
                Some(ConditionOneOf::Field(field)) => {
                    assert_eq!(field.key, "namespace");
                    // Keyword = exact equality; a Text match would also hit
                    // `user::vk-alpha::child` or token overlaps.
                    assert_eq!(
                        field.r#match.as_ref().and_then(|m| m.match_value.clone()),
                        Some(MatchValue::Keyword(namespace.to_owned()))
                    );
                }
                other => panic!("expected a field condition, got {other:?}"),
            }
        }
    }

    #[test]
    fn connect_failures_are_classified_for_the_supervisor() {
        // A refused connection arrives as `Internal` from qdrant-client.
        assert_eq!(
            class_for_grpc_status(
                13,
                "Failed to connect to http://127.0.0.1:9/: tcp connect error"
            ),
            VectorErrorClass::Unavailable
        );
        assert_eq!(class_for_grpc_status(13, "segment failure"), VectorErrorClass::Other);
        assert_eq!(class_for_grpc_status(16, "Failed to connect to"), VectorErrorClass::AuthFailed);

        assert!(VectorErrorClass::AuthFailed.is_persistent());
        assert!(VectorErrorClass::DimensionMismatch.is_persistent());
        assert!(VectorErrorClass::InvalidConfig.is_persistent());
        assert!(!VectorErrorClass::Unavailable.is_persistent());
        assert!(!VectorErrorClass::NotFound.is_persistent());
        assert!(!VectorErrorClass::Other.is_persistent());

        assert_eq!(class_for_embedding_status(401), VectorErrorClass::AuthFailed);
        assert_eq!(class_for_embedding_status(403), VectorErrorClass::AuthFailed);
        assert_eq!(class_for_embedding_status(429), VectorErrorClass::Unavailable);
        assert_eq!(class_for_embedding_status(503), VectorErrorClass::Unavailable);
        assert_eq!(class_for_embedding_status(400), VectorErrorClass::Other);
        assert_eq!(
            serde_json::to_value(VectorErrorClass::DimensionMismatch).unwrap(),
            serde_json::json!("dimension_mismatch")
        );
    }

    #[tokio::test]
    async fn unusable_embedding_providers_fail_as_invalid_config_without_network() {
        let missing = QdrantConnector::new(MemoryQdrantConfig::default(), None);
        let (class, message) = missing.connect().await.err().expect("no provider");
        assert_eq!(class, VectorErrorClass::InvalidConfig);
        assert!(message.contains("is not configured"), "{message}");

        for provider in [
            serde_json::json!({"name": "oauth", "type": "openai", "base_url": "http://127.0.0.1:1", "auth_method": "oauth"}),
            serde_json::json!({"name": "bedrock", "type": "bedrock"}),
            serde_json::json!({"name": "no-url", "type": "openai"}),
        ] {
            let provider: Provider = serde_json::from_value(provider).unwrap();
            let connector = QdrantConnector::new(MemoryQdrantConfig::default(), Some(provider));
            let (class, _) = connector.connect().await.err().expect("unusable provider");
            assert_eq!(class, VectorErrorClass::InvalidConfig);
        }
    }

    /// A tier whose Qdrant and embedding endpoints would both fail or be
    /// recorded if called.
    fn offline_tier(embedding: &wiremock::MockServer) -> QdrantMemoryVectorTier {
        QdrantMemoryVectorTier {
            qdrant: Arc::new(
                Qdrant::from_url("http://127.0.0.1:1")
                    .skip_compatibility_check()
                    .build()
                    .unwrap(),
            ),
            http: Client::new(),
            collection: "obey_memories".to_owned(),
            similarity_threshold: 0.7,
            embedding_provider: "embeddings".to_owned(),
            embedding_model: "text-embedding-3-small".to_owned(),
            embedding_base_url: format!("{}/v1", embedding.uri()),
            embedding_api_key: String::new(),
            vector_dimension_override: None,
        }
    }

    #[tokio::test]
    async fn empty_namespaces_search_nothing_and_call_nothing() {
        let embedding = wiremock::MockServer::start().await;
        let tier = offline_tier(&embedding);
        assert_eq!(tier.search("deploy steps", &[], 50).await.unwrap(), Vec::new());
        assert_eq!(
            tier.search("deploy steps", &[String::new()], 50).await.unwrap(),
            Vec::new()
        );
        assert!(embedding.received_requests().await.unwrap().is_empty());
    }

    fn keyed_config(
        api_key: Option<&str>,
        encrypted: Option<String>,
        env: Option<&str>,
    ) -> MemoryQdrantConfig {
        MemoryQdrantConfig {
            qdrant_url: "https://qdrant.example.com:6333".to_owned(),
            api_key: api_key.map(str::to_owned),
            api_key_encrypted: encrypted,
            api_key_env: env.map(str::to_owned),
            ..MemoryQdrantConfig::default()
        }
    }

    #[test]
    fn client_config_carries_the_key_from_each_source() {
        let unauthenticated = qdrant_client_config(&keyed_config(None, None, None)).unwrap();
        assert_eq!(unauthenticated.uri, "https://qdrant.example.com:6334");
        assert_eq!(unauthenticated.api_key, None);

        let literal = qdrant_client_config(&keyed_config(Some("fake-qdrant-literal-1"), None, None));
        assert_eq!(literal.unwrap().api_key.as_deref(), Some("fake-qdrant-literal-1"));

        let encrypted = crate::secrets::encrypt_provider_secret("fake-qdrant-stored-2").unwrap();
        let stored = qdrant_client_config(&keyed_config(None, Some(encrypted), None));
        assert_eq!(stored.unwrap().api_key.as_deref(), Some("fake-qdrant-stored-2"));

        let env_name = "MEMORY_VECTOR_TEST_QDRANT_KEY";
        std::env::set_var(env_name, "fake-qdrant-env-3");
        let from_env = qdrant_client_config(&keyed_config(None, None, Some(env_name)));
        std::env::remove_var(env_name);
        assert_eq!(from_env.unwrap().api_key.as_deref(), Some("fake-qdrant-env-3"));

        // An unset variable is no key (the name is never sent as a key).
        let unset = qdrant_client_config(&keyed_config(
            None,
            None,
            Some("MEMORY_VECTOR_TEST_QDRANT_KEY_UNSET"),
        ));
        assert_eq!(unset.unwrap().api_key, None);
    }

    #[derive(Clone)]
    struct LogCapture(Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for LogCapture {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn client_setup_logs_never_contain_the_key() {
        let output = LogCapture(Arc::new(std::sync::Mutex::new(Vec::new())));
        let writer = output.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_max_level(tracing::Level::TRACE)
            .with_writer(move || writer.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            // Remote http with a key (TLS warning) and a 6333 rewrite (info).
            let mut remote = keyed_config(Some("fake-qdrant-log-key-6"), None, None);
            remote.qdrant_url = "http://qdrant.internal:6333".to_owned();
            assert!(qdrant_client_config(&remote).is_ok());
            // Configured but unresolvable keys (warnings).
            let unset = keyed_config(None, None, Some("MEMORY_VECTOR_TEST_QDRANT_KEY_UNSET"));
            assert!(qdrant_client_config(&unset).is_ok());
            let unreadable =
                keyed_config(None, Some("enc-v1:fake-qdrant-log-cipher-7".to_owned()), None);
            assert!(qdrant_client_config(&unreadable).is_ok());
            let unsendable = keyed_config(Some("fake\nqdrant-log-key-8"), None, None);
            assert!(qdrant_client_config(&unsendable).is_err());
        });
        let text = String::from_utf8(output.0.lock().unwrap().clone()).unwrap();
        assert!(text.contains("without TLS"), "{text}");
        assert!(text.contains("could not be resolved"), "{text}");
        for secret in ["fake-qdrant-log-key-6", "fake-qdrant-log-cipher-7", "qdrant-log-key-8"] {
            assert!(!text.contains(secret), "log leaked key material: {text}");
        }
    }

    #[test]
    fn unsendable_key_is_rejected_without_echoing_it() {
        let error = qdrant_client_config(&keyed_config(Some("fake\nqdrant-key-4"), None, None))
            .err()
            .expect("a key with a newline cannot be a header value")
            .to_string();
        assert!(error.contains("cannot be sent"), "{error}");
        assert!(!error.contains("qdrant-key-4"), "{error}");
    }

    #[test]
    fn grpc_auth_failures_classify_as_auth_failed_with_a_fixed_message() {
        assert_eq!(class_for_grpc_code(16), VectorErrorClass::AuthFailed);
        assert_eq!(class_for_grpc_code(7), VectorErrorClass::AuthFailed);
        assert_eq!(class_for_grpc_code(5), VectorErrorClass::NotFound);
        assert_eq!(class_for_grpc_code(14), VectorErrorClass::Unavailable);
        assert_eq!(class_for_grpc_code(4), VectorErrorClass::Unavailable);
        assert_eq!(class_for_grpc_code(3), VectorErrorClass::Other);
        let detail = "Unauthenticated: invalid api-key fake-qdrant-key-5";
        let safe = content_safe_detail(VectorErrorClass::AuthFailed, &detail);
        assert_eq!(safe, QDRANT_AUTH_FAILED_MESSAGE);
        assert!(!safe.contains("fake-qdrant-key-5"));
        assert_eq!(content_safe_detail(VectorErrorClass::NotFound, &"missing"), "missing");

        let io = QdrantError::Io(std::io::Error::other("connection refused"));
        assert_eq!(classify_qdrant_error(&io), VectorErrorClass::Unavailable);
        let conversion = QdrantError::ConversionError("bad vector".to_owned());
        assert_eq!(classify_qdrant_error(&conversion), VectorErrorClass::Other);
        let failure = qdrant_failure("search", &io).to_string();
        assert!(failure.contains("Qdrant search failed"), "{failure}");
    }

    /// Live check against a real Qdrant (`QDRANT_TEST_URL`, e.g.
    /// `http://localhost:6334`; optional `QDRANT_TEST_API_KEY`): the tier
    /// creates the `namespace` keyword index (also on an existing
    /// collection) and filtered searches return only the caller's points.
    #[tokio::test]
    #[ignore = "needs a live Qdrant at QDRANT_TEST_URL"]
    async fn live_qdrant_filters_by_namespace_and_indexes_the_payload() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let url = std::env::var("QDRANT_TEST_URL").expect("QDRANT_TEST_URL");
        let embedding = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/embeddings"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"data": [{"embedding": [0.5, 0.5, 0.5, 0.5]}]})),
            )
            .mount(&embedding)
            .await;
        let provider: Provider = serde_json::from_value(serde_json::json!({
            "name": "embeddings",
            "type": "openai",
            "base_url": embedding.uri(),
        }))
        .unwrap();
        let collection = format!("obey_memory_filter_test_{}", Uuid::new_v4().simple());
        let config = MemoryQdrantConfig {
            qdrant_url: url,
            qdrant_collection: collection.clone(),
            embedding_provider: "embeddings".to_owned(),
            embedding_model: "fake-embedding-model".to_owned(),
            vector_dimension: Some(4),
            similarity_threshold: 0.1,
            api_key: std::env::var("QDRANT_TEST_API_KEY").ok(),
            ..MemoryQdrantConfig::default()
        };
        let tier = QdrantMemoryVectorTier::new(&config, &provider).await.unwrap();
        // Emulate a collection from before the payload index: drop the index
        // the tier just created. Filtering still works without it, and
        // re-initialising below must add it back.
        tier.qdrant
            .delete_field_index(
                qdrant_client::qdrant::DeleteFieldIndexCollectionBuilder::new(
                    &collection,
                    "namespace",
                )
                .wait(true),
            )
            .await
            .unwrap();
        let legacy = tier
            .qdrant
            .collection_info(&collection)
            .await
            .unwrap()
            .result
            .expect("collection info")
            .payload_schema;
        assert!(!legacy.contains_key("namespace"), "{legacy:?}");
        let entry = |namespace: &str| MemoryEntry {
            id: Uuid::new_v4(),
            namespace: namespace.to_owned(),
            content: "Deploys use the canary pipeline first".to_owned(),
            memory_type: crate::memory::MemoryType::Fact,
            relevance_score: 1.0,
            created_at: chrono::Utc::now(),
            last_accessed_at: chrono::Utc::now(),
            access_count: 0,
            source_request_id: None,
            updated_at: None,
            superseded_by: None,
        };
        let mine = entry("user::vk-live-mine");
        let foreign = (0..5).map(|_| entry("user::vk-live-foreign")).collect::<Vec<_>>();
        tier.index(&mine).await.unwrap();
        for other in &foreign {
            tier.index(other).await.unwrap();
        }

        let found = tier
            .search("anything", &["user::vk-live-mine".to_owned()], 3)
            .await
            .unwrap();
        assert_eq!(found.iter().map(|m| m.id).collect::<Vec<_>>(), vec![mine.id]);
        assert_eq!(found[0].namespace.as_deref(), Some("user::vk-live-mine"));
        assert!(tier.search("anything", &[], 3).await.unwrap().is_empty());

        // Reconciliation reads every point with its memory id and namespace,
        // page by page.
        let mut scrolled = Vec::new();
        let mut offset = None;
        loop {
            let page = tier.scroll_point_ids(offset, 2).await.unwrap();
            assert!(page.points.len() <= 2);
            scrolled.extend(page.points);
            offset = page.next_offset;
            if offset.is_none() {
                break;
            }
        }
        assert_eq!(scrolled.len(), 6);
        assert!(scrolled.contains(&VectorPoint {
            id: mine.id,
            namespace: Some("user::vk-live-mine".to_owned()),
        }));
        // A namespace delete removes exactly that namespace's points.
        tier.delete_namespace("user::vk-live-foreign").await.unwrap();
        let remaining = tier.scroll_point_ids(None, 256).await.unwrap().points;
        assert_eq!(remaining.iter().map(|point| point.id).collect::<Vec<_>>(), vec![mine.id]);

        // Re-initialising on the existing collection keeps the data and
        // creates the missing index.
        let again = QdrantMemoryVectorTier::new(&config, &provider).await.unwrap();
        // (`mine` is the only point left after the namespace delete above.)
        let info = again.qdrant.collection_info(&collection).await.unwrap();
        let schema = info.result.expect("collection info").payload_schema;
        assert!(schema.contains_key("namespace"), "payload index missing: {schema:?}");
        assert_eq!(
            again.search("anything", &["user::vk-live-mine".to_owned()], 3).await.unwrap().len(),
            1
        );
        // Once the index exists, initialising again takes the
        // "already exists" path.
        QdrantMemoryVectorTier::new(&config, &provider).await.unwrap();
        again.qdrant.delete_collection(&collection).await.unwrap();
    }

    // **Validates: Requirements 3.1, 3.2, 3.3, 3.4**
    //
    // Preservation: Known OpenAI models must continue to return their correct
    // dimensions from the lookup table without any probe call. This test MUST
    // PASS on both unfixed and fixed code.
    proptest! {
        #[test]
        fn preservation_known_openai_models_return_correct_dimension(
            (model, expected_dim) in prop::sample::select(vec![
                ("text-embedding-3-small", 1536u64),
                ("text-embedding-3-large", 3072u64),
                ("text-embedding-ada-002", 1536u64),
            ])
        ) {
            let resolved = vector_dimension_for_model(model);
            prop_assert_eq!(
                resolved,
                Some(expected_dim),
                "vector_dimension_for_model(\"{}\") returned {:?} but expected Some({}) (preservation violated)",
                model,
                resolved,
                expected_dim
            );
        }
    }

    // **Validates: Requirements 1.1, 1.2**
    //
    // Bug Condition Exploration: non-OpenAI models should return their actual
    // embedding dimension, NOT the default 1536. This test is EXPECTED TO FAIL
    // on unfixed code, proving the bug exists.
    proptest! {
        #[test]
        fn bug_condition_non_openai_models_return_correct_dimension(
            (model, expected_dim) in prop::sample::select(vec![
                ("nomic-embed-text", 768u64),
                ("all-MiniLM-L6-v2", 384u64),
                ("bge-small-en-v1.5", 384u64),
                ("bge-base-en-v1.5", 768u64),
                ("bge-large-en-v1.5", 1024u64),
                ("mxbai-embed-large-v1", 1024u64),
                ("e5-mistral-7b-instruct", 4096u64),
                ("embed-english-v3.0", 1024u64),
                ("embed-multilingual-v3.0", 1024u64),
            ])
        ) {
            let resolved = vector_dimension_for_model(model);
            prop_assert_eq!(
                resolved,
                Some(expected_dim),
                "vector_dimension_for_model(\"{}\") returned {:?} but expected Some({})",
                model,
                resolved,
                expected_dim
            );
        }
    }
}
