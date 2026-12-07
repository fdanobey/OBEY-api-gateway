//! GitHub release manifest validation and retrieval.

use reqwest::{Client, Response, Url};
use semver::Version;
use serde::{de, Deserialize, Deserializer, Serialize};
use thiserror::Error;

const MANIFEST_MAX_BYTES: usize = 256 * 1024;
const MANIFEST_PATH: &str = "releases/latest/download/latest.json";

#[derive(Debug, Error)]
pub enum ManifestError {
    #[error("could not initialize the update manifest client")]
    Client,
    #[error("invalid update repository")]
    InvalidRepo,
    #[error("could not fetch the update manifest")]
    Fetch,
    #[error("could not read the update manifest response")]
    Read,
    #[error("update manifest request returned HTTP {0}")]
    Status(u16),
    #[error("update manifest exceeds 256 KB")]
    TooLarge,
    #[error("update manifest JSON is invalid (line {line}, column {column})")]
    InvalidManifest { line: usize, column: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Platform {
    #[serde(rename = "windows-x86_64")]
    WindowsX86_64,
    #[serde(rename = "linux-x86_64")]
    LinuxX86_64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AssetKind {
    Portable,
    Installer,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Asset {
    pub name: String,
    #[serde(deserialize_with = "deserialize_https_url")]
    pub url: String,
    #[serde(deserialize_with = "deserialize_sha256")]
    pub sha256: String,
    pub platform: Platform,
    pub kind: AssetKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub version: Version,
    #[serde(deserialize_with = "deserialize_released_at")]
    pub released_at: String,
    pub assets: Vec<Asset>,
}

impl Manifest {
    pub fn asset_for(&self, platform: Platform, kind: AssetKind) -> Option<&Asset> {
        self.assets
            .iter()
            .find(|asset| asset.platform == platform && asset.kind == kind)
    }
}

pub fn is_newer(running: &Version, latest: &Version) -> bool {
    latest.cmp_precedence(running).is_gt()
}

fn deserialize_released_at<'de, D: Deserializer<'de>>(de: D) -> Result<String, D::Error> {
    let value = String::deserialize(de)?;
    chrono::DateTime::parse_from_rfc3339(&value)
        .map_err(|_| de::Error::custom("released_at must be RFC 3339"))?;
    Ok(value)
}

fn deserialize_https_url<'de, D: Deserializer<'de>>(de: D) -> Result<String, D::Error> {
    let value = String::deserialize(de)?;
    let valid = value
        .split_once("://")
        .is_some_and(|(scheme, _)| scheme.eq_ignore_ascii_case("https"))
        && !value.contains(char::is_whitespace)
        && Url::parse(&value).is_ok_and(|url| {
            url.scheme() == "https" && url.has_host() && url.username().is_empty() && url.password().is_none()
        });
    if !valid {
        return Err(de::Error::custom("asset URL must be HTTPS without credentials"));
    }
    Ok(value)
}

fn deserialize_sha256<'de, D: Deserializer<'de>>(de: D) -> Result<String, D::Error> {
    let value = String::deserialize(de)?;
    if value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(de::Error::custom("sha256 must contain exactly 64 hex digits"));
    }
    Ok(value)
}

/// A dedicated client for public release assets, with HTTPS required even on redirects.
pub struct ManifestClient(Client);

impl ManifestClient {
    pub fn new() -> Result<Self, ManifestError> {
        Client::builder()
            .https_only(true)
            .retry(reqwest::retry::never())
            .referer(false)
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .map(Self)
            .map_err(|_| ManifestError::Client)
    }
}

pub async fn fetch_manifest(client: &ManifestClient, repo: &str) -> Result<Manifest, ManifestError> {
    fetch_manifest_url(&client.0, &manifest_url(repo)?).await
}

fn manifest_url(repo: &str) -> Result<String, ManifestError> {
    let valid_segment = |segment: &str| {
        !matches!(segment, "" | "." | "..")
            && segment
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"-_.".contains(&byte))
    };
    if !repo
        .split_once('/')
        .is_some_and(|(owner, name)| valid_segment(owner) && valid_segment(name))
    {
        return Err(ManifestError::InvalidRepo);
    }
    Ok(format!("https://github.com/{repo}/{MANIFEST_PATH}"))
}

async fn fetch_manifest_url(client: &Client, url: &str) -> Result<Manifest, ManifestError> {
    let response = client.get(url).send().await.map_err(|error| {
        tracing::debug!(timeout = error.is_timeout(), "update manifest request failed");
        ManifestError::Fetch
    })?;
    if !response.status().is_success() {
        return Err(ManifestError::Status(response.status().as_u16()));
    }
    read_manifest(response).await
}

async fn read_manifest(mut response: Response) -> Result<Manifest, ManifestError> {
    if response
        .content_length()
        .is_some_and(|length| length > MANIFEST_MAX_BYTES as u64)
    {
        return Err(ManifestError::TooLarge);
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|_| ManifestError::Read)? {
        if chunk.len() > MANIFEST_MAX_BYTES - body.len() {
            return Err(ManifestError::TooLarge);
        }
        body.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&body).map_err(|error| ManifestError::InvalidManifest {
        line: error.line(),
        column: error.column(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn manifest_json() -> Value {
        json!({
            "version": "1.2.3",
            "released_at": "2026-12-01T00:00:00Z",
            "assets": [{
                "name": "gateway.zip",
                "url": "https://github.com/example/repo/releases/download/v1.2.3/gateway.zip",
                "sha256": "aF".repeat(32),
                "platform": "windows-x86_64",
                "kind": "portable"
            }, {
                "name": "gateway-setup.exe",
                "url": "https://github.com/example/repo/releases/download/v1.2.3/gateway-setup.exe",
                "sha256": "bc".repeat(32),
                "platform": "windows-x86_64",
                "kind": "installer"
            }, {
                "name": "gateway.tar.gz",
                "url": "https://github.com/example/repo/releases/download/v1.2.3/gateway.tar.gz",
                "sha256": "12".repeat(32),
                "platform": "linux-x86_64",
                "kind": "portable"
            }]
        })
    }

    #[test]
    fn rejects_missing_fields() {
        for field in ["version", "released_at", "assets"] {
            let mut value = manifest_json();
            value.as_object_mut().unwrap().remove(field);
            assert!(serde_json::from_value::<Manifest>(value).is_err(), "{field}");
        }
        for field in ["name", "url", "sha256", "platform", "kind"] {
            let mut value = manifest_json()["assets"][0].clone();
            value.as_object_mut().unwrap().remove(field);
            assert!(serde_json::from_value::<Asset>(value).is_err(), "{field}");
        }
    }

    #[test]
    fn rejects_invalid_asset_fields() {
        for (field, bad) in [
            ("url", json!("http://example.com/file")),
            ("url", json!("https://")),
            ("url", json!("https://user:password@example.com/file")),
            ("sha256", json!("a".repeat(63))),
            ("sha256", json!("a".repeat(65))),
            ("sha256", json!("g".repeat(64))),
            ("platform", json!("windows-arm64")),
            ("kind", json!("container")),
        ] {
            let mut value = manifest_json()["assets"][0].clone();
            value[field] = bad;
            assert!(serde_json::from_value::<Asset>(value).is_err(), "{field}");
        }
    }

    #[test]
    fn rejects_invalid_manifest_fields() {
        for (field, bad) in [
            ("version", "v1.2.3"),
            ("version", "1.2"),
            ("released_at", "2026-12-01"),
            ("released_at", "2026-12-01T00:00:00"),
            ("unexpected", "value"),
        ] {
            let mut value = manifest_json();
            value[field] = json!(bad);
            assert!(serde_json::from_value::<Manifest>(value).is_err(), "{field}");
        }
    }

    #[test]
    fn asset_for_matches_platform_and_kind() {
        let manifest: Manifest = serde_json::from_value(manifest_json()).unwrap();
        for (platform, kind, name) in [
            (Platform::WindowsX86_64, AssetKind::Portable, "gateway.zip"),
            (Platform::WindowsX86_64, AssetKind::Installer, "gateway-setup.exe"),
            (Platform::LinuxX86_64, AssetKind::Portable, "gateway.tar.gz"),
        ] {
            assert_eq!(manifest.asset_for(platform, kind).unwrap().name, name);
        }
        assert!(manifest.asset_for(Platform::LinuxX86_64, AssetKind::Installer).is_none());
    }

    #[test]
    fn compares_semver_precedence() {
        for (running, latest, newer) in [
            ("1.2.9", "1.2.10", true),
            ("1.2.3-rc.1", "1.2.3", true),
            ("1.2.3", "1.2.3-rc.1", false),
            ("1.2.3", "1.2.3", false),
            ("1.2.3", "1.2.2", false),
            ("1.2.3+build.1", "1.2.3+build.2", false),
        ] {
            assert_eq!(is_newer(&running.parse().unwrap(), &latest.parse().unwrap()), newer);
        }
    }

    #[test]
    fn builds_only_the_direct_release_asset_url() {
        assert_eq!(
            manifest_url("example/repo").unwrap(),
            "https://github.com/example/repo/releases/latest/download/latest.json"
        );
        for repo in ["example", "example/../repo", "example/repo?token=secret"] {
            assert!(matches!(manifest_url(repo), Err(ManifestError::InvalidRepo)));
        }
    }

    async fn mock_response(template: ResponseTemplate) -> (MockServer, String) {
        let server = MockServer::start().await;
        let path_to_asset = format!("/example/repo/{MANIFEST_PATH}");
        Mock::given(method("GET"))
            .and(path(path_to_asset.as_str()))
            .respond_with(template)
            .expect(1)
            .mount(&server)
            .await;
        let url = format!("{}{path_to_asset}", server.uri());
        (server, url)
    }

    fn mock_client() -> Client {
        Client::builder().no_proxy().retry(reqwest::retry::never()).build().unwrap()
    }

    #[tokio::test]
    async fn fetch_accepts_exactly_the_response_limit() {
        let mut body = manifest_json().to_string();
        body.push_str(&" ".repeat(MANIFEST_MAX_BYTES - body.len()));
        let (server, url) = mock_response(ResponseTemplate::new(200).set_body_string(body)).await;
        let manifest = fetch_manifest_url(&mock_client(), &url).await.unwrap();
        assert_eq!(manifest.version, Version::new(1, 2, 3));
        server.verify().await;
    }

    #[tokio::test]
    async fn fetch_rejects_oversized_response() {
        let body = "x".repeat(MANIFEST_MAX_BYTES + 1);
        let (server, url) = mock_response(ResponseTemplate::new(200).set_body_string(body)).await;
        assert!(matches!(fetch_manifest_url(&mock_client(), &url).await, Err(ManifestError::TooLarge)));
        server.verify().await;
    }

    #[tokio::test]
    async fn read_rejects_oversized_chunked_response() {
        let (server, url) = mock_response(
            ResponseTemplate::new(200)
                .set_body_string("x".repeat(MANIFEST_MAX_BYTES + 1))
                .insert_header("transfer-encoding", "chunked"),
        )
        .await;
        let response = mock_client().get(url).send().await.unwrap();
        assert_eq!(response.content_length(), None);
        assert!(matches!(read_manifest(response).await, Err(ManifestError::TooLarge)));
        server.verify().await;
    }

    #[tokio::test]
    async fn fetch_reports_failed_status_after_one_attempt() {
        let (server, url) = mock_response(ResponseTemplate::new(503)).await;
        assert!(matches!(fetch_manifest_url(&mock_client(), &url).await, Err(ManifestError::Status(503))));
        server.verify().await;
    }
}
