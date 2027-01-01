//! OAuth 2.0 client for Streamable HTTP MCP servers: client-credentials grant, refresh-token
//! rotation, bearer injection, 401 retry, persistent token cache (`~/.apsis/oauth_tokens.json`)
//! and an interactive authorization-code + PKCE flow (`tf mcp auth <server>`).

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use ureq::Agent;
use uuid::Uuid;

const TOKEN_HTTP_TIMEOUT_SECS: u64 = 30;
const OAUTH_HTTP_TIMEOUT_SECS: u64 = 15;
const REFRESH_SKEW_SECS: i64 = 60;

/// JSON block `"oauth": { ... }` on a Streamable HTTP MCP server entry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OAuthConfig {
    /// OAuth client id (required for automatic grants; may be empty for pre-seeded tokens).
    pub client_id: String,
    /// Client secret or `env:VAR_NAME` reference.
    pub client_secret: Option<String>,
    /// Token endpoint URL; can be discovered from `issuer` when omitted.
    pub token_url: Option<String>,
    /// Authorization endpoint URL; required for `tf mcp auth <server>`.
    pub authorization_url: Option<String>,
    /// OAuth issuer base URL used to fetch `/.well-known/oauth-authorization-server`.
    pub issuer: Option<String>,
    /// `client_credentials` or `authorization_code`; inferred when omitted.
    pub flow: Option<String>,
    /// Space-separated scopes from JSON `"scope"`.
    pub scope: Option<String>,
    /// Array form of scopes; joined with spaces on the wire.
    #[serde(default)]
    pub scopes: Vec<String>,
    /// Static bearer token seed (or `env:VAR_NAME`).
    pub access_token: Option<String>,
    /// Initial refresh token seed (or `env:VAR_NAME`).
    pub refresh_token: Option<String>,
    /// Environment variable holding a static bearer token.
    pub bearer_token_env: Option<String>,
    /// Local redirect listener port for interactive PKCE auth (0 = ephemeral).
    pub redirect_port: Option<u16>,
    /// Optional path override for the persistent token cache (tests/isolated profiles).
    pub cache_path: Option<PathBuf>,
}

/// One cached OAuth token set.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct StoredToken {
    access_token: String,
    refresh_token: Option<String>,
    token_type: Option<String>,
    /// Unix seconds; 0 means unknown/no expiry.
    expires_at: i64,
    scope: Option<String>,
}

impl StoredToken {
    fn fresh(&self, now: i64) -> bool {
        !self.access_token.is_empty()
            && (self.expires_at == 0 || now.saturating_add(REFRESH_SKEW_SECS) < self.expires_at)
    }

    fn header_value(&self) -> String {
        let kind = self
            .token_type
            .as_deref()
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .unwrap_or("Bearer");
        format!("{kind} {}", self.access_token)
    }
}

/// Stateful OAuth helper owned by one HTTP MCP connection.
#[derive(Debug, Clone)]
pub struct OAuthClient {
    cfg: OAuthConfig,
    server_name: String,
    token: Option<StoredToken>,
    loaded: bool,
    endpoints_resolved: bool,
}

impl OAuthClient {
    pub fn new(mut cfg: OAuthConfig, server_name: &str) -> Self {
        cfg.scope = normalize_scope(&cfg);
        Self {
            cfg,
            server_name: server_name.to_string(),
            token: None,
            loaded: false,
            endpoints_resolved: false,
        }
    }

    pub fn config(&self) -> &OAuthConfig {
        &self.cfg
    }

    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    /// Loads the cached token (if any), merges seed values from config and resolves metadata.
    fn ensure_loaded(&mut self) {
        if self.loaded {
            return;
        }
        self.loaded = true;
        let cached = self.read_cached_token();
        self.token = cached;
        let seed_access = self.resolve_secret(self.cfg.access_token.as_deref());
        let env_bearer = self
            .cfg
            .bearer_token_env
            .as_deref()
            .and_then(|name| env::var(name).ok())
            .filter(|v| !v.trim().is_empty());
        let seed_refresh = self.resolve_secret(self.cfg.refresh_token.as_deref());
        let tok = self.token.get_or_insert_with(StoredToken::default);
        if tok.access_token.is_empty() {
            if let Some(access) = seed_access.or(env_bearer) {
                tok.access_token = access;
                if tok.token_type.is_none() {
                    tok.token_type = Some("Bearer".to_string());
                }
            }
        }
        if tok.refresh_token.is_none() {
            if let Some(refresh) = seed_refresh {
                tok.refresh_token = Some(refresh);
            }
        }
        if tok.access_token.is_empty() && tok.refresh_token.is_none() {
            self.token = None;
        }
    }

    fn resolve_secret(&self, raw: Option<&str>) -> Option<String> {
        let value = raw?.trim();
        if value.is_empty() {
            return None;
        }
        if let Some(var) = value.strip_prefix("env:") {
            return env::var(var.trim()).ok().filter(|v| !v.trim().is_empty());
        }
        Some(value.to_string())
    }

    fn ensure_endpoints(&mut self) -> Result<(), String> {
        if self.endpoints_resolved {
            return Ok(());
        }
        self.endpoints_resolved = true;
        let need_auth = self.cfg.authorization_url.is_none();
        let need_token = self.cfg.token_url.is_none();
        if !need_auth && !need_token {
            return Ok(());
        }
        let Some(issuer) = self
            .cfg
            .issuer
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            if need_token {
                return Err(format!(
                    "MCP server '{}' has oauth without token_url (set token_url or issuer)",
                    self.server_name
                ));
            }
            return Ok(());
        };
        let url = format!(
            "{}/.well-known/oauth-authorization-server",
            issuer.trim_end_matches('/')
        );
        let agent = token_agent(OAUTH_HTTP_TIMEOUT_SECS);
        let (status, text) = http_get_text(&agent, &url)
            .map_err(|e| format!("oauth metadata fetch failed for {url}: {e}"))?;
        if status >= 400 {
            return Err(format!(
                "oauth metadata HTTP {status} from {url}: {}",
                truncate_oneline(&text, 200)
            ));
        }
        let meta: Value = serde_json::from_str(&text)
            .map_err(|e| format!("invalid oauth metadata JSON from {url}: {e}"))?;
        if self.cfg.authorization_url.is_none() {
            self.cfg.authorization_url = meta
                .get("authorization_endpoint")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
        }
        if self.cfg.token_url.is_none() {
            self.cfg.token_url = meta
                .get("token_endpoint")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
        }
        if self.cfg.token_url.is_none() {
            return Err(format!(
                "oauth metadata from {url} has no token_endpoint"
            ));
        }
        Ok(())
    }

    fn flow(&self) -> &'static str {
        match self
            .cfg
            .flow
            .as_deref()
            .map(|f| f.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("client_credentials") | Some("client-credentials") => "client_credentials",
            Some("authorization_code") | Some("authorization-code") | Some("auth_code") => {
                "authorization_code"
            }
            _ if self.cfg.authorization_url.is_some() || self.token_has_refresh() => {
                "authorization_code"
            }
            _ => "client_credentials",
        }
    }

    fn token_has_refresh(&self) -> bool {
        self.token
            .as_ref()
            .and_then(|t| t.refresh_token.as_ref())
            .is_some()
            || self.resolve_secret(self.cfg.refresh_token.as_deref()).is_some()
    }

    /// Returns the full `Authorization` header value, refreshing/obtaining a token as needed.
    pub fn bearer(&mut self) -> Result<String, String> {
        self.ensure_loaded();
        self.ensure_endpoints()?;
        let now = now_unix();
        if let Some(tok) = &self.token {
            if tok.fresh(now) {
                return Ok(tok.header_value());
            }
        }
        self.obtain_token().map_err(|e| {
            format!(
                "server '{}': {e}. Run `tf mcp auth {}` to authorize",
                self.server_name, self.server_name
            )
        })?;
        let tok = self
            .token
            .as_ref()
            .ok_or_else(|| "oauth token acquisition returned no token".to_string())?;
        Ok(tok.header_value())
    }

    /// Drops the in-memory access token (keeping the refresh token) before a 401 retry.
    pub fn invalidate_access_token(&mut self) {
        if let Some(tok) = self.token.as_mut() {
            tok.access_token.clear();
            tok.expires_at = 0;
        }
    }

    fn obtain_token(&mut self) -> Result<(), String> {
        match self.flow() {
            "client_credentials" => {
                let token = self.fetch_client_credentials()?;
                self.store_and_cache(token)?;
                Ok(())
            }
            _ => {
                let refresh = self
                    .token
                    .as_ref()
                    .and_then(|t| t.refresh_token.clone())
                    .or_else(|| self.resolve_secret(self.cfg.refresh_token.as_deref()));
                if let Some(refresh_token) = refresh {
                    match self.fetch_refresh(&refresh_token) {
                        Ok(token) => {
                            self.store_and_cache(token)?;
                            return Ok(());
                        }
                        Err(err) => {
                            // Fall through to a fresh client-credentials attempt only when the
                            // configured flow was inferred (no explicit auth_code flow).
                            let explicit = self
                                .cfg
                                .flow
                                .as_deref()
                                .map(|f| f.to_ascii_lowercase().contains("auth"))
                                .unwrap_or(false);
                            if explicit {
                                return Err(format!("refresh_token grant failed: {err}"));
                            }
                            let token = self.fetch_client_credentials().map_err(|cc_err| {
                                format!("refresh_token failed ({err}); client_credentials failed: {cc_err}")
                            })?;
                            self.store_and_cache(token)?;
                            return Ok(());
                        }
                    }
                }
                Err(
                    "OAuth access token is missing or expired and no refresh_token is available"
                        .to_string(),
                )
            }
        }
    }

    fn fetch_client_credentials(&mut self) -> Result<StoredToken, String> {
        let token_url = self
            .cfg
            .token_url
            .clone()
            .ok_or_else(|| "oauth token_url is not configured".to_string())?;
        if self.cfg.client_id.trim().is_empty() {
            return Err("oauth client_id is empty".to_string());
        }
        let mut form: Vec<(String, String)> = vec![
            ("grant_type".to_string(), "client_credentials".to_string()),
            ("client_id".to_string(), self.cfg.client_id.clone()),
        ];
        if let Some(secret) = self.resolve_secret(self.cfg.client_secret.as_deref()) {
            form.push(("client_secret".to_string(), secret));
        }
        if let Some(scope) = self.cfg.scope.as_deref().filter(|s| !s.is_empty()) {
            form.push(("scope".to_string(), scope.to_string()));
        }
        let agent = token_agent(TOKEN_HTTP_TIMEOUT_SECS);
        let (_status, text) = post_form(&agent, &token_url, &form)?;
        parse_token_response(&text, None)
    }

    fn fetch_refresh(&mut self, refresh_token: &str) -> Result<StoredToken, String> {
        let token_url = self
            .cfg
            .token_url
            .clone()
            .ok_or_else(|| "oauth token_url is not configured".to_string())?;
        let mut form: Vec<(String, String)> = vec![
            ("grant_type".to_string(), "refresh_token".to_string()),
            ("refresh_token".to_string(), refresh_token.to_string()),
        ];
        if !self.cfg.client_id.trim().is_empty() {
            form.push(("client_id".to_string(), self.cfg.client_id.clone()));
        }
        if let Some(secret) = self.resolve_secret(self.cfg.client_secret.as_deref()) {
            form.push(("client_secret".to_string(), secret));
        }
        let agent = token_agent(TOKEN_HTTP_TIMEOUT_SECS);
        let (_status, text) = post_form(&agent, &token_url, &form)?;
        parse_token_response(&text, Some(refresh_token))
    }

    fn fetch_authorization_code(
        &mut self,
        code: &str,
        redirect_uri: &str,
        verifier: &str,
    ) -> Result<StoredToken, String> {
        self.ensure_endpoints()?;
        let token_url = self
            .cfg
            .token_url
            .clone()
            .ok_or_else(|| "oauth token_url is not configured".to_string())?;
        let mut form: Vec<(String, String)> = vec![
            ("grant_type".to_string(), "authorization_code".to_string()),
            ("code".to_string(), code.to_string()),
            ("redirect_uri".to_string(), redirect_uri.to_string()),
            ("client_id".to_string(), self.cfg.client_id.clone()),
            ("code_verifier".to_string(), verifier.to_string()),
        ];
        if let Some(secret) = self.resolve_secret(self.cfg.client_secret.as_deref()) {
            form.push(("client_secret".to_string(), secret));
        }
        let agent = token_agent(TOKEN_HTTP_TIMEOUT_SECS);
        let (_status, text) = post_form(&agent, &token_url, &form)?;
        parse_token_response(&text, None)
    }

    fn store_and_cache(&mut self, token: StoredToken) -> Result<(), String> {
        self.write_cached_token(&token)?;
        self.token = Some(token);
        Ok(())
    }

    fn cache_path(&self) -> PathBuf {
        if let Some(path) = &self.cfg.cache_path {
            return path.clone();
        }
        if let Ok(path) = env::var("APSIS_OAUTH_CACHE") {
            if !path.trim().is_empty() {
                return PathBuf::from(path);
            }
        }
        home_dir().join(".apsis").join("oauth_tokens.json")
    }

    fn cache_key(&self) -> String {
        let endpoint = self
            .cfg
            .token_url
            .as_deref()
            .or(self.cfg.authorization_url.as_deref())
            .or(self.cfg.issuer.as_deref())
            .unwrap_or("");
        format!("{endpoint}|{}", self.cfg.client_id)
    }

    fn read_cached_token(&self) -> Option<StoredToken> {
        let path = self.cache_path();
        let text = fs::read_to_string(path).ok()?;
        let map: BTreeMap<String, StoredToken> = serde_json::from_str(&text).ok()?;
        map.get(&self.cache_key()).cloned()
    }

    fn write_cached_token(&self, token: &StoredToken) -> Result<(), String> {
        let path = self.cache_path();
        let mut map = fs::read_to_string(&path)
            .ok()
            .and_then(|text| serde_json::from_str::<BTreeMap<String, StoredToken>>(&text).ok())
            .unwrap_or_default();
        map.insert(self.cache_key(), token.clone());
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create oauth cache directory: {e}"))?;
        }
        let body = serde_json::to_string_pretty(&map)
            .map_err(|e| format!("failed to serialize oauth cache: {e}"))?;
        fs::write(&path, format!("{body}\n"))
            .map_err(|e| format!("failed to write oauth cache {}: {e}", path.display()))?;
        restrict_permissions(&path);
        Ok(())
    }
}

fn restrict_permissions(path: &PathBuf) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

fn home_dir() -> PathBuf {
    env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn normalize_scope(cfg: &OAuthConfig) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    if let Some(raw) = cfg.scope.as_deref() {
        for part in raw.split_whitespace() {
            if !part.is_empty() && !parts.iter().any(|p| p == part) {
                parts.push(part.to_string());
            }
        }
    }
    for part in &cfg.scopes {
        let part = part.trim();
        if !part.is_empty() && !parts.iter().any(|p| p == part) {
            parts.push(part.to_string());
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(" "))
    }
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn token_agent(timeout_secs: u64) -> Agent {
    Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(timeout_secs)))
        .build()
        .into()
}

fn post_form(agent: &Agent, url: &str, form: &[(String, String)]) -> Result<(u16, String), String> {
    let body = form
        .iter()
        .map(|(k, v)| format!("{}={}", percent_encode(k), percent_encode(v)))
        .collect::<Vec<_>>()
        .join("&");
    let mut resp = agent
        .post(url)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .header("Accept", "application/json")
        .send(body.as_str())
        .map_err(|e| format!("OAuth token request to {url} failed: {e}"))?;
    let status = resp.status().as_u16();
    let text = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("OAuth token response read failed: {e}"))?;
    if status >= 400 {
        return Err(format!(
            "OAuth token endpoint HTTP {status}: {}",
            truncate_oneline(&text, 200)
        ));
    }
    Ok((status, text))
}

fn http_get_text(agent: &Agent, url: &str) -> Result<(u16, String), String> {
    let mut resp = agent
        .get(url)
        .header("Accept", "application/json")
        .call()
        .map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    let text = resp.body_mut().read_to_string().map_err(|e| e.to_string())?;
    Ok((status, text))
}

fn parse_token_response(text: &str, previous_refresh: Option<&str>) -> Result<StoredToken, String> {
    let value: Value = serde_json::from_str(text)
        .map_err(|e| format!("invalid OAuth token JSON: {e}"))?;
    if let Some(err) = value.get("error").and_then(Value::as_str) {
        let desc = value
            .get("error_description")
            .and_then(Value::as_str)
            .unwrap_or("");
        return Err(if desc.is_empty() {
            format!("OAuth error: {err}")
        } else {
            format!("OAuth error: {err} ({desc})")
        });
    }
    let access = value
        .get("access_token")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "OAuth token response has no access_token".to_string())?
        .to_string();
    let refresh = value
        .get("refresh_token")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.to_string())
        .or_else(|| previous_refresh.map(|s| s.to_string()));
    let expires_at = match value.get("expires_in") {
        Some(Value::Number(n)) => n
            .as_i64()
            .or_else(|| n.as_f64().map(|f| f as i64))
            .map(|secs| now_unix().saturating_add(secs.max(0)))
            .unwrap_or(0),
        Some(Value::String(s)) => s
            .trim()
            .parse::<i64>()
            .map(|secs| now_unix().saturating_add(secs.max(0)))
            .unwrap_or(0),
        _ => 0,
    };
    Ok(StoredToken {
        access_token: access,
        refresh_token: refresh,
        token_type: value
            .get("token_type")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        expires_at,
        scope: value
            .get("scope")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
    })
}

fn truncate_oneline(text: &str, max_chars: usize) -> String {
    let one: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let trimmed = one.trim();
    let mut iter = trimmed.chars();
    let collected: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() && max_chars > 3 {
        let mut s: String = collected.chars().take(max_chars - 3).collect();
        s.push_str("...");
        s
    } else {
        collected
    }
}

fn percent_encode(value: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::new();
    for b in value.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => {
                out.push('%');
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0F) as usize] as char);
            }
        }
    }
    out
}

fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hi = (bytes[i + 1] as char).to_digit(16);
                let lo = (bytes[i + 2] as char).to_digit(16);
                if let (Some(h), Some(l)) = (hi, lo) {
                    out.push((h * 16 + l) as u8);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_query(query: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(percent_decode(k), percent_decode(v));
        } else {
            map.insert(percent_decode(pair), String::new());
        }
    }
    map
}

fn base64url(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::new();
    let mut i = 0usize;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16)
            | ((bytes[i + 1] as u32) << 8)
            | bytes[i + 2] as u32;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(TABLE[((n >> 6) & 63) as usize] as char);
        out.push(TABLE[(n & 63) as usize] as char);
        i += 3;
    }
    let rem = bytes.len() - i;
    if rem == 1 {
        let n = (bytes[i] as u32) << 16;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
    } else if rem == 2 {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(TABLE[((n >> 6) & 63) as usize] as char);
    }
    out
}

fn pkce_challenge(verifier: &str) -> String {
    let digest = Sha256::digest(verifier.as_bytes());
    base64url(&digest)
}

fn build_authorization_url(
    authorization_url: &str,
    cfg: &OAuthConfig,
    redirect_uri: &str,
    state: &str,
    challenge: &str,
) -> String {
    let mut params: Vec<(&str, String)> = vec![
        ("response_type", "code".to_string()),
        ("client_id", cfg.client_id.clone()),
        ("redirect_uri", redirect_uri.to_string()),
        ("state", state.to_string()),
        ("code_challenge", challenge.to_string()),
        ("code_challenge_method", "S256".to_string()),
    ];
    if let Some(scope) = cfg.scope.as_deref().filter(|s| !s.is_empty()) {
        params.push(("scope", scope.to_string()));
    }
    let query = params
        .into_iter()
        .map(|(k, v)| format!("{}={}", percent_encode(k), percent_encode(&v)))
        .collect::<Vec<_>>()
        .join("&");
    let sep = if authorization_url.contains('?') {
        if authorization_url.ends_with('?') || authorization_url.ends_with('&') {
            ""
        } else {
            "&"
        }
    } else {
        "?"
    };
    format!("{authorization_url}{sep}{query}")
}

/// Runs an interactive OAuth 2.0 Authorization Code + PKCE flow against the configured server:
/// opens the browser, accepts the localhost redirect, exchanges the code and stores the token.
pub fn authorize_interactive(cfg: &OAuthConfig, server_name: &str) -> Result<String, String> {
    let mut client = OAuthClient::new(cfg.clone(), server_name);
    client.ensure_loaded();
    client.ensure_endpoints()?;
    if client.cfg.client_id.trim().is_empty() {
        return Err("oauth.client_id is empty".to_string());
    }
    let authorization_url = client
        .cfg
        .authorization_url
        .clone()
        .ok_or_else(|| "oauth.authorization_url (or issuer metadata) is required".to_string())?;
    let token_url = client
        .cfg
        .token_url
        .clone()
        .ok_or_else(|| "oauth.token_url (or issuer metadata) is required".to_string())?;

    let listener = TcpListener::bind(("127.0.0.1", client.cfg.redirect_port.unwrap_or(0)))
        .map_err(|e| format!("failed to bind local OAuth redirect listener: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("failed to read OAuth redirect port: {e}"))?
        .port();
    let redirect_uri = format!("http://127.0.0.1:{port}/callback");
    let verifier = format!(
        "{}{}",
        Uuid::new_v4().to_string().replace('-', ""),
        Uuid::new_v4().to_string().replace('-', "")
    );
    let challenge = pkce_challenge(&verifier);
    let state = Uuid::new_v4().to_string();
    let url = build_authorization_url(&authorization_url, &client.cfg, &redirect_uri, &state, &challenge);

    println!("Open this URL to authorize MCP server '{server_name}':\n{url}");
    open_browser(&url);
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("failed to configure redirect listener: {e}"))?;
    let deadline = Instant::now() + Duration::from_secs(300);
    let code = loop {
        if Instant::now() >= deadline {
            return Err("OAuth authorization timed out after 300s".to_string());
        }
        match listener.accept() {
            Ok((mut stream, _addr)) => {
                stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
                stream.set_write_timeout(Some(Duration::from_secs(2))).ok();
                let request_line = read_request_line(&mut stream);
                let path = request_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .to_string();
                if path.starts_with("/favicon.ico") {
                    let _ = write_http_response(&mut stream, 404, "text/plain", "not found");
                    continue;
                }
                let (path_only, query) = match path.split_once('?') {
                    Some((p, q)) => (p, q),
                    None => (path.as_str(), ""),
                };
                if path_only != "/callback" {
                    let _ = write_http_response(&mut stream, 404, "text/plain", "not found");
                    continue;
                }
                let params = parse_query(query);
                if let Some(err) = params.get("error") {
                    let desc = params.get("error_description").cloned().unwrap_or_default();
                    let _ = write_http_response(
                        &mut stream,
                        400,
                        "text/html",
                        "<h1>Authorization failed</h1>",
                    );
                    return Err(if desc.is_empty() {
                        format!("OAuth authorization error: {err}")
                    } else {
                        format!("OAuth authorization error: {err} ({desc})")
                    });
                }
                if params.get("state").map(String::as_str) != Some(state.as_str()) {
                    let _ = write_http_response(
                        &mut stream,
                        400,
                        "text/html",
                        "<h1>Invalid OAuth state</h1>",
                    );
                    continue;
                }
                let Some(code) = params.get("code").cloned().filter(|c| !c.is_empty()) else {
                    let _ = write_http_response(
                        &mut stream,
                        400,
                        "text/html",
                        "<h1>Missing authorization code</h1>",
                    );
                    continue;
                };
                let _ = write_http_response(
                    &mut stream,
                    200,
                    "text/html",
                    "<h1>Apsis MCP authorized</h1><p>You can close this tab and return to the terminal.</p>",
                );
                break code;
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(50));
            }
            Err(e) => return Err(format!("OAuth redirect listener failed: {e}")),
        }
    };

    let token = client.fetch_authorization_code(&code, &redirect_uri, &verifier)?;
    client.store_and_cache(token)?;
    Ok(format!(
        "Authorized MCP server '{}' via {} and stored token in {}.",
        server_name,
        token_url,
        client.cache_path().display()
    ))
}

fn open_browser(url: &str) {
    #[cfg(target_os = "macos")]
    let result = Command::new("open").arg(url).spawn();
    #[cfg(target_os = "windows")]
    let result = Command::new("cmd").args(["/C", "start", "", url]).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let result = Command::new("xdg-open").arg(url).spawn();
    let _ = result;
}

fn read_request_line(stream: &mut TcpStream) -> String {
    let mut line = String::new();
    let Ok(mut reader) = stream.try_clone() else {
        return line;
    };
    let mut buf_reader = BufReader::new(&mut reader);
    let _ = buf_reader.read_line(&mut line);
    line
}

fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Error",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Read;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!(
            "apsis-oauth-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn percent_and_base64url_helpers() {
        assert_eq!(percent_encode("a b+c/="), "a%20b%2Bc%2F%3D");
        assert_eq!(percent_decode("a%20b+c%2B"), "a b c+");
        // RFC 7636 appendix B: verifier -> challenge.
        assert_eq!(
            pkce_challenge("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"),
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );
    }

    #[test]
    fn client_credentials_fetches_caches_and_refreshes_on_401() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let token_hits = Arc::new(AtomicUsize::new(0));
        let token_hits_srv = Arc::clone(&token_hits);
        let accept = Arc::new(AtomicUsize::new(0));
        let accept_srv = Arc::clone(&accept);
        let handle = thread::spawn(move || {
            let mut n = 0usize;
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                n += 1;
                let _ = accept_srv.fetch_add(1, Ordering::SeqCst);
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                reader.read_line(&mut req_line).unwrap_or(0);
                let mut content_len = 0usize;
                loop {
                    let mut h = String::new();
                    if reader.read_line(&mut h).unwrap_or(0) == 0 {
                        break;
                    }
                    let ht = h.trim();
                    if ht.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = ht.split_once(':') {
                        if k.eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                let mut body = vec![0u8; content_len];
                reader.read_exact(&mut body).ok();
                let body_str = String::from_utf8_lossy(&body);
                let resp_body = if req_line.contains("/token") {
                    let hit = token_hits_srv.fetch_add(1, Ordering::SeqCst);
                    assert!(body_str.contains("grant_type=client_credentials"));
                    assert!(body_str.contains("client_id=test-client"));
                    json!({
                        "access_token": format!("tok-{hit}"),
                        "token_type": "Bearer",
                        "expires_in": 3600,
                        "refresh_token": "refresh-1"
                    })
                    .to_string()
                } else {
                    // First MCP request fails 401 to exercise forced refresh; next succeeds.
                    if n <= 4 {
                        String::new()
                    } else {
                        json!({"jsonrpc":"2.0","id":1,"result":{"ok":true}}).to_string()
                    }
                };
                let status = if req_line.contains("/token") {
                    "200 OK"
                } else if n <= 4 {
                    "401 Unauthorized"
                } else {
                    "200 OK"
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    resp_body.len(),
                    resp_body
                );
                let _ = stream.write_all(resp.as_bytes());
                if n >= 12 {
                    break;
                }
            }
        });

        let dir = temp_dir("cc");
        let cache = dir.join("tokens.json");
        let cfg = OAuthConfig {
            client_id: "test-client".to_string(),
            client_secret: Some("shh".to_string()),
            token_url: Some(format!("http://{addr}/token")),
            flow: Some("client_credentials".to_string()),
            scope: Some("mcp:tools".to_string()),
            cache_path: Some(cache.clone()),
            ..OAuthConfig::default()
        };
        let mut client = OAuthClient::new(cfg, "remote");
        let header = client.bearer().unwrap();
        assert_eq!(header, "Bearer tok-0");
        assert!(cache.exists());
        // Persistent cache is reused by a fresh client (no new token request).
        let cfg2 = OAuthConfig {
            client_id: "test-client".to_string(),
            token_url: Some(format!("http://{addr}/token")),
            flow: Some("client_credentials".to_string()),
            cache_path: Some(cache.clone()),
            ..OAuthConfig::default()
        };
        let mut client2 = OAuthClient::new(cfg2, "remote");
        assert_eq!(client2.bearer().unwrap(), "Bearer tok-0");
        // Invalidate simulated 401 and refresh; client_credentials flow re-grants.
        client2.invalidate_access_token();
        assert_eq!(client2.bearer().unwrap(), "Bearer tok-1");
        assert_eq!(token_hits.load(Ordering::SeqCst), 2);
        drop(handle);
        let _ = fs::remove_dir_all(&dir);
        let _ = accept.load(Ordering::SeqCst);
    }

    #[test]
    fn token_response_errors_and_refresh_rotation() {
        assert!(parse_token_response(r#"{"error":"invalid_grant","error_description":"expired"}"#, None)
            .unwrap_err()
            .contains("invalid_grant"));
        assert!(parse_token_response("{}", None)
            .unwrap_err()
            .contains("no access_token"));
        let tok = parse_token_response(
            r#"{"access_token":"a1","refresh_token":"r1","expires_in":120,"token_type":"Bearer"}"#,
            Some("old"),
        )
        .unwrap();
        assert_eq!(tok.refresh_token.as_deref(), Some("r1"));
        let tok2 = parse_token_response(r#"{"access_token":"a2"}"#, Some("r1")).unwrap();
        assert_eq!(tok2.refresh_token.as_deref(), Some("r1"));
        assert_eq!(tok2.header_value(), "Bearer a2");
    }

    #[test]
    fn metadata_discovery_fills_endpoints() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            for stream in listener.incoming().take(2) {
                let Ok(mut stream) = stream else { break };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                reader.read_line(&mut req_line).unwrap_or(0);
                let mut content_len = 0usize;
                loop {
                    let mut h = String::new();
                    if reader.read_line(&mut h).unwrap_or(0) == 0 { break; }
                    let ht = h.trim();
                    if ht.is_empty() { break; }
                    if let Some((k, v)) = ht.split_once(':') {
                        if k.eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                if content_len > 0 {
                    let mut discard = vec![0u8; content_len];
                    let _ = reader.read_exact(&mut discard);
                }
                let body = if req_line.contains("/.well-known/oauth-authorization-server") {
                    json!({
                        "authorization_endpoint": format!("http://{addr}/authorize"),
                        "token_endpoint": format!("http://{addr}/token")
                    })
                    .to_string()
                } else {
                    json!({"access_token":"meta-token","expires_in":3600}).to_string()
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    body.len(), body
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        });
        let cfg = OAuthConfig {
            client_id: "meta-client".to_string(),
            issuer: Some(format!("http://{addr}")),
            flow: Some("client_credentials".to_string()),
            cache_path: Some(temp_dir("meta").join("tokens.json")),
            ..OAuthConfig::default()
        };
        let mut client = OAuthClient::new(cfg, "meta");
        assert_eq!(client.bearer().unwrap(), "Bearer meta-token");
        handle.join().ok();
    }
}
