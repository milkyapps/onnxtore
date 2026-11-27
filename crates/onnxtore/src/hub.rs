//! Minimal client for the model hub the catalog's repositories live on.

use std::fmt;
use std::path::{Component, Path};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail, ensure};
use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, utf8_percent_encode};
use serde::Deserialize;
use ureq::config::RedirectAuthHeaders;
use ureq::http::Response;
use ureq::{Agent, Body};

const HUB: &str = "https://huggingface.co";
const ATTEMPTS: u32 = 5;
/// Everything but unreserved characters and the path separator.
const PATH: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'/')
    .remove(b'-')
    .remove(b'_')
    .remove(b'.')
    .remove(b'~');

/// Expected content hash of a file, as reported by the Hub.
#[derive(Debug, Clone, PartialEq)]
pub enum Digest {
    /// Large (LFS) files.
    Sha256(String),
    /// Small files stored directly in git.
    GitBlobSha1(String),
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Digest::Sha256(hex) => write!(f, "sha256:{hex}"),
            Digest::GitBlobSha1(hex) => write!(f, "git-sha1:{hex}"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RemoteFile {
    pub path: String,
    pub size: u64,
    pub digest: Digest,
}

/// The files of a repository at one commit.
pub struct Snapshot {
    pub commit: String,
    pub files: Vec<RemoteFile>,
}

pub struct Hub {
    agent: Agent,
    base: String,
    token: Option<String>,
}

#[derive(Deserialize)]
struct Revision {
    sha: String,
}

#[derive(Deserialize)]
struct Entry {
    r#type: String,
    path: String,
    size: u64,
    oid: String,
    lfs: Option<Lfs>,
}

#[derive(Deserialize)]
struct Lfs {
    oid: String,
    size: u64,
}

impl Hub {
    /// Uses `HF_TOKEN` when set, for private or gated repositories.
    pub fn from_env() -> Self {
        let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty());
        Self::new(HUB, token)
    }

    pub fn new(base: &str, token: Option<String>) -> Self {
        let agent = Agent::config_builder()
            .user_agent(concat!("onnxtore/", env!("CARGO_PKG_VERSION")))
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(60)))
            // Never forward the token to the CDN that serves large files.
            .redirect_auth_headers(RedirectAuthHeaders::SameHost)
            .build()
            .into();
        Self {
            agent,
            base: base.to_string(),
            token,
        }
    }

    fn get(&self, url: &str, offset: u64) -> Result<Response<Body>, ureq::Error> {
        let mut request = self.agent.get(url);
        if let Some(token) = &self.token {
            request = request.header("Authorization", format!("Bearer {token}"));
        }
        if offset > 0 {
            request = request.header("Range", format!("bytes={offset}-"));
        }
        request.call()
    }

    fn get_text(&self, url: &str) -> Result<(String, Option<String>)> {
        retry(|| {
            let mut response = self.get(url, 0).map_err(explain)?;
            let next = response
                .headers()
                .get("link")
                .and_then(|v| v.to_str().ok())
                .and_then(next_link);
            let text = response.body_mut().read_to_string()?;
            Ok((text, next))
        })
        .with_context(|| format!("GET {url}"))
    }

    /// Resolves `main` to a commit and lists every file in it.
    pub fn snapshot(&self, repo: &str) -> Result<Snapshot> {
        ensure!(
            is_repo_id(repo),
            "`{repo}` is not a repository id (owner/name)"
        );
        let url = format!("{}/api/models/{repo}/revision/main", self.base);
        let revision: Revision = serde_json::from_str(&self.get_text(&url)?.0)?;
        ensure!(
            revision.sha.bytes().all(|b| b.is_ascii_hexdigit()),
            "server returned an invalid commit id"
        );

        let mut files = Vec::new();
        let mut page = Some(format!(
            "{}/api/models/{repo}/tree/{}?recursive=true",
            self.base, revision.sha
        ));
        while let Some(url) = page {
            // The token goes with every request, so stay on the Hub.
            ensure!(
                url.starts_with(&format!("{}/", self.base)),
                "unexpected pagination link: {url}"
            );
            let (text, next) = self.get_text(&url)?;
            let entries: Vec<Entry> = serde_json::from_str(&text)?;
            for entry in entries.into_iter().filter(|e| e.r#type == "file") {
                ensure!(
                    is_safe_path(&entry.path),
                    "refusing unsafe file path {:?}",
                    entry.path
                );
                let (size, digest) = match entry.lfs {
                    Some(lfs) => (lfs.size, Digest::Sha256(lfs.oid)),
                    None => (entry.size, Digest::GitBlobSha1(entry.oid)),
                };
                files.push(RemoteFile {
                    path: entry.path,
                    size,
                    digest,
                });
            }
            page = next;
        }
        Ok(Snapshot {
            commit: revision.sha,
            files,
        })
    }

    /// Opens a file outside the Hub, like [`open`](Self::open). The token is not
    /// sent.
    pub fn open_url(&self, url: &str, offset: u64) -> Result<Response<Body>> {
        let mut request = self.agent.get(url);
        if offset > 0 {
            request = request.header("Range", format!("bytes={offset}-"));
        }
        request
            .call()
            .map_err(anyhow::Error::from)
            .with_context(|| format!("GET {url}"))
    }

    /// Opens a file for reading, asking the server to skip `offset` bytes.
    pub fn open(
        &self,
        repo: &str,
        commit: &str,
        path: &str,
        offset: u64,
    ) -> Result<Response<Body>> {
        let path = utf8_percent_encode(path, PATH);
        let url = format!("{}/{repo}/resolve/{commit}/{path}", self.base);
        self.get(&url, offset)
            .map_err(explain)
            .with_context(|| format!("GET {url}"))
    }
}

fn explain(error: ureq::Error) -> anyhow::Error {
    let hint = match error {
        ureq::Error::StatusCode(401 | 403) => {
            "the repository does not exist, or is private or gated (set HF_TOKEN)"
        }
        ureq::Error::StatusCode(404) => "not found",
        ureq::Error::StatusCode(429) => "rate limited (setting HF_TOKEN raises the limit)",
        _ => return error.into(),
    };
    anyhow!(error).context(hint)
}

/// Whether trying again could help.
fn is_transient(error: &anyhow::Error) -> bool {
    match error.downcast_ref::<ureq::Error>() {
        Some(ureq::Error::StatusCode(code)) => *code == 429 || *code >= 500,
        Some(_) => true,
        None => error.downcast_ref::<std::io::Error>().is_some_and(|e| {
            use std::io::ErrorKind::*;
            matches!(
                e.kind(),
                ConnectionReset | ConnectionAborted | TimedOut | UnexpectedEof | Interrupted
            )
        }),
    }
}

/// Runs `action`, backing off and repeating on transient failures.
pub fn retry<T>(action: impl FnMut() -> Result<T>) -> Result<T> {
    retry_telling(action, |error, wait| {
        eprintln!("{error:#}; retrying in {}s", wait.as_secs());
    })
}

/// [`retry`], telling `tell` of each failure and of the wait before the next try.
pub fn retry_telling<T>(
    mut action: impl FnMut() -> Result<T>,
    tell: impl Fn(&anyhow::Error, Duration),
) -> Result<T> {
    let mut attempt = 1;
    loop {
        match action() {
            Err(error) if attempt < ATTEMPTS && is_transient(&error) => {
                let wait = Duration::from_secs(1 << attempt);
                tell(&error, wait);
                thread::sleep(wait);
                attempt += 1;
            }
            result => return result,
        }
    }
}

fn next_link(header: &str) -> Option<String> {
    header.split(',').find_map(|part| {
        let (url, params) = part.trim().strip_prefix('<')?.split_once('>')?;
        params.contains("rel=\"next\"").then(|| url.to_string())
    })
}

pub fn is_repo_id(repo: &str) -> bool {
    let valid = |s: &str| {
        !matches!(s, "" | "." | "..")
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    };
    repo.split_once('/')
        .is_some_and(|(owner, name)| valid(owner) && valid(name))
}

/// Accepts only relative paths that cannot escape the download directory.
fn is_safe_path(path: &str) -> bool {
    !path.is_empty()
        && !path.contains(['\\', '\0'])
        && Path::new(path)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}

/// Fails unless `path` is safe; used again right before writing.
pub fn check_path(path: &str) -> Result<()> {
    if !is_safe_path(path) {
        bail!("refusing unsafe file path {path:?}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_paths_that_escape() {
        for bad in ["", "/etc/passwd", "../x", "a/../../x", "./x", "a\\..\\x"] {
            assert!(!is_safe_path(bad), "{bad:?}");
        }
        for good in ["model.onnx", "onnx/model.onnx_data", ".gitattributes"] {
            assert!(is_safe_path(good), "{good:?}");
        }
    }

    #[test]
    fn validates_repo_ids() {
        assert!(is_repo_id("onnx-community/whisper-tiny"));
        for bad in ["name", "a/b/c", "../b", "a/..", "a/b?x=1", "/b"] {
            assert!(!is_repo_id(bad), "{bad:?}");
        }
    }

    #[test]
    fn parses_pagination_links() {
        let header = r#"<https://h/x?cursor=a>; rel="next""#;
        assert_eq!(next_link(header).as_deref(), Some("https://h/x?cursor=a"));
        assert_eq!(next_link(r#"<https://h/x>; rel="prev""#), None);
    }
}
