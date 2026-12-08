//! The precompiled runtimes in the cache, one per `crates/runtime` and
//! `crates/runtime-*`. `just runtime` writes them there; one that is missing is
//! downloaded from the GitHub release of this version. Nothing is compiled here:
//! a program is one of them linked with a model's IR.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

use crate::download::{self, Activity};
use crate::hub::{self, Digest, Hub, RemoteFile};
use crate::paths::Cache;

/// The machine the precompiled runtimes are for.
const TARGET: &str = env!("ONNXTORE_TARGET");

/// The runtime with the generic command line, for a single model.
pub const GENERIC: &str = "runtime";

/// The runtime that has the driver called `name`.
pub fn of_driver(name: &str) -> String {
    format!("runtime-{name}")
}

/// Where the runtime `name` is in the cache, whether or not it is there yet.
pub fn in_directory(cache: &Path, name: &str) -> PathBuf {
    cache.join(format!("{name}-{TARGET}.bc"))
}

#[derive(Deserialize)]
struct Release {
    assets: Vec<Asset>,
}

#[derive(Deserialize)]
struct Asset {
    name: String,
    size: u64,
    digest: Option<String>,
    browser_download_url: String,
}

/// What GitHub's API says of the release of this version.
fn release_url() -> String {
    let repository = env!("CARGO_PKG_REPOSITORY");
    let name = repository.trim_start_matches("https://github.com/");
    let version = env!("CARGO_PKG_VERSION");
    format!("https://api.github.com/repos/{name}/releases/tags/v{version}")
}

/// The bitcode of the runtime `name`, downloaded first if the cache has none.
/// `watch` is told how many of how many bytes have arrived.
pub fn find(name: &str, watch: &dyn Fn(u64, u64)) -> Result<PathBuf> {
    let cache = Cache::find()?;
    let bitcode = in_directory(cache.root(), name);
    if !bitcode.is_file() {
        // No token: neither address is the model hub's.
        let hub = Hub::new("https://github.com", None);
        download(&hub, &release_url(), &bitcode, watch).with_context(|| {
            format!(
                "{} is missing and could not be downloaded; build it with `just runtime`",
                bitcode.display()
            )
        })?;
    }
    Ok(bitcode)
}

/// Downloads the file of the release at `release` that has the name of `to`,
/// checking it against the hash the release gives.
fn download(hub: &Hub, release: &str, to: &Path, watch: &dyn Fn(u64, u64)) -> Result<()> {
    let name = to.file_name().and_then(|n| n.to_str()).context("a name")?;
    let folder = to.parent().context("a folder")?;
    let text = hub::retry(|| {
        let mut response = hub.open_url(release, 0)?;
        Ok(response.body_mut().read_to_string()?)
    })?;
    let release: Release = serde_json::from_str(&text).context("reading the release")?;
    let asset = release
        .assets
        .into_iter()
        .find(|asset| asset.name == name)
        .with_context(|| format!("the release has no {name}"))?;
    let hash = asset
        .digest
        .as_deref()
        .and_then(|digest| digest.strip_prefix("sha256:"))
        .with_context(|| format!("the release gives no hash for {name}"))?;
    let file = RemoteFile {
        path: name.to_string(),
        size: asset.size,
        digest: Digest::Sha256(hash.to_string()),
    };
    let size = asset.size;
    download::fetch_url(
        hub,
        &asset.browser_download_url,
        &file,
        folder,
        &|activity| {
            if let Activity::Downloading(done) = activity {
                watch(done, size);
            }
        },
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::thread;

    /// Serves a release whose one file, `runtime-x.bc`, should hold `hello`
    /// but holds `body`. Returns the release's address.
    fn serve(body: &'static str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let release = format!(
            r#"{{"assets":[{{"name":"runtime-x.bc","size":5,"digest":"sha256:{}","browser_download_url":"{base}/file"}}]}}"#,
            "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
        );
        thread::spawn(move || {
            for reply in [release, body.to_string()] {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut headers = String::new();
                while reader.read_line(&mut headers).unwrap() > 2 {}
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()
                )
                .unwrap();
            }
        });
        format!("{base}/release")
    }

    #[test]
    fn downloads_only_what_matches_its_hash() {
        for (index, (body, good)) in [("hello", true), ("jello", false)].into_iter().enumerate() {
            let folder = std::env::temp_dir()
                .join(format!("onnxtore-release-{index}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&folder);
            let to = folder.join("runtime-x.bc");
            let release = serve(body);
            let hub = Hub::new("http://127.0.0.1:1", None);
            let done = download(&hub, &release, &to, &|_, _| ());
            assert_eq!(done.is_ok(), good, "{done:?}");
            assert_eq!(to.is_file(), good);
            fs::remove_dir_all(folder).unwrap();
        }
    }

    #[test]
    fn asks_for_the_release_of_this_version() {
        let url = release_url();
        assert!(url.starts_with("https://api.github.com/repos/"), "{url}");
        assert!(url.ends_with(concat!("/releases/tags/v", env!("CARGO_PKG_VERSION"))));
    }

    #[test]
    fn names_carry_the_triple() {
        assert!(TARGET.split('-').count() >= 3, "{TARGET}");
        for name in [GENERIC.to_string(), of_driver("m-1b")] {
            let file = format!("{name}-{TARGET}.bc");
            assert_eq!(
                in_directory(Path::new("c"), &name),
                Path::new("c").join(file)
            );
        }
    }
}
