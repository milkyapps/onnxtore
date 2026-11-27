//! Resumable, verified file downloads.

use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use sha1::Sha1;
use sha2::{Digest as _, Sha256};
use ureq::Body;
use ureq::http::Response;

use crate::hub::{self, Digest, Hub, RemoteFile};

#[derive(Debug, PartialEq)]
pub enum Outcome {
    Downloaded,
    AlreadyPresent,
}

/// What a download is doing, and how far into the file it is.
#[derive(Clone, Copy, Debug)]
pub enum Activity {
    /// Receiving it: this many bytes are on disk.
    Downloading(u64),
    /// Checking its hash: this many bytes have been read.
    Verifying(u64),
    /// Waiting this long before trying again.
    Retrying(Duration),
}

/// Downloads `file` below `root`.
///
/// Data goes to a `.part` file first, which is resumed on the next run if
/// interrupted, and is renamed into place only after its hash checks out.
pub fn fetch(
    hub: &Hub,
    repo: &str,
    commit: &str,
    file: &RemoteFile,
    root: &Path,
    watch: &dyn Fn(Activity),
) -> Result<Outcome> {
    let open = |offset| hub.open(repo, commit, &file.path, offset);
    fetch_from(file, root, open, watch)
}

/// Like [`fetch`], for a file at any address; `file.path` is where to put it.
pub fn fetch_url(
    hub: &Hub,
    url: &str,
    file: &RemoteFile,
    root: &Path,
    watch: &dyn Fn(Activity),
) -> Result<Outcome> {
    fetch_from(file, root, |offset| hub.open_url(url, offset), watch)
}

/// Downloads what `open` serves, from a given offset, as `file`.
fn fetch_from(
    file: &RemoteFile,
    root: &Path,
    open: impl Fn(u64) -> Result<Response<Body>>,
    watch: &dyn Fn(Activity),
) -> Result<Outcome> {
    hub::check_path(&file.path)?;
    let dest = root.join(&file.path);
    if dest.is_file() && verify(&dest, file, watch)? {
        return Ok(Outcome::AlreadyPresent);
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let part = part_path(&dest, &file.digest);

    let result = hub::retry_telling(
        || transfer(&open, file, &part, watch),
        |_, wait| watch(Activity::Retrying(wait)),
    );
    result.with_context(|| format!("downloading {}", file.path))?;

    if !verify(&part, file, watch)? {
        fs::remove_file(&part)?;
        anyhow::bail!("{} failed verification; run again to retry", file.path);
    }
    fs::rename(&part, &dest).with_context(|| format!("writing {}", dest.display()))?;
    Ok(Outcome::Downloaded)
}

/// One request, appending to whatever is already in `part`.
fn transfer(
    open: &impl Fn(u64) -> Result<Response<Body>>,
    file: &RemoteFile,
    part: &Path,
    watch: &dyn Fn(Activity),
) -> Result<()> {
    let mut have = fs::metadata(part).map_or(0, |m| m.len());
    if have > file.size {
        have = 0;
    }
    if have == file.size && part.is_file() {
        return Ok(());
    }

    let response = open(have)?;
    // A server that ignores the range replies 200 with the whole file.
    let resumed = have > 0 && response.status() == 206;
    if !resumed {
        have = 0;
    }
    let mut out = OpenOptions::new()
        .create(true)
        .write(true)
        .append(resumed)
        .truncate(!resumed)
        .open(part)
        .with_context(|| format!("opening {}", part.display()))?;

    watch(Activity::Downloading(have));
    // One byte past the expected size is enough to detect an oversized reply.
    let body = response
        .into_body()
        .into_reader()
        .take(file.size - have + 1);
    let mut body = Watched {
        inner: body,
        position: have,
        watch,
    };
    let copied = io::copy(&mut body, &mut out)?;
    out.flush()?;

    if have + copied < file.size {
        return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into());
    }
    ensure!(have + copied == file.size, "server sent too much data");
    Ok(())
}

/// A reader that says how far into the file it is.
struct Watched<'a, R> {
    inner: R,
    position: u64,
    watch: &'a dyn Fn(Activity),
}

impl<R: Read> Read for Watched<'_, R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buffer)?;
        self.position += n as u64;
        (self.watch)(Activity::Downloading(self.position));
        Ok(n)
    }
}

/// `<dest>.<hash prefix>.part`, so a new revision never resumes an old one.
fn part_path(dest: &Path, digest: &Digest) -> PathBuf {
    let (Digest::Sha256(hex) | Digest::GitBlobSha1(hex)) = digest;
    let tag: String = hex
        .chars()
        .filter(char::is_ascii_hexdigit)
        .take(12)
        .collect();
    let mut name = OsString::from(dest);
    name.push(format!(".{tag}.part"));
    name.into()
}

/// Whether the file on disk has the expected size and hash.
fn verify(path: &Path, file: &RemoteFile, watch: &dyn Fn(Activity)) -> Result<bool> {
    let mut input = File::open(path).with_context(|| format!("reading {}", path.display()))?;
    if input.metadata()?.len() != file.size {
        return Ok(false);
    }
    let mut buffer = vec![0; 1 << 20];
    let mut sha256 = Sha256::new();
    let mut sha1 = Sha1::new();
    if matches!(file.digest, Digest::GitBlobSha1(_)) {
        sha1.update(format!("blob {}\0", file.size));
    }
    let mut done = 0;
    loop {
        watch(Activity::Verifying(done));
        let n = input.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        done += n as u64;
        match file.digest {
            Digest::Sha256(_) => sha256.update(&buffer[..n]),
            Digest::GitBlobSha1(_) => sha1.update(&buffer[..n]),
        }
    }
    Ok(match &file.digest {
        Digest::Sha256(expected) => hex(&sha256.finalize()) == *expected,
        Digest::GitBlobSha1(expected) => hex(&sha1.finalize()) == *expected,
    })
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::thread;

    const HELLO_SHA256: &str = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";
    /// `printf hello | git hash-object --stdin`
    const HELLO_BLOB: &str = "b6fc4c620b67d95f953a5c1c1230aaab5db5a1b0";

    fn file(digest: Digest) -> RemoteFile {
        RemoteFile {
            path: "dir/hello.txt".into(),
            size: 5,
            digest,
        }
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("onnxtore-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Answers one request and returns the headers it received.
    fn serve(status: &'static str, body: &'static str) -> (Hub, thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut headers = String::new();
            while reader.read_line(&mut headers).unwrap() > 2 {}
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            headers.to_lowercase()
        });
        (Hub::new(&base, None), handle)
    }

    #[test]
    fn downloads_verifies_then_skips() {
        let root = temp_dir("fresh");
        let file = file(Digest::GitBlobSha1(HELLO_BLOB.into()));
        let (hub, server) = serve("200 OK", "hello");
        let first = fetch(&hub, "a/b", "c0", &file, &root, &|_| ()).unwrap();
        assert_eq!(first, Outcome::Downloaded);
        server.join().unwrap();
        assert_eq!(fs::read(root.join("dir/hello.txt")).unwrap(), b"hello");
        // The server is gone: a second run must not need it.
        let second = fetch(&hub, "a/b", "c0", &file, &root, &|_| ()).unwrap();
        assert_eq!(second, Outcome::AlreadyPresent);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn resumes_partial_download() {
        let root = temp_dir("resume");
        let file = file(Digest::Sha256(HELLO_SHA256.into()));
        let dest = root.join(&file.path);
        fs::create_dir_all(dest.parent().unwrap()).unwrap();
        fs::write(part_path(&dest, &file.digest), "hel").unwrap();
        let (hub, server) = serve("206 Partial Content", "lo");
        fetch(&hub, "a/b", "c0", &file, &root, &|_| ()).unwrap();
        assert!(server.join().unwrap().contains("range: bytes=3-"));
        assert_eq!(fs::read(dest).unwrap(), b"hello");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn replaces_damaged_files() {
        // Truncated, same size but wrong content, and too long.
        for (index, damaged) in ["hel", "jello", "hello!"].into_iter().enumerate() {
            let root = temp_dir(&format!("damaged-{index}"));
            let file = file(Digest::Sha256(HELLO_SHA256.into()));
            let dest = root.join(&file.path);
            fs::create_dir_all(dest.parent().unwrap()).unwrap();
            fs::write(&dest, damaged).unwrap();
            let (hub, server) = serve("200 OK", "hello");
            let outcome = fetch(&hub, "a/b", "c0", &file, &root, &|_| ()).unwrap();
            assert_eq!(outcome, Outcome::Downloaded, "{damaged}");
            server.join().unwrap();
            assert_eq!(fs::read(dest).unwrap(), b"hello");
            fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn finishes_complete_part_without_a_request() {
        let root = temp_dir("complete-part");
        let file = file(Digest::Sha256(HELLO_SHA256.into()));
        let dest = root.join(&file.path);
        fs::create_dir_all(dest.parent().unwrap()).unwrap();
        fs::write(part_path(&dest, &file.digest), "hello").unwrap();
        // Nothing listens here, so any request would fail.
        let hub = Hub::new("http://127.0.0.1:1", None);
        fetch(&hub, "a/b", "c0", &file, &root, &|_| ()).unwrap();
        assert_eq!(fs::read(dest).unwrap(), b"hello");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn discards_corrupt_download() {
        let root = temp_dir("corrupt");
        let file = file(Digest::Sha256(HELLO_SHA256.into()));
        let (hub, server) = serve("200 OK", "jello");
        assert!(fetch(&hub, "a/b", "c0", &file, &root, &|_| ()).is_err());
        server.join().unwrap();
        assert_eq!(fs::read_dir(root.join("dir")).unwrap().count(), 0);
        fs::remove_dir_all(root).unwrap();
    }
}
