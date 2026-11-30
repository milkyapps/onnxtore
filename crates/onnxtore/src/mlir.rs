//! Textual MLIR: what every dialect shares. Dialect specifics live in
//! [`dialects`].

pub mod ast;
pub mod dialects;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "nothing links modules until a driver has one")
)]
pub mod link;
pub mod lowerings;
pub mod opt;
mod parse;

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

/// Writes `dest` from `body`, replacing any previous file.
pub fn generate(dest: &Path, body: impl FnOnce(&mut BufWriter<File>) -> Result<()>) -> Result<()> {
    // Written aside and renamed, so a failed run never leaves a partial file.
    let mut part = dest.as_os_str().to_os_string();
    part.push(".part");
    let part = PathBuf::from(part);
    let written = (|| -> Result<()> {
        let mut out = BufWriter::new(File::create(&part)?);
        body(&mut out)?;
        out.flush()?;
        fs::rename(&part, dest)?;
        Ok(())
    })();
    if written.is_err() {
        let _ = fs::remove_file(&part);
    }
    written
}

/// A file that reports, as it is read, which fraction of it has been.
pub struct Tracked<'a> {
    file: File,
    done: u64,
    total: u64,
    report: &'a dyn Fn(f64),
}

impl Read for Tracked<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let n = self.file.read(buffer)?;
        self.done += n as u64;
        (self.report)(self.done as f64 / self.total.max(1) as f64);
        Ok(n)
    }
}

/// Opens `path` to be read line by line, telling `report` how far it is.
pub fn open<'a>(path: &Path, report: &'a dyn Fn(f64)) -> Result<BufReader<Tracked<'a>>> {
    let context = || format!("reading {}", path.display());
    let file = File::open(path).with_context(context)?;
    let total = file.metadata().with_context(context)?.len();
    Ok(BufReader::new(Tracked {
        file,
        done: 0,
        total,
        report,
    }))
}

/// A ranked tensor type; `None` is a dynamic dimension.
pub fn ranked(dims: impl Iterator<Item = Option<i64>>, element: &str) -> String {
    let mut text = String::from("tensor<");
    for dim in dims {
        match dim {
            Some(size) => text += &format!("{size}x"),
            None => text += "?x",
        }
    }
    text + element + ">"
}

/// A `dense<...> : <type>` attribute for a tensor of the given shape, from its
/// elements as little-endian bytes. Booleans take one byte each.
pub fn write_dense(
    out: &mut impl Write,
    r#type: &str,
    dims: &[i64],
    bytes: &[u8],
    boolean: bool,
) -> io::Result<()> {
    if bytes.is_empty() {
        write!(out, "dense<> : {type}")?;
    } else if boolean {
        // Spelled out: the hex layout of booleans differs between MLIR versions.
        let flags: Vec<&str> = bytes
            .iter()
            .map(|b| if *b == 0 { "false" } else { "true" })
            .collect();
        if dims.is_empty() {
            write!(out, "dense<{}> : {type}", flags[0])?;
        } else {
            // A flat list needs a flat type, so nest it to match the shape.
            write!(out, "dense<{}> : {type}", nest(&flags, dims))?;
        }
    } else {
        write!(out, "dense<\"0x")?;
        write_hex(out, bytes)?;
        write!(out, "\"> : {type}")?;
    }
    Ok(())
}

fn nest(items: &[&str], dims: &[i64]) -> String {
    if dims.len() <= 1 {
        return format!("[{}]", items.join(", "));
    }
    let rows: Vec<String> = items
        .chunks(items.len() / dims[0] as usize)
        .map(|row| nest(row, &dims[1..]))
        .collect();
    format!("[{}]", rows.join(", "))
}

fn write_hex(out: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    const DIGITS: &[u8; 16] = b"0123456789ABCDEF";
    let mut buffer = [0; 8192];
    for chunk in bytes.chunks(buffer.len() / 2) {
        for (pair, byte) in buffer.chunks_exact_mut(2).zip(chunk) {
            pair[0] = DIGITS[usize::from(byte >> 4)];
            pair[1] = DIGITS[usize::from(byte & 15)];
        }
        out.write_all(&buffer[..chunk.len() * 2])?;
    }
    Ok(())
}

/// An exact MLIR float literal.
pub fn float(value: f32) -> String {
    if !value.is_finite() {
        return format!("0x{:08X}", value.to_bits());
    }
    // Shortest round-trip digits; MLIR insists on a decimal point.
    let text = format!("{value:e}");
    match text.split_once('e') {
        Some((mantissa, exponent)) if !mantissa.contains('.') => {
            format!("{mantissa}.0e{exponent}")
        }
        _ => text,
    }
}

pub fn quote(bytes: &[u8]) -> String {
    let mut text = String::from("\"");
    for &byte in bytes {
        match byte {
            b'"' => text += "\\\"",
            b'\\' => text += "\\\\",
            0x20..=0x7e => text.push(char::from(byte)),
            _ => text += &format!("\\{byte:02X}"),
        }
    }
    text + "\""
}

/// The bytes of a string literal written by [`quote`].
pub fn unquote(literal: &str) -> Result<Vec<u8>> {
    let inner = literal
        .strip_prefix('"')
        .and_then(|l| l.strip_suffix('"'))
        .context("expected a string")?;
    let mut bytes = inner.bytes();
    let mut text = Vec::with_capacity(inner.len());
    while let Some(byte) = bytes.next() {
        if byte != b'\\' {
            text.push(byte);
            continue;
        }
        let first = bytes.next().context("unfinished escape")?;
        text.push(match first {
            b'"' | b'\\' => first,
            _ => {
                let second = bytes.next().context("unfinished escape")?;
                let digit = |b: u8| char::from(b).to_digit(16).context("bad escape");
                u8::try_from(digit(first)? << 4 | digit(second)?)?
            }
        });
    }
    Ok(text)
}

pub fn is_identifier(name: &str) -> bool {
    name.bytes()
        .next()
        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.$".contains(&b))
}

pub fn key(name: &str) -> String {
    if is_identifier(name) {
        name.to_string()
    } else {
        quote(name.as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_literals() {
        assert_eq!(float(0.5), "5.0e-1");
        assert_eq!(float(1.25), "1.25e0");
        assert_eq!(float(f32::NEG_INFINITY), "0xFF800000");
        assert_eq!(quote(b"a\"\\\n"), r#""a\"\\\0A""#);
        assert_eq!(unquote(&quote(b"a\"\\\n")).unwrap(), b"a\"\\\n");
        assert_eq!(nest(&["a", "b", "c", "d"], &[2, 2]), "[[a, b], [c, d]]");
    }
}
