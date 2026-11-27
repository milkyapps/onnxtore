//! The byte level BPE tokenizer of the Qwen models, read from `vocab.json`,
//! `merges.txt` and `tokenizer_config.json`.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use fancy_regex::Regex;
use unicode_normalization::UnicodeNormalization;

/// How Qwen cuts text into the words that BPE then merges.
const WORDS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    vocab: HashMap<String, i64>,
    /// Earlier merges first.
    merges: HashMap<(String, String), usize>,
    /// Tokens matched in the raw text, longest first.
    added: Vec<(String, i64)>,
    words: Regex,
    /// The printable character standing for each byte.
    bytes: [char; 256],
}

/// GPT-2's byte to character table: printable bytes stand for themselves, the
/// others for the characters from U+0100 on.
fn byte_characters() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next = 0x100;
    for (byte, character) in table.iter_mut().enumerate() {
        *character = if matches!(byte, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff) {
            char::from(byte as u8)
        } else {
            next += 1;
            char::from_u32(next - 1).expect("a valid character")
        };
    }
    table
}

impl Tokenizer {
    /// Reads `vocab.json`, `merges.txt` and `tokenizer_config.json`, wherever
    /// and however they are named.
    pub fn load(vocabulary: &Path, merges: &Path, config: &Path) -> Result<Self, String> {
        let read =
            |path: &Path| fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()));
        let fail = |path: &Path, e: serde_json::Error| format!("{}: {e}", path.display());
        let vocab: HashMap<String, i64> =
            serde_json::from_str(&read(vocabulary)?).map_err(|e| fail(vocabulary, e))?;
        let config: serde_json::Value =
            serde_json::from_str(&read(config)?).map_err(|e| fail(config, e))?;
        let added = config["added_tokens_decoder"]
            .as_object()
            .ok_or("tokenizer_config.json has no added tokens")?
            .iter()
            .map(|(id, token)| {
                let content = token["content"].as_str().ok_or("a token without content")?;
                let id = id.parse().map_err(|_| "a token id that is not a number")?;
                Ok((content.to_string(), id))
            })
            .collect::<Result<Vec<_>, String>>()?;
        Self::new(vocab, &read(merges)?, added)
    }

    fn new(
        vocab: HashMap<String, i64>,
        merges: &str,
        mut added: Vec<(String, i64)>,
    ) -> Result<Self, String> {
        let merges = merges
            .lines()
            .filter(|l| !l.starts_with("#version"))
            .filter_map(|l| l.split_once(' '))
            .enumerate()
            .map(|(rank, (a, b))| ((a.to_string(), b.to_string()), rank))
            .collect();
        added.sort_by_key(|(content, _)| std::cmp::Reverse(content.len()));
        Ok(Self {
            vocab,
            merges,
            added,
            words: Regex::new(WORDS).map_err(|e| e.to_string())?,
            bytes: byte_characters(),
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<i64>, String> {
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // The first added token ahead, the longest where several start.
            let found = self
                .added
                .iter()
                .filter_map(|(content, id)| Some((rest.find(content)?, content.len(), *id)))
                .min_by_key(|(at, length, _)| (*at, usize::MAX - length));
            match found {
                Some((at, length, id)) => {
                    self.encode_plain(&rest[..at], &mut ids)?;
                    ids.push(id);
                    rest = &rest[at + length..];
                }
                None => {
                    self.encode_plain(rest, &mut ids)?;
                    break;
                }
            }
        }
        Ok(ids)
    }

    /// Text without added tokens.
    fn encode_plain(&self, text: &str, ids: &mut Vec<i64>) -> Result<(), String> {
        let normalized: String = text.nfc().collect();
        for word in self.words.find_iter(&normalized) {
            let word = word.map_err(|e| e.to_string())?;
            let symbols = word
                .as_str()
                .bytes()
                .map(|b| self.bytes[usize::from(b)].to_string())
                .collect();
            for symbol in self.merge(symbols) {
                let id = self
                    .vocab
                    .get(&symbol)
                    .ok_or_else(|| format!("{symbol:?} is not in the vocabulary"))?;
                ids.push(*id);
            }
        }
        Ok(())
    }

    /// Applies the merges, best ranked first, until none fits.
    fn merge(&self, mut symbols: Vec<String>) -> Vec<String> {
        loop {
            let best = symbols
                .windows(2)
                .filter_map(|pair| {
                    let key = (pair[0].clone(), pair[1].clone());
                    Some((*self.merges.get(&key)?, key))
                })
                .min_by_key(|(rank, _)| *rank);
            let Some((_, (first, second))) = best else {
                return symbols;
            };
            let mut merged = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if symbols[i] == first && symbols.get(i + 1) == Some(&second) {
                    merged.push(format!("{first}{second}"));
                    i += 2;
                } else {
                    merged.push(std::mem::take(&mut symbols[i]));
                    i += 1;
                }
            }
            symbols = merged;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_added_tokens_and_merges_by_rank() {
        let vocab = ["h", "i", "hi", "Ġ", "Ġhi", "!"]
            .iter()
            .enumerate()
            .map(|(id, s)| (s.to_string(), id as i64))
            .collect();
        let merges = "#version: 0.2\nh i\nĠ hi\n";
        let tokenizer = Tokenizer::new(vocab, merges, vec![("<s>".into(), 99)]).unwrap();
        assert_eq!(tokenizer.encode("<s>hi hi!<s>").unwrap(), [99, 2, 4, 5, 99]);
        assert!(tokenizer.encode("z").is_err());
        assert_eq!(byte_characters()[usize::from(b' ')], 'Ġ');
        // Punctuation takes the space before it into the same word.
        let words: Vec<&str> = tokenizer
            .words
            .find_iter("a = b")
            .map(|w| w.unwrap().as_str())
            .collect();
        assert_eq!(words, ["a", " =", " b"]);
    }
}
