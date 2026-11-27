//! The list of known models, embedded in the binary from `catalog.toml`.

use std::collections::BTreeMap;

use anyhow::{Result, anyhow, bail};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct Model {
    /// Repository id, `owner/name`.
    pub repo: String,
    /// `name:size[:extra]`, set only on the recommended repository for a model.
    pub slug: Option<String>,
    pub category: String,
    /// `None` when the model card declares no license.
    pub license: Option<String>,
    pub description: String,
    /// Platform name to the repository files it needs.
    pub files: BTreeMap<String, Vec<String>>,
    /// Files from other repositories needed to run the model.
    #[serde(default)]
    pub extra: Vec<Extra>,
    /// The program that runs the model, if there is one.
    pub driver: Option<Driver>,
    /// The program's default voice.
    pub reference: Option<Reference>,
}

/// A recording of a voice and its transcript.
#[derive(Debug, Deserialize)]
pub struct Reference {
    /// Where to download the WAV file.
    pub url: String,
    pub size: u64,
    pub sha256: String,
    /// What the recording says.
    pub text: String,
}

#[derive(Debug, Deserialize)]
pub struct Driver {
    /// The models (`<name>.onnx`) it is linked with, in the order the runtime's
    /// driver takes them.
    pub models: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub struct Extra {
    /// Repository id, `owner/name`.
    pub repo: String,
    pub files: Vec<String>,
}

impl Model {
    fn name(&self) -> &str {
        self.repo
            .split_once('/')
            .map_or(&self.repo, |(_, name)| name)
    }

    /// The model's folder and program name in the cache: its slug, which cannot
    /// keep its colons in a `$PATH`, or else its repository.
    pub fn local_name(&self) -> String {
        match &self.slug {
            Some(slug) => slug.replace(':', "-"),
            None => local_name(&self.repo),
        }
    }

    /// The files to download on `platform`.
    pub fn files_for(&self, platform: &str) -> Result<&[String]> {
        self.files.get(platform).map(Vec::as_slice).ok_or_else(|| {
            anyhow!(
                "{} has no files for platform `{platform}`; choose one with --platform: {}",
                self.repo,
                self.platforms()
            )
        })
    }

    pub fn platforms(&self) -> String {
        let names: Vec<&str> = self.files.keys().map(String::as_str).collect();
        names.join(", ")
    }

    /// True when every term appears in the repo id, slug, category or description.
    pub fn matches(&self, terms: &[String]) -> bool {
        let slug = self.slug.as_deref().unwrap_or_default();
        let haystack = format!(
            "{} {slug} {} {}",
            self.repo, self.category, self.description
        )
        .to_lowercase();
        terms.iter().all(|t| haystack.contains(&t.to_lowercase()))
    }
}

#[derive(Deserialize)]
struct File {
    model: Vec<Model>,
}

pub fn load() -> Result<Vec<Model>> {
    let file: File = toml::from_str(include_str!("../../../catalog.toml"))?;
    Ok(file.model)
}

/// The cache name of a repository that is not in the catalog.
pub fn local_name(repo: &str) -> String {
    repo.replace('/', "--")
}

/// Turns user input into a repository id.
///
/// Accepts a slug, `owner/name` (in the catalog or not), or a bare name that
/// identifies exactly one catalog entry.
pub fn resolve(catalog: &[Model], query: &str) -> Result<String> {
    if query.contains('/') {
        let known = catalog.iter().find(|m| m.repo.eq_ignore_ascii_case(query));
        return Ok(known.map_or_else(|| query.to_string(), |m| m.repo.clone()));
    }
    let slugged = catalog.iter().find(|m| {
        m.slug
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case(query))
    });
    if let Some(model) = slugged {
        return Ok(model.repo.clone());
    }
    if query.contains(':') {
        bail!("unknown slug `{query}`; see `onnxtore ls`");
    }
    let found: Vec<&str> = catalog
        .iter()
        .filter(|m| m.name().eq_ignore_ascii_case(query))
        .map(|m| m.repo.as_str())
        .collect();
    match found.as_slice() {
        [one] => Ok(one.to_string()),
        [] => bail!(
            "unknown model `{query}`; search with `onnxtore pull --list {query}` or pass a repository id (owner/name)"
        ),
        many => bail!(
            "`{query}` is ambiguous, use one of:\n  {}",
            many.join("\n  ")
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    const REPO: &str = "onnx-community/Qwen3-TTS-12Hz-0.6B-Base";

    fn model(repo: &str) -> Model {
        Model {
            repo: repo.into(),
            slug: None,
            category: "test".into(),
            license: None,
            description: String::new(),
            files: BTreeMap::new(),
            extra: Vec::new(),
            driver: None,
            reference: None,
        }
    }

    #[test]
    fn catalog_is_well_formed() {
        let mut seen = HashSet::new();
        for m in load().unwrap() {
            assert!(crate::hub::is_repo_id(&m.repo), "bad id {}", m.repo);
            assert!(seen.insert(m.repo.to_lowercase()), "duplicate {}", m.repo);
        }
    }

    #[test]
    fn catalog_lists_only_onnx_files() {
        for m in load().unwrap() {
            for platform in ["macos", "linux", "windows"] {
                assert!(!m.files_for(platform).unwrap().is_empty(), "{}", m.repo);
            }
            for (platform, files) in &m.files {
                let mut seen = HashSet::new();
                for f in files {
                    let onnx = [".onnx", ".onnx.data", ".onnx_data"];
                    assert!(onnx.iter().any(|end| f.ends_with(end)), "{platform}: {f}");
                    assert!(seen.insert(f), "{platform}: duplicate {f}");
                }
            }
        }
    }

    #[test]
    fn drivers_exist_and_have_their_models() {
        // The source of each runtime that adds a driver, by crate folder.
        let sources = [(
            "runtime-qwen3-tts-0.6b-base",
            include_str!("../../runtime-qwen3-tts-0.6b-base/src/lib.rs"),
        )];
        for m in load().unwrap() {
            let Some(driver) = &m.driver else { continue };
            // The model's runtime is a crate named after it.
            let slug = m.slug.as_deref().expect("a model with a driver has a slug");
            let folder = crate::runtime::of_driver(&m.local_name());
            let (_, source) = sources
                .iter()
                .find(|(f, _)| *f == folder)
                .unwrap_or_else(|| panic!("crates/{folder} is missing"));
            let symbol = format!("fn {}(", crate::entry::driver(slug));
            assert!(
                source.contains(&symbol),
                "{folder} does not define {symbol}"
            );
            // The driver names the models in the order the catalog passes them.
            let mut rest = *source;
            for model in &driver.models {
                let name = format!("=> \"{model}\",");
                let at = rest
                    .find(&name)
                    .unwrap_or_else(|| panic!("{model} is out of order"));
                rest = &rest[at + name.len()..];
            }
            for (platform, files) in &m.files {
                for model in &driver.models {
                    let onnx = format!("/{model}.onnx");
                    assert!(
                        files.iter().any(|f| f.ends_with(&onnx)),
                        "{platform}: {model}"
                    );
                }
            }
        }
    }

    #[test]
    fn local_names_are_unique_file_names() {
        let mut seen = HashSet::new();
        for m in load().unwrap() {
            let name = m.local_name();
            assert!(!name.contains(['/', '\\', ':']), "{name}");
            assert!(seen.insert(name), "{}", m.repo);
        }
    }

    #[test]
    fn references_are_pinned() {
        for m in load().unwrap() {
            let Some(reference) = &m.reference else {
                continue;
            };
            assert!(reference.url.starts_with("https://"), "{}", reference.url);
            assert_eq!(reference.sha256.len(), 64, "{}", m.repo);
            assert!(reference.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
            assert!(reference.size > 0 && !reference.text.trim().is_empty());
        }
    }

    #[test]
    fn extra_files_are_well_formed() {
        for m in load().unwrap() {
            for extra in &m.extra {
                assert!(crate::hub::is_repo_id(&extra.repo), "bad id {}", extra.repo);
                for f in &extra.files {
                    // They are copied into one directory, so plain names only.
                    assert!(!f.contains('/') && !f.ends_with(".py"), "{f}");
                }
            }
        }
    }

    #[test]
    fn unknown_platform_names_the_choices() {
        let catalog = load().unwrap();
        let err = catalog[0].files_for("beos").unwrap_err().to_string();
        assert!(err.contains("macos"), "{err}");
    }

    #[test]
    fn resolves_ids_and_unique_names() {
        let catalog = load().unwrap();
        let name = "qwen3-tts-12hz-0.6b-base";
        assert_eq!(resolve(&catalog, name).unwrap(), REPO);
        assert_eq!(resolve(&catalog, &REPO.to_uppercase()).unwrap(), REPO);
        assert_eq!(resolve(&catalog, "someone/else").unwrap(), "someone/else");
        assert!(resolve(&catalog, "nope").is_err());
    }

    #[test]
    fn slugs_are_unique_and_well_formed() {
        let valid = |part: &str| {
            !part.is_empty()
                && part
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-.".contains(&b))
        };
        let mut seen = HashSet::new();
        for m in load().unwrap() {
            let Some(slug) = m.slug else { continue };
            let parts: Vec<&str> = slug.split(':').collect();
            assert!(matches!(parts.len(), 2 | 3), "bad slug {slug}");
            assert!(parts.iter().all(|p| valid(p)), "bad slug {slug}");
            assert!(m.license.is_some(), "{slug} has no license");
            assert!(seen.insert(slug.clone()), "duplicate slug {slug}");
        }
    }

    #[test]
    fn resolves_slugs() {
        let catalog = load().unwrap();
        assert_eq!(resolve(&catalog, "qwen3-tts:0.6b:base").unwrap(), REPO);
        assert_eq!(resolve(&catalog, "Qwen3-TTS:0.6B:Base").unwrap(), REPO);
        let err = resolve(&catalog, "qwen3-tts:9b").unwrap_err();
        assert!(err.to_string().contains("unknown slug"));
    }

    #[test]
    fn shared_names_are_ambiguous() {
        let catalog = [model("a/same"), model("b/same")];
        let err = resolve(&catalog, "same").unwrap_err();
        assert!(err.to_string().contains("ambiguous"));
    }
}
