//! The list of known models, embedded in the binary from `catalog.toml`.

use std::collections::BTreeMap;

use anyhow::{Result, bail};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct Model {
    /// Repository id, `owner/name`.
    pub repo: String,
    /// `name:size[:extra[:quantization]]`, set only on the recommended
    /// repository for a model.
    pub slug: Option<String>,
    pub category: String,
    /// `None` when the model card declares no license.
    pub license: Option<String>,
    pub description: String,
    /// The repository files it needs.
    pub files: Vec<String>,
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
    /// Names the runtime that has it, the crate `runtime-<name>`, and its entry
    /// point. Models that differ only in quantization share one.
    pub name: String,
    /// The models it is linked with, in the order the runtime's driver takes
    /// them: compiled from `<name>.onnx`, or one of `link`.
    pub models: Vec<String>,
    /// Modules of the driver's own, `<name>.mlir` in the runtime's crate, each
    /// linked with the compiled models listed for it.
    #[serde(default)]
    pub link: BTreeMap<String, Vec<String>>,
}

/// The text of the module `<name>.mlir` of the runtime with the driver
/// `driver`.
pub fn module(driver: &str, name: &str) -> Result<&'static str> {
    Ok(match (driver, name) {
        ("qwen3-tts-0.6b-base", "qwen") => {
            include_str!("../../runtime-qwen3-tts-0.6b-base/qwen.mlir")
        }
        _ => bail!("the driver {driver} has no module {name}"),
    })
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

/// What a user's words name: a repository, and the catalog's models of it that
/// they fit.
#[derive(Debug)]
pub struct Found<'a> {
    /// Repository id, `owner/name`.
    pub repo: String,
    /// None if it is not in the catalog; several if it is listed once for each
    /// quantization and the words do not say which.
    pub models: Vec<&'a Model>,
}

impl<'a> Found<'a> {
    /// The one model meant, or `None` outside the catalog. An error if there are
    /// several to choose from.
    pub fn model(&self) -> Result<Option<&'a Model>> {
        match self.models.as_slice() {
            [] => Ok(None),
            [one] => Ok(Some(one)),
            many => {
                let slugs: Vec<&str> = many.iter().filter_map(|m| m.slug.as_deref()).collect();
                bail!(
                    "{} has several models, use one of:\n  {}",
                    self.repo,
                    slugs.join("\n  ")
                )
            }
        }
    }
}

/// Turns user input into a repository and its models.
///
/// Accepts a slug, `owner/name` (in the catalog or not), or a bare name that
/// identifies exactly one repository of the catalog.
pub fn resolve<'a>(catalog: &'a [Model], query: &str) -> Result<Found<'a>> {
    let of = |repo: &str| -> Vec<&'a Model> {
        catalog
            .iter()
            .filter(|m| m.repo.eq_ignore_ascii_case(repo))
            .collect()
    };
    let listed = |models: Vec<&'a Model>, otherwise: &str| Found {
        repo: models
            .first()
            .map_or_else(|| otherwise.to_string(), |m| m.repo.clone()),
        models,
    };
    if query.contains('/') {
        return Ok(listed(of(query), query));
    }
    let slugged = catalog.iter().find(|m| {
        m.slug
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case(query))
    });
    if let Some(model) = slugged {
        return Ok(listed(vec![model], query));
    }
    if query.contains(':') {
        // A slug without its last part, such as the quantization.
        let start = format!("{}:", query.to_lowercase());
        let longer: Vec<&str> = catalog
            .iter()
            .filter_map(|m| m.slug.as_deref())
            .filter(|s| s.to_lowercase().starts_with(&start))
            .collect();
        if longer.is_empty() {
            bail!("unknown slug `{query}`; see `onnxtore ls`");
        }
        bail!(
            "unknown slug `{query}`, use one of:\n  {}",
            longer.join("\n  ")
        );
    }
    let mut repos: Vec<&str> = catalog
        .iter()
        .filter(|m| m.name().eq_ignore_ascii_case(query))
        .map(|m| m.repo.as_str())
        .collect();
    repos.sort_unstable();
    repos.dedup();
    match repos.as_slice() {
        [one] => Ok(listed(of(one), one)),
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
            files: Vec::new(),
            extra: Vec::new(),
            driver: None,
            reference: None,
        }
    }

    #[test]
    fn catalog_is_well_formed() {
        for m in load().unwrap() {
            assert!(crate::hub::is_repo_id(&m.repo), "bad id {}", m.repo);
        }
    }

    #[test]
    fn catalog_lists_only_onnx_files() {
        for m in load().unwrap() {
            assert!(!m.files.is_empty(), "{}", m.repo);
            let mut seen = HashSet::new();
            for f in &m.files {
                let onnx = [".onnx", ".onnx.data", ".onnx_data"];
                assert!(onnx.iter().any(|end| f.ends_with(end)), "{f}");
                assert!(seen.insert(f), "duplicate {f}");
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
            assert!(m.slug.is_some(), "a model with a driver has a slug");
            // The driver's runtime is a crate named after it.
            let folder = crate::runtime::of_driver(&driver.name);
            let (_, source) = sources
                .iter()
                .find(|(f, _)| *f == folder)
                .unwrap_or_else(|| panic!("crates/{folder} is missing"));
            let symbol = format!("fn {}(", crate::entry::driver(&driver.name));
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
            let compiled = |model: &String| {
                let onnx = format!("/{model}.onnx");
                m.files.iter().any(|f| f.ends_with(&onnx))
            };
            for model in &driver.models {
                assert!(
                    compiled(model) || driver.link.contains_key(model),
                    "{model}"
                );
            }
            // Each module of the driver's declares what it is linked with.
            for (name, linked) in &driver.link {
                assert!(driver.models.contains(name), "{name} is not run");
                let text = module(&driver.name, name).unwrap();
                let parsed = crate::mlir::ast::Module::parse(text).unwrap();
                for model in linked {
                    assert!(compiled(model), "{model}");
                    assert!(parsed.externals.iter().any(|e| e.name == *model));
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
    fn resolves_ids_and_unique_names() {
        let catalog = load().unwrap();
        for query in ["qwen3-tts-12hz-0.6b-base", &REPO.to_uppercase()] {
            let found = resolve(&catalog, query).unwrap();
            assert_eq!(found.repo, REPO);
            // One for each quantization, so the repository does not name one.
            assert_eq!(found.models.len(), 3);
            let error = found.model().unwrap_err().to_string();
            assert!(error.contains("qwen3-tts:0.6b:base:I4"), "{error}");
        }
        let outside = resolve(&catalog, "someone/else").unwrap();
        assert_eq!(outside.repo, "someone/else");
        assert!(outside.model().unwrap().is_none());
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
        // The fourth part, written as quantizations are: `I4`, `F16`.
        let quantization = |part: &str| {
            !part.is_empty()
                && part
                    .bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        };
        let mut seen = HashSet::new();
        for m in load().unwrap() {
            let Some(slug) = m.slug else { continue };
            let parts: Vec<&str> = slug.split(':').collect();
            assert!(matches!(parts.len(), 2..=4), "bad slug {slug}");
            assert!(parts.iter().take(3).all(|p| valid(p)), "bad slug {slug}");
            assert!(
                parts.get(3).is_none_or(|p| quantization(p)),
                "bad slug {slug}"
            );
            assert!(m.license.is_some(), "{slug} has no license");
            assert!(seen.insert(slug.clone()), "duplicate slug {slug}");
        }
    }

    #[test]
    fn resolves_slugs() {
        let catalog = load().unwrap();
        for quantization in ["I4", "F16", "F32"] {
            let slug = format!("qwen3-tts:0.6b:base:{quantization}");
            for query in [slug.clone(), slug.to_lowercase()] {
                let found = resolve(&catalog, &query).unwrap();
                assert_eq!(found.repo, REPO);
                let model = found.model().unwrap().unwrap();
                assert_eq!(model.slug.as_deref(), Some(slug.as_str()));
            }
        }
        let error = resolve(&catalog, "qwen3-tts:9b").unwrap_err();
        assert!(error.to_string().contains("unknown slug"));
        let error = resolve(&catalog, "qwen3-tts:0.6b:base").unwrap_err();
        assert!(
            error.to_string().contains("qwen3-tts:0.6b:base:F32"),
            "{error}"
        );
    }

    #[test]
    fn shared_names_are_ambiguous() {
        let catalog = [model("a/same"), model("b/same")];
        let err = resolve(&catalog, "same").unwrap_err();
        assert!(err.to_string().contains("ambiguous"));
    }
}
