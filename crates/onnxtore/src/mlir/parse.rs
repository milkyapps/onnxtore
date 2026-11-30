//! Parses the textual MLIR this tool writes: generic operation syntax, one
//! operation per line. It is not a general MLIR parser.
//!
//! Everything is returned as slices of the input, because attribute values can
//! be hundreds of megabytes long.

use anyhow::{Context, Result, bail, ensure};

/// `results = "name"(operands) {attributes} : (types) -> types`
#[derive(Debug)]
pub struct Op<'a> {
    pub results: Vec<&'a str>,
    pub name: &'a str,
    pub operands: Vec<&'a str>,
    pub attributes: Attributes<'a>,
    pub operand_types: Vec<&'a str>,
    pub result_types: Vec<&'a str>,
}

/// Names and values in source order; a unit attribute has no value.
pub type Attributes<'a> = Vec<(&'a str, Option<&'a str>)>;

/// A function argument or result with its attribute dictionary.
#[derive(Debug)]
pub struct Param<'a> {
    /// Empty for results.
    pub id: &'a str,
    pub r#type: &'a str,
    pub attributes: Attributes<'a>,
}

#[derive(Debug)]
pub struct Signature<'a> {
    /// Whether only its own module can call it.
    pub private: bool,
    pub name: &'a str,
    pub arguments: Vec<Param<'a>>,
    pub results: Vec<Param<'a>>,
    /// The function's own dictionary.
    pub attributes: Attributes<'a>,
}

pub fn op(line: &str) -> Result<Op<'_>> {
    let line = line.trim();
    let (results, rest) = if line.starts_with('"') {
        ("", line)
    } else {
        line.split_once(" = ").context("expected `results = `")?
    };
    let rest = rest
        .strip_prefix('"')
        .context("expected an operation name")?;
    let (name, rest) = rest.split_once('"').context("unterminated name")?;
    let (operands, mut rest) = group(rest, '(')?;
    let mut dictionary = "";
    if rest.trim_start().starts_with('{') {
        (dictionary, rest) = group(rest, '{')?;
    }
    let rest = rest
        .trim_start()
        .strip_prefix(':')
        .context("expected `:` before the type")?;
    let (operand_types, rest) = group(rest, '(')?;
    let rest = rest
        .trim_start()
        .strip_prefix("->")
        .context("expected `->`")?
        .trim();
    let result_types = match rest.strip_prefix('(') {
        Some(_) => split(group(rest, '(')?.0)?,
        None => vec![rest],
    };
    let op = Op {
        results: split(results)?,
        name,
        operands: split(operands)?,
        attributes: attributes(dictionary)?,
        operand_types: split(operand_types)?,
        result_types,
    };
    ensure!(
        op.operands.len() == op.operand_types.len(),
        "operand and type counts differ"
    );
    ensure!(
        op.results.len() == op.result_types.len(),
        "result and type counts differ"
    );
    Ok(op)
}

/// A function without a body, which the module only declares.
#[derive(Debug, PartialEq)]
pub struct Declaration<'a> {
    pub name: &'a str,
    /// The types of its arguments.
    pub arguments: Vec<&'a str>,
    /// The types of its results.
    pub results: Vec<&'a str>,
}

/// `func.func private @name(type, type) -> (type)`.
pub fn declaration(line: &str) -> Result<Declaration<'_>> {
    let rest = line
        .trim()
        .strip_prefix("func.func private @")
        .context("expected `func.func private @` and a name")?;
    let open = rest.find('(').context("expected the argument types")?;
    let (name, rest) = rest.split_at(open);
    let (arguments, rest) = group(rest, '(')?;
    let rest = rest
        .trim_start()
        .strip_prefix("->")
        .context("expected `->`")?;
    let (results, rest) = group(rest, '(')?;
    ensure!(
        rest.trim().is_empty(),
        "unexpected text after the declaration"
    );
    Ok(Declaration {
        name,
        arguments: split(arguments)?,
        results: split(results)?,
    })
}

/// `func.func @name(%arg: type {...}) -> (type {...}) {`, possibly `private`
/// before the name and `attributes {...}` before the brace.
pub fn signature(line: &str) -> Result<Signature<'_>> {
    let rest = line
        .trim()
        .strip_prefix("func.func ")
        .context("expected `func.func`")?;
    let (private, rest) = match rest.strip_prefix("private ") {
        Some(rest) => (true, rest),
        None => (false, rest),
    };
    let rest = rest.strip_prefix('@').context("expected `@` and a name")?;
    let open = rest.find('(').context("expected the argument list")?;
    let (name, rest) = rest.split_at(open);
    let (arguments, rest) = group(rest, '(')?;
    let rest = rest
        .trim_start()
        .strip_prefix("->")
        .context("expected `->`")?;
    let (results, mut rest) = group(rest, '(')?;
    let mut dictionary = "";
    if let Some(after) = rest.trim_start().strip_prefix("attributes") {
        (dictionary, rest) = group(after, '{')?;
    }
    ensure!(rest.trim() == "{", "expected `{{` after the signature");

    let param = |text| -> Result<(&str, Attributes)> {
        let text: &str = text;
        match text.find('{') {
            Some(at) => {
                let (dictionary, rest) = group(&text[at..], '{')?;
                ensure!(rest.is_empty(), "unexpected text after attributes");
                Ok((text[..at].trim(), attributes(dictionary)?))
            }
            None => Ok((text, Vec::new())),
        }
    };
    let arguments = split(arguments)?
        .into_iter()
        .map(|text| {
            let (id, rest) = text.split_once(':').context("argument without a type")?;
            let (r#type, attributes) = param(rest.trim())?;
            Ok(Param {
                id,
                r#type,
                attributes,
            })
        })
        .collect::<Result<_>>()?;
    let results = split(results)?
        .into_iter()
        .map(|text| {
            let (r#type, attributes) = param(text)?;
            Ok(Param {
                id: "",
                r#type,
                attributes,
            })
        })
        .collect::<Result<_>>()?;
    Ok(Signature {
        private,
        name,
        arguments,
        results,
        attributes: attributes(dictionary)?,
    })
}

/// Splits `text` at the commas that are not nested in brackets or strings.
pub fn split(text: &str) -> Result<Vec<&str>> {
    let mut parts = Vec::new();
    let mut start = 0;
    scan(text, |at, byte, depth| {
        if byte == b',' && depth == 0 {
            parts.push(text[start..at].trim());
            start = at + 1;
        }
        false
    })?;
    let last = text[start..].trim();
    if !last.is_empty() || !parts.is_empty() {
        parts.push(last);
    }
    Ok(parts)
}

/// The inside of a dictionary: `name = value, unit, "quoted name" = value`.
pub fn attributes(text: &str) -> Result<Attributes<'_>> {
    split(text)?
        .into_iter()
        .map(|entry| {
            let mut equals = None;
            // Stops at the first `=`, so a huge value is never scanned here.
            scan(entry, |at, byte, depth| {
                if byte == b'=' && depth == 0 {
                    equals = Some(at);
                }
                equals.is_some()
            })?;
            Ok(match equals {
                Some(at) => (entry[..at].trim(), Some(entry[at + 1..].trim())),
                None => (entry, None),
            })
        })
        .collect()
}

/// For text starting (after spaces) with `open`: what is inside the matching
/// brackets, and what follows them.
fn group(text: &str, open: char) -> Result<(&str, &str)> {
    let text = text.trim_start();
    ensure!(text.starts_with(open), "expected `{open}`");
    let mut end = None;
    scan(text, |at, byte, depth| {
        if depth == 0 && matches!(byte, b')' | b']' | b'}' | b'>') {
            end = Some(at);
        }
        end.is_some()
    })?;
    let end = end.with_context(|| format!("unclosed `{open}`"))?;
    Ok((&text[1..end], &text[end + 1..]))
}

/// Visits every byte outside string literals with its nesting depth (a bracket
/// is reported at the depth outside it) until `visit` returns true.
fn scan(text: &str, mut visit: impl FnMut(usize, u8, usize) -> bool) -> Result<()> {
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut at = 0;
    while at < bytes.len() {
        let byte = bytes[at];
        match byte {
            b'"' => {
                at += 1;
                loop {
                    match bytes.get(at) {
                        Some(b'\\') => at += 2,
                        Some(b'"') => break,
                        Some(_) => at += 1,
                        None => bail!("unterminated string"),
                    }
                }
            }
            b'(' | b'[' | b'{' | b'<' => {
                if visit(at, byte, depth) {
                    return Ok(());
                }
                depth += 1;
            }
            b')' | b']' | b'}' | b'>' => {
                depth = depth.checked_sub(1).context("unbalanced brackets")?;
                if visit(at, byte, depth) {
                    return Ok(());
                }
            }
            _ => {
                if visit(at, byte, depth) {
                    return Ok(());
                }
            }
        }
        at += 1;
    }
    ensure!(depth == 0, "unbalanced brackets");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_operations() {
        let line = r#"  %3, %4 = "d.op"(%1, %2) {a = [1, 2], s = "x,\"}) = y", u, t = dense<"0x00"> : tensor<1xi8>} : (tensor<?x2xf32>, none) -> (tensor<*x!d.unknown>, none)"#;
        let op = op(line).unwrap();
        assert_eq!(op.results, ["%3", "%4"]);
        assert_eq!(op.name, "d.op");
        assert_eq!(op.operands, ["%1", "%2"]);
        assert_eq!(
            op.attributes,
            [
                ("a", Some("[1, 2]")),
                ("s", Some(r#""x,\"}) = y""#)),
                ("u", None),
                ("t", Some(r#"dense<"0x00"> : tensor<1xi8>"#)),
            ]
        );
        assert_eq!(op.result_types, ["tensor<*x!d.unknown>", "none"]);
    }

    #[test]
    fn parses_operations_without_results() {
        let op = op(r#""func.return"() : () -> ()"#).unwrap();
        assert!(op.results.is_empty() && op.operands.is_empty() && op.result_types.is_empty());
    }

    #[test]
    fn parses_signatures() {
        let line = r#"  func.func @f(%arg0: tensor<2xf32> {n = "a"}) -> (tensor<2xf32> {n = "b"}, none) {"#;
        let signature = signature(line).unwrap();
        assert_eq!(signature.name, "f");
        assert_eq!(signature.arguments[0].id, "%arg0");
        assert_eq!(signature.arguments[0].r#type, "tensor<2xf32>");
        assert_eq!(signature.results[0].attributes, [("n", Some(r#""b""#))]);
        assert_eq!(signature.results[1].r#type, "none");
        assert!(!signature.private && signature.attributes.is_empty());
    }

    #[test]
    fn parses_declarations() {
        let found =
            declaration("  func.func private @pick(tensor<?xf32>, none) -> (tensor<1xi64>)")
                .unwrap();
        let expected = Declaration {
            name: "pick",
            arguments: vec!["tensor<?xf32>", "none"],
            results: vec!["tensor<1xi64>"],
        };
        assert_eq!(found, expected);
        let bare = declaration("func.func private @done() -> ()").unwrap();
        assert!(bare.arguments.is_empty() && bare.results.is_empty());
        for bad in [
            "func.func @pick() -> ()",
            "func.func private @pick() -> () {",
            "func.func private @pick()",
            "func.func private @pick -> ()",
        ] {
            assert!(declaration(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn parses_private_functions() {
        let line = r#"  func.func private @g.0() -> () attributes {t = "a) -> {", unit} {"#;
        let private = signature(line).unwrap();
        assert!(private.private);
        assert_eq!(private.name, "g.0");
        assert!(private.arguments.is_empty() && private.results.is_empty());
        assert_eq!(
            private.attributes,
            [("t", Some(r#""a) -> {""#)), ("unit", None)]
        );
        for bad in [
            "func.func public @f() -> () {",
            "func.func private f() -> () {",
            "func.func @f() -> () attributes {",
            "func.func @f() -> () other {a} {",
            "func.func @f() -> () {a} {",
        ] {
            assert!(signature(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn rejects_malformed_lines() {
        for bad in [
            r#"%0 = "a"( : () -> none"#,
            r#"%0 = "a"() {s = "x} : () -> none"#,
            r#"%0 = "a"(%1) : () -> none"#,
            "}",
        ] {
            assert!(op(bad).is_err(), "{bad}");
        }
    }
}
