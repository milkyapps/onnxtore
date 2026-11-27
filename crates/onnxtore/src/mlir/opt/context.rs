//! What a pass is given besides the module.

use std::fmt::{Display, Write};

/// Collects what one pass prints, which ends up in its `.diff` file.
#[derive(Default)]
pub struct OptContext {
    debug: bool,
    output: String,
}

impl OptContext {
    /// A context for a pass that should print debug information if `debug`.
    pub fn new(debug: bool) -> Self {
        Self {
            debug,
            output: String::new(),
        }
    }

    /// Whether the pass should print debug information, which is worth asking
    /// before working it out.
    pub fn debug(&self) -> bool {
        self.debug
    }

    /// Prints `text`: a string, a number, or `format_args!(...)`.
    pub fn write(&mut self, text: impl Display) {
        // Writing to a string fails only if `text` does, and then there is no
        // more of it to print.
        let _ = write!(self.output, "{text}");
    }

    /// Prints `text` and ends the line.
    pub fn writeln(&mut self, text: impl Display) {
        self.write(text);
        self.output.push('\n');
    }

    /// Everything printed.
    pub fn output(&self) -> &str {
        &self.output
    }
}
