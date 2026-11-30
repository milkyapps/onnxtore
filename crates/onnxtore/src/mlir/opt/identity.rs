//! The pass that changes nothing, to exercise the pipeline.

use anyhow::Result;

use super::{OptContext, Pass};
use crate::mlir::ast::Module;

pub struct Identity;

impl Pass for Identity {
    fn name(&self) -> &'static str {
        "identity"
    }

    fn run(&self, module: &mut Module, context: &mut OptContext) -> Result<bool> {
        if context.debug() {
            let count: usize = module.functions().map(|f| f.operations.len()).sum();
            context.writeln(format_args!("saw {count} operations"));
        }
        Ok(false)
    }
}
