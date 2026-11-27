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
            let count = module.function.operations.len();
            context.writeln(format_args!("saw {count} operations"));
        }
        Ok(false)
    }
}
