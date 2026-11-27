//! The list of scenarios, which every backend runs.

mod host;
mod math;
mod nn;
mod shape;

use crate::scenario::Scenarios;

pub fn all() -> Scenarios {
    let mut list = Scenarios::default();
    host::register(&mut list);
    math::register(&mut list);
    shape::register(&mut list);
    nn::register(&mut list);
    list.assert_complete();
    list
}
