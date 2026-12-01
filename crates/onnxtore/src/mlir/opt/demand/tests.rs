//! What the rules ask for, case by case. That asking for no more is enough is
//! checked by running the operations, with the tests of compiled code.

use std::collections::HashMap;

use super::*;
use crate::mlir::ast::Module;

/// The operation `line` writes.
fn operation(line: &str) -> Operation {
    let text = format!("module {{\n  func.func @main_graph() -> () {{\n    {line}\n  }}\n}}\n");
    Module::parse(&text).unwrap().function.operations.remove(0)
}

fn these(indices: impl IntoIterator<Item = i64>) -> Along {
    Along::These(indices.into_iter().collect())
}

fn boxed(sets: &[Along]) -> Demand {
    Demand::within(sets.to_vec())
}

/// What `line` needs of its operands for `demanded` of its results, knowing the
/// elements `values` of some operands.
fn needed(line: &str, demanded: &[Demand], values: &[(&str, &[i64])]) -> Vec<Demand> {
    let values: HashMap<&str, &[i64]> = values.iter().copied().collect();
    let known = |name: &str| values.get(name).map(|v| v.to_vec());
    operands(&operation(line), demanded, &known)
}

#[test]
fn a_take_of_one_row_needs_that_row() {
    // One of the fifteen heads of the code predictor.
    let line = "%0 = \"runtime.take\"(%logits, %head) {axis = 1 : i64} : (tensor<?x15x2048xf32>, tensor<1xi64>) -> tensor<?x1x2048xf32>";
    let found = needed(line, &[Demand::All], &[("%head", &[3])]);
    assert_eq!(found[0], boxed(&[Along::All, these([3]), Along::All]));
    assert_eq!(found[1], Demand::All);
    // From the end, and of a part of what is taken.
    let part = boxed(&[Along::All, Along::All, these([7, 9])]);
    let found = needed(line, std::slice::from_ref(&part), &[("%head", &[-1])]);
    assert_eq!(found[0], boxed(&[Along::All, these([14]), these([7, 9])]));
    // Without knowing which row, any may be.
    let found = needed(line, &[part], &[]);
    assert_eq!(found[0], boxed(&[Along::All, Along::All, these([7, 9])]));
}

#[test]
fn rules_follow_elements_that_move() {
    let line = "%1 = \"runtime.reshape\"(%0, %shape) {allowzero = 0 : i64} : (tensor<?x16x1024xf32>, tensor<4xi64>) -> tensor<?x16x8x128xf32>";
    let wanted = boxed(&[Along::All, these([2]), these([1]), Along::All]);
    let found = needed(line, &[wanted], &[]);
    assert_eq!(found[0], boxed(&[Along::All, these([2]), these(128..256)]));
    // The shape is needed whole.
    assert_eq!(found[1], Demand::All);

    // Back again: the rows of one head within each of the merged ones.
    let back = "%1 = \"runtime.reshape\"(%0, %shape) {allowzero = 0 : i64} : (tensor<?x16x8x128xf32>, tensor<3xi64>) -> tensor<?x16x1024xf32>";
    let wanted = boxed(&[Along::All, these([0]), these([0, 129])]);
    let found = needed(back, &[wanted], &[]);
    let expected = [Along::All, these([0]), these([0, 1]), these([0, 1])];
    assert_eq!(found[0], boxed(&expected));

    let line = "%1 = \"runtime.permute\"(%0) {perm = [2, 0, 1]} : (tensor<2x3x4xf32>) -> tensor<4x2x3xf32>";
    let found = needed(line, &[boxed(&[these([3]), these([1]), Along::All])], &[]);
    assert_eq!(found[0], boxed(&[these([1]), Along::All, these([3])]));

    let line = "%1 = \"runtime.slice\"(%0, %starts, %ends, %axes, %steps) : (tensor<1x16x4xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1x5x4xf32>";
    let values: [(&str, &[i64]); 4] = [
        ("%starts", &[2]),
        ("%ends", &[12]),
        ("%axes", &[1]),
        ("%steps", &[2]),
    ];
    let found = needed(line, &[Demand::All], &values);
    assert_eq!(
        found[0],
        boxed(&[Along::All, these([2, 4, 6, 8, 10]), Along::All])
    );
    let some = boxed(&[Along::All, these([0, 4]), Along::All]);
    let found = needed(line, &[some], &values);
    assert_eq!(found[0], boxed(&[Along::All, these([2, 10]), Along::All]));
}

#[test]
fn parts_that_nothing_needs_are_not_needed() {
    let cat = "%2 = \"runtime.cat\"(%0, %1) {axis = -1 : i64} : (tensor<?x3xf32>, tensor<?x5xf32>) -> tensor<?x8xf32>";
    let first = boxed(&[Along::All, these([0, 2])]);
    let found = needed(cat, std::slice::from_ref(&first), &[]);
    assert_eq!(found, [first, Demand::Nothing]);
    let found = needed(cat, &[boxed(&[these([1]), these([4])])], &[]);
    assert_eq!(found, [Demand::Nothing, boxed(&[these([1]), these([1])])]);

    let split = "%1, %2 = \"runtime.split\"(%0, %sizes) {axis = 0 : i64} : (tensor<5xf32>, tensor<2xi64>) -> (tensor<2xf32>, tensor<3xf32>)";
    let found = needed(split, &[Demand::Nothing, boxed(&[these([0])])], &[]);
    assert_eq!(found, [boxed(&[these([2])]), Demand::All]);

    let write = "%3 = \"runtime.update_slice\"(%0, %1, %2) : (tensor<1x16xi64>, tensor<1x2xi64>, tensor<2xi64>) -> tensor<1x16xi64>";
    let outside = boxed(&[these([0]), these([0, 1])]);
    let found = needed(write, std::slice::from_ref(&outside), &[("%2", &[0, 5])]);
    assert_eq!(found, [outside, Demand::Nothing, Demand::All]);
}

#[test]
fn broadcasting_needs_the_one_element_there_is() {
    let add = "%2 = \"runtime.add\"(%0, %1) : (tensor<4x1xf32>, tensor<3xf32>) -> tensor<4x3xf32>";
    let found = needed(add, &[boxed(&[these([2]), these([1])])], &[]);
    assert_eq!(
        found,
        [boxed(&[these([2]), Along::All]), boxed(&[these([1])])]
    );
    // A size that may be one: the element needed may be the one there is.
    let unknown = add.replace("tensor<3xf32>", "tensor<?xf32>");
    let found = needed(&unknown, &[boxed(&[these([2]), these([1])])], &[]);
    assert_eq!(found[1], Demand::All);
}

#[test]
fn only_shapes_and_the_unknown_are_needed_for_nothing_or_all() {
    let nothing = [Demand::Nothing];
    let shape = "%1 = \"runtime.shape\"(%0) {start = 0 : i64, end = 2 : i64} : (tensor<4x3xf32>) -> tensor<2xi64>";
    assert_eq!(needed(shape, &[Demand::All], &[]), [Demand::Nothing]);
    // What a shape follows from is needed even for a result nothing needs.
    let reshape = "%1 = \"runtime.reshape\"(%0, %s) {allowzero = 0 : i64} : (tensor<4xf32>, tensor<1xi64>) -> tensor<4xf32>";
    assert_eq!(
        needed(reshape, &nothing, &[]),
        [Demand::Nothing, Demand::All]
    );
    // An operation without a rule needs everything, whatever is needed of it.
    let norm = "%2 = \"runtime.layer_norm\"(%0, %1) {axis = -1 : i64, epsilon = 1.0e-5 : f32} : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2x2xf32>";
    assert_eq!(needed(norm, &nothing, &[]), [Demand::All, Demand::All]);
    let call = "%1 = \"func.call\"(%0) {callee = @f} : (tensor<2xf32>) -> tensor<2xf32>";
    assert_eq!(needed(call, &nothing, &[]), [Demand::All]);
    // An omitted operand has nothing to need.
    let clamp = "%1 = \"runtime.clamp\"(%0, %low, %none) : (tensor<2xf32>, tensor<f32>, none) -> tensor<2xf32>";
    let found = needed(clamp, &[Demand::All], &[]);
    assert_eq!(found, [Demand::All, Demand::All, Demand::Nothing]);
}

#[test]
fn a_product_needs_the_rows_and_columns_its_elements_come_from() {
    // A batch the right broadcasts over, one row and two columns.
    let line = "%2 = \"runtime.matmul\"(%0, %1) : (tensor<3x4x5xf32>, tensor<5x6xf32>) -> tensor<3x4x6xf32>";
    let wanted = boxed(&[these([2]), these([1]), these([0, 5])]);
    let found = needed(line, std::slice::from_ref(&wanted), &[]);
    assert_eq!(found[0], boxed(&[these([2]), these([1]), Along::All]));
    assert_eq!(found[1], boxed(&[Along::All, these([0, 5])]));

    // Of 8 columns in 4 blocks each, the fourth: its row of weights, its four
    // scales, and its bias.
    let line = "%1 = \"runtime.matmul_nbits\"(%0, %w, %s, %none, %b) {K = 64 : i64, N = 8 : i64, bits = 4 : i64, block_size = 16 : i64} : (tensor<?x64xf32>, tensor<8x4x8xui8>, tensor<32xf32>, none, tensor<8xf32>) -> tensor<?x8xf32>";
    let found = needed(line, &[boxed(&[Along::All, these([3])])], &[]);
    assert_eq!(
        found,
        [
            Demand::All,
            boxed(&[these([3]), Along::All, Along::All]),
            boxed(&[these(12..16)]),
            Demand::Nothing,
            boxed(&[these([3])]),
        ]
    );
}

#[test]
fn reductions_need_all_along_their_axes() {
    let line =
        "%1 = \"runtime.softmax\"(%0) {axis = -1 : i64} : (tensor<4x8xf32>) -> tensor<4x8xf32>";
    let found = needed(line, &[boxed(&[these([1]), these([6])])], &[]);
    assert_eq!(found, [boxed(&[these([1]), Along::All])]);

    let line = "%1 = \"runtime.mean_dim\"(%0, %axes) {keepdims = 0 : i64, noop_with_empty_axes = 0 : i64} : (tensor<4x8x2xf32>, tensor<1xi64>) -> tensor<4x2xf32>";
    let wanted = boxed(&[these([3]), these([0])]);
    let found = needed(line, std::slice::from_ref(&wanted), &[("%axes", &[1])]);
    assert_eq!(found[0], boxed(&[these([3]), Along::All, these([0])]));
    // Without knowing the axes, any may be one.
    assert_eq!(needed(line, &[wanted], &[])[0], Demand::All);
}

#[test]
fn a_quantized_table_needs_the_rows_named_and_their_blocks() {
    // Four bit values: two a byte, 16 a scale, and two scales a zero point byte.
    let line = "%1 = \"runtime.gather_block_quantized\"(%t, %i, %s, %z) {bits = 4 : i64, block_size = 16 : i64, gather_axis = 0 : i64, quantize_axis = 1 : i64} : (tensor<100x32xui8>, tensor<2xi64>, tensor<100x4xf32>, tensor<100x2xui8>) -> tensor<2x64xf32>";
    let wanted = boxed(&[these([1]), these([33, 50])]);
    let found = needed(line, &[wanted], &[("%i", &[7, -1])]);
    assert_eq!(
        found,
        [
            boxed(&[these([99]), these([16, 25])]),
            boxed(&[these([1])]),
            boxed(&[these([99]), these([2, 3])]),
            boxed(&[these([99]), these([1])]),
        ]
    );
}

#[test]
fn boxes_join_into_boxes() {
    let mut found = Demand::Nothing;
    found.join(&boxed(&[these([1]), these([2])]));
    found.join(&Demand::Nothing);
    found.join(&boxed(&[these([3]), these([2])]));
    assert_eq!(found, boxed(&[these([1, 3]), these([2])]));
    found.join(&boxed(&[Along::All, these([0])]));
    assert_eq!(found, boxed(&[Along::All, these([0, 2])]));
    found.join(&Demand::All);
    assert_eq!(found, Demand::All);
    assert_eq!(boxed(&[these([])]), Demand::Nothing);
}
