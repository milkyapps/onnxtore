use super::*;

/// Two products of a row by 1000 weights of 1000 columns, in 4 bits and in
/// `f32`, added, then given to the host twice.
const MODULE: &str = r#"module {
  func.func private @note(tensor<1x1000xf32>) -> ()
  func.func @main_graph(%x: tensor<?x1000xf32>, %w: tensor<1000x32x16xui8>, %s: tensor<32000xf32>, %v: tensor<1000x1000xf32>) -> (tensor<?x1000xf32>) {
    %none = "runtime.none"() : () -> none
    %0 = "runtime.matmul_nbits"(%x, %w, %s, %none, %none) {K = 1000 : i64, N = 1000 : i64, bits = 4 : i64, block_size = 32 : i64} : (tensor<?x1000xf32>, tensor<1000x32x16xui8>, tensor<32000xf32>, none, none) -> tensor<?x1000xf32>
    %1 = "runtime.matmul"(%x, %v) : (tensor<?x1000xf32>, tensor<1000x1000xf32>) -> tensor<?x1000xf32>
    %2 = "runtime.add"(%0, %1) : (tensor<?x1000xf32>, tensor<?x1000xf32>) -> tensor<?x1000xf32>
    "func.call"(%2) {callee = @note} : (tensor<?x1000xf32>) -> ()
    "func.call"(%x) {callee = @note} : (tensor<?x1000xf32>) -> ()
    "func.return"(%2) : (tensor<?x1000xf32>) -> ()
  }
}
"#;

#[test]
fn finds_what_waits_for_what_and_how_each_splits() {
    let module = Module::parse(MODULE).unwrap();
    let found = nodes(&module.function);
    let work: Vec<u64> = found.iter().map(|n| n.work).collect();
    // A size not known of a batch is 1.
    assert_eq!(work, [0, 1_000_000, 1_000_000, 1000, 0, 0, 0]);
    let waits: Vec<&[usize]> = found.iter().map(|n| n.waits.as_slice()).collect();
    // The second call after the first, though it reads nothing it makes.
    let expected: [&[usize]; 7] = [&[], &[0], &[], &[1, 2], &[3], &[4], &[3]];
    assert_eq!(waits, expected);
    // Along the columns, whose weights in 4 bits are one after another, and
    // those in `f32` apart.
    let columns = |in_place| {
        Some(Split {
            dimension: 1,
            size: 1000,
            in_place,
        })
    };
    assert_eq!(found[1].split, columns(true));
    assert_eq!(found[2].split, columns(false));
    assert_eq!(found[3].split, columns(true));
    assert_eq!(found[4].split, None);
}

#[test]
fn splits_a_known_dimension_before_one_that_may_be_1() {
    let module = Module::parse(
        r#"module {
  func.func @main_graph(%x: tensor<1x?x32xf32>, %w: tensor<32x500xf32>, %c: tensor<1x32x100xf32>, %k: tensor<32x16x3xf32>) -> (tensor<1x?x500xf32>, tensor<1x16x300xf32>) {
    %0 = "runtime.matmul"(%x, %w) : (tensor<1x?x32xf32>, tensor<32x500xf32>) -> tensor<1x?x500xf32>
    %1 = "runtime.conv_transpose"(%c, %k) : (tensor<1x32x100xf32>, tensor<32x16x3xf32>) -> tensor<1x16x300xf32>
    "func.return"(%0, %1) : (tensor<1x?x500xf32>, tensor<1x16x300xf32>) -> ()
  }
}
"#,
    )
    .unwrap();
    let found = nodes(&module.function);
    // The columns, though the positions would be in place.
    let columns = Split {
        dimension: 2,
        size: 500,
        in_place: false,
    };
    assert_eq!(found[0].split, Some(columns));
    // Each value read is weighed for 16 channels at 3 places, and the weights of
    // a channel of the result are apart.
    assert_eq!(found[1].work, 32 * 100 * 16 * 3);
    let channels = Split {
        dimension: 1,
        size: 16,
        in_place: false,
    };
    assert_eq!(found[1].split, Some(channels));
}

#[test]
fn tells_the_time_threads_take() {
    let module = Module::parse(MODULE).unwrap();
    let found = nodes(&module.function);
    // The two products at once, each a task, then the sum.
    assert_eq!(time(&found, 2, true, false), 1_016_000 + 1000);
    // One after the other, each in as many parts as there are threads.
    assert_eq!(time(&found, 2, false, true), 2 * 516_000 + 1000);
    assert_eq!(time(&found, 4, false, true), 2 * 266_000 + 1000);
    // Eight parts for four threads.
    assert_eq!(time(&found, 4, true, true), 2 * 266_000 + 1000);
    // One thread takes the work, with what handing tasks out costs.
    assert_eq!(time(&found, 1, false, false), 2_001_000);
    assert_eq!(time(&found, 1, true, false), 2_001_000 + 2 * OVERHEAD);
}

#[test]
fn reports_the_gain_and_changes_nothing() {
    let mut module = Module::parse(MODULE).unwrap();
    let mut context = OptContext::new(false);
    assert!(!Report.run(&mut module, &mut context).unwrap());
    assert_eq!(module.to_string(), MODULE);
    let expected = "\
@main_graph: work 2001000, of which 1001000 along the longest chain
2 threads: 1.97x running operations at once, 1.94x splitting them, 1.94x both
4 threads: 1.97x running operations at once, 3.75x splitting them, 3.75x both
8 threads: 1.97x running operations at once, 7.07x splitting them, 7.07x both
100% of the work can be split, 50% in place
1 x runtime.matmul along dimension 1, apart in memory: 50% of the work
1 x runtime.matmul_nbits along dimension 1, in place: 50% of the work
";
    assert_eq!(context.output(), expected);
}
