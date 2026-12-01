// The part of the driver's work that is compiled with the models it calls (see
// `src/lib.rs`). `onnxtore pull` links it with those the catalog names.
module {
  // The model of that name, linked in.
  func.func private @code_predictor(tensor<?x1024xf32>, tensor<?x16xi64>) -> (tensor<?x15x2048xf32>)
  // The driver's: the code of a frame at a position, given as the second operand,
  // chosen from the scores for it.
  func.func private @pick_code(tensor<?x1x2048xf32>, tensor<1xi64>) -> (tensor<1x1xi64>)

  // A frame of sixteen codes, given the talker's hidden state and the frame with
  // its first code: the others are chosen one at a time, each after those before.
  // Its values are finite, and so are those of the code predictor once inlined:
  // what the attention mask gives no weight need not be computed.
  func.func @main_model(%hidden: tensor<?x1024xf32>, %begun: tensor<?x16xi64>) -> (tensor<?x16xi64>) attributes {runtime.assume_finite} {
    %zero = "arith.constant"() {value = 0 : index} : () -> index
    %one = "arith.constant"() {value = 1 : index} : () -> index
    %fifteen = "arith.constant"() {value = 15 : index} : () -> index
    %batch = "arith.constant"() {value = 0 : i64} : () -> i64
    // The code predictor has a head for each position but the first.
    %frame = "scf.for"(%zero, %fifteen, %one, %begun) ({
    ^bb0(%head: index, %so_far: tensor<?x16xi64>):
      %logits = "func.call"(%hidden, %so_far) {callee = @code_predictor} : (tensor<?x1024xf32>, tensor<?x16xi64>) -> tensor<?x15x2048xf32>
      %position = "arith.addi"(%head, %one) : (index, index) -> index
      %head_number = "arith.index_cast"(%head) : (index) -> i64
      %position_number = "arith.index_cast"(%position) : (index) -> i64
      %heads = "tensor.from_elements"(%head_number) : (i64) -> tensor<1xi64>
      %positions = "tensor.from_elements"(%position_number) : (i64) -> tensor<1xi64>
      %scores = "runtime.take"(%logits, %heads) {axis = 1 : i64} : (tensor<?x15x2048xf32>, tensor<1xi64>) -> tensor<?x1x2048xf32>
      %code = "func.call"(%scores, %positions) {callee = @pick_code} : (tensor<?x1x2048xf32>, tensor<1xi64>) -> tensor<1x1xi64>
      %start = "tensor.from_elements"(%batch, %position_number) : (i64, i64) -> tensor<2xi64>
      %next = "runtime.update_slice"(%so_far, %code, %start) : (tensor<?x16xi64>, tensor<1x1xi64>, tensor<2xi64>) -> tensor<?x16xi64>
      "scf.yield"(%next) : (tensor<?x16xi64>) -> ()
    }) : (index, index, index, tensor<?x16xi64>) -> tensor<?x16xi64>
    "func.return"(%frame) : (tensor<?x16xi64>) -> ()
  }
}
