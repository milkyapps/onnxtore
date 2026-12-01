//! Host functions: functions of a program that its compiled models call.
//!
//! A module declares one without a body, and calls it with `func.call`:
//!
//! ```mlir
//! func.func private @pick(tensor<?xf32>) -> (tensor<1xi64>)
//! ```
//!
//! The program linking the module defines `onnxtore_host_pick`, a
//! [`Run`](crate::driver::Run), answering it with [`answer`]:
//!
//! ```ignore
//! #[unsafe(export_name = "onnxtore_host_pick")]
//! pub unsafe extern "C" fn pick(
//!     _: *mut Runtime,
//!     inputs: *const *mut Tensor,
//!     outputs: *mut *mut Tensor,
//! ) {
//!     unsafe { host::answer(inputs, outputs, |[scores]| [choose(&scores)]) }
//! }
//! ```
//!
//! A function that needs what the program knows keeps it where it can reach it,
//! such as in a `thread_local`: a model runs on the thread that calls it.

use std::sync::Arc;

use crate::Tensor;
use crate::model::Value;

/// Runs a host function of `I` inputs and `O` outputs: `body` is given the
/// first and returns the second.
///
/// # Safety
///
/// `inputs` points to `I` tensors, none of them null, which are borrowed, and
/// `outputs` has room for `O`, which the caller ends up owning. Compiled models
/// pass both so for a function declared with that many.
pub unsafe fn answer<const I: usize, const O: usize>(
    inputs: *const *mut Tensor,
    outputs: *mut *mut Tensor,
    body: impl FnOnce([Value; I]) -> [Value; O],
) {
    let inputs: [Value; I] = std::array::from_fn(|index| {
        // SAFETY: there are `I` inputs, each a tensor the caller holds a
        // reference to; this takes one more, dropped with the value.
        unsafe {
            let tensor = *inputs.add(index);
            assert!(!tensor.is_null(), "input {index} is missing");
            Arc::increment_strong_count(tensor);
            Arc::from_raw(tensor)
        }
    });
    for (index, result) in body(inputs).into_iter().enumerate() {
        // SAFETY: there is room for `O` outputs.
        unsafe { *outputs.add(index) = Arc::into_raw(result).cast_mut() };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borrows_the_inputs_and_hands_over_the_outputs() {
        let input = Tensor::from_f32(&[2], &[1.0, 2.0]);
        let inputs = [Arc::as_ptr(&input).cast_mut()];
        let mut outputs = [std::ptr::null_mut(); 2];
        unsafe {
            answer(inputs.as_ptr(), outputs.as_mut_ptr(), |[x]| {
                assert_eq!(x.to_f32().unwrap(), [1.0, 2.0]);
                [x.clone(), Tensor::from_i64(&[1], &[7])]
            });
        }
        // The caller's reference, and the output that is the input.
        assert_eq!(Arc::strong_count(&input), 2);
        let [same, other] = outputs.map(|o| unsafe { Arc::from_raw(o) });
        assert!(Arc::ptr_eq(&same, &input));
        assert_eq!(other.to_i64().unwrap(), [7]);
        assert_eq!(Arc::strong_count(&other), 1);
    }
}
