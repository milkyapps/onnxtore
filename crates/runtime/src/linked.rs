//! What a program's IR hands its driver: the compiled models it was linked with.

use std::ffi::{CStr, c_char};

use crate::driver::Run;

/// A compiled model as the IR lays it out: `{ ptr, ptr }`.
#[repr(C)]
pub struct Entry {
    info: *const c_char,
    run: Run,
}

/// A compiled model.
pub struct Model {
    /// Its description: weights, inputs, outputs and operation count.
    pub info: &'static str,
    /// Its entry point, which takes and returns what `info` lists.
    pub run: Run,
}

/// The `N` models a driver takes, in the order it documents.
///
/// # Safety
///
/// `entries` holds `N` entries whose descriptions are C strings that live as long
/// as the program.
pub unsafe fn models<const N: usize>(entries: *const Entry) -> [Model; N] {
    std::array::from_fn(|i| {
        let entry = unsafe { &*entries.add(i) };
        let info = unsafe { CStr::from_ptr(entry.info) };
        Model {
            info: info.to_str().expect("a description that is not UTF-8"),
            run: entry.run,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Runtime, Tensor};

    unsafe extern "C" fn nothing(_: *mut Runtime, _: *const *mut Tensor, _: *mut *mut Tensor) {}

    #[test]
    fn reads_the_entries_in_order() {
        let entry = |info: &'static CStr| Entry {
            info: info.as_ptr(),
            run: nothing,
        };
        let entries = [entry(c"a"), entry(c"b")];
        let [a, b] = unsafe { models(entries.as_ptr()) };
        assert_eq!((a.info, b.info), ("a", "b"));
    }
}
