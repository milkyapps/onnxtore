use super::*;
use std::fs;
use std::sync::Arc;

use ::runtime::Tensor;
use ::runtime::model::Value;

mod demand;
mod driver;
mod facts;
mod linked;
mod loops;
mod passes;
mod reuse;

const MODULE: &str = r#"module {
  func.func @main_graph(%arg0: tensor<2xf32> {runtime.name = "x"}) -> (tensor<2xf32> {runtime.name = "y"}, tensor<2xf32>, tensor<2xf32>) {
    %0 = "runtime.constant"() {value = dense<"0x4122005C"> : tensor<1xf32>} : () -> tensor<1xf32>
    %none = "runtime.none"() : () -> none
    %1 = "runtime.mul"(%0, %0) : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xf32>
    %2 = "runtime.clamp"(%arg0, %1, %none) : (tensor<2xf32>, tensor<1xf32>, none) -> tensor<2xf32>
    %3, %4 = "runtime.split"(%2, %none) {axis = 0 : i64} : (tensor<2xf32>, none) -> (tensor<1xf32>, tensor<1xf32>)
    %5 = "runtime.cat"(%3, %3) {axis = 0 : i64} : (tensor<1xf32>, tensor<1xf32>) -> tensor<2xf32>
    "func.return"(%5, %5, %arg0) : (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) -> ()
  }
}
"#;

/// A function asking the program for values, and telling it others.
const HOSTED: &str = r#"module {
  func.func private @double(tensor<?xf32>) -> (tensor<?xf32>)
  func.func private @note(tensor<?xf32>) -> ()
  func.func private @two() -> (tensor<?xf32>, tensor<?xf32>)
  func.func @main_graph(%arg0: tensor<?xf32>) -> (tensor<?xf32>) {
    %0 = "func.call"(%arg0) {callee = @double} : (tensor<?xf32>) -> tensor<?xf32>
    "func.call"(%0) {callee = @note} : (tensor<?xf32>) -> ()
    %1, %2 = "func.call"() {callee = @two} : () -> (tensor<?xf32>, tensor<?xf32>)
    %3 = "runtime.add"(%0, %1) : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
    "func.call"(%3) {callee = @note} : (tensor<?xf32>) -> ()
    "func.return"(%3) : (tensor<?xf32>) -> ()
  }
}
"#;

#[test]
fn declares_the_host_functions_it_calls() {
    let text = lower_text(HOSTED).unwrap();
    verify(&text);
    for line in [
        "call void @onnxtore_host_double(ptr %rt, ptr %host.0.inputs, ptr %host.0.results)",
        "declare void @onnxtore_host_double(ptr, ptr, ptr)",
        "declare void @onnxtore_host_note(ptr, ptr, ptr)",
        "%host.2.results = alloca [2 x ptr]",
    ] {
        assert!(text.contains(line), "{line}:\n{text}");
    }
    // Calls to the host are not operations of the model.
    assert!(text.contains("operations\\091\\0A"), "{text}");
}

#[test]
fn refuses_host_calls_that_do_not_match_a_declaration() {
    for (bad, reason) in [
        (
            HOSTED.replacen("@note(tensor<?xf32>)", "@note(tensor<2xf32>)", 1),
            "types differ",
        ),
        (
            HOSTED.replace("  func.func private @note(tensor<?xf32>) -> ()\n", ""),
            "nor declared",
        ),
        (
            HOSTED.replace("private @two()", "private @note()"),
            "declared twice",
        ),
        (HOSTED.replace("@double", "@two.fold"), "not a usable host"),
        (
            HOSTED.replace("func.func @main_graph", "func.func @double"),
            "defined twice",
        ),
    ] {
        let error = format!("{:#}", lower_text(&bad).unwrap_err());
        assert!(error.contains(reason), "{reason}: {error}");
    }
}

/// The host functions of [`HOSTED`], and what they were told and gave.
mod host_of_the_test {
    use std::cell::RefCell;

    use ::runtime::model::Value;
    use ::runtime::{Runtime, Tensor, host};

    thread_local! {
        pub static NOTED: RefCell<Vec<Value>> = const { RefCell::new(Vec::new()) };
        pub static GIVEN: RefCell<Vec<Value>> = const { RefCell::new(Vec::new()) };
    }

    /// `pick_code` of a driver's module: a hundred times the first score, and
    /// the position.
    pub unsafe extern "C" fn pick_code(
        _: *mut Runtime,
        inputs: *const *mut Tensor,
        outputs: *mut *mut Tensor,
    ) {
        unsafe {
            host::answer(inputs, outputs, |[scores, position]| {
                let best = scores.to_f32().unwrap()[0] as i64;
                let position = position.to_i64().unwrap()[0];
                [Tensor::from_i64(&[1, 1], &[100 * best + position])]
            });
        }
    }

    pub unsafe extern "C" fn double(
        _: *mut Runtime,
        inputs: *const *mut Tensor,
        outputs: *mut *mut Tensor,
    ) {
        unsafe {
            host::answer(inputs, outputs, |[x]| {
                let twice: Vec<f32> = x.to_f32().unwrap().iter().map(|v| 2.0 * v).collect();
                [Tensor::from_f32(x.dims(), &twice)]
            });
        }
    }

    pub unsafe extern "C" fn note(
        _: *mut Runtime,
        inputs: *const *mut Tensor,
        outputs: *mut *mut Tensor,
    ) {
        unsafe {
            host::answer(inputs, outputs, |[x]| {
                NOTED.with_borrow_mut(|noted| noted.push(x));
                []
            });
        }
    }

    pub unsafe extern "C" fn two(
        _: *mut Runtime,
        inputs: *const *mut Tensor,
        outputs: *mut *mut Tensor,
    ) {
        unsafe {
            host::answer(inputs, outputs, |[]| {
                let both = [1.0, 100.0].map(|v| Tensor::from_f32(&[2], &[v, v]));
                GIVEN.with_borrow_mut(|given| given.extend(both.clone()));
                both
            });
        }
    }
}

/// The runtime's functions, keeping an eye on the tensors compiled code makes.
mod tracked {
    use std::cell::{Cell, RefCell};
    use std::sync::{Arc, Weak};

    use ::runtime::{Runtime, Tensor};

    thread_local! {
        /// Every tensor made, whether anything still refers to it or not.
        pub static MADE: RefCell<Vec<Weak<Tensor>>> = const { RefCell::new(Vec::new()) };
        /// Whether to forget those nothing refers to, for long runs.
        pub static FORGET: Cell<bool> = const { Cell::new(false) };
        /// The longest [`MADE`] has been.
        pub static MOST: Cell<usize> = const { Cell::new(0) };
    }

    /// Aborts if `tensor` was made here and then released for good.
    fn alive(tensor: *const Tensor) {
        MADE.with_borrow(|made| {
            for weak in made.iter().filter(|w| std::ptr::eq(w.as_ptr(), tensor)) {
                assert!(weak.strong_count() > 0, "a tensor used after its release");
            }
        });
    }

    fn note(tensor: *mut Tensor) -> *mut Tensor {
        // SAFETY: the runtime just made `tensor` from an `Arc`, of which this
        // takes a second reference to make a weak one.
        let weak = unsafe {
            Arc::increment_strong_count(tensor.cast_const());
            Arc::downgrade(&Arc::from_raw(tensor.cast_const()))
        };
        MADE.with_borrow_mut(|made| {
            if FORGET.get() {
                made.retain(|w| w.strong_count() > 0);
            }
            made.push(weak);
            MOST.set(MOST.get().max(made.len()));
        });
        tensor
    }

    pub unsafe extern "C" fn add(
        rt: *mut Runtime,
        a: *const Tensor,
        b: *const Tensor,
    ) -> *mut Tensor {
        alive(a);
        alive(b);
        note(unsafe { ::runtime::runtime_add(rt, a, b) })
    }

    pub unsafe extern "C" fn retain(rt: *mut Runtime, tensor: *const Tensor) -> *mut Tensor {
        alive(tensor);
        unsafe { ::runtime::runtime_retain(rt, tensor) }
    }

    pub unsafe extern "C" fn tensor_new(
        rt: *mut Runtime,
        dtype: i32,
        rank: i64,
        dims: *const i64,
        data: *const u8,
        bytes: i64,
    ) -> *mut Tensor {
        note(unsafe { ::runtime::runtime_tensor_new(rt, dtype, rank, dims, data, bytes) })
    }

    pub unsafe extern "C" fn update_slice(
        rt: *mut Runtime,
        input: *const Tensor,
        update: *const Tensor,
        starts: *const Tensor,
    ) -> *mut Tensor {
        for tensor in [input, update, starts] {
            alive(tensor);
        }
        note(unsafe { ::runtime::runtime_update_slice(rt, input, update, starts) })
    }
}

/// That all compiled code made is gone, but for what it returned, and that it
/// took no reference to its inputs which it did not give back.
fn nothing_leaked(inputs: &[&Value], results: &[Value]) {
    let returned = |tensor: *const Tensor| {
        let same = |r: &&Value| std::ptr::eq(Arc::as_ptr(r), tensor);
        results.iter().filter(same).count()
    };
    for made in tracked::MADE.take() {
        assert_eq!(made.strong_count(), returned(made.as_ptr()), "a leak");
    }
    for input in inputs {
        assert_eq!(
            Arc::strong_count(input),
            1 + returned(Arc::as_ptr(input)),
            "a reference to an input was kept or given away"
        );
    }
}

/// The number of operations the description of a compiled module gives.
fn operations(text: &str) -> u64 {
    let (_, rest) = text.split_once("operations\\09").unwrap();
    let (count, _) = rest.split_once("\\0A").unwrap();
    count.parse().unwrap()
}

/// Compiles `module` and runs its public function in this process on `inputs`,
/// returning its `outputs` results.
fn run_in_process(module: &str, inputs: &[&Value], outputs: usize) -> Vec<Value> {
    run_with(&mut ::runtime::Runtime::default(), module, inputs, outputs)
}

/// [`run_in_process`] with a runtime of the caller's, such as one holding
/// weights.
fn run_with(
    rt: &mut ::runtime::Runtime,
    module: &str,
    inputs: &[&Value],
    outputs: usize,
) -> Vec<Value> {
    use ::runtime::driver::Run;
    use inkwell::OptimizationLevel;
    use inkwell::targets::{InitializationConfig, Target};

    let text = lower_text(module).unwrap();
    Target::initialize_native(&InitializationConfig::default()).unwrap();
    let context = inkwell::context::Context::create();
    let buffer =
        inkwell::memory_buffer::MemoryBuffer::create_from_memory_range_copy(text.as_bytes(), "m");
    let module = context.create_module_from_ir(buffer).unwrap();
    let engine = module
        .create_jit_execution_engine(OptimizationLevel::None)
        .unwrap();
    // What the module declares, found in this process.
    for function in module.get_functions() {
        if function.count_basic_blocks() > 0 {
            continue;
        }
        let address = match function.get_name().to_str().unwrap() {
            "runtime_add" => tracked::add as *const () as usize,
            "runtime_release" => ::runtime::runtime_release as *const () as usize,
            "runtime_retain" => tracked::retain as *const () as usize,
            "runtime_tensor_new" => tracked::tensor_new as *const () as usize,
            "runtime_update_slice" => tracked::update_slice as *const () as usize,
            "runtime_weight" => ::runtime::runtime_weight as *const () as usize,
            "runtime_cast" => ::runtime::runtime_cast as *const () as usize,
            "runtime_constant" => ::runtime::runtime_constant as *const () as usize,
            "runtime_full" => ::runtime::runtime_full as *const () as usize,
            "runtime_matmul" => ::runtime::runtime_matmul as *const () as usize,
            "runtime_mul" => ::runtime::runtime_mul as *const () as usize,
            "runtime_powf" => ::runtime::runtime_powf as *const () as usize,
            "runtime_shape" => ::runtime::runtime_shape as *const () as usize,
            "runtime_take" => ::runtime::runtime_take as *const () as usize,
            "runtime_bool_and" => ::runtime::runtime_bool_and as *const () as usize,
            "runtime_cat" => ::runtime::runtime_cat as *const () as usize,
            "runtime_clamp" => ::runtime::runtime_clamp as *const () as usize,
            "runtime_cos" => ::runtime::runtime_cos as *const () as usize,
            "runtime_div" => ::runtime::runtime_div as *const () as usize,
            "runtime_elu" => ::runtime::runtime_elu as *const () as usize,
            "runtime_equal" => ::runtime::runtime_equal as *const () as usize,
            "runtime_expand" => ::runtime::runtime_expand as *const () as usize,
            "runtime_gelu" => ::runtime::runtime_gelu as *const () as usize,
            "runtime_log" => ::runtime::runtime_log as *const () as usize,
            "runtime_lower" => ::runtime::runtime_lower as *const () as usize,
            "runtime_lower_equal" => ::runtime::runtime_lower_equal as *const () as usize,
            "runtime_max_pair" => ::runtime::runtime_max_pair as *const () as usize,
            "runtime_neg" => ::runtime::runtime_neg as *const () as usize,
            "runtime_permute" => ::runtime::runtime_permute as *const () as usize,
            "runtime_recip" => ::runtime::runtime_recip as *const () as usize,
            "runtime_relu" => ::runtime::runtime_relu as *const () as usize,
            "runtime_reshape" => ::runtime::runtime_reshape as *const () as usize,
            "runtime_select" => ::runtime::runtime_select as *const () as usize,
            "runtime_sigmoid" => ::runtime::runtime_sigmoid as *const () as usize,
            "runtime_sin" => ::runtime::runtime_sin as *const () as usize,
            "runtime_slice" => ::runtime::runtime_slice as *const () as usize,
            "runtime_split" => ::runtime::runtime_split as *const () as usize,
            "runtime_split_next" => ::runtime::runtime_split_next as *const () as usize,
            "runtime_once" => ::runtime::runtime_once as *const () as usize,
            "runtime_sqrt" => ::runtime::runtime_sqrt as *const () as usize,
            "runtime_squeeze_dims" => ::runtime::runtime_squeeze_dims as *const () as usize,
            "runtime_sub" => ::runtime::runtime_sub as *const () as usize,
            "runtime_tanh" => ::runtime::runtime_tanh as *const () as usize,
            "runtime_unsqueeze_dims" => ::runtime::runtime_unsqueeze_dims as *const () as usize,
            "runtime_argmin" => ::runtime::runtime_argmin as *const () as usize,
            "runtime_gather_block_quantized" => {
                ::runtime::runtime_gather_block_quantized as *const () as usize
            }
            "runtime_matmul_nbits" => ::runtime::runtime_matmul_nbits as *const () as usize,
            "runtime_mean_dim" => ::runtime::runtime_mean_dim as *const () as usize,
            "runtime_softmax" => ::runtime::runtime_softmax as *const () as usize,
            "runtime_sum_dim" => ::runtime::runtime_sum_dim as *const () as usize,
            "onnxtore_host_pick_code" => host_of_the_test::pick_code as *const () as usize,
            "onnxtore_host_double" => host_of_the_test::double as *const () as usize,
            "onnxtore_host_note" => host_of_the_test::note as *const () as usize,
            "onnxtore_host_two" => host_of_the_test::two as *const () as usize,
            other => panic!("the module declares {other}"),
        };
        engine.add_global_mapping(&function, address);
    }
    let address = engine.get_function_address("onnxtore_m_run").unwrap();
    // SAFETY: the public function of a compiled module is a `Run`.
    let run = unsafe { std::mem::transmute::<usize, Run>(address) };
    // SAFETY: the caller passes what the function takes, and counts its results.
    unsafe { ::runtime::model::call(rt, run, inputs, outputs) }
}

#[test]
fn compiled_code_writes_slices() {
    let text = r#"module {
  func.func @main_graph(%arg0: tensor<1x4xi64>, %arg1: tensor<1x1xi64>, %arg2: tensor<2xi64>) -> (tensor<1x4xi64>) {
    %0 = "runtime.update_slice"(%arg0, %arg1, %arg2) : (tensor<1x4xi64>, tensor<1x1xi64>, tensor<2xi64>) -> tensor<1x4xi64>
    "func.return"(%0) : (tensor<1x4xi64>) -> ()
  }
}
"#;
    let input = Tensor::from_i64(&[1, 4], &[1, 2, 3, 4]);
    let update = Tensor::from_i64(&[1, 1], &[9]);
    let starts = Tensor::from_i64(&[2], &[0, 2]);
    let results = run_in_process(text, &[&input, &update, &starts], 1);
    assert_eq!(results[0].to_i64().unwrap(), [1, 2, 9, 4]);
    // The input is copied, not written into, and released.
    assert_eq!(input.to_i64().unwrap(), [1, 2, 3, 4]);
    assert_eq!(Arc::strong_count(&input), 1);
    assert_eq!(Arc::strong_count(&results[0]), 1);
}

#[test]
fn compiled_code_splits_products_without_changing_them() {
    // A single row, then many rows, by the same weights.
    let module = |grain: &str| {
        format!(
            r#"module {{
  func.func @main_graph(%x: tensor<?x100xf32>, %y: tensor<?x100xf32>, %w: tensor<100x300xf32>) -> (tensor<?x300xf32>, tensor<?x300xf32>) {{
    %0 = "runtime.matmul"(%x, %w){grain} : (tensor<?x100xf32>, tensor<100x300xf32>) -> tensor<?x300xf32>
    %1 = "runtime.matmul"(%y, %w){grain} : (tensor<?x100xf32>, tensor<100x300xf32>) -> tensor<?x300xf32>
    "func.return"(%0, %1) : (tensor<?x300xf32>, tensor<?x300xf32>) -> ()
  }}
}}
"#
        )
    };
    let split = module(" {runtime.grain = 1000 : i64}");
    let text = lower_text(&split).unwrap();
    verify(&text);
    // Said before each product, not once for both.
    let said = "call void @runtime_split_next(ptr %rt, i64 1000)\n";
    assert_eq!(text.matches(said).count(), 2, "{text}");
    let values = |dims: &[i64]| {
        let count = dims.iter().product::<i64>();
        let values: Vec<f32> = (0..count).map(|i| (i as f32 * 0.7).sin()).collect();
        Tensor::from_f32(dims, &values)
    };
    let inputs = [values(&[1, 100]), values(&[70, 100]), values(&[100, 300])];
    let inputs: Vec<&Value> = inputs.iter().collect();
    let bits = |results: Vec<Value>| -> Vec<Vec<u32>> {
        let bits = |r: &Value| r.to_f32().unwrap().iter().map(|v| v.to_bits()).collect();
        results.iter().map(bits).collect()
    };
    let whole = bits(run_in_process(&module(""), &inputs, 2));
    assert_eq!(bits(run_in_process(&split, &inputs, 2)), whole);
    // Only what the runtime can split may be marked.
    let sum = split.replace("\"runtime.matmul\"(%y, %w)", "\"runtime.add\"(%y, %y)");
    let error = format!("{:#}", lower_text(&sum).unwrap_err());
    assert!(error.contains("runtime.add cannot be split"), "{error}");
}

#[test]
fn compiled_code_computes_once_what_it_is_let_keep() {
    use std::cell::Cell;
    use std::rc::Rc;

    use ::runtime::progress;
    use safetensors::tensor::TensorView;

    let file = format!("compiled-once-{}.safetensors", std::process::id());
    let path = std::env::temp_dir().join(&file);
    let weights: Vec<u8> = (0..100 * 100)
        .flat_map(|i| (i as f32 * 0.7).sin().to_le_bytes())
        .collect();
    let view = TensorView::new(safetensors::Dtype::F32, vec![100, 100], &weights).unwrap();
    safetensors::serialize_to_file([("w", view)], None, &path).unwrap();
    // Prepared from the weights, and used by each of two calls.
    let module = |kept: &str| {
        format!(
            r#"module attributes {{runtime.weights = "{file}"}} {{
  func.func private @prepare() -> (tensor<100x100xf32>) {{
    %w = "runtime.weight"() {{name = "w"}} : () -> tensor<100x100xf32>
    %s = "runtime.mul"(%w, %w) : (tensor<100x100xf32>, tensor<100x100xf32>) -> tensor<100x100xf32>
    "func.return"(%s) : (tensor<100x100xf32>) -> ()
  }}
  func.func private @apply(%x: tensor<1x100xf32>) -> (tensor<1x100xf32>) {{
    %s = "func.call"() {{callee = @prepare{kept}}} : () -> tensor<100x100xf32>
    %y = "runtime.matmul"(%x, %s) : (tensor<1x100xf32>, tensor<100x100xf32>) -> tensor<1x100xf32>
    "func.return"(%y) : (tensor<1x100xf32>) -> ()
  }}
  func.func @main_graph(%x: tensor<1x100xf32>) -> (tensor<1x100xf32>) {{
    %a = "func.call"(%x) {{callee = @apply}} : (tensor<1x100xf32>) -> tensor<1x100xf32>
    %b = "func.call"(%a) {{callee = @apply}} : (tensor<1x100xf32>) -> tensor<1x100xf32>
    "func.return"(%b) : (tensor<1x100xf32>) -> ()
  }}
}}
"#
        )
    };
    let input = Tensor::from_f32(&[1, 100], &[0.25; 100]);
    let run = |text: &str| {
        let mut rt = ::runtime::Runtime::default();
        rt.load_weights(&path).unwrap();
        let counted = Rc::new(Cell::new(0));
        let count = counted.clone();
        progress::on_operation(Some(Box::new(move || count.set(count.get() + 1))));
        let results = run_with(&mut rt, text, &[&input], 1);
        progress::on_operation(None);
        let bits: Vec<u32> = results[0]
            .to_f32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        (bits, counted.get())
    };
    let (kept, whole) = (module(", runtime.once"), module(""));
    let text = lower_text(&kept).unwrap();
    verify(&text);
    assert!(
        text.contains("call void @runtime_once(ptr %rt, ptr @fn.prepare, "),
        "{text}"
    );
    let (found, operations) = run(&kept);
    let (expected, all) = run(&whole);
    assert_eq!(found, expected);
    // The two products, without the preparing, which is not counted.
    assert_eq!((operations, all), (2, 4));
    fs::remove_file(path).unwrap();
}

/// Compiled code calling into Rust, run in this process.
#[test]
fn compiled_code_calls_into_the_host() {
    let input = Tensor::from_f32(&[2], &[3.0, 4.0]);
    let results = run_in_process(HOSTED, &[&input], 1);
    assert_eq!(results[0].to_f32().unwrap(), [7.0, 9.0]);
    let noted = host_of_the_test::NOTED.take();
    let told: Vec<Vec<f32>> = noted.iter().map(|v| v.to_f32().unwrap()).collect();
    assert_eq!(told, [[6.0, 8.0], [7.0, 9.0]]);
    // Compiled code released all it was given and made: what is left are the
    // references of this test.
    assert_eq!(Arc::strong_count(&input), 1);
    assert_eq!(Arc::strong_count(&noted[0]), 1);
    assert!(Arc::ptr_eq(&noted[1], &results[0]));
    assert_eq!(Arc::strong_count(&results[0]), 2);
    for given in host_of_the_test::GIVEN.take() {
        assert_eq!(Arc::strong_count(&given), 1);
    }
}

fn lower_text(text: &str) -> Result<String> {
    lower_for(text, false)
}

fn lower_for(text: &str, gpu: bool) -> Result<String> {
    let lifetimes = Lifetimes::read(text.as_bytes())?;
    let mut out = Vec::new();
    emit(text.as_bytes(), &lifetimes, "m", gpu, &mut out)?;
    Ok(String::from_utf8(out)?)
}

/// That LLVM accepts `text`.
fn verify(text: &str) {
    let context = inkwell::context::Context::create();
    let buffer =
        inkwell::memory_buffer::MemoryBuffer::create_from_memory_range_copy(text.as_bytes(), "m");
    let parsed = context.create_module_from_ir(buffer);
    let parsed = parsed.unwrap_or_else(|e| panic!("{e}\n{text}"));
    parsed.verify().unwrap_or_else(|e| panic!("{e}\n{text}"));
}

/// Functions marked for the GPU: two of one product, one with a second
/// operation, and an unmarked one.
const GPU: &str = r#"module {
  func.func private @wgpu_0(%arg0: tensor<?x2xf32>, %arg1: tensor<2x3xf32>) -> (tensor<?x3xf32>) attributes {runtime.target = "wgpu"} {
    %0 = "runtime.matmul"(%arg0, %arg1) : (tensor<?x2xf32>, tensor<2x3xf32>) -> tensor<?x3xf32>
    "func.return"(%0) : (tensor<?x3xf32>) -> ()
  }
  func.func private @wgpu_1(%arg0: tensor<4x2xf32>, %arg1: tensor<2x5xf32>) -> (tensor<4x5xf32>) attributes {runtime.target = "wgpu"} {
    %0 = "runtime.matmul"(%arg0, %arg1) : (tensor<4x2xf32>, tensor<2x5xf32>) -> tensor<4x5xf32>
    "func.return"(%0) : (tensor<4x5xf32>) -> ()
  }
  func.func private @wgpu_2(%arg0: tensor<4x2xf32>, %arg1: tensor<2x5xf32>) -> (tensor<4x5xf32>) attributes {runtime.target = "wgpu"} {
    %0 = "runtime.matmul"(%arg0, %arg1) : (tensor<4x2xf32>, tensor<2x5xf32>) -> tensor<4x5xf32>
    %1 = "runtime.relu"(%0) : (tensor<4x5xf32>) -> tensor<4x5xf32>
    "func.return"(%1) : (tensor<4x5xf32>) -> ()
  }
  func.func private @plain(%arg0: tensor<4x2xf32>, %arg1: tensor<2x5xf32>) -> (tensor<4x5xf32>) {
    %0 = "runtime.matmul"(%arg0, %arg1) : (tensor<4x2xf32>, tensor<2x5xf32>) -> tensor<4x5xf32>
    "func.return"(%0) : (tensor<4x5xf32>) -> ()
  }
  func.func @main_graph(%arg0: tensor<4x2xf32>, %arg1: tensor<2x5xf32>) -> (tensor<4x5xf32>) {
    %0 = "func.call"(%arg0, %arg1) {callee = @wgpu_1} : (tensor<4x2xf32>, tensor<2x5xf32>) -> tensor<4x5xf32>
    "func.return"(%0) : (tensor<4x5xf32>) -> ()
  }
}
"#;

/// The text of the function `@fn.<name>`.
fn definition<'a>(text: &'a str, name: &str) -> &'a str {
    let start = text.find(&format!("@fn.{name}(ptr")).unwrap();
    let length = text[start..].find("\n}\n").unwrap();
    &text[start..start + length]
}

#[test]
fn offers_the_marked_functions_to_the_gpu() {
    let text = lower_for(GPU, true).unwrap();
    verify(&text);
    let lines: Vec<&str> = definition(&text, "wgpu_0")
        .lines()
        .skip(1)
        .map(str::trim)
        .collect();
    let expected = [
        "entry:",
        "%gpu.ran = call i32 @runtime_wgpu_run(ptr %rt, ptr @data1, i64 1, ptr @data2, i64 11, ptr %inputs, i64 2, ptr %outputs, i64 1)",
        "%gpu.declined = icmp eq i32 %gpu.ran, 0",
        "br i1 %gpu.declined, label %gpu.cpu, label %gpu.done",
        "gpu.done:",
        "ret void",
        "gpu.cpu:",
    ];
    assert_eq!(lines[..expected.len()], expected, "{text}");
    // The work as the CPU does it follows.
    assert!(
        lines[expected.len()..]
            .iter()
            .any(|l| l.contains("@runtime_matmul(")),
        "{text}"
    );
    // Two shaders and a program of two dispatches, in one call.
    assert!(
        definition(&text, "wgpu_2")
            .contains("@runtime_wgpu_run(ptr %rt, ptr @data6, i64 2, ptr @data7, i64 18,"),
        "{text}"
    );
    assert!(!definition(&text, "plain").contains("gpu."), "{text}");
    // Each shader is written once.
    assert_eq!(text.matches("@workgroup_size(8, 8)").count(), 1);
    assert!(text.contains("@data3 = private constant [1 x ptr] [ptr @data0]"));
    assert!(
        text.contains("declare i32 @runtime_wgpu_run(ptr, ptr, i64, ptr, i64, ptr, i64, ptr, i64)")
    );
}

#[test]
fn stays_on_the_cpu_unless_asked() {
    let text = lower_for(GPU, false).unwrap();
    verify(&text);
    assert!(
        !text.contains("gpu.") && !text.contains("wgpu_run"),
        "{text}"
    );
}

#[test]
fn fails_on_a_marked_function_the_gpu_cannot_run() {
    for (broken, reason) in [
        // An operation without a shader, and an argument returned as it is.
        (
            GPU.replace("runtime.relu", "runtime.log"),
            "no shader computes runtime.log",
        ),
        (
            GPU.replacen(
                "\"func.return\"(%0) : (tensor<?x3xf32>)",
                "\"func.return\"(%arg0) : (tensor<?x3xf32>)",
                1,
            ),
            "returned without being computed",
        ),
    ] {
        let error = format!("{:#}", lower_for(&broken, true).unwrap_err());
        assert!(
            error.contains("is marked for the GPU") && error.contains(reason),
            "{reason}: {error}"
        );
        // The CPU runs it all the same.
        verify(&lower_text(&broken).unwrap());
    }
}

#[test]
fn calls_the_runtime_and_releases_after_the_last_use() {
    let text = lower_text(MODULE).unwrap();
    // `A"`, NUL and a backslash: only the first is written as itself.
    assert!(text.contains(r#"@data1 = private constant [4 x i8] c"A\22\00\5C", align 16"#));
    let body: Vec<&str> = text
        .lines()
        .filter(|l| l.contains("call ") || l.contains("store ptr %"))
        .map(str::trim)
        .collect();
    let expected = [
        "%v0 = call ptr @runtime_constant(ptr %rt, i32 1, i64 1, ptr @data0, ptr @data1, i64 4)",
        "%v1 = call ptr @runtime_mul(ptr %rt, ptr %v0, ptr %v0)",
        // Used twice by one operation, released once.
        "call void @runtime_release(ptr %rt, ptr %v0)",
        // The input is borrowed and the omitted operand is null.
        "%v2 = call ptr @runtime_clamp(ptr %rt, ptr %arg0, ptr %v1, ptr null)",
        "call void @runtime_release(ptr %rt, ptr %v1)",
        "call void @runtime_split(ptr %rt, ptr %v2, ptr null, i64 0, ptr %v3.results, i64 2)",
        "call void @runtime_release(ptr %rt, ptr %v2)",
        // Never read.
        "call void @runtime_release(ptr %rt, ptr %v4)",
        "store ptr %v3, ptr %v5.inputs.0",
        "store ptr %v3, ptr %v5.inputs.1",
        "%v5 = call ptr @runtime_cat(ptr %rt, ptr %v5.inputs, i64 2, i64 0)",
        "call void @runtime_release(ptr %rt, ptr %v3)",
        "store ptr %v5, ptr %out0.addr",
        "%out1 = call ptr @runtime_retain(ptr %rt, ptr %v5)",
        "store ptr %out1, ptr %out1.addr",
        "%out2 = call ptr @runtime_retain(ptr %rt, ptr %arg0)",
        "store ptr %out2, ptr %out2.addr",
    ];
    assert_eq!(body, expected, "{text}");
    assert!(text.contains("define void @onnxtore_m_run(ptr %rt, ptr %inputs, ptr %outputs)"));
    assert!(text.contains("declare void @runtime_split(ptr, ptr, ptr, i64, ptr, i64)"));
}

#[test]
fn fetches_weights_by_name() {
    let module = r#"module attributes {runtime.weights = "m.safetensors"} {
  func.func @main_graph() -> (tensor<2048xf32>) {
    %0 = "runtime.weight"() {name = "a\22b"} : () -> tensor<2048xf32>
    "func.return"(%0) : (tensor<2048xf32>) -> ()
  }
}
"#;
    let text = lower_text(module).unwrap();
    for line in [
        r#"@data0 = private constant [14 x i8] c"m.safetensors\00""#,
        r#"@data1 = private constant [4 x i8] c"a\22b\00""#,
        "%v0 = call ptr @runtime_weight(ptr %rt, ptr @data0, ptr @data1)",
        "declare ptr @runtime_weight(ptr, ptr, ptr)",
    ] {
        assert!(text.contains(line), "missing {line}\nin:\n{text}");
    }
    let unnamed = module.replace(r#"attributes {runtime.weights = "m.safetensors"} "#, "");
    assert!(lower_text(&unnamed).is_err());
}

#[test]
fn describes_the_model() {
    let text = lower_text(MODULE).unwrap();
    // `\09` is a tab and `\0A` a newline.
    let expected = concat!(
        r"input\09f32\092\09x\0A",
        r"output\09f32\092\09y\0A",
        r"output\09f32\092\09output1\0A",
        r"output\09f32\092\09output2\0A",
        r"operations\094\0A\00",
    );
    assert!(text.contains("@onnxtore_m_info = constant ["), "{text}");
    assert!(text.contains(expected), "{text}");
}

/// Two private functions, one calling the other, with omitted values passing
/// through.
const CALLS: &str = r#"module attributes {runtime.weights = "m.safetensors"} {
  func.func private @pair(%arg0: tensor<2xf32>, %arg1: none) -> (tensor<2xf32>, none, tensor<2xf32>) {
    %0 = "runtime.clamp"(%arg0, %arg1, %arg1) : (tensor<2xf32>, none, none) -> tensor<2xf32>
    "func.return"(%0, %arg1, %arg0) : (tensor<2xf32>, none, tensor<2xf32>) -> ()
  }
  func.func private @outer(%arg0: tensor<2xf32>) -> (tensor<2xf32>) attributes {runtime.target = "wgpu"} {
    %none = "runtime.none"() : () -> none
    %0, %1, %2 = "func.call"(%arg0, %none) {callee = @pair} : (tensor<2xf32>, none) -> (tensor<2xf32>, none, tensor<2xf32>)
    %3 = "runtime.add"(%0, %2) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%3) : (tensor<2xf32>) -> ()
  }
  func.func @main_graph(%arg0: tensor<2xf32> {runtime.name = "x"}) -> (tensor<2xf32> {runtime.name = "y"}) {
    %0 = "func.call"(%arg0) {callee = @outer} : (tensor<2xf32>) -> tensor<2xf32>
    %1 = "func.call"(%0) {callee = @outer} : (tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%1) : (tensor<2xf32>) -> ()
  }
}
"#;

#[test]
fn calls_private_functions() {
    let text = lower_text(CALLS).unwrap();
    let body: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("define ") || l.contains("call ") || l.starts_with("store "))
        .collect();
    let expected = [
        "define internal void @fn.pair(ptr %rt, ptr %inputs, ptr %outputs) {",
        "%v0 = call ptr @runtime_clamp(ptr %rt, ptr %arg0, ptr null, ptr null)",
        "store ptr %v0, ptr %out0.addr",
        // Nothing to retain.
        "store ptr null, ptr %out1.addr",
        // The argument is borrowed, and the caller gets a reference of its own.
        "%out2 = call ptr @runtime_retain(ptr %rt, ptr %arg0)",
        "store ptr %out2, ptr %out2.addr",
        "define internal void @fn.outer(ptr %rt, ptr %inputs, ptr %outputs) {",
        "store ptr %arg0, ptr %v0.inputs.0",
        "store ptr null, ptr %v0.inputs.1",
        "call void @fn.pair(ptr %rt, ptr %v0.inputs, ptr %v0.results)",
        "%v3 = call ptr @runtime_add(ptr %rt, ptr %v0, ptr %v2)",
        "call void @runtime_release(ptr %rt, ptr %v0)",
        "call void @runtime_release(ptr %rt, ptr %v2)",
        "store ptr %v3, ptr %out0.addr",
        "define void @onnxtore_m_run(ptr %rt, ptr %inputs, ptr %outputs) {",
        "store ptr %arg0, ptr %v0.inputs.0",
        "call void @fn.outer(ptr %rt, ptr %v0.inputs, ptr %v0.results)",
        "store ptr %v0, ptr %v1.inputs.0",
        "call void @fn.outer(ptr %rt, ptr %v1.inputs, ptr %v1.results)",
        // What a call returned is the caller's to release.
        "call void @runtime_release(ptr %rt, ptr %v0)",
        "store ptr %v1, ptr %out0.addr",
    ];
    assert_eq!(body, expected, "{text}");
    // Only the public function is described, and `operations` counts what runs:
    // one in `pair`, two in `outer`, which is called twice.
    let info = concat!(
        r"weights\09m.safetensors\0A",
        r"input\09f32\092\09x\0A",
        r"output\09f32\092\09y\0A",
        r"operations\094\0A\00",
    );
    assert!(text.contains(info), "{text}");
}

#[test]
fn writes_valid_llvm_ir() {
    for module in [MODULE, CALLS] {
        // Through the syntax tree, as after a pass.
        let module = mlir::ast::Module::parse(module).unwrap().to_string();
        verify(&lower_text(&module).unwrap());
    }
}

#[test]
fn rejects_bad_calls() {
    let unknown = "is not a private function defined earlier";
    for (broken, reason) in [
        (CALLS.replace("= @pair", "= @missing"), unknown),
        // Itself, and the public function.
        (CALLS.replace("= @pair", "= @outer"), unknown),
        (CALLS.replacen("= @outer", "= @main_graph", 1), unknown),
        (CALLS.replace(" {callee = @pair}", ""), "missing attribute"),
        (
            CALLS.replacen(
                "{callee = @outer} : (tensor<2xf32>)",
                "{callee = @outer} : (tensor<?xf32>)",
                1,
            ),
            "the types differ",
        ),
        (CALLS.replace("@outer", "@pair"), "is defined twice"),
        (
            CALLS.replace("@pair", "@pa-ir"),
            "not a usable function name",
        ),
        (
            CALLS.replace("func.func @", "func.func private @"),
            "no public function",
        ),
        (
            CALLS.replace("private @outer", "@outer"),
            "expected the module to end",
        ),
        (
            CALLS.replace("-> (tensor<2xf32>) attributes", "-> () attributes"),
            "returns nothing",
        ),
        (
            CALLS.replace("\"func.return\"(%3)", "\"func.return\"(%3, %3)"),
            "operand and type counts differ",
        ),
        (
            CALLS.strip_suffix("}\n").unwrap().to_string(),
            "the module ends early",
        ),
        (format!("{CALLS}more\n"), "unexpected text after the module"),
    ] {
        let error = format!("{:#}", lower_text(&broken).unwrap_err());
        assert!(error.contains(reason), "{reason}: {error}\n{broken}");
    }
}

#[test]
fn writes_literals() {
    assert_eq!(float("1.0e0 : f32").unwrap(), "0x3FF0000000000000");
    assert_eq!(float("0xFF800000 : f32").unwrap(), "0xFFF0000000000000");
    let bytes = |text| {
        let mut out = Vec::new();
        Dense::parse(text).unwrap().write(&mut out).unwrap();
        String::from_utf8(out).unwrap()
    };
    assert_eq!(
        bytes("dense<[[true], [false]]> : tensor<2x1xi1>"),
        r#"[2 x i8] c"\01\00""#
    );
    assert_eq!(bytes("dense<> : tensor<0xi64>"), "[0 x i8] zeroinitializer");
    let short = Dense::parse("dense<\"0x00\"> : tensor<2xf32>").unwrap();
    assert!(short.write(&mut Vec::new()).is_err());
}

#[test]
fn rejects_bad_modules() {
    for broken in [
        MODULE.replace("runtime.mul", "runtime.mystery"),
        MODULE.replace("(%0, %0)", "(%0, %9)"),
        MODULE.replace("func.return", "runtime.relu"),
    ] {
        assert!(lower_text(&broken).is_err(), "{broken}");
    }
}

#[test]
fn writes_beside_the_input() {
    let directory = std::env::temp_dir().join(format!("onnxtore-llvm-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let input = directory.join("my.model.runtime.mlir");
    fs::write(&input, MODULE).unwrap();
    lower(&input, false, &|_| ()).unwrap();
    let text = fs::read_to_string(directory.join("my.model.ll")).unwrap();
    assert!(text.contains("@onnxtore_my_model_run("));
    // The optimized module makes the same file.
    assert_eq!(
        output_path(&directory.join("my.model.runtime.opt.mlir")),
        output_path(&input)
    );
    fs::remove_dir_all(directory).unwrap();
}
