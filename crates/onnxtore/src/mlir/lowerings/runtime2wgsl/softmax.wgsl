// The softmax of each line of elements along one axis: the exponential of each
// element less the largest of its line, over the sum of these. Taking away the
// largest keeps every exponential from overflowing.
//
// An invocation computes a line.

struct Shape {
    lines: u32,
    // The elements of a line, and how far apart they are.
    length: u32,
    stride: u32,
}

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> computed: array<f32>;
@group(0) @binding(2) var<uniform> shape: Shape;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    // The last workgroup reaches past the end.
    if id.x >= shape.lines {
        return;
    }
    // Lines whose first elements are neighbours share a block of `length` times
    // `stride` elements.
    let first = id.x / shape.stride * shape.stride * shape.length + id.x % shape.stride;
    let end = first + shape.length * shape.stride;
    var largest = a[first];
    for (var at = first + shape.stride; at < end; at += shape.stride) {
        largest = max(largest, a[at]);
    }
    var total = 0.0;
    for (var at = first; at < end; at += shape.stride) {
        let raised = exp(a[at] - largest);
        computed[at] = raised;
        total += raised;
    }
    for (var at = first; at < end; at += shape.stride) {
        computed[at] /= total;
    }
}
