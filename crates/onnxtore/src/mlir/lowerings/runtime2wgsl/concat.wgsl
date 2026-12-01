// Two operands one after the other along an axis: the result takes the elements
// of each that come before the other's next, in turn. The elements are moved as
// words, whatever they hold.

struct Shape {
    count: u32,
    first: u32,
    second: u32,
}

@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<storage, read_write> computed: array<u32>;
@group(0) @binding(3) var<uniform> shape: Shape;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    // The last workgroup reaches past the end.
    if id.x >= shape.count {
        return;
    }
    let both = shape.first + shape.second;
    let turn = id.x / both;
    let within = id.x % both;
    if within < shape.first {
        computed[id.x] = a[turn * shape.first + within];
    } else {
        computed[id.x] = b[turn * shape.second + within - shape.first];
    }
}
