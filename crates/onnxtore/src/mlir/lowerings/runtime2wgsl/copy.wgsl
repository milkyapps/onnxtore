// Each element of the result copied from the operand, one step along each
// dimension of the result moving a number of elements in it from the first one
// taken. The elements are moved as words, whatever they hold.

struct Shape {
    count: u32,
    rank: u32,
    first: u32,
    // From the innermost dimension out: the extents of the result, and how far
    // one step along each moves in the operand, zero where it repeats.
    extent: array<vec4<u32>, 2>,
    a: array<vec4<u32>, 2>,
    unused: array<vec4<u32>, 2>,
}

@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read_write> computed: array<u32>;
@group(0) @binding(2) var<uniform> shape: Shape;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    // The last workgroup reaches past the end.
    if id.x >= shape.count {
        return;
    }
    var rest = id.x;
    var at = shape.first;
    for (var d = 0u; d < shape.rank; d++) {
        let part = d / 4u;
        let lane = d % 4u;
        let position = rest % shape.extent[part][lane];
        rest /= shape.extent[part][lane];
        at += position * shape.a[part][lane];
    }
    computed[id.x] = a[at];
}
