// Each element of the result from the elements of the operands that numpy-style
// broadcasting puts at its position. The lines starting with `//=` are replaced
// for each operation.

struct Shape {
    count: u32,
    rank: u32,
    // From the innermost dimension out: the extents of the result, and how far
    // one step along each moves in an operand, zero where that one repeats.
    extent: array<vec4<u32>, 2>,
    a: array<vec4<u32>, 2>,
    b: array<vec4<u32>, 2>,
}

//=bindings
//=helpers
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    // The last workgroup reaches past the end.
    if id.x >= shape.count {
        return;
    }
    var rest = id.x;
    var at_a = 0u;
    var at_b = 0u;
    for (var d = 0u; d < shape.rank; d++) {
        let part = d / 4u;
        let lane = d % 4u;
        let position = rest % shape.extent[part][lane];
        rest /= shape.extent[part][lane];
        at_a += position * shape.a[part][lane];
        at_b += position * shape.b[part][lane];
    }
    //=body
}
