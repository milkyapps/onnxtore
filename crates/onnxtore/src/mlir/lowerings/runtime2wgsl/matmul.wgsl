// product = a x b, matrix by matrix over a number of batches, all row-major: a
// is batches x rows x inner and b batches x inner x columns. Either may be one
// matrix shared by all batches, with a step of zero.
//
// An invocation computes four neighbouring columns of one row, taking sixteen
// terms of the sum in each step of its loop. A thread mostly waits for memory,
// and there are rarely enough rows and columns to keep a GPU busy with other
// threads meanwhile: the loads of a step wait together. One term at a time was
// several times slower.

struct Shape {
    rows: u32,
    inner: u32,
    columns: u32,
    // Elements from one batch to the next.
    a_step: u32,
    b_step: u32,
}

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> product: array<f32>;
@group(0) @binding(3) var<uniform> shape: Shape;

// One term for each of four columns: the element of a at `left` times those of
// the row of b starting at `right`.
fn term(left: u32, right: u32, column: vec4<u32>) -> vec4<f32> {
    let at = vec4<u32>(right) + column;
    return a[left] * vec4<f32>(b[at.x], b[at.y], b[at.z], b[at.w]);
}

// Four consecutive terms.
fn four(left: u32, right: u32, column: vec4<u32>) -> vec4<f32> {
    let next = shape.columns;
    return (term(left, right, column) + term(left + 1u, right + next, column))
        + (term(left + 2u, right + 2u * next, column) + term(left + 3u, right + 3u * next, column));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let first = id.x * 4u;
    let row = id.y;
    let batch = id.z;
    // The last workgroups reach past the end.
    if first >= shape.columns || row >= shape.rows {
        return;
    }
    // Columns past the end repeat the last one, and are not written.
    let column = min(vec4<u32>(first) + vec4<u32>(0u, 1u, 2u, 3u), vec4<u32>(shape.columns - 1u));
    // Where the row of a and the next row of b to read start.
    var left = batch * shape.a_step + row * shape.inner;
    var right = batch * shape.b_step;
    let end = left + shape.inner;
    var sum = vec4<f32>(0.0);
    for (; left + 16u <= end; left += 16u) {
        let next = 4u * shape.columns;
        sum += (four(left, right, column) + four(left + 4u, right + next, column))
            + (four(left + 8u, right + 2u * next, column) + four(left + 12u, right + 3u * next, column));
        right += 4u * next;
    }
    // What is left of an inner size that sixteen does not divide.
    for (; left < end; left++) {
        sum += term(left, right, column);
        right += shape.columns;
    }
    let out_row = (batch * shape.rows + row) * shape.columns;
    for (var j = 0u; j < 4u && first + j < shape.columns; j++) {
        product[out_row + first + j] = sum[j];
    }
}
