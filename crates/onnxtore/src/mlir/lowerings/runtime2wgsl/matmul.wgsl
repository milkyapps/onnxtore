// product = a x b, all row-major: a is rows x inner (its leading dimensions
// counting as rows), b is inner x columns.
//
// An invocation computes four neighbouring columns of one row.

struct Shape {
    rows: u32,
    inner: u32,
    columns: u32,
}

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> product: array<f32>;
@group(0) @binding(3) var<uniform> shape: Shape;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let first = id.x * 4u;
    let row = id.y;
    // The last workgroups reach past the end.
    if first >= shape.columns || row >= shape.rows {
        return;
    }
    // Columns past the end repeat the last one, and are not written.
    let column = min(vec4<u32>(first) + vec4<u32>(0u, 1u, 2u, 3u), vec4<u32>(shape.columns - 1u));
    var sum = vec4<f32>(0.0);
    for (var k = 0u; k < shape.inner; k++) {
        let at = vec4<u32>(k * shape.columns) + column;
        sum += a[row * shape.inner + k] * vec4<f32>(b[at.x], b[at.y], b[at.z], b[at.w]);
    }
    for (var j = 0u; j < 4u && first + j < shape.columns; j++) {
        product[row * shape.columns + first + j] = sum[j];
    }
}
