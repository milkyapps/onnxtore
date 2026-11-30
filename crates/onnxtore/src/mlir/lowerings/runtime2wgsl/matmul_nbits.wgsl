// MatMulNBits with 4 bit weights: product[row][column] sums, over k, the
// elements a[row][k] times the weight [column][k]. The weights of a column come
// in blocks of `8 * words` along k, and each stands for its number less the zero
// point of the block, times the scale of the block.
//
// An invocation computes four neighbouring columns of one row. The weights are
// decoded here, so they take on the GPU the memory they take in the model, and
// two words of eight are taken in each step, their loads waiting together.

struct Shape {
    rows: u32,
    k: u32,
    columns: u32,
    // The blocks along k, and the words of weights in each, an even number.
    blocks: u32,
    words: u32,
    // The bytes of zero points from one column to the next.
    zero_stride: u32,
}

// The rows of a, four elements at a time: four divides k.
@group(0) @binding(0) var<storage, read> a: array<vec4<f32>>;
// Column after column and block after block, the first weight in the low bits.
@group(0) @binding(1) var<storage, read> weights: array<u32>;
// One for each block of each column.
@group(0) @binding(2) var<storage, read> scales: array<f32>;
//=bindings

//=zero_point

// The four bits at `shift` of each word, less the zero point.
fn weight(words: vec4<u32>, shift: u32, zero: vec4<f32>) -> vec4<f32> {
    return vec4<f32>((words >> vec4<u32>(shift)) & vec4<u32>(15u)) - zero;
}

// Eight terms for each of four columns: the elements of a from the four at
// `left` on, times the word of weights of each column at `at`.
fn eight(left: u32, at: vec4<u32>, zero: vec4<f32>) -> vec4<f32> {
    let words = vec4<u32>(weights[at.x], weights[at.y], weights[at.z], weights[at.w]);
    let low = a[left];
    let high = a[left + 1u];
    return ((low.x * weight(words, 0u, zero) + low.y * weight(words, 4u, zero))
            + (low.z * weight(words, 8u, zero) + low.w * weight(words, 12u, zero)))
        + ((high.x * weight(words, 16u, zero) + high.y * weight(words, 20u, zero))
            + (high.z * weight(words, 24u, zero) + high.w * weight(words, 28u, zero)));
}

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
    // Where the next elements of the row of a and the next weights are.
    var left = row * (shape.k / 4u);
    var at = column * (shape.blocks * shape.words);
    var sum = vec4<f32>(0.0);
    for (var block = 0u; block < shape.blocks; block++) {
        let zero = zero_point(column, block);
        var part = vec4<f32>(0.0);
        for (var word = 0u; word < shape.words; word += 2u) {
            part += eight(left, at, zero) + eight(left + 2u, at + vec4<u32>(1u), zero);
            left += 4u;
            at += vec4<u32>(2u);
        }
        let own = column * shape.blocks + vec4<u32>(block);
        sum += vec4<f32>(scales[own.x], scales[own.y], scales[own.z], scales[own.w]) * part;
    }
    let out_row = row * shape.columns;
    for (var j = 0u; j < 4u && first + j < shape.columns; j++) {
        product[out_row + first + j] = sum[j];
    }
}
