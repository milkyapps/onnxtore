// The mean of each line of elements along one axis. An invocation computes a
// line.
//
// The runtime adds in double precision on the CPU, which shaders lack. Adding
// sixteen terms among themselves before adding them to the total keeps the
// error of long lines small, and lets their loads wait together.

struct Shape {
    lines: u32,
    // The elements of a line, and how far apart they are.
    length: u32,
    stride: u32,
}

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> computed: array<f32>;
@group(0) @binding(2) var<uniform> shape: Shape;

// Four terms from `first` on.
fn four(first: u32) -> f32 {
    let step = shape.stride;
    return (a[first] + a[first + step]) + (a[first + 2u * step] + a[first + 3u * step]);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    // The last workgroup reaches past the end.
    if id.x >= shape.lines {
        return;
    }
    // Lines whose first elements are neighbours share a block of `length` times
    // `stride` elements.
    var at = id.x / shape.stride * shape.stride * shape.length + id.x % shape.stride;
    var left = shape.length;
    var total = 0.0;
    for (; left >= 16u; left -= 16u) {
        let next = 4u * shape.stride;
        total += (four(at) + four(at + next)) + (four(at + 2u * next) + four(at + 3u * next));
        at += 4u * next;
    }
    // What is left of a length that sixteen does not divide.
    for (; left > 0u; left--) {
        total += a[at];
        at += shape.stride;
    }
    computed[id.x] = total / f32(shape.length);
}
