// One workgroup per d-shell atom and energy. Each invocation handles one row
// and three of the nine RHS columns. Keep the four real SGEMM sums
// separate, in the original atom and magnetic order.
@group(0) @binding(0) var<storage, read> starts: array<u32>;
@group(0) @binding(1) var<storage, read> blocks: array<vec2f>;
@group(0) @binding(2) var<storage, read> weights: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> result: array<vec2f>;

// xy and zw are the independent real and imaginary products.
// Three consecutive k values amortize indexing without reordering sums.
fn step3(acc: vec4f, a: vec2f, b: vec2f, c: vec2f, q: u32) -> vec4f {
    let x = fma(a.xyxy, weights[q].xxyy, acc);
    let y = fma(b.xyxy, weights[q + 1u].xxyy, x);
    return fma(c.xyxy, weights[q + 2u].xxyy, y);
}

fn combine(x: vec4f) -> vec2f {
    return x.xy + vec2f(-x.w, x.z);
}

@compute @workgroup_size(9, 3)
fn dot_rows(@builtin(workgroup_id) tile: vec3u,
            @builtin(local_invocation_id) local: vec3u,
            @builtin(num_workgroups) count: vec3u) {
    let atoms = count.x;
    let n = 9u * atoms;
    let dictionary = tile.y * (arrayLength(&blocks) / count.y);
    let base = tile.y * 9u * n;
    var r0 = vec4f(0.);
    var r1 = vec4f(0.);
    var r2 = vec4f(0.);
    for (var t = 0u; t < atoms; t++) {
        let offset = dictionary + starts[t * atoms + tile.x];
        for (var k = 0u; k < 9u; k += 3u) {
            let q = base + local.y * n + 9u * t + k;
            let row = offset + 9u * k + local.x;
            let a = blocks[row];
            let b = blocks[row + 9u];
            let c = blocks[row + 18u];
            r0 = step3(r0, a, b, c, q);
            r1 = step3(r1, a, b, c, q + 3u * n);
            r2 = step3(r2, a, b, c, q + 6u * n);
        }
    }
    let dst = base + (local.y * atoms + tile.x) * 9u + local.x;
    result[dst] = combine(r0);
    result[dst + 3u * n] = combine(r1);
    result[dst + 6u * n] = combine(r2);
}
