// Verify the original FEFF equations for one f-shell absorber (16 RHS).
// A workgroup handles one atom row at one energy. The block offsets index pairs of
// consecutive complex values, including a real zero block for the cutoff.
@group(0) @binding(0) var<storage, read> starts: array<u32>;
@group(0) @binding(1) var<storage, read> blocks: array<vec4f>;
@group(0) @binding(2) var<storage, read> weights: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> result: array<vec4f>;

fn combine(re: vec4f, im: vec4f) -> vec4f {
    return re + vec4f(-im.y, im.x, -im.w, im.z);
}

@compute @workgroup_size(8, 4)
fn dot_rows(@builtin(workgroup_id) tile: vec3u,
            @builtin(local_invocation_id) local: vec3u,
            @builtin(num_workgroups) count: vec3u) {
    let atoms = count.x;
    let n = 16u * atoms;
    let dictionary = tile.y * (arrayLength(&blocks) / count.y);
    let base = tile.y * 16u * n;
    // Keep real and imaginary sums separate, as in the CPU SGEMM.
    // Each invocation accumulates two rows and four columns.
    var r0 = vec4f(0.);
    var i0 = vec4f(0.);
    var r1 = vec4f(0.);
    var i1 = vec4f(0.);
    var r2 = vec4f(0.);
    var i2 = vec4f(0.);
    var r3 = vec4f(0.);
    var i3 = vec4f(0.);
    for (var t = 0u; t < atoms; t++) {
        let offset = dictionary + starts[t * atoms + tile.x];
        for (var k = 0u; k < 16u; k++) {
            let a = blocks[offset + 8u * k + local.x];
            let q = base + local.y * n + 16u * t + k;
            let b0 = weights[q];
            r0 = fma(a, b0.xxxx, r0);
            i0 = fma(a, b0.yyyy, i0);
            let b1 = weights[q + 4u * n];
            r1 = fma(a, b1.xxxx, r1);
            i1 = fma(a, b1.yyyy, i1);
            let b2 = weights[q + 8u * n];
            r2 = fma(a, b2.xxxx, r2);
            i2 = fma(a, b2.yyyy, i2);
            let b3 = weights[q + 12u * n];
            r3 = fma(a, b3.xxxx, r3);
            i3 = fma(a, b3.yyyy, i3);
        }
    }
    let dst = base / 2u + (local.y * atoms + tile.x) * 8u + local.x;
    result[dst] = combine(r0, i0);
    result[dst + 2u * n] = combine(r1, i1);
    result[dst + 4u * n] = combine(r2, i2);
    result[dst + 6u * n] = combine(r3, i3);
}
