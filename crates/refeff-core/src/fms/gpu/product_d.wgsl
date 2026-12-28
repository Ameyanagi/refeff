// One workgroup per d-shell atom. Each invocation handles one row
// and three of the nine RHS columns. Keep the four real SGEMM sums
// separate, in the original atom and magnetic order.
@group(0) @binding(0) var<storage, read> starts: array<u32>;
@group(0) @binding(1) var<storage, read> blocks: array<vec2f>;
@group(0) @binding(2) var<storage, read> weights: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> result: array<vec2f>;

fn combine(re: vec2f, im: vec2f) -> vec2f {
    return re + vec2f(-im.y, im.x);
}

@compute @workgroup_size(9, 3)
fn dot_rows(@builtin(workgroup_id) tile: vec3u,
            @builtin(local_invocation_id) local: vec3u,
            @builtin(num_workgroups) count: vec3u) {
    let atoms = count.x;
    let n = 9u * atoms;
    var r0 = vec2f(0.);
    var i0 = vec2f(0.);
    var r1 = vec2f(0.);
    var i1 = vec2f(0.);
    var r2 = vec2f(0.);
    var i2 = vec2f(0.);
    for (var t = 0u; t < atoms; t++) {
        let offset = starts[t * atoms + tile.x];
        for (var k = 0u; k < 9u; k++) {
            let q = local.y * n + 9u * t + k;
            let a = blocks[offset + 9u * k + local.x];
            let b0 = weights[q];
            r0 = fma(a, b0.xx, r0);
            i0 = fma(a, b0.yy, i0);
            let b1 = weights[q + 3u * n];
            r1 = fma(a, b1.xx, r1);
            i1 = fma(a, b1.yy, i1);
            let b2 = weights[q + 6u * n];
            r2 = fma(a, b2.xx, r2);
            i2 = fma(a, b2.yy, i2);
        }
    }
    let dst = (local.y * atoms + tile.x) * 9u + local.x;
    result[dst] = combine(r0, i0);
    result[dst + 3u * n] = combine(r1, i1);
    result[dst + 6u * n] = combine(r2, i2);
}
