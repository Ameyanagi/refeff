// Column-major [A | B], one system per energy, padded to whole 16x16 panels.
// Matrix and panel offsets count complex elements.
struct Panel {
    n: u32,
    rhs: u32,
    first: u32,
    stride: u32,
}
@group(0) @binding(0) var<storage, read_write> a: array<vec2f>;
@group(0) @binding(1) var<uniform> p: Panel;
@group(0) @binding(2) var<storage, read_write> result: array<vec2f>;

fn subtract_product(x: vec2f, y: vec2f, z: vec2f) -> vec2f {
    return fma(vec2f(y.y, -y.x), z.yy, fma(-y, z.xx, x));
}
fn multiply(y: vec2f, z: vec2f) -> vec2f {
    return fma(vec2f(-y.y, y.x), z.yy, y * z.xx);
}

// Evaluate each row at a fixed register index. A strict comparison preserves
// the first eligible row on ties, including when a row swap is required.
struct Candidate {
    row: u32,
    score: f32,
}
fn consider(best: Candidate, value: vec2f, row: u32, k: u32) -> Candidate {
    let score = abs(value.x) + abs(value.y);
    if (row >= k && score > best.score) {
        return Candidate(row, score);
    }
    return best;
}

var<workgroup> pivot: u32;
var<workgroup> inverse: vec2f;
var<workgroup> factors: array<vec2f, 16>;

// Each group eliminates the diagonal 16x16 panel against 16 columns.
// The first 16 lanes carry the panel, the rest carry the target columns.
// The pivot search and operation order are identical in both paths.
@compute @workgroup_size(32)
fn normalize(@builtin(workgroup_id) group: vec3u,
             @builtin(local_invocation_index) local: u32,
             @builtin(subgroup_invocation_id) subgroup_lane: u32,
             @builtin(subgroup_size) size: u32) {
    let lane = select(local, subgroup_lane, size == 32u);
    let col = select(p.first + group.x * 16u + lane, p.first + lane, lane < 16u);
    let base = p.stride * group.y + p.first + col * p.n;
    var v: array<vec2f, 16>;
    for (var i = 0u; i < 16u; i++) {
        v[i] = a[base + i];
    }
    for (var k = 0u; k < 16u; k++) {
        var row = k;
        if (lane == k) {
            var best = Candidate(k, -1.0);
            best = consider(best, v[0], 0u, k);
            best = consider(best, v[1], 1u, k);
            best = consider(best, v[2], 2u, k);
            best = consider(best, v[3], 3u, k);
            best = consider(best, v[4], 4u, k);
            best = consider(best, v[5], 5u, k);
            best = consider(best, v[6], 6u, k);
            best = consider(best, v[7], 7u, k);
            best = consider(best, v[8], 8u, k);
            best = consider(best, v[9], 9u, k);
            best = consider(best, v[10], 10u, k);
            best = consider(best, v[11], 11u, k);
            best = consider(best, v[12], 12u, k);
            best = consider(best, v[13], 13u, k);
            best = consider(best, v[14], 14u, k);
            best = consider(best, v[15], 15u, k);
            row = best.row;
        }
        if (size == 32u) {
            let piv = subgroupShuffle(row, k);
            let d = subgroupShuffle(v[piv], k);
            let inv = vec2f(d.x, -d.y) / dot(d, d);
            let x = multiply(v[piv], inv);
            v[piv] = v[k];
            // Constant indices keep the inner update in registers on Metal.
            v[0] = subtract_product(v[0], subgroupShuffle(v[0], k), x);
            v[1] = subtract_product(v[1], subgroupShuffle(v[1], k), x);
            v[2] = subtract_product(v[2], subgroupShuffle(v[2], k), x);
            v[3] = subtract_product(v[3], subgroupShuffle(v[3], k), x);
            v[4] = subtract_product(v[4], subgroupShuffle(v[4], k), x);
            v[5] = subtract_product(v[5], subgroupShuffle(v[5], k), x);
            v[6] = subtract_product(v[6], subgroupShuffle(v[6], k), x);
            v[7] = subtract_product(v[7], subgroupShuffle(v[7], k), x);
            v[8] = subtract_product(v[8], subgroupShuffle(v[8], k), x);
            v[9] = subtract_product(v[9], subgroupShuffle(v[9], k), x);
            v[10] = subtract_product(v[10], subgroupShuffle(v[10], k), x);
            v[11] = subtract_product(v[11], subgroupShuffle(v[11], k), x);
            v[12] = subtract_product(v[12], subgroupShuffle(v[12], k), x);
            v[13] = subtract_product(v[13], subgroupShuffle(v[13], k), x);
            v[14] = subtract_product(v[14], subgroupShuffle(v[14], k), x);
            v[15] = subtract_product(v[15], subgroupShuffle(v[15], k), x);
            v[k] = x;
        } else {
            if (lane == k) {
                pivot = row;
                let d = v[row];
                inverse = vec2f(d.x, -d.y) / dot(d, d);
                for (var i = 0u; i < 16u; i++) { factors[i] = v[i]; }
                factors[row] = v[k];
            }
            workgroupBarrier();
            let x = multiply(v[pivot], inverse);
            v[pivot] = v[k];
            for (var i = 0u; i < 16u; i++) {
                v[i] = subtract_product(v[i], factors[i], x);
            }
            v[k] = x;
            workgroupBarrier();
        }
    }
    if (lane >= 16u) {
        for (var i = 0u; i < 16u; i++) { a[base + i] = v[i]; }
    }
}

// Delay updates to the interior for four panels. Between full updates,
// only the next block row and column are needed. Each tile is written
// once, but each panel's 16 products are still accumulated separately.
@compute @workgroup_size(4, 8)
fn update(@builtin(workgroup_id) group: vec3u,
          @builtin(local_invocation_id) local: vec3u) {
    let offset = p.stride * group.z;
    let end = p.first + 16u;
    let height = (p.n - end) / 16u;
    let horizontal = (end % 64u != 0u) && group.x >= height;
    let tx = select(group.x, 0u, horizontal);
    let ty = select(group.y, group.x + 1u - height, horizontal);
    let row = end + 16u * tx + local.x;
    let col = end + 16u * ty + local.y;
    let first = offset + row + col * p.n;
    let second = first + 8u * p.n;

    // One invocation owns four rows of two columns in a 16x16 tile.
    var d00 = a[first];
    var d01 = a[first + 4u];
    var d02 = a[first + 8u];
    var d03 = a[first + 12u];
    var d10 = a[second];
    var d11 = a[second + 4u];
    var d12 = a[second + 8u];
    var d13 = a[second + 12u];
    for (var panel = p.first - p.first % 64u; panel <= p.first; panel += 16u) {
        var v00 = vec2f(0.);
        var v01 = vec2f(0.);
        var v02 = vec2f(0.);
        var v03 = vec2f(0.);
        var v10 = vec2f(0.);
        var v11 = vec2f(0.);
        var v12 = vec2f(0.);
        var v13 = vec2f(0.);
        for (var k = 0u; k < 16u; k++) {
            let left = offset + row + (panel + k) * p.n;
            let right = offset + panel + k + col * p.n;
            let l0 = a[left];
            let l1 = a[left + 4u];
            let l2 = a[left + 8u];
            let l3 = a[left + 12u];
            let u0 = a[right];
            let u1 = a[right + 8u * p.n];
            v00 = subtract_product(v00, l0, u0);
            v01 = subtract_product(v01, l1, u0);
            v02 = subtract_product(v02, l2, u0);
            v03 = subtract_product(v03, l3, u0);
            v10 = subtract_product(v10, l0, u1);
            v11 = subtract_product(v11, l1, u1);
            v12 = subtract_product(v12, l2, u1);
            v13 = subtract_product(v13, l3, u1);
        }
        d00 += v00;
        d01 += v01;
        d02 += v02;
        d03 += v03;
        d10 += v10;
        d11 += v11;
        d12 += v12;
        d13 += v13;
    }
    a[first] = d00;
    a[first + 4u] = d01;
    a[first + 8u] = d02;
    a[first + 12u] = d03;
    a[second] = d10;
    a[second + 4u] = d11;
    a[second + 8u] = d12;
    a[second + 12u] = d13;
}

var<workgroup> rhs: array<vec2f, 2048>;

// The diagonal blocks are now identity. Solve one column per workgroup.
@compute @workgroup_size(128)
fn backward(@builtin(workgroup_id) group: vec3u,
            @builtin(local_invocation_index) lane: u32) {
    let offset = p.stride * group.y;
    let base = offset + (p.n + group.x)*p.n;
    for (var i = lane; i < p.n; i += 128u) { rhs[i] = a[base+i]; }
    for (var end = p.n; end > 16u; end -= 16u) {
        workgroupBarrier();
        let start = end - 16u;
        for (var i = lane; i < start; i += 128u) {
            var x = rhs[i];
            // Consume the entire solved panel in the original column order.
            let index = offset + i + start * p.n;
            x = subtract_product(x, a[index], rhs[start]);
            x = subtract_product(x, a[index + p.n], rhs[start + 1u]);
            x = subtract_product(x, a[index + 2u * p.n], rhs[start + 2u]);
            x = subtract_product(x, a[index + 3u * p.n], rhs[start + 3u]);
            x = subtract_product(x, a[index + 4u * p.n], rhs[start + 4u]);
            x = subtract_product(x, a[index + 5u * p.n], rhs[start + 5u]);
            x = subtract_product(x, a[index + 6u * p.n], rhs[start + 6u]);
            x = subtract_product(x, a[index + 7u * p.n], rhs[start + 7u]);
            x = subtract_product(x, a[index + 8u * p.n], rhs[start + 8u]);
            x = subtract_product(x, a[index + 9u * p.n], rhs[start + 9u]);
            x = subtract_product(x, a[index + 10u * p.n], rhs[start + 10u]);
            x = subtract_product(x, a[index + 11u * p.n], rhs[start + 11u]);
            x = subtract_product(x, a[index + 12u * p.n], rhs[start + 12u]);
            x = subtract_product(x, a[index + 13u * p.n], rhs[start + 13u]);
            x = subtract_product(x, a[index + 14u * p.n], rhs[start + 14u]);
            x = subtract_product(x, a[index + 15u * p.n], rhs[start + 15u]);
            rhs[i] = x;
        }
    }
    let out = (group.y * p.rhs + group.x) * p.n;
    for (var i = lane; i < p.n; i += 128u) { result[out+i] = rhs[i]; }
}
