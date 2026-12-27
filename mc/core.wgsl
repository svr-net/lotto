// Monte Carlo of a European call under geometric Brownian motion: what every kernel shares, the register-resident
// fused_gbm and its unfused baseline classic_mc. The Dockerfile completes the module with one of the reductions
// (reduce_workgroup.wgsl, reduce_subgroup.wgsl), which define reduce().
const WORKGROUP_SIZE = 64u;

struct Params {  // 64 bytes; bench.cpp packs the same
    num_paths: u32,    // in this dispatch
    first_path: u32,   // number of its first path, so that a run split over dispatches draws the same paths
    num_blocks: u32,   // time steps / 4: a block takes one draw of four normals
    block: u32,        // classic_mc: the block this dispatch advances
    seed: u32,
    s0: f32,
    strike: f32,
    drift: f32,        // (r - sigma^2 / 2) dt / ln 2
    vol: f32,          // sigma sqrt(dt) / ln 2: a step multiplies the price by exp2(drift + vol z), z normal
    log2_moneyness: f32,  // adaptive_qpu_mc: log2(strike / s0)
    tilt: f32,         // adaptive_qpu_mc: the drift one level adds to a normal
    zero: u32,         // 0, which the compiler cannot know: see keep()
    pad0: u32, pad1: u32, pad2: u32, pad3: u32,
}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> prices: array<f32>;  // classic_mc alone: a value per path
struct Sums { hi: mat3x4f, lo: mat3x4f }                            // compensated: the value is hi + lo
@group(0) @binding(2) var<storage, read_write> results: array<Sums>;  // one per workgroup

// ---------------------------------------------------------------- random numbers
// Counter-based and stateless: Threefry-4x32 with 12 rounds (Salmon et al. 2011), the counter (path, block, stream, 0)
// under the key (seed, 0, 0, 0), written out for the zeros. Cheaper hashes do not do here: pcg4d leaves the blocks of a
// path correlated by up to 0.17 on such counters, which prices the option 9% low, and splitmix32 seeded by
// seed ^ hash(path) puts a million overlapping stretches on one cycle of 2^32.
fn two_rounds(x: vec4u, even: vec2u, odd: vec2u) -> vec4u {  // x: words 0, 2, 1, 3
    var a = x.xy; var b = x.zw;
    a += b; b = ((b << even) | (b >> (32u - even))) ^ a;
    a += b.yx; b = ((b << odd) | (b >> (32u - odd))) ^ a.yx;
    return vec4u(a, b);
}
fn four_rounds_a(x: vec4u) -> vec4u { return two_rounds(two_rounds(x, vec2u(10u, 26u), vec2u(21u, 11u)), vec2u(13u, 27u), vec2u(5u, 23u)); }
fn four_rounds_b(x: vec4u) -> vec4u { return two_rounds(two_rounds(x, vec2u(6u, 20u), vec2u(11u, 17u)), vec2u(25u, 10u), vec2u(20u, 18u)); }
fn random4(path: u32, block: u32, stream: u32) -> vec4u {
    let key4 = 0x1BD11BDAu ^ P.seed;
    var x = four_rounds_a(vec4u(path + P.seed, stream, block, 0u)) + vec4u(0u, 0u, 0u, key4 + 1u);
    x = four_rounds_b(x) + vec4u(0u, key4, 0u, P.seed + 2u);
    x = four_rounds_a(x) + vec4u(0u, P.seed, key4, 3u);
    return x.xzyw;
}
// The inverse normal (Wichura's AS 241, PPND7: 7 digits). One bit is the sign and 31 make p in (0, 1/2], at least 2^-33:
// both tails have the full resolution of a small f32, log never sees 0, and nothing is clamped. Not Box-Muller: WGSL
// allows sin and cos an absolute error of 2^-11.
fn normal4(bits: vec4u) -> vec4f {
    let p = (vec4f(bits >> vec4u(1u)) + 0.5) * 0x1p-32;
    let q = 0.5 - p;
    let r = 0.180625 - q * q;
    let centre = q * (((59.109374720 * r + 159.29113202) * r + 50.434271938) * r + 3.3871327179)
                   / (((67.187563600 * r + 78.757757664) * r + 17.895169469) * r + 1.0);
    let t = sqrt(-log(p)) - 1.6;
    let tail = (((0.17023821103 * t + 1.3067284816) * t + 2.7568153900) * t + 1.4234372777)
             / ((0.12021132975 * t + 0.73700164250) * t + 1.0);
    let z = select(tail, centre, q <= vec4f(0.425));
    return select(z, -z, (bits & vec4u(1u)) == vec4u(1u));
}

// ---------------------------------------------------------------- moments, compensated
// The columns: (w, w^2, wp, (wp)^2), (wc, (wc)^2, wp wc, paths), and unweighted (p, p^2, c, c^2), with w the path's
// importance weight, p its payoff and c = S_T / s0, whose mean is known: exp(rT).
fn moments(w: f32, price: f32) -> mat3x4f {
    let p = max(price - P.strike, 0.0); let c = price / P.s0; let y = w * p; let x = w * c;
    return mat3x4f(w, w * w, y, y * y, x, x * x, x * y, 1.0, p, p * p, c, c * c);
}
// m, computed as written. WGSL lets a compiler reassociate, and Mesa does: it cancels the rounding error below to zero.
// An exclusive or with a zero it cannot see ends the expression there; bench.cpp checks that the errors survive.
fn keep(m: mat3x4f) -> mat3x4f {
    let z = vec4u(P.zero);
    return mat3x4f(bitcast<vec4f>(bitcast<vec4u>(m[0]) ^ z), bitcast<vec4f>(bitcast<vec4u>(m[1]) ^ z), bitcast<vec4f>(bitcast<vec4u>(m[2]) ^ z));
}
// a + b with its rounding error (Knuth's TwoSum)
fn plus(a: Sums, b: mat3x4f, b_lo: mat3x4f) -> Sums {
    let s = keep(a.hi + b); let v = keep(s - a.hi);
    return Sums(s, a.lo + b_lo + (keep(a.hi - keep(s - v)) + keep(b - v)));
}

// ---------------------------------------------------------------- the kernels
// A path carries x = log2(S / s0) and takes one exp2, at its end: the product of the steps' exp2(drift + vol z) without
// the calls or the errors they compound. A payoff that looks at the price on the way would take one where it looks.
fn four_steps(x: f32, path: u32, block: u32) -> f32 {
    return x + (4.0 * P.drift + P.vol * dot(normal4(random4(path, block, 0u)), vec4f(1.0)));
}

// Everything in registers: the path's x and random counter, the running sums. Storage is written once, by reduce().
@compute @workgroup_size(WORKGROUP_SIZE)
fn fused_gbm(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u,
             @builtin(local_invocation_index) local: u32, @builtin(workgroup_id) group: vec3u) {
    var sums = Sums();
    for (var i = id.x; i < P.num_paths; i += groups.x * WORKGROUP_SIZE) {
        var x = 0.0;
        for (var b = 0u; b < P.num_blocks; b++) { x = four_steps(x, P.first_path + i, b); }
        sums = plus(sums, moments(1.0, P.s0 * exp2(x)), mat3x4f());
    }
    reduce(sums, local, group.x);
}

// The baseline: the same paths, a dispatch per block, every x read from storage and written back, the price in the last
// one; the host reduces.
@compute @workgroup_size(WORKGROUP_SIZE)
fn classic_mc(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
    for (var i = id.x; i < P.num_paths; i += groups.x * WORKGROUP_SIZE) {
        let x = four_steps(select(prices[i], 0.0, P.block == 0u), P.first_path + i, P.block);
        prices[i] = select(x, P.s0 * exp2(x), P.block + 1u == P.num_blocks);
    }
}
