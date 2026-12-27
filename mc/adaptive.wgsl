// Importance sampling steered path by path by a simulated two-qubit register, for payoffs that few paths reach.
// Before each step the register is put in cos(a)|k> + sin(a)|k+1>, k = 0, 1, 2: its four basis states are the drifts
// 0, 1, 2, 3 x P.tilt added to the step's normal, and its mean drift is what would carry the path to the strike over the
// steps left. Measuring it draws the level. Only two amplitudes are ever non-zero, so k and sin^2(a) are the register.
//
// Unbiased: the register depends on the path so far only, and the weight divides by the normal's exact density under
// the measurement, summed over both outcomes, (1 - f) e_k + f e_{k+1} with e_j = exp(j h z - (j h)^2 / 2). No weight is
// clamped or normalised by its own sum, and there are no retries, which would change that density.
// One path in ten is left untilted, and the density counts that too (a defensive mixture, Hesterberg 1995). It bounds
// every weight by 10; without it the weights' mean hangs on paths too rare to be drawn, and no standard error shows it.
const UNTILTED = 0.1;
@compute @workgroup_size(WORKGROUP_SIZE)
fn adaptive_qpu_mc(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u,
                   @builtin(local_invocation_index) local: u32, @builtin(workgroup_id) group: vec3u) {
    let h = P.tilt;
    var sums = Sums();
    for (var i = id.x; i < P.num_paths; i += groups.x * WORKGROUP_SIZE) {
        var x = 0.0;  // log2(S / s0)
        var density = 1.0;  // of the tilted path, relative to the untilted
        let tilted = f32(random4(P.first_path + i, 0u, 2u).x) * 0x1p-32 >= UNTILTED;
        for (var b = 0u; b < P.num_blocks; b++) {
            let z4 = normal4(random4(P.first_path + i, b, 0u));
            let u4 = vec4f(random4(P.first_path + i, b, 1u)) * 0x1p-32;
            for (var lane = 0u; lane < 4u; lane++) {
                let left = f32(4u * (P.num_blocks - b) - lane);
                let level = clamp((P.log2_moneyness - x - P.drift * left) / (P.vol * left * h), 0.0, 3.0);
                let k = min(floor(level), 2.0); let f = level - k;
                let z = z4[lane] + select(0.0, h * select(k, k + 1.0, u4[lane] < f), tilted);
                density *= exp(k * h * (z - 0.5 * k * h)) * (1.0 - f + f * exp(h * (z - (k + 0.5) * h)));
                x += P.drift + P.vol * z;
            }
        }
        sums = plus(sums, moments(1.0 / (UNTILTED + (1.0 - UNTILTED) * density), P.s0 * exp2(x)), mat3x4f());
    }
    reduce(sums, local, group.x);
}
