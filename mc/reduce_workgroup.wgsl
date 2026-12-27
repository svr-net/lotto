// A workgroup's sums, compensated all the way, as a tree over workgroup memory. Runs on every WebGPU device.
var<workgroup> tree: array<Sums, WORKGROUP_SIZE>;
fn reduce(sums: Sums, local: u32, group: u32) {
    tree[local] = sums;
    workgroupBarrier();
    for (var half = WORKGROUP_SIZE / 2u; half > 0u; half /= 2u) {
        if (local < half) { tree[local] = plus(tree[local], tree[local + half].hi, tree[local + half].lo); }
        workgroupBarrier();
    }
    if (local == 0u) { results[group] = tree[0]; }
}
