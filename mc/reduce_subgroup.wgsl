// A workgroup's sums with subgroupAdd, for devices with the subgroups feature. subgroupAdd returns no rounding error, so
// this reduction is compensated within an invocation and between subgroups but not inside one.
var<workgroup> tree: array<Sums, WORKGROUP_SIZE>;
var<workgroup> subgroups_done: atomic<u32>;
fn subgroup_sum(m: mat3x4f) -> mat3x4f { return mat3x4f(subgroupAdd(m[0]), subgroupAdd(m[1]), subgroupAdd(m[2])); }
fn reduce(sums: Sums, local: u32, group: u32) {
    let total = Sums(subgroup_sum(sums.hi), subgroup_sum(sums.lo));
    if (subgroupExclusiveAdd(1u) == 0u) {  // the subgroup's first (naga has no subgroupElect)
        tree[atomicAdd(&subgroups_done, 1u)] = total;
    }
    workgroupBarrier();
    if (local == 0u) {
        var all = tree[0];
        for (var s = 1u; s < atomicLoad(&subgroups_done); s++) { all = plus(all, tree[s].hi, tree[s].lo); }
        results[group] = all;
    }
}
