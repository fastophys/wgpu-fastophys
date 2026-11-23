// count += the number of the words i < n where a and b differ, for the bit checks of the tuner (_tuning.py): each
// workgroup counts its words in workgroup memory and adds its count once

@group(0) @binding(0)
var<storage, read> a: array<u32>;
@group(0) @binding(1)
var<storage, read> b: array<u32>;
@group(0) @binding(2)
var<storage, read_write> count: atomic<u32>;

override n: u32;

const wg_size: u32 = 256u;

var<workgroup> workgroup_count: atomic<u32>;

// invocations indexed as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn count_differences(
    @builtin(global_invocation_id) gid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    if (lid == 0u) {
        atomicStore(&workgroup_count, 0u);
    }
    workgroupBarrier();
    let i = gid.y * nwg.x * wg_size + gid.x;
    if (i < n && a[i] != b[i]) {
        atomicAdd(&workgroup_count, 1u);
    }
    workgroupBarrier();
    if (lid == 0u) {
        let c = atomicLoad(&workgroup_count);
        if (c > 0u) {
            atomicAdd(&count, c);
        }
    }
}
