// sums[i] = sums[i] + values[i] for i < n: the sum over the chunks of frames of a read of the out-of-core demixing, in
// float32 on the GPU (GpuSums of js/src/out_of_core/sums.js). One invocation per value, workgroups along x and y as
// dispatch_grid's 2D grids.

@group(0) @binding(0)
var<storage, read> values: array<f32>;
@group(0) @binding(1)
var<storage, read_write> sums: array<f32>;

override n: u32;

const wg_size: u32 = 256u;

@compute @workgroup_size(wg_size)
fn add_into(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let index = gid.y * nwg.x * wg_size + gid.x;
    if (index < n) {
        sums[index] = sums[index] + values[index];
    }
}
