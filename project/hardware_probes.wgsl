// The measurement kernels of the tuner (_tuning.py), for hardware values that WebGPU does not give:
// - read_sweep reads the first n4 vec4s of data again and again, consecutive invocations consecutive vec4s, each read
//   of an invocation stride4 vec4s after its previous one: an odd number near n4 / golden ratio, so that its reads are
//   far apart and different. Its read bandwidth over n4 shows the L2 size: it drops when the vec4s no longer fit in the
//   L2 cache.
// - occupy holds n_floats floats of workgroup memory per workgroup and runs a loop of a fixed length over them. With
//   the largest workgroup memory, its time over the number of workgroups rises in steps of the workgroups that run at
//   the same time.
// Both write one value per invocation to out, so that the compiler keeps their work.

@group(0) @binding(0)
var<storage, read> data: array<vec4<f32>>;
@group(0) @binding(1)
var<storage, read_write> out: array<f32>;

// read_sweep: the vec4s read, a power of two, the reads of an invocation, and the vec4s from one read to the next
override n4: u32 = 1u;
override reads: u32 = 1u;
override stride4: u32 = 1u;
// occupy: the floats of workgroup memory of a workgroup, and the iterations of its loop
override n_floats: u32 = 64u;
override iterations: u32 = 1u;

const wg_size: u32 = 256u;

var<workgroup> scratch: array<f32, n_floats>;

// invocations indexed as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn read_sweep(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let index = gid.y * nwg.x * wg_size + gid.x;
    var s = vec4<f32>(0.0);
    for (var r = 0u; r < reads; r++) {
        s += data[(index + r * stride4) & (n4 - 1u)];
    }
    out[index] = (s.x + s.y) + (s.z + s.w);
}

@compute @workgroup_size(wg_size)
fn occupy(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    for (var i = lid; i < n_floats; i += wg_size) {
        scratch[i] = f32(i);
    }
    workgroupBarrier();
    var x = 0.0;
    for (var k = 0u; k < iterations; k++) {
        x = fma(x, 0.999, scratch[(lid + k) % n_floats]);
    }
    out[(wid.y * nwg.x + wid.x) * wg_size + lid] = x;
}
