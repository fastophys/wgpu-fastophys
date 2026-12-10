// The kernel of the tests of reductions.wgsl, which is prepended to it: workgroup_sum and workgroup_max of the rows of
// frames, one workgroup per row. Each invocation sums and takes the max of the values i of the row with
// i % wg_size == lid, in order, then the workgroup reduces these.

// [n_rows, n_cols] row-major
@group(0) @binding(0)
var<storage, read> x: array<f32>;
@group(0) @binding(1)
var<storage, read_write> sums: array<f32>;
@group(0) @binding(2)
var<storage, read_write> maxima: array<f32>;

override n_cols: u32;

const wg_size: u32 = 256u;

@compute @workgroup_size(wg_size)
fn row_reductions(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let row = wid.x;
    var sum = 0.0;
    // -FLT_MAX, the lowest finite f32, exactly: Chrome's WGSL compiler rejects a literal beyond it
    var largest = -3.4028234663852886e38;
    for (var i = lid; i < n_cols; i += wg_size) {
        let value = x[row * n_cols + i];
        sum += value;
        largest = max(largest, value);
    }
    let total = workgroup_sum(sum, lid);
    let top = workgroup_max(largest, lid);
    if (lid == 0u) {
        sums[row] = total;
        maxima[row] = top;
    }
}
