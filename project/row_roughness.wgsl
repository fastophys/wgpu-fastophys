// out[i] = (sum of |(x[t - 1] + x[t + 1]) - 2 x[t]|, sum of |x[t]|, mean, sum of (x[t] - mean)^2) over the first
// n_frames frames of each row i of x [n_rows, n_frames_padded]: masknmf's temporal roughness statistic and std of a trace
// from the sums. One workgroup per row, the frames strided over the invocations, their partial sums summed by a tree.

@group(0) @binding(0)
var<storage, read> x: array<f32>;
@group(0) @binding(1)
var<storage, read_write> out: array<vec4<f32>>;

override n_rows: u32;
override n_frames: u32;
override n_frames_padded: u32;

const wg_size: u32 = 256u;

// workgroups indexed as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn row_roughness(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let i = wid.y * nwg.x + wid.x;
    // the same for the whole workgroup
    if (i >= n_rows) {
        return;
    }
    let row = i * n_frames_padded;

    var sum = 0.0;
    for (var t = lid; t < n_frames; t += wg_size) {
        sum += x[row + t];
    }
    let mean = workgroup_sum(sum, lid) / f32(n_frames);

    var second_differences = 0.0;
    var magnitudes = 0.0;
    var squares = 0.0;
    for (var t = lid; t < n_frames; t += wg_size) {
        let value = x[row + t];
        if (t >= 1u && t + 1u < n_frames) {
            second_differences += abs((x[row + t - 1u] + x[row + t + 1u]) - 2.0 * value);
        }
        magnitudes += abs(value);
        let centered = value - mean;
        squares = fma(centered, centered, squares);
    }
    let total_second_differences = workgroup_sum(second_differences, lid);
    let total_magnitudes = workgroup_sum(magnitudes, lid);
    let total_squares = workgroup_sum(squares, lid);
    if (lid == 0u) {
        out[i] = vec4<f32>(total_second_differences, total_magnitudes, mean, total_squares);
    }
}
