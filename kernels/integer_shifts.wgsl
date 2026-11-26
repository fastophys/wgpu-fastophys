// masknmf's integer shifts of estimate_rigid_shifts for the frames of a batch, from the peaks of
// cross_correlation_peaks.wgsl: per frame the first position in row-major order of the maximum of its cross-correlation
// with the template, the invalid shifts set to -|amax|, amax the maximum of the cross-correlations of all frames of the
// batch. So the maximum of the valid shifts wins unless it is at most -|amax|: then the first invalid position
// (first_invalid) wins, or the first of the two on a tie. shifts[t] = (row, column) of frame t as f32. One workgroup.

// [frames.x, height], see cross_correlation_peaks.wgsl
@group(0) @binding(0)
var<storage, read> peaks: array<vec4<u32>>;
@group(0) @binding(1)
var<storage, read_write> shifts: array<vec2<f32>>;
// x: frames of the batch
@group(0) @binding(2)
var<uniform> frames: vec4<u32>;

override height: u32;
override width: u32;
override max_shift_rows: u32;
// the first invalid position in row-major order, 0xffffffff if all positions are valid
override first_invalid: u32;
// invocations per workgroup, a power of two
override wg_size: u32;

const lowest: f32 = -3.4028234663852886e38;

var<workgroup> partial: array<f32, wg_size>;

@compute @workgroup_size(wg_size)
fn integer_shifts(@builtin(local_invocation_index) lid: u32) {
    let n = frames.x;
    // amax
    var maximum = lowest;
    for (var e = lid; e < n * height; e += wg_size) {
        maximum = max(maximum, bitcast<f32>(peaks[e].x));
    }
    partial[lid] = maximum;
    workgroupBarrier();
    for (var stride = wg_size / 2u; stride > 0u; stride /= 2u) {
        if (lid < stride) {
            partial[lid] = max(partial[lid], partial[lid + stride]);
        }
        workgroupBarrier();
    }
    let invalid_value = -abs(partial[0]);
    for (var t = lid; t < n; t += wg_size) {
        // the maximum of the valid shifts, the first in row-major order: row 0 is always valid, the rows in increasing
        // order, the first column of each row from cross_correlation_peaks.wgsl
        let first = peaks[t * height];
        var best = bitcast<f32>(first.y);
        var best_index = first.z;
        for (var r = 1u; r < height; r++) {
            if (r <= max_shift_rows || r + 1u + max_shift_rows >= height) {
                let p = peaks[t * height + r];
                let value = bitcast<f32>(p.y);
                if (value > best) {
                    best = value;
                    best_index = r * width + p.z;
                }
            }
        }
        var index = best_index;
        if (first_invalid != 0xffffffffu && best <= invalid_value) {
            index = select(first_invalid, min(best_index, first_invalid), best == invalid_value);
        }
        shifts[t] = vec2<f32>(f32(index / width), f32(index % width));
    }
}
