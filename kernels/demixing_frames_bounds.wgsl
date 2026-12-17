// frame t of masknmf's PMD, AC, residual and fluctuating background arrays without rescaling: U V[:, t], a c[t],
// U V[:, t] - U x - a c[t] - b and U x, x = q0 q1[:, t] the ring term of the frame on the columns of U (ring_frame.wgsl)
//
// U as in uv_frame.wgsl: one dense tile per cell, the values V[k, t] and x[k] of the columns k that support a cell are
// loaded once into workgroup memory and shared by every pixel of the cell. One workgroup per cell, each invocation
// computes 4 horizontally adjacent pixels of the cell. a c[t] is summed over the entries of a at each pixel, in the
// pixel-major view of a (see compute_signal_structures).
//
// demixing_frames_bounds stores frame t into the textures. The max projections keep the largest value of each pixel
// over the frames in maxima, with the values of demixing_frames_bounds: pmd_frames_max of the PMD frames, 16 frames
// per read of U, and demixing_frames_max of the AC, residual and fluctuating background frames, 8 frames per read of U.
// A dispatch of either computes frames_per_dispatch frames in groups and keeps the largest values in registers until
// its end. ring_frames computes x of the frames of a dispatch of demixing_frames_max before it, as ring_frame.wgsl.
//
// The browser version's copy of demixing_frames.wgsl for its cells of 16 x 16 pixels, whose last row and column extend
// past the field of view (computeCellTiles in js/src/compress/compression.js): the pixels outside it are skipped.

// start of each cell's columns in cell_cols, [n_cells + 1]
@group(0) @binding(0)
var<storage, read> cell_col_ptr: array<u32>;
// column of U for each tile column
@group(0) @binding(1)
var<storage, read> cell_cols: array<u32>;
// each tile column is cell_size * cell_size contiguous values, pixels of a cell in row-major order
@group(0) @binding(2)
var<storage, read> tiles: array<vec4<f32>>;
// V, [rank, n_frames_padded]
@group(0) @binding(3)
var<storage, read> temporal_compressed: array<f32>;
@group(0) @binding(4)
var<uniform> t: u32;
// [rank]
@group(0) @binding(5)
var<storage, read> x: array<f32>;
@group(0) @binding(6)
var<storage, read> pixel_ptr: array<u32>;
@group(0) @binding(7)
var<storage, read> pixel_entries: array<u32>;
@group(0) @binding(8)
var<storage, read> pixel_signals: array<u32>;
@group(0) @binding(9)
var<storage, read> a_values: array<f32>;
// c, [n_signals, n_frames_padded]
@group(0) @binding(10)
var<storage, read> temporal_demixed: array<f32>;
@group(0) @binding(11)
var<storage, read> b: array<f32>;

@group(0) @binding(12) var pmd_texture: texture_storage_2d<r32float, write>;
@group(0) @binding(13) var ac_texture: texture_storage_2d<r32float, write>;
@group(0) @binding(14) var residual_texture: texture_storage_2d<r32float, write>;
@group(0) @binding(15) var background_texture: texture_storage_2d<r32float, write>;

// the largest values of the frames so far: of the PMD frames, [height * width] (pmd_frames_max), or of the AC, residual
// and fluctuating background frames, [3, height * width] (demixing_frames_max)
@group(0) @binding(16)
var<storage, read_write> maxima: array<f32>;
// the ring term q0 [rank, ring_rank4] and q1^T [n_frames_padded, ring_rank4] vec4s, as ring_frame.wgsl reads them
@group(0) @binding(17)
var<storage, read> ring_left: array<vec4<f32>>;
@group(0) @binding(18)
var<storage, read> ring_right_t: array<vec4<f32>>;
// the frames of a dispatch of the max projections: frames_per_dispatch frames from first on in n_groups groups, the
// last frame of the movie again past its end (dispatch_frame). The first dispatch of the movie (write 1) writes maxima,
// the others keep the larger values. ring_rank4 0 without a ring term
struct Batch {
    first: u32,
    last: u32,
    n_groups: u32,
    write: u32,
    ring_rank4: u32,
}
@group(0) @binding(19)
var<uniform> batch: Batch;
// x of the frames of a dispatch of demixing_frames_max on each column of U, [rank, frames_per_dispatch] (ring_frames)
@group(0) @binding(20)
var<storage, read_write> x_frames: array<f32>;

override cell_size: u32;
// number of cells along the fov width
override n_cells_x: u32;
// the field of view
override height: u32;
override width: u32;
override n_frames_padded: u32;
// max number of columns of U that support a cell
override max_cell_cols: u32;
// the max projections: the columns of U, and the frames of a dispatch, a multiple of 16
override rank: u32;
override frames_per_dispatch: u32;

// V[k, t] and x[k] for each column k that supports this cell
var<workgroup> v_t: array<f32, max_cell_cols>;
var<workgroup> x_t: array<f32, max_cell_cols>;
// the max projections: the values of a group of frames for each column k that supports this cell, V[k, t] of the 16
// frames of pmd_frames_max, or V[k, t] of the 8 frames of demixing_frames_max, then their x[k]
var<workgroup> group_values: array<array<vec4<f32>, 4>, max_cell_cols>;

@compute @workgroup_size(cell_size * cell_size / 4u)
fn demixing_frames_bounds(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let n_invocations = cell_size * cell_size / 4u;

    let cell = wid.y * n_cells_x + wid.x;
    let col_start = cell_col_ptr[cell];
    let n_cols = cell_col_ptr[cell + 1u] - col_start;

    for (var k = lid; k < n_cols; k += n_invocations) {
        let col = cell_cols[col_start + k];
        v_t[k] = temporal_compressed[col * n_frames_padded + t];
        x_t[k] = x[col];
    }
    workgroupBarrier();

    var uv = vec4<f32>(0.0);
    var ux = vec4<f32>(0.0);
    for (var k = 0u; k < n_cols; k++) {
        let u = tiles[(col_start + k) * n_invocations + lid];
        uv = fma(u, vec4<f32>(v_t[k]), uv);
        ux = fma(u, vec4<f32>(x_t[k]), ux);
    }

    // first of the 4 pixels computed by this invocation
    let row = wid.y * cell_size + (4u * lid) / cell_size;
    let col = wid.x * cell_size + (4u * lid) % cell_size;

    for (var i = 0u; i < 4u; i++) {
        if (row >= height || col + i >= width) {
            break;
        }
        let p = row * width + col + i;
        var ac = 0.0;
        for (var e = pixel_ptr[p]; e < pixel_ptr[p + 1u]; e++) {
            ac = fma(a_values[pixel_entries[e]], temporal_demixed[pixel_signals[e] * n_frames_padded + t], ac);
        }
        let pixel = vec2u(col + i, row);
        textureStore(pmd_texture, pixel, vec4f(uv[i], 0.0, 0.0, 0.0));
        textureStore(ac_texture, pixel, vec4f(ac, 0.0, 0.0, 0.0));
        textureStore(residual_texture, pixel, vec4f(uv[i] - ux[i] - ac - b[p], 0.0, 0.0, 0.0));
        textureStore(background_texture, pixel, vec4f(ux[i], 0.0, 0.0, 0.0));
    }
}

// the frame at index i of the frames of a dispatch of the max projections, the last frame of the movie past its end
fn dispatch_frame(i: u32) -> u32 {
    return min(batch.first + i, batch.last);
}

// the largest of the 4 values of a vec4
fn largest(values: vec4<f32>) -> f32 {
    return max(max(values.x, values.y), max(values.z, values.w));
}

// value into maxima at index, or the larger of value and the value there from the dispatches before
fn update_maximum(index: u32, value: f32) {
    maxima[index] = select(max(maxima[index], value), value, batch.write == 1u);
}

// the largest AC, residual and fluctuating background values of pixel p into maxima (update_maximum)
fn update_maxima(p: u32, values: vec3<f32>) {
    let n_pixels = height * width;
    update_maximum(p, values.x);
    update_maximum(n_pixels + p, values.y);
    update_maximum(2u * n_pixels + p, values.z);
}

// x of the frames of a dispatch on each column k of U, x_frames[k * frames_per_dispatch + i] for the frame
// dispatch_frame(i), as ring_frame.wgsl computes x[k] for one frame
@compute @workgroup_size(256)
fn ring_frames(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let index = gid.y * nwg.x * 256u + gid.x;
    if (index >= rank * frames_per_dispatch) {
        return;
    }
    let k = index / frames_per_dispatch;
    let frame = dispatch_frame(index % frames_per_dispatch);
    var sum = vec4<f32>(0.0);
    for (var j = 0u; j < batch.ring_rank4; j++) {
        sum = fma(ring_left[k * batch.ring_rank4 + j], ring_right_t[frame * batch.ring_rank4 + j], sum);
    }
    x_frames[index] = (sum.x + sum.y) + (sum.z + sum.w);
}

@compute @workgroup_size(cell_size * cell_size / 4u)
fn pmd_frames_max(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let n_invocations = cell_size * cell_size / 4u;

    let cell = wid.y * n_cells_x + wid.x;
    let col_start = cell_col_ptr[cell];
    let n_cols = cell_col_ptr[cell + 1u] - col_start;

    // the largest PMD values of the 4 pixels of this invocation so far, one pixel per component
    var pmd_max = vec4<f32>(-3.4028234663852886e38);
    for (var group = 0u; group < batch.n_groups; group++) {
        let first = 16u * group;
        for (var k = lid; k < n_cols; k += n_invocations) {
            let v_row = cell_cols[col_start + k] * n_frames_padded;
            for (var j = 0u; j < 4u; j++) {
                let frame = first + 4u * j;
                group_values[k][j] = vec4<f32>(
                    temporal_compressed[v_row + dispatch_frame(frame)],
                    temporal_compressed[v_row + dispatch_frame(frame + 1u)],
                    temporal_compressed[v_row + dispatch_frame(frame + 2u)],
                    temporal_compressed[v_row + dispatch_frame(frame + 3u)]
                );
            }
        }
        workgroupBarrier();

        // U V[:, t] of the 4 pixels at each of the 16 frames, one pixel per component, in the order of
        // demixing_frames_bounds
        var uv0 = vec4<f32>(0.0);
        var uv1 = vec4<f32>(0.0);
        var uv2 = vec4<f32>(0.0);
        var uv3 = vec4<f32>(0.0);
        var uv4 = vec4<f32>(0.0);
        var uv5 = vec4<f32>(0.0);
        var uv6 = vec4<f32>(0.0);
        var uv7 = vec4<f32>(0.0);
        var uv8 = vec4<f32>(0.0);
        var uv9 = vec4<f32>(0.0);
        var uv10 = vec4<f32>(0.0);
        var uv11 = vec4<f32>(0.0);
        var uv12 = vec4<f32>(0.0);
        var uv13 = vec4<f32>(0.0);
        var uv14 = vec4<f32>(0.0);
        var uv15 = vec4<f32>(0.0);
        for (var k = 0u; k < n_cols; k++) {
            let u = tiles[(col_start + k) * n_invocations + lid];
            let v0 = group_values[k][0];
            let v1 = group_values[k][1];
            let v2 = group_values[k][2];
            let v3 = group_values[k][3];
            uv0 = fma(u, vec4<f32>(v0.x), uv0);
            uv1 = fma(u, vec4<f32>(v0.y), uv1);
            uv2 = fma(u, vec4<f32>(v0.z), uv2);
            uv3 = fma(u, vec4<f32>(v0.w), uv3);
            uv4 = fma(u, vec4<f32>(v1.x), uv4);
            uv5 = fma(u, vec4<f32>(v1.y), uv5);
            uv6 = fma(u, vec4<f32>(v1.z), uv6);
            uv7 = fma(u, vec4<f32>(v1.w), uv7);
            uv8 = fma(u, vec4<f32>(v2.x), uv8);
            uv9 = fma(u, vec4<f32>(v2.y), uv9);
            uv10 = fma(u, vec4<f32>(v2.z), uv10);
            uv11 = fma(u, vec4<f32>(v2.w), uv11);
            uv12 = fma(u, vec4<f32>(v3.x), uv12);
            uv13 = fma(u, vec4<f32>(v3.y), uv13);
            uv14 = fma(u, vec4<f32>(v3.z), uv14);
            uv15 = fma(u, vec4<f32>(v3.w), uv15);
        }
        // the values of the next group replace these after the barrier
        workgroupBarrier();
        let max_a = max(max(uv0, uv1), max(uv2, uv3));
        let max_b = max(max(uv4, uv5), max(uv6, uv7));
        let max_c = max(max(uv8, uv9), max(uv10, uv11));
        let max_d = max(max(uv12, uv13), max(uv14, uv15));
        pmd_max = max(pmd_max, max(max(max_a, max_b), max(max_c, max_d)));
    }

    // the first of the 4 pixels of this invocation
    let row = wid.y * cell_size + (4u * lid) / cell_size;
    let col = wid.x * cell_size + (4u * lid) % cell_size;
    if (row < height) {
        let p = row * width + col;
        if (col < width) {
            update_maximum(p, pmd_max.x);
        }
        if (col + 1u < width) {
            update_maximum(p + 1u, pmd_max.y);
        }
        if (col + 2u < width) {
            update_maximum(p + 2u, pmd_max.z);
        }
        if (col + 3u < width) {
            update_maximum(p + 3u, pmd_max.w);
        }
    }
}

// the largest AC and residual values of pixel p at the 8 frames of a group of demixing_frames_max from first on, from
// its PMD and fluctuating background values at the frames 0 to 3 and 4 to 7 of the group
fn pixel_maxima(
    p: u32,
    first: u32,
    pmd_a: vec4<f32>,
    pmd_b: vec4<f32>,
    background_a: vec4<f32>,
    background_b: vec4<f32>,
) -> vec2<f32> {
    var ac_a = vec4<f32>(0.0);
    var ac_b = vec4<f32>(0.0);
    for (var e = pixel_ptr[p]; e < pixel_ptr[p + 1u]; e++) {
        let trace = pixel_signals[e] * n_frames_padded;
        let a = vec4<f32>(a_values[pixel_entries[e]]);
        let traces_a = vec4<f32>(
            temporal_demixed[trace + dispatch_frame(first)],
            temporal_demixed[trace + dispatch_frame(first + 1u)],
            temporal_demixed[trace + dispatch_frame(first + 2u)],
            temporal_demixed[trace + dispatch_frame(first + 3u)]
        );
        let traces_b = vec4<f32>(
            temporal_demixed[trace + dispatch_frame(first + 4u)],
            temporal_demixed[trace + dispatch_frame(first + 5u)],
            temporal_demixed[trace + dispatch_frame(first + 6u)],
            temporal_demixed[trace + dispatch_frame(first + 7u)]
        );
        ac_a = fma(a, traces_a, ac_a);
        ac_b = fma(a, traces_b, ac_b);
    }
    let b_p = vec4<f32>(b[p]);
    let residual_a = pmd_a - background_a - ac_a - b_p;
    let residual_b = pmd_b - background_b - ac_b - b_p;
    return vec2<f32>(largest(max(ac_a, ac_b)), largest(max(residual_a, residual_b)));
}

@compute @workgroup_size(cell_size * cell_size / 4u)
fn demixing_frames_max(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let n_invocations = cell_size * cell_size / 4u;

    let cell = wid.y * n_cells_x + wid.x;
    let col_start = cell_col_ptr[cell];
    let n_cols = cell_col_ptr[cell + 1u] - col_start;
    // the first of the 4 pixels of this invocation
    let row = wid.y * cell_size + (4u * lid) / cell_size;
    let col = wid.x * cell_size + (4u * lid) % cell_size;
    let p = row * width + col;

    // the largest AC, residual and fluctuating background values of the 4 pixels so far, one pixel per component
    var ac_max = vec4<f32>(-3.4028234663852886e38);
    var residual_max = ac_max;
    var background_max = ac_max;
    for (var group = 0u; group < batch.n_groups; group++) {
        let first = 8u * group;
        for (var k = lid; k < n_cols; k += n_invocations) {
            let column = cell_cols[col_start + k];
            let v_row = column * n_frames_padded;
            let x_row = column * frames_per_dispatch + first;
            group_values[k][0] = vec4<f32>(
                temporal_compressed[v_row + dispatch_frame(first)],
                temporal_compressed[v_row + dispatch_frame(first + 1u)],
                temporal_compressed[v_row + dispatch_frame(first + 2u)],
                temporal_compressed[v_row + dispatch_frame(first + 3u)]
            );
            group_values[k][1] = vec4<f32>(
                temporal_compressed[v_row + dispatch_frame(first + 4u)],
                temporal_compressed[v_row + dispatch_frame(first + 5u)],
                temporal_compressed[v_row + dispatch_frame(first + 6u)],
                temporal_compressed[v_row + dispatch_frame(first + 7u)]
            );
            group_values[k][2] = vec4<f32>(
                x_frames[x_row],
                x_frames[x_row + 1u],
                x_frames[x_row + 2u],
                x_frames[x_row + 3u]
            );
            group_values[k][3] = vec4<f32>(
                x_frames[x_row + 4u],
                x_frames[x_row + 5u],
                x_frames[x_row + 6u],
                x_frames[x_row + 7u]
            );
        }
        workgroupBarrier();

        // U V[:, t] and U x of the 4 pixels at each of the 8 frames, one pixel per component, in the order of
        // demixing_frames_bounds
        var uv0 = vec4<f32>(0.0);
        var uv1 = vec4<f32>(0.0);
        var uv2 = vec4<f32>(0.0);
        var uv3 = vec4<f32>(0.0);
        var uv4 = vec4<f32>(0.0);
        var uv5 = vec4<f32>(0.0);
        var uv6 = vec4<f32>(0.0);
        var uv7 = vec4<f32>(0.0);
        var ux0 = vec4<f32>(0.0);
        var ux1 = vec4<f32>(0.0);
        var ux2 = vec4<f32>(0.0);
        var ux3 = vec4<f32>(0.0);
        var ux4 = vec4<f32>(0.0);
        var ux5 = vec4<f32>(0.0);
        var ux6 = vec4<f32>(0.0);
        var ux7 = vec4<f32>(0.0);
        for (var k = 0u; k < n_cols; k++) {
            let u = tiles[(col_start + k) * n_invocations + lid];
            let v_a = group_values[k][0];
            let v_b = group_values[k][1];
            let x_a = group_values[k][2];
            let x_b = group_values[k][3];
            uv0 = fma(u, vec4<f32>(v_a.x), uv0);
            uv1 = fma(u, vec4<f32>(v_a.y), uv1);
            uv2 = fma(u, vec4<f32>(v_a.z), uv2);
            uv3 = fma(u, vec4<f32>(v_a.w), uv3);
            uv4 = fma(u, vec4<f32>(v_b.x), uv4);
            uv5 = fma(u, vec4<f32>(v_b.y), uv5);
            uv6 = fma(u, vec4<f32>(v_b.z), uv6);
            uv7 = fma(u, vec4<f32>(v_b.w), uv7);
            ux0 = fma(u, vec4<f32>(x_a.x), ux0);
            ux1 = fma(u, vec4<f32>(x_a.y), ux1);
            ux2 = fma(u, vec4<f32>(x_a.z), ux2);
            ux3 = fma(u, vec4<f32>(x_a.w), ux3);
            ux4 = fma(u, vec4<f32>(x_b.x), ux4);
            ux5 = fma(u, vec4<f32>(x_b.y), ux5);
            ux6 = fma(u, vec4<f32>(x_b.z), ux6);
            ux7 = fma(u, vec4<f32>(x_b.w), ux7);
        }
        // the values of the next group replace these after the barrier
        workgroupBarrier();

        let background_a = max(max(ux0, ux1), max(ux2, ux3));
        let background_b = max(max(ux4, ux5), max(ux6, ux7));
        background_max = max(background_max, max(background_a, background_b));
        // column i: the values of pixel i of the 4 at the frames of the group
        let pmd_a = transpose(mat4x4<f32>(uv0, uv1, uv2, uv3));
        let pmd_b = transpose(mat4x4<f32>(uv4, uv5, uv6, uv7));
        let pixel_background_a = transpose(mat4x4<f32>(ux0, ux1, ux2, ux3));
        let pixel_background_b = transpose(mat4x4<f32>(ux4, ux5, ux6, ux7));
        if (row < height) {
            if (col < width) {
                let m = pixel_maxima(p, first, pmd_a[0], pmd_b[0], pixel_background_a[0], pixel_background_b[0]);
                ac_max.x = max(ac_max.x, m.x);
                residual_max.x = max(residual_max.x, m.y);
            }
            if (col + 1u < width) {
                let m = pixel_maxima(p + 1u, first, pmd_a[1], pmd_b[1], pixel_background_a[1], pixel_background_b[1]);
                ac_max.y = max(ac_max.y, m.x);
                residual_max.y = max(residual_max.y, m.y);
            }
            if (col + 2u < width) {
                let m = pixel_maxima(p + 2u, first, pmd_a[2], pmd_b[2], pixel_background_a[2], pixel_background_b[2]);
                ac_max.z = max(ac_max.z, m.x);
                residual_max.z = max(residual_max.z, m.y);
            }
            if (col + 3u < width) {
                let m = pixel_maxima(p + 3u, first, pmd_a[3], pmd_b[3], pixel_background_a[3], pixel_background_b[3]);
                ac_max.w = max(ac_max.w, m.x);
                residual_max.w = max(residual_max.w, m.y);
            }
        }
    }

    if (row < height) {
        if (col < width) {
            update_maxima(p, vec3<f32>(ac_max.x, residual_max.x, background_max.x));
        }
        if (col + 1u < width) {
            update_maxima(p + 1u, vec3<f32>(ac_max.y, residual_max.y, background_max.y));
        }
        if (col + 2u < width) {
            update_maxima(p + 2u, vec3<f32>(ac_max.z, residual_max.z, background_max.z));
        }
        if (col + 3u < width) {
            update_maxima(p + 3u, vec3<f32>(ac_max.w, residual_max.w, background_max.w));
        }
    }
}
