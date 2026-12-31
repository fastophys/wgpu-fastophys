// The residual movie of a band of the fov, one row of cells, for local correlation images: for the pixels p of the
// band, q their row-major index in the band, traces[q, t] = u_p^T V'[:, t] - sum_s a_ps c_s(t) for the frames
// t < 4 n4, with V' = V - q0 q1 (subtract_ring.wgsl) or V without a ring term, 0 beyond the movie's frames as V' and c
// are.
//
// The residual_traces_bounds.wgsl of LocalCorrelationImage with the sums of the 8 vec4s of frames of each pixel in 8
// named vec4s (Frames) instead of an array indexed in loops, as out_of_core/residual_traces.wgsl: the NVIDIA driver
// kept the arrays in memory, not in registers. The same sums in the same order.
//
// One workgroup per cell of the band and chunk of 32 frames, one invocation per two pixels of the cell, half a cell
// apart. The chunk of V' for the cell's columns of U is staged in workgroup memory, each of its values read once for
// both pixels, then each invocation sums the pixels' rows of the cell's tile times it and subtracts a c^T of the
// signals with an entry at each pixel.
//
// The browser version's copy of out_of_core/residual_traces.wgsl for its cells of 16 x 16 pixels, whose last row and
// column extend past the field of view (computeCellTiles in js/src/compress/compression.js): the band is n_cells_x
// cells wide, and its pixels outside the field of view have the traces of their rows of U, which are 0, without a c^T.

@group(0) @binding(0)
var<storage, read> cell_col_ptr: array<u32>;
@group(0) @binding(1)
var<storage, read> cell_cols: array<u32>;
@group(0) @binding(2)
var<storage, read> tiles: array<f32>;
// V' [rank, n4]
@group(0) @binding(3)
var<storage, read> v: array<vec4<f32>>;
// the pixel-major view of a, see compute_signal_structures
@group(0) @binding(4)
var<storage, read> pixel_ptr: array<u32>;
@group(0) @binding(5)
var<storage, read> pixel_entries: array<u32>;
@group(0) @binding(6)
var<storage, read> pixel_signals: array<u32>;
@group(0) @binding(7)
var<storage, read> a_values: array<f32>;
// c [n_signals, n4]
@group(0) @binding(8)
var<storage, read> c: array<vec4<f32>>;
// [n_cells_x cell_size^2, n4]
@group(0) @binding(9)
var<storage, read_write> traces: array<vec4<f32>>;
// x: the row of cells of the band, a uniform with a row per band
@group(0) @binding(10)
var<uniform> band: vec4<u32>;

override cell_size: u32;
// number of cells along the fov width
override n_cells_x: u32;
// the field of view
override height: u32;
override width: u32;
override max_cell_cols: u32;
// vec4s per row of V', c and traces
override n4: u32;

// the vec4s of frames of a chunk, the fields of Frames
const chunk4: u32 = 8u;

// the chunk of V' for the cell's columns
var<workgroup> v_chunk: array<vec4<f32>, max_cell_cols * chunk4>;

// the 8 vec4s of frames of a chunk of one pixel
struct Frames {
    f0: vec4<f32>,
    f1: vec4<f32>,
    f2: vec4<f32>,
    f3: vec4<f32>,
    f4: vec4<f32>,
    f5: vec4<f32>,
    f6: vec4<f32>,
    f7: vec4<f32>,
}

// x + u y of each vec4
fn add_scaled(x: Frames, u: vec4<f32>, y: Frames) -> Frames {
    return Frames(
        fma(u, y.f0, x.f0),
        fma(u, y.f1, x.f1),
        fma(u, y.f2, x.f2),
        fma(u, y.f3, x.f3),
        fma(u, y.f4, x.f4),
        fma(u, y.f5, x.f5),
        fma(u, y.f6, x.f6),
        fma(u, y.f7, x.f7),
    );
}

// workgroup x indexes the chunks of frames, workgroup y the cells of the band
@compute @workgroup_size(cell_size * cell_size / 2u)
fn residual_traces_bounds(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let n_cell_pixels = cell_size * cell_size;
    let n_invocations = n_cell_pixels / 2u;
    let cell = band.x * n_cells_x + wid.y;
    let col_start = cell_col_ptr[cell];
    let n_cols = cell_col_ptr[cell + 1u] - col_start;
    let first4 = wid.x * chunk4;

    for (var i = lid; i < n_cols * chunk4; i += n_invocations) {
        let col = cell_cols[col_start + i / chunk4];
        v_chunk[i] = v[col * n4 + min(first4 + i % chunk4, n4 - 1u)];
    }
    workgroupBarrier();

    // this invocation's pixels lid and lid + n_invocations of the cell, rows half a cell apart
    let t = col_start * n_cell_pixels + lid;
    let zero = vec4<f32>(0.0);
    var acc0 = Frames(zero, zero, zero, zero, zero, zero, zero, zero);
    var acc1 = acc0;
    for (var k = 0u; k < n_cols; k++) {
        let u0 = vec4<f32>(tiles[t + k * n_cell_pixels]);
        let u1 = vec4<f32>(tiles[t + n_invocations + k * n_cell_pixels]);
        let i = k * chunk4;
        let x = Frames(
            v_chunk[i],
            v_chunk[i + 1u],
            v_chunk[i + 2u],
            v_chunk[i + 3u],
            v_chunk[i + 4u],
            v_chunk[i + 5u],
            v_chunk[i + 6u],
            v_chunk[i + 7u],
        );
        acc0 = add_scaled(acc0, u0, x);
        acc1 = add_scaled(acc1, u1, x);
    }

    finish(acc0, lid, wid.y, first4);
    finish(acc1, lid + n_invocations, wid.y, first4);
}

// frame vec4 j of the chunk of signal row s, the last vec4 of the row beyond it
fn signal_frames(s: u32, first4: u32) -> Frames {
    let last = n4 - 1u - first4;
    return Frames(
        c[s + min(0u, last)],
        c[s + min(1u, last)],
        c[s + min(2u, last)],
        c[s + min(3u, last)],
        c[s + min(4u, last)],
        c[s + min(5u, last)],
        c[s + min(6u, last)],
        c[s + min(7u, last)],
    );
}

// vec4 j of the traces of the pixel at q, if it is a frame vec4 of the rows
fn write_frames(q: u32, j: u32, first4: u32, x: vec4<f32>) {
    if (first4 + j < n4) {
        traces[q + j] = x;
    }
}

// subtracts a c^T at the pixel of the cell, inside the field of view, and writes its traces
fn finish(sums: Frames, pixel: u32, cell_x: u32, first4: u32) {
    var acc = sums;
    let band_width = n_cells_x * cell_size;
    let row = pixel / cell_size;
    let col = cell_x * cell_size + pixel % cell_size;
    let fov_row = band.x * cell_size + row;
    if (fov_row < height && col < width) {
        let p = fov_row * width + col;
        for (var e = pixel_ptr[p]; e < pixel_ptr[p + 1u]; e++) {
            let a = vec4<f32>(-a_values[pixel_entries[e]]);
            acc = add_scaled(acc, a, signal_frames(pixel_signals[e] * n4 + first4, first4));
        }
    }
    let q = (row * band_width + col) * n4 + first4;
    write_frames(q, 0u, first4, acc.f0);
    write_frames(q, 1u, first4, acc.f1);
    write_frames(q, 2u, first4, acc.f2);
    write_frames(q, 3u, first4, acc.f3);
    write_frames(q, 4u, first4, acc.f4);
    write_frames(q, 5u, first4, acc.f5);
    write_frames(q, 6u, first4, acc.f6);
    write_frames(q, 7u, first4, acc.f7);
}
