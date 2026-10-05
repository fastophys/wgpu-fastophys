// masknmf's apply_pwrigid_shifts (PiecewiseRigidRegistrationArray) for whole frames: the shift of each pixel is
// interpolated bilinearly from the shifts of the patches at masknmf's normalized pixel centers grid_y, grid_x
// (grid_sample bilinear, align_corners=False, border padding), and the raw frame is sampled at the pixel minus its
// shift with grid_sample's bicubic interpolation (align_corners=False, border padding: the taps are clamped to the
// frame). The raw frames of a chunk are int16 or uint16 values, two per u32. Output: the rows first_row:first_row +
// n_rows of each frame in out, the corrected values rounded to int16 minus offset (32768 for uint16 movies) two per
// u32, or with float_output the values themselves, in tiles: the rows of each frame in tiles of tile_width pixels, the
// frames of each tile of a row contiguous, pixel (r, c) of frame t at ((r n_tiles + c / tile_width) n_out_frames + t)
// tile_width + c % tile_width. One invocation per two horizontally adjacent pixels.

@group(0) @binding(0)
var<storage, read> raw: array<u32>;
// [n_frames, n_patch_rows, n_patch_cols], the row and column shift of each patch of each frame of the movie
@group(0) @binding(1)
var<storage, read> shifts: array<vec2<f32>>;
@group(0) @binding(2)
var<storage, read> grid_y: array<f32>;
@group(0) @binding(3)
var<storage, read> grid_x: array<f32>;
@group(0) @binding(4)
var<storage, read_write> out: array<u32>;
// x: frames of the chunk, y: its first frame in the movie, z: its first frame in out
@group(0) @binding(5)
var<uniform> chunk: vec4<u32>;

override height: u32;
override width: u32;
override n_patch_rows: u32;
override n_patch_cols: u32;
override first_row: u32;
override n_rows: u32;
override raw_unsigned: bool;
override offset: f32;
override float_output: bool;
// frames of out
override n_out_frames: u32;
override n_tiles: u32 = (width + tile_width - 1u) / tile_width;

const wg_size: u32 = 64u;
const tile_width: u32 = 16u;
// grid_sample's bicubic coefficient
const a: f32 = -0.75;

// pixel (y, x) of frame t of the chunk
fn raw_value(t: u32, y: u32, x: u32) -> f32 {
    let index = (t * height + y) * width + x;
    let word = raw[index / 2u];
    let half = select(word & 0xffffu, word >> 16u, (index & 1u) == 1u);
    if (raw_unsigned) {
        return f32(half);
    }
    return f32(i32(half << 16u) >> 16u);
}

// grid_sample's bilinear interpolation of the shifts of the patches of frame f of the movie at the normalized
// coordinates (gx, gy); the corners beyond the grid have weight 0
fn get_shift(f: u32, gx: f32, gy: f32) -> vec2<f32> {
    let ix = clamp(((gx + 1.0) * f32(n_patch_cols) - 1.0) / 2.0, 0.0, f32(n_patch_cols - 1u));
    let iy = clamp(((gy + 1.0) * f32(n_patch_rows) - 1.0) / 2.0, 0.0, f32(n_patch_rows - 1u));
    let ix_nw = floor(ix);
    let iy_nw = floor(iy);
    let x0 = u32(ix_nw);
    let y0 = u32(iy_nw);
    let x1 = min(x0 + 1u, n_patch_cols - 1u);
    let y1 = min(y0 + 1u, n_patch_rows - 1u);
    let nw = (ix_nw + 1.0 - ix) * (iy_nw + 1.0 - iy);
    let ne = (ix - ix_nw) * (iy_nw + 1.0 - iy);
    let sw = (ix_nw + 1.0 - ix) * (iy - iy_nw);
    let se = (ix - ix_nw) * (iy - iy_nw);
    let base = f * n_patch_rows * n_patch_cols;
    return shifts[base + y0 * n_patch_cols + x0] * nw + shifts[base + y0 * n_patch_cols + x1] * ne
        + shifts[base + y1 * n_patch_cols + x0] * sw + shifts[base + y1 * n_patch_cols + x1] * se;
}

fn cubic_convolution1(x: f32) -> f32 {
    return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
}

fn cubic_convolution2(x: f32) -> f32 {
    return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
}

// grid_sample's weights of the 4 taps around a coordinate with fractional part t
fn cubic_coefficients(t: f32) -> vec4<f32> {
    return vec4<f32>(
        cubic_convolution2(t + 1.0),
        cubic_convolution1(t),
        cubic_convolution1(1.0 - t),
        cubic_convolution2(1.0 - t + 1.0),
    );
}

// the taps of row y of frame t at the columns x0 - 1:x0 + 3, clamped to the frame, weighted by c
fn interpolate_row(t: u32, y: i32, x0: i32, c: vec4<f32>) -> f32 {
    let row = u32(clamp(y, 0, i32(height) - 1));
    let last = i32(width) - 1;
    return raw_value(t, row, u32(clamp(x0 - 1, 0, last))) * c.x + raw_value(t, row, u32(clamp(x0, 0, last))) * c.y
        + raw_value(t, row, u32(clamp(x0 + 1, 0, last))) * c.z + raw_value(t, row, u32(clamp(x0 + 2, 0, last))) * c.w;
}

// grid_sample's bicubic interpolation of frame t of the chunk at (sy, sx)
fn bicubic(t: u32, sy: f32, sx: f32) -> f32 {
    let x0 = floor(sx);
    let y0 = floor(sy);
    let cx = cubic_coefficients(sx - x0);
    let cy = cubic_coefficients(sy - y0);
    let xi = i32(x0);
    let yi = i32(y0);
    return interpolate_row(t, yi - 1, xi, cx) * cy.x + interpolate_row(t, yi, xi, cx) * cy.y
        + interpolate_row(t, yi + 1, xi, cx) * cy.z + interpolate_row(t, yi + 2, xi, cx) * cy.w;
}

// the corrected value of pixel (y, x) of frame t of the chunk
fn corrected(t: u32, y: u32, x: u32) -> f32 {
    let shift = get_shift(chunk.y + t, grid_x[x], grid_y[y]);
    return bicubic(t, f32(y) - shift.x, f32(x) - shift.y);
}

// the value rounded to int16 minus offset, in the low 16 bits
fn int16_bits(value: f32) -> u32 {
    return u32(i32(clamp(round(value) - offset, -32768.0, 32767.0))) & 0xffffu;
}

// invocations indexed as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn apply_pwrigid_shifts(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let pair = gid.y * nwg.x * wg_size + gid.x;
    let pairs_per_frame = n_rows * width / 2u;
    if (pair >= chunk.x * pairs_per_frame) {
        return;
    }
    let t = pair / pairs_per_frame;
    let p = 2u * (pair % pairs_per_frame);
    let y = first_row + p / width;
    let x = p % width;
    let value0 = corrected(t, y, x);
    let value1 = corrected(t, y, x + 1u);
    // pixels x and x + 1 are in the same tile, x is even
    let tile = (y - first_row) * n_tiles + x / tile_width;
    let index = (tile * n_out_frames + chunk.z + t) * tile_width + x % tile_width;
    if (float_output) {
        out[index] = bitcast<u32>(value0);
        out[index + 1u] = bitcast<u32>(value1);
    } else {
        out[index / 2u] = int16_bits(value0) | (int16_bits(value1) << 16u);
    }
}
