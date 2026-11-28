// Per pixel of the rows first_row:last_row of the movie in tiles (the rows of each frame in tiles of tile_width pixels,
// the frames of each tile of a row contiguous, see block_products.wgsl), pixels row-major: the mean over the frames
// and, with compute_normalizer, the noise std of masknmf's blockwise_decomposition_singlepass from the values c minus
// the mean, sqrt of sum c[t]^2 / n_frames - sum c[t] c[t - 1] / (n_frames - 1), that is 0 below 1e-8 and then 1 if
// below 1e-8, otherwise 1, written from index first_pixel of pixel_mean and pixel_noise_std on. One invocation per
// pixel, adjacent invocations read adjacent pixels of a frame. The sums are blocked: over 64 frames, 16 of them and in
// total.

// float32 values, or with int16_values int16 values two per u32 (the one of the even index in the low 16 bits) to which
// offset is added
@group(0) @binding(0)
var<storage, read> movie: array<u32>;
@group(0) @binding(1)
var<storage, read_write> pixel_mean: array<f32>;
@group(0) @binding(2)
var<storage, read_write> pixel_noise_std: array<f32>;

// pixels of a row and rows of movie
override width: u32;
override n_rows: u32;
override n_frames: u32;
override compute_normalizer: bool;
override int16_values: bool;
override offset: f32;
// the index in pixel_mean and pixel_noise_std of the first pixel
override first_pixel: u32 = 0u;

override n_tiles: u32 = (width + tile_width - 1u) / tile_width;

const wg_size: u32 = 256u;
const tile_width: u32 = 16u;

// the value at index of movie
fn movie_at(index: u32) -> f32 {
    if (int16_values) {
        let word = movie[index / 2u];
        let half = select(word & 0xffffu, word >> 16u, (index & 1u) == 1u);
        return f32(i32(half << 16u) >> 16u) + offset;
    }
    return bitcast<f32>(movie[index]);
}

// invocations indexed as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn pixel_statistics(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let p = gid.y * nwg.x * wg_size + gid.x;
    if (p >= n_rows * width) {
        return;
    }
    let row = p / width;
    let col = p % width;
    // the index of the pixel of frame 0, those of the next frames tile_width values apart
    let first = (row * n_tiles + col / tile_width) * n_frames * tile_width + col % tile_width;

    var total = 0.0;
    var sum16 = 0.0;
    var sum = 0.0;
    for (var t = 0u; t < n_frames; t++) {
        sum += movie_at(first + t * tile_width);
        if (t % 64u == 63u) {
            sum16 += sum;
            sum = 0.0;
            if (t % 1024u == 1023u) {
                total += sum16;
                sum16 = 0.0;
            }
        }
    }
    let mean = (total + (sum16 + sum)) / f32(n_frames);
    pixel_mean[first_pixel + p] = mean;

    var noise_std = 1.0;
    if (compute_normalizer) {
        var squares_total = 0.0;
        var squares16 = 0.0;
        var squares = 0.0;
        var lags_total = 0.0;
        var lags16 = 0.0;
        var lags = 0.0;
        var previous = movie_at(first) - mean;
        squares = previous * previous;
        for (var t = 1u; t < n_frames; t++) {
            let value = movie_at(first + t * tile_width) - mean;
            squares = fma(value, value, squares);
            lags = fma(value, previous, lags);
            previous = value;
            if (t % 64u == 63u) {
                squares16 += squares;
                squares = 0.0;
                lags16 += lags;
                lags = 0.0;
                if (t % 1024u == 1023u) {
                    squares_total += squares16;
                    squares16 = 0.0;
                    lags_total += lags16;
                    lags16 = 0.0;
                }
            }
        }
        var variance = (squares_total + (squares16 + squares)) / f32(n_frames)
            - (lags_total + (lags16 + lags)) / f32(n_frames - 1u);
        if (variance < 1e-8) {
            variance = 0.0;
        }
        noise_std = sqrt(variance);
        if (noise_std < 1e-8) {
            noise_std = 1.0;
        }
    }
    pixel_noise_std[first_pixel + p] = noise_std;
}
