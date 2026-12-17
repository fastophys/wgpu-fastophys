// The metrics of a motion correction of the NoRMCorre paper (section 2.2) of the reference frames of a movie, raw or
// motion corrected, on the crop of the rows first_row:first_row + n_rows and the columns first_col:first_col + n_cols
// of the frames. Each value y is taken relative to the template at its pixel, y' = y - template: the sums then hold
// small values, which float32 sums keep accurately, and the correlations do not change.
//
// frame_statistics: for each frame of a part, the sums of y', y'^2 and y' (template - its mean over the crop) over the
// pixels of each square of 16 x 16 pixels of the crop, partials[frame, square]; and for each pixel of the crop the sums
// over the frames of the part of y', y'^2 and y' times the y' of the pixel to the right, below, below right and below
// left, added to pixel_sums. One workgroup per square, one invocation per pixel; the values of a frame on the square
// and one pixel to the left, to the right and below in workgroup memory. It also adds the value y of each pixel of each
// frame, times its weights of OpenCV's INTER_AREA (area_weights), to the frames of the residual optical flow, averaged
// over time: those of the even groups of flow_group averaged frames in flow_even, of the odd groups in flow_odd.
//
// flow_statistics: for each flow of a group, from the flows [flow, 2, n_rows, n_cols] of farneback.wgsl, the sums of
// the squared magnitude and of the magnitude of its displacements over the pixels of each square, partials[flow,
// square]; and for each pixel its magnitudes added to magnitude_sums, in the order of the flows. One workgroup per
// square, one invocation per pixel. frame_statistics_reduce then sums the partials of each flow.
//
// frame_statistics_reduce: the sums of the partials of each frame of the part over the squares, in a fixed order, into
// frame_sums[part.y + frame]. One workgroup per frame.
//
// correlation_image: the correlation image of the frames of a chunk with 8 neighbours, from pixel_sums: for each pixel
// the mean of 8 correlations over time (5 at an edge, 3 at a corner) with numpy's population statistics. Six are the
// correlations of the pixel with its neighbors to the right, left, below, above, below right and above right; the
// other two are those of its neighbor to the left with its neighbors above and below. A correlation with a pixel whose
// values do not change is 0. Into image, or the maximum with image after the first chunk (above 3,000 frames). It also
// adds the sum of y' of each pixel over the chunk to movie_sums, for the mean image. One invocation per pixel.

// the frames of a part: float32 in tiles if tiled, see apply_rigid_shifts.wgsl, frame t of the part at frame part.z + t
// of the tiles; else [frames, height, width], frame t of the part at frame part.y + t: integers of raw_bits bits,
// unsigned if raw_unsigned, 16-bit integers two per u32 (the one of the even index in the low 16 bits) or 8-bit
// integers four per u32 (the first 8 bits are the value of the index that is a multiple of 4, the next 8 bits the
// value after it, and so on), or float32 if raw_float, as the raw frames and the highpassed reference frames of a
// motion corrector
@group(0) @binding(0)
var<storage, read> frames: array<u32>;
// the template on the crop (template is a reserved word of WGSL), and the template minus its mean over the crop
@group(0) @binding(1)
var<storage, read> template_values: array<f32>;
@group(0) @binding(2)
var<storage, read> centered_template: array<f32>;
// (sum of y', sum of y'^2, sum of y' centered_template, 0) of each frame of a part over the pixels of each square
@group(0) @binding(3)
var<storage, read_write> partials: array<vec4<f32>>;
// per pixel of the crop, the sums over the frames of a chunk so far of y', y'^2, and y' times the y' of the pixel to
// the right, below, below right and below left: pixel_sums[k n_pixels + pixel] for k = 0..5
@group(0) @binding(4)
var<storage, read_write> pixel_sums: array<f32>;
// the sums of the partials of each frame over the squares
@group(0) @binding(5)
var<storage, read_write> frame_sums: array<vec4<f32>>;
// the correlation image: of the first chunk, then its maximum over the chunks so far
@group(0) @binding(6)
var<storage, read_write> image: array<f32>;
// the sum of y' of each pixel over the frames of the chunks so far
@group(0) @binding(7)
var<storage, read_write> movie_sums: array<f32>;
// frame_statistics: x frames of the part, y the first of them in frames, z the first of them in the tiles, w the first
// of them in the movie; frame_statistics_reduce: x frames of the part, y the first of them in frame_sums;
// correlation_image: x frames of the chunk, y 1 for the first chunk; flow_statistics: x flows of the group
@group(0) @binding(8)
var<uniform> part: vec4<u32>;
// the averaged frames of the even and of the odd groups of flow_group averaged frames: averaged frame j at frame
// j % flow_group of the buffer of its group j / flow_group
@group(0) @binding(9)
var<storage, read_write> flow_even: array<f32>;
@group(0) @binding(10)
var<storage, read_write> flow_odd: array<f32>;
// for each frame of the movie: the averaged frame that it adds to first, the bits of its float32 weight, the averaged
// frame that it adds to next, and the bits of its weight, 0 if it adds to one averaged frame only
@group(0) @binding(11)
var<storage, read> area_weights: array<vec4<u32>>;
// the flows of a group, [flow, 2, n_rows, n_cols]: the x and then the y displacement of each pixel
@group(0) @binding(12)
var<storage, read> flows: array<f32>;
// the sum of the magnitudes of the displacement of each pixel over the flows so far
@group(0) @binding(13)
var<storage, read_write> magnitude_sums: array<f32>;

override height: u32;
override width: u32;
override first_row: u32;
override first_col: u32;
override n_rows: u32;
override n_cols: u32;
override tiled: bool;
// frames of the layout of the tiles
override tile_frames: u32 = 1u;
override raw_unsigned: bool = false;
override raw_bits: u32 = 16u;
override raw_float: bool = false;
// the averaged frames of a group of flows
override flow_group: u32 = 1u;
override n_tiles: u32 = (width + tile_width - 1u) / tile_width;
override n_pixels: u32 = n_rows * n_cols;
override squares_per_row: u32 = (n_cols + side - 1u) / side;
override n_squares: u32 = squares_per_row * ((n_rows + side - 1u) / side);

const tile_width: u32 = 16u;
const side: u32 = 16u;
// the halo of a square: row i, column j at row i, column j - 1 of the square
const halo_cols: u32 = side + 2u;
const halo_size: u32 = (side + 1u) * halo_cols;

var<workgroup> values: array<f32, halo_size>;
var<workgroup> halo_template: array<f32, halo_size>;
var<workgroup> square_sums: array<vec4<f32>, 256>;
var<workgroup> reduce_sums: array<vec4<f32>, 256>;

// pixel (y, x) of frame t of the part
fn frame_value(t: u32, y: u32, x: u32) -> f32 {
    if (tiled) {
        let tile = (y * n_tiles + x / tile_width) * tile_frames + part.z + t;
        return bitcast<f32>(frames[tile * tile_width + x % tile_width]);
    }
    let index = ((part.y + t) * height + y) * width + x;
    if (raw_float) {
        return bitcast<f32>(frames[index]);
    }
    if (raw_bits == 8u) {
        let byte = (frames[index / 4u] >> ((index % 4u) * 8u)) & 0xffu;
        if (raw_unsigned) {
            return f32(byte);
        }
        return f32(i32(byte << 24u) >> 24u);
    }
    let word = frames[index / 2u];
    let half = select(word & 0xffffu, word >> 16u, (index & 1u) == 1u);
    if (raw_unsigned) {
        return f32(half);
    }
    return f32(i32(half << 16u) >> 16u);
}

// adds weight times value to pixel of averaged frame j, in the buffer of its group
fn add_flow_value(j: u32, weight: f32, pixel: u32, value: f32) {
    let index = (j % flow_group) * n_pixels + pixel;
    if ((j / flow_group) % 2u == 0u) {
        flow_even[index] += weight * value;
    } else {
        flow_odd[index] += weight * value;
    }
}

// the row and the column in the crop of entry i of the halo of the square at (square_row, square_col), and whether it
// is in the crop
fn halo_pixel(i: u32, square_row: u32, square_col: u32) -> vec3<u32> {
    let row = square_row + i / halo_cols;
    let col_plus_one = square_col + i % halo_cols;
    let inside = row < n_rows && col_plus_one >= 1u && col_plus_one <= n_cols;
    return vec3<u32>(row, col_plus_one - 1u, u32(inside));
}

// one workgroup per square, index wid.y nwg.x + wid.x; invocation (x, y) for pixel (y, x) of the square
@compute @workgroup_size(16, 16)
fn frame_statistics(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_id) lid: vec3u,
    @builtin(local_invocation_index) li: u32,
) {
    let square = wid.y * nwg.x + wid.x;
    if (square >= n_squares) {
        return;
    }
    let square_row = (square / squares_per_row) * side;
    let square_col = (square % squares_per_row) * side;
    for (var i = li; i < halo_size; i += 256u) {
        let pixel = halo_pixel(i, square_row, square_col);
        var value = 0.0;
        if (pixel.z == 1u) {
            value = template_values[pixel.x * n_cols + pixel.y];
        }
        halo_template[i] = value;
    }
    let row = square_row + lid.y;
    let col = square_col + lid.x;
    let inside = row < n_rows && col < n_cols;
    let pixel = row * n_cols + col;
    var centered = 0.0;
    if (inside) {
        centered = centered_template[pixel];
    }
    // the pixel in the halo
    let center = lid.y * halo_cols + lid.x + 1u;
    var sum = 0.0;
    var squares = 0.0;
    var right = 0.0;
    var down = 0.0;
    var down_right = 0.0;
    var down_left = 0.0;
    workgroupBarrier();
    for (var t = 0u; t < part.x; t++) {
        // the neighbors outside the crop hold 0: correlation_image leaves their products out
        for (var i = li; i < halo_size; i += 256u) {
            let halo = halo_pixel(i, square_row, square_col);
            var value = 0.0;
            if (halo.z == 1u) {
                value = frame_value(t, first_row + halo.x, first_col + halo.y) - halo_template[i];
            }
            values[i] = value;
        }
        workgroupBarrier();
        let y = values[center];
        sum += y;
        squares += y * y;
        right += y * values[center + 1u];
        down += y * values[center + halo_cols];
        down_right += y * values[center + halo_cols + 1u];
        down_left += y * values[center + halo_cols - 1u];
        if (inside) {
            let weights = area_weights[part.w + t];
            let value = frame_value(t, first_row + row, first_col + col);
            add_flow_value(weights.x, bitcast<f32>(weights.y), pixel, value);
            if (weights.w != 0u) {
                add_flow_value(weights.z, bitcast<f32>(weights.w), pixel, value);
            }
        }
        square_sums[li] = select(vec4<f32>(0.0), vec4<f32>(y, y * y, y * centered, 0.0), inside);
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride >>= 1u) {
            if (li < stride) {
                square_sums[li] += square_sums[li + stride];
            }
            workgroupBarrier();
        }
        if (li == 0u) {
            partials[t * n_squares + square] = square_sums[0];
        }
    }
    if (inside) {
        pixel_sums[pixel] += sum;
        pixel_sums[n_pixels + pixel] += squares;
        pixel_sums[2u * n_pixels + pixel] += right;
        pixel_sums[3u * n_pixels + pixel] += down;
        pixel_sums[4u * n_pixels + pixel] += down_right;
        pixel_sums[5u * n_pixels + pixel] += down_left;
    }
}

// one workgroup per square, index wid.y nwg.x + wid.x; invocation (x, y) for pixel (y, x) of the square
@compute @workgroup_size(16, 16)
fn flow_statistics(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_id) lid: vec3u,
    @builtin(local_invocation_index) li: u32,
) {
    let square = wid.y * nwg.x + wid.x;
    if (square >= n_squares) {
        return;
    }
    let row = (square / squares_per_row) * side + lid.y;
    let col = (square % squares_per_row) * side + lid.x;
    let inside = row < n_rows && col < n_cols;
    let pixel = row * n_cols + col;
    // the sum continues from the flows before, in their order: the same sums for any groups
    var total = 0.0;
    if (inside) {
        total = magnitude_sums[pixel];
    }
    for (var t = 0u; t < part.x; t++) {
        var squared = 0.0;
        var magnitude = 0.0;
        if (inside) {
            let x = flows[2u * t * n_pixels + pixel];
            let y = flows[(2u * t + 1u) * n_pixels + pixel];
            squared = x * x + y * y;
            magnitude = sqrt(squared);
        }
        total += magnitude;
        square_sums[li] = vec4<f32>(squared, magnitude, 0.0, 0.0);
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride >>= 1u) {
            if (li < stride) {
                square_sums[li] += square_sums[li + stride];
            }
            workgroupBarrier();
        }
        if (li == 0u) {
            partials[t * n_squares + square] = square_sums[0];
        }
    }
    if (inside) {
        magnitude_sums[pixel] = total;
    }
}

// one workgroup per frame of the part, index wid.y nwg.x + wid.x
@compute @workgroup_size(256)
fn frame_statistics_reduce(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) li: u32,
) {
    let t = wid.y * nwg.x + wid.x;
    if (t >= part.x) {
        return;
    }
    var sum = vec4<f32>(0.0);
    for (var i = li; i < n_squares; i += 256u) {
        sum += partials[t * n_squares + i];
    }
    reduce_sums[li] = sum;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (li < stride) {
            reduce_sums[li] += reduce_sums[li + stride];
        }
        workgroupBarrier();
    }
    if (li == 0u) {
        frame_sums[part.y + t] = reduce_sums[0];
    }
}

// the variance over the frames of the chunk of pixel a relative to its mean square, at most, of a pixel whose values do
// not change: 64 times the epsilon of float32, the rounding of the sums of its y'
const rounding: f32 = 64.0 * 1.1920929e-7;

// the variance over the frames of the chunk of pixel a, 0 for a pixel whose values do not change (see rounding)
fn pixel_variance(a: u32) -> f32 {
    let n = f32(part.x);
    let mean = pixel_sums[a] / n;
    let mean_square = pixel_sums[n_pixels + a] / n;
    let variance = mean_square - mean * mean;
    return select(variance, 0.0, variance <= rounding * mean_square);
}

// the correlation over the frames of the chunk of pixels a and b, whose products of y' sum to products; 0 if one of
// them does not change, as the pixels that the ReLU of highpassed frames sets to 0 in all frames
fn pair_correlation(a: u32, b: u32, products: f32) -> f32 {
    let variances = pixel_variance(a) * pixel_variance(b);
    if (variances == 0.0) {
        return 0.0;
    }
    let n = f32(part.x);
    return (products / n - pixel_sums[a] / n * (pixel_sums[b] / n)) / sqrt(variances);
}

// one invocation per pixel of the crop, index (wid.y nwg.x + wid.x) 256 + lid
@compute @workgroup_size(256)
fn correlation_image(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) li: u32,
) {
    let pixel = (wid.y * nwg.x + wid.x) * 256u + li;
    if (pixel >= n_pixels) {
        return;
    }
    let row = pixel / n_cols;
    let col = pixel % n_cols;
    let left = col > 0u;
    let right = col + 1u < n_cols;
    let up = row > 0u;
    let down = row + 1u < n_rows;
    var sum = 0.0;
    var count = 0.0;
    if (right) {
        sum += pair_correlation(pixel, pixel + 1u, pixel_sums[2u * n_pixels + pixel]);
        count += 1.0;
    }
    if (left) {
        sum += pair_correlation(pixel, pixel - 1u, pixel_sums[2u * n_pixels + pixel - 1u]);
        count += 1.0;
    }
    if (down) {
        sum += pair_correlation(pixel, pixel + n_cols, pixel_sums[3u * n_pixels + pixel]);
        count += 1.0;
    }
    if (up) {
        sum += pair_correlation(pixel, pixel - n_cols, pixel_sums[3u * n_pixels + pixel - n_cols]);
        count += 1.0;
    }
    if (down && right) {
        sum += pair_correlation(pixel, pixel + n_cols + 1u, pixel_sums[4u * n_pixels + pixel]);
        count += 1.0;
    }
    if (up && right) {
        let above_right = pixel - n_cols + 1u;
        sum += pair_correlation(above_right, pixel, pixel_sums[5u * n_pixels + above_right]);
        count += 1.0;
    }
    // the other two diagonal terms: the neighbor above with the neighbor to the left (below left of it), and the
    // neighbor to the left with the neighbor below (below right of it)
    if (up && left) {
        sum += pair_correlation(pixel - n_cols, pixel - 1u, pixel_sums[5u * n_pixels + pixel - n_cols]);
        count += 1.0;
    }
    if (down && left) {
        sum += pair_correlation(pixel - 1u, pixel + n_cols, pixel_sums[4u * n_pixels + pixel - 1u]);
        count += 1.0;
    }
    let rho = sum / count;
    image[pixel] = select(max(image[pixel], rho), rho, part.y == 1u);
    movie_sums[pixel] += pixel_sums[pixel];
}
