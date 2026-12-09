// Products of the blocks of a batch with small matrices, block b with its pixels p row-major in the block over the frames
// t, y_b(p, t):
//
//     block_sketch:                        out[b, p, j] = sum over t of y_b(p, t) w[b, j, t]    (Y_b W_b^T)
//     block_projection, noise_projection:  out[b, j, t] = sum over p of w[b, p, j] y_b(p, t)    (W_b^T Y_b)
//
// y_b(p, t) is the movie normalized as masknmf normalizes a block, (x - mean) / noise_std of the pixel, from the rows
// first_row:last_row of the movie in tiles: the rows of each frame in tiles of tile_width pixels, the frames of each
// tile of a row contiguous, pixel (r, c) of frame t at ((r n_tiles + c / tile_width) n_frames + t) tile_width +
// c % tile_width. The movie can be in n_parts bindings, at most 8 (movie, then movie1 to movie7), the words
// i part_words:(i + 1) part_words of the movie in part i: the parts of a row group, their rows one after the other.
// With noise (and noise_projection for W_b^T Y_b) it is the standard normal of index p n_frames_padded
// + t of seed block_offsets[b] (random.wgsl), one transform per pair of frames: the values of normal.wgsl's [n_pixels,
// n_frames_padded], masknmf's randn(n_frames, n_pixels) of a simulated block transposed. Frames from n_frames on are 0.
//
// The columns j are padded to n_columns4 vec4s: w of block_sketch is [n_blocks, 4 n_columns4, n_frames4] vec4s over the
// frames and its out [n_blocks, n_pixels, n_columns4] vec4s, w of the projections [n_blocks, n_pixels, n_columns4]
// vec4s and their out [n_blocks, 4 n_columns4, n_frames_padded]. w only depends on the block and the loop counters, so
// its values are the same for a whole workgroup. Each invocation computes two pixels (block_sketch) or two frames (the
// projections) and loads each value of w once for both. The sums are blocked. block_sketch sums over 64 frames, then
// over the 16 sums of 64 frames of each split of 1,024 frames (split-K), each split in workgroups of its own, into
// split_sums. sketch_split_sums then adds the splits in order. The projections sum over a row of the block and in
// total.

// float32 values, or with int16_values int16 values two per u32 (the one of the even index in the low 16 bits) to which
// offset is added
@group(0) @binding(0)
var<storage, read> movie: array<u32>;
// [n_rows, frame_width]
@group(0) @binding(1)
var<storage, read> pixel_mean: array<f32>;
@group(0) @binding(2)
var<storage, read> pixel_noise_std: array<f32>;
// the offset of the first pixel of each block in a frame of movie, row * frame_width + column, the seed of each block
// with noise
@group(0) @binding(3)
var<storage, read> block_offsets: array<u32>;
@group(0) @binding(4)
var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(5)
var<storage, read_write> out_sketch: array<vec4<f32>>;
@group(0) @binding(6)
var<storage, read_write> out_projection: array<f32>;
// block_sketch and sketch_split_sums: the block and the first pixel in it of the 2 wg_size pixels of each chunk of the
// dispatch
@group(0) @binding(7)
var<storage, read> chunks: array<vec2<u32>>;
// the parts of the movie after the first, see movie_word
@group(0) @binding(8)
var<storage, read> movie1: array<u32>;
@group(0) @binding(9)
var<storage, read> movie2: array<u32>;
@group(0) @binding(10)
var<storage, read> movie3: array<u32>;
@group(0) @binding(11)
var<storage, read> movie4: array<u32>;
@group(0) @binding(12)
var<storage, read> movie5: array<u32>;
@group(0) @binding(13)
var<storage, read> movie6: array<u32>;
@group(0) @binding(14)
var<storage, read> movie7: array<u32>;
// [n_splits, chunks of the dispatch, 2 wg_size, n_columns4] the sums of block_sketch over each split of the frames, by
// chunk and pixel of the chunk
@group(0) @binding(15)
var<storage, read_write> split_sums: array<vec4<f32>>;

override noise: bool;
override int16_values: bool;
override offset: f32;
override block_height: u32;
override block_width: u32;
override frame_width: u32;
override n_frames: u32;
override n_frames_padded: u32;
// vec4s of columns, at most max_columns4
override n_columns4: u32;
// the bindings of the movie and the words of each, see movie_word
override n_parts: u32 = 1u;
override part_words: u32 = 0u;

override n_pixels: u32 = block_height * block_width;
override n_frames4: u32 = n_frames_padded / 4u;
override pixels_per_word: u32 = select(1u, 2u, int16_values);
override n_tiles: u32 = (frame_width + tile_width - 1u) / tile_width;
// the splits of 1,024 frames of block_sketch
override n_splits: u32 = (n_frames_padded + 1023u) / 1024u;
// block_sketch loads the words of the next step during the products of a step, the faster on some GPUs only
// (block_sketch_prefetch of the kernel config); the same values either way
override prefetch_words: bool = true;
// block_projection loads the words of the next row during the products of a row, the faster on some GPUs only
// (block_projection_prefetch of the kernel config); the same values either way
override prefetch_rows: bool = true;

const wg_size: u32 = 256u;
const max_columns4: u32 = 7u;
const tile_width: u32 = 16u;

// the columns of a pixel or frame, 4 per vec4, those from n_columns4 on not used
struct Columns {
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
    c3: vec4<f32>,
    c4: vec4<f32>,
    c5: vec4<f32>,
    c6: vec4<f32>,
}

fn add_columns(x: Columns, y: Columns) -> Columns {
    return Columns(x.c0 + y.c0, x.c1 + y.c1, x.c2 + y.c2, x.c3 + y.c3, x.c4 + y.c4, x.c5 + y.c5, x.c6 + y.c6);
}

// the columns of the two pixels or the two frames of an invocation
struct ColumnsPair {
    first: Columns,
    second: Columns,
}

fn add_columns_pair(x: ColumnsPair, y: ColumnsPair) -> ColumnsPair {
    return ColumnsPair(add_columns(x.first, y.first), add_columns(x.second, y.second));
}

// the index in movie of the word of pixel (row, col) of frame t
fn word_index(t: u32, row: u32, col: u32) -> u32 {
    return (((row * n_tiles + col / tile_width) * n_frames + t) * tile_width + col % tile_width) / pixels_per_word;
}

// the word of index of the movie, from the binding of its part; the same part for a whole workgroup
fn movie_word(index: u32) -> u32 {
    if (n_parts == 1u) {
        return movie[index];
    }
    let part = index / part_words;
    let i = index - part * part_words;
    switch part {
        case 0u: { return movie[i]; }
        case 1u: { return movie1[i]; }
        case 2u: { return movie2[i]; }
        case 3u: { return movie3[i]; }
        case 4u: { return movie4[i]; }
        case 5u: { return movie5[i]; }
        case 6u: { return movie6[i]; }
        default: { return movie7[i]; }
    }
}

// the value in a word of the pixel of index i, with int16 values the one in the low 16 bits for an even i
fn word_value(word: u32, i: u32) -> f32 {
    if (int16_values) {
        let half = select(word & 0xffffu, word >> 16u, (i & 1u) == 1u);
        return f32(i32(half << 16u) >> 16u) + offset;
    }
    return bitcast<f32>(word);
}

// 16 consecutive frames of a pixel
struct Frames {
    f0: vec4<f32>,
    f1: vec4<f32>,
    f2: vec4<f32>,
    f3: vec4<f32>,
}

// the words of 16 consecutive frames of a pixel
struct Words {
    w0: vec4<u32>,
    w1: vec4<u32>,
    w2: vec4<u32>,
    w3: vec4<u32>,
}

// the words of the frames t:t + 4 of a pixel, its word of frame 0 at index; frames from n_frames on read the last frame
fn load_words4(index: u32, t: u32) -> vec4<u32> {
    let step = tile_width / pixels_per_word;
    let last = n_frames - 1u;
    return vec4<u32>(
        movie_word(index + min(t, last) * step),
        movie_word(index + min(t + 1u, last) * step),
        movie_word(index + min(t + 2u, last) * step),
        movie_word(index + min(t + 3u, last) * step),
    );
}

fn load_words(index: u32, t: u32) -> Words {
    return Words(
        load_words4(index, t),
        load_words4(index, t + 4u),
        load_words4(index, t + 8u),
        load_words4(index, t + 12u),
    );
}

// the normalized values of the frames t:t + 4 of the pixel of column col
fn movie_values4(words: vec4<u32>, col: u32, mean: f32, noise_std: f32, t: u32) -> vec4<f32> {
    let x = vec4<f32>(
        word_value(words.x, col),
        word_value(words.y, col),
        word_value(words.z, col),
        word_value(words.w, col),
    );
    let y = (x - mean) / noise_std;
    return select(y, vec4<f32>(), vec4<u32>(t) + vec4<u32>(0u, 1u, 2u, 3u) >= vec4<u32>(n_frames));
}

fn movie_frames(words: Words, col: u32, mean: f32, noise_std: f32, t: u32) -> Frames {
    return Frames(
        movie_values4(words.w0, col, mean, noise_std, t),
        movie_values4(words.w1, col, mean, noise_std, t + 4u),
        movie_values4(words.w2, col, mean, noise_std, t + 8u),
        movie_values4(words.w3, col, mean, noise_std, t + 12u),
    );
}

fn noise_values4(seed: u32, p: u32, t: u32) -> vec4<f32> {
    let i = (p * n_frames_padded + t) / 2u;
    let y = vec4<f32>(standard_normal_pair(seed, i), standard_normal_pair(seed, i + 1u));
    return select(y, vec4<f32>(), vec4<u32>(t) + vec4<u32>(0u, 1u, 2u, 3u) >= vec4<u32>(n_frames));
}

fn noise_frames(seed: u32, p: u32, t: u32) -> Frames {
    return Frames(
        noise_values4(seed, p, t),
        noise_values4(seed, p, t + 4u),
        noise_values4(seed, p, t + 8u),
        noise_values4(seed, p, t + 12u),
    );
}

// 4 columns plus their products with 4 frames y, in the order of the frames: w_i the 4 frames of column i
fn add_frames4(x: vec4<f32>, y: vec4<f32>, w0: vec4<f32>, w1: vec4<f32>, w2: vec4<f32>, w3: vec4<f32>) -> vec4<f32> {
    var s = fma(vec4<f32>(y.x), vec4<f32>(w0.x, w1.x, w2.x, w3.x), x);
    s = fma(vec4<f32>(y.y), vec4<f32>(w0.y, w1.y, w2.y, w3.y), s);
    s = fma(vec4<f32>(y.z), vec4<f32>(w0.z, w1.z, w2.z, w3.z), s);
    return fma(vec4<f32>(y.w), vec4<f32>(w0.w, w1.w, w2.w, w3.w), s);
}

// 4 columns of the two pixels of an invocation
struct Vec4Pair {
    first: vec4<f32>,
    second: vec4<f32>,
}

// 4 columns of two pixels, x0 and x1, plus their products with 16 frames of each, y0 and y1, each vec4 of w loaded
// once for both: index the vec4 of w of the first frame of the first column
fn add_frames16(x0: vec4<f32>, x1: vec4<f32>, y0: Frames, y1: Frames, index: u32) -> Vec4Pair {
    let i1 = index + n_frames4;
    let i2 = index + 2u * n_frames4;
    let i3 = index + 3u * n_frames4;
    var w0 = w[index];
    var w1 = w[i1];
    var w2 = w[i2];
    var w3 = w[i3];
    var s0 = add_frames4(x0, y0.f0, w0, w1, w2, w3);
    var s1 = add_frames4(x1, y1.f0, w0, w1, w2, w3);
    w0 = w[index + 1u];
    w1 = w[i1 + 1u];
    w2 = w[i2 + 1u];
    w3 = w[i3 + 1u];
    s0 = add_frames4(s0, y0.f1, w0, w1, w2, w3);
    s1 = add_frames4(s1, y1.f1, w0, w1, w2, w3);
    w0 = w[index + 2u];
    w1 = w[i1 + 2u];
    w2 = w[i2 + 2u];
    w3 = w[i3 + 2u];
    s0 = add_frames4(s0, y0.f2, w0, w1, w2, w3);
    s1 = add_frames4(s1, y1.f2, w0, w1, w2, w3);
    w0 = w[index + 3u];
    w1 = w[i1 + 3u];
    w2 = w[i2 + 3u];
    w3 = w[i3 + 3u];
    s0 = add_frames4(s0, y0.f3, w0, w1, w2, w3);
    s1 = add_frames4(s1, y1.f3, w0, w1, w2, w3);
    return Vec4Pair(s0, s1);
}

// the columns of two pixels of block b plus their products with the 16 frames from 4 t4 of each, y0 and y1
fn add_step(x: ColumnsPair, y0: Frames, y1: Frames, b: u32, t4: u32) -> ColumnsPair {
    let index = b * 4u * n_columns4 * n_frames4 + t4;
    let column4 = 4u * n_frames4;
    var z = x;
    var sums = add_frames16(x.first.c0, x.second.c0, y0, y1, index);
    z.first.c0 = sums.first;
    z.second.c0 = sums.second;
    if (n_columns4 > 1u) {
        sums = add_frames16(x.first.c1, x.second.c1, y0, y1, index + column4);
        z.first.c1 = sums.first;
        z.second.c1 = sums.second;
    }
    if (n_columns4 > 2u) {
        sums = add_frames16(x.first.c2, x.second.c2, y0, y1, index + 2u * column4);
        z.first.c2 = sums.first;
        z.second.c2 = sums.second;
    }
    if (n_columns4 > 3u) {
        sums = add_frames16(x.first.c3, x.second.c3, y0, y1, index + 3u * column4);
        z.first.c3 = sums.first;
        z.second.c3 = sums.second;
    }
    if (n_columns4 > 4u) {
        sums = add_frames16(x.first.c4, x.second.c4, y0, y1, index + 4u * column4);
        z.first.c4 = sums.first;
        z.second.c4 = sums.second;
    }
    if (n_columns4 > 5u) {
        sums = add_frames16(x.first.c5, x.second.c5, y0, y1, index + 5u * column4);
        z.first.c5 = sums.first;
        z.second.c5 = sums.second;
    }
    if (n_columns4 > 6u) {
        sums = add_frames16(x.first.c6, x.second.c6, y0, y1, index + 6u * column4);
        z.first.c6 = sums.first;
        z.second.c6 = sums.second;
    }
    return z;
}

fn store_split_sums(x: Columns, index: u32) {
    split_sums[index] = x.c0;
    if (n_columns4 > 1u) {
        split_sums[index + 1u] = x.c1;
    }
    if (n_columns4 > 2u) {
        split_sums[index + 2u] = x.c2;
    }
    if (n_columns4 > 3u) {
        split_sums[index + 3u] = x.c3;
    }
    if (n_columns4 > 4u) {
        split_sums[index + 4u] = x.c4;
    }
    if (n_columns4 > 5u) {
        split_sums[index + 5u] = x.c5;
    }
    if (n_columns4 > 6u) {
        split_sums[index + 6u] = x.c6;
    }
}

// one invocation per two pixels p0 and p0 + wg_size of the chunks of 2 wg_size pixels of the blocks, workgroup (x, y)
// chunk x of the dispatch over split y of the frames, into split_sums. The frames in steps of 16, with prefetch_words
// the words of the next step loaded during the products of a step.
@compute @workgroup_size(wg_size)
fn block_sketch(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let chunk = chunks[wid.x];
    let b = chunk.x;
    let p0 = chunk.y + lid;
    if (p0 >= n_pixels) {
        return;
    }
    // the second pixel, or the first one again if the second one is beyond the block; then its sums are not stored
    let has_p1 = p0 + wg_size < n_pixels;
    let p1 = select(p0, p0 + wg_size, has_p1);
    let offset = block_offsets[b];
    let pixel0 = offset + (p0 / block_width) * frame_width + p0 % block_width;
    let pixel1 = offset + (p1 / block_width) * frame_width + p1 % block_width;
    let col0 = pixel0 % frame_width;
    let col1 = pixel1 % frame_width;
    // the steps of 16 frames of the split
    let first_step = 64u * wid.y;
    let last_step = min(first_step + 64u, (n_frames_padded + 15u) / 16u);
    var mean0 = 0.0;
    var noise_std0 = 1.0;
    var mean1 = 0.0;
    var noise_std1 = 1.0;
    var index0 = 0u;
    var index1 = 0u;
    var next0: Words;
    var next1: Words;
    if (!noise) {
        mean0 = pixel_mean[pixel0];
        noise_std0 = pixel_noise_std[pixel0];
        mean1 = pixel_mean[pixel1];
        noise_std1 = pixel_noise_std[pixel1];
        index0 = word_index(0u, pixel0 / frame_width, col0);
        index1 = word_index(0u, pixel1 / frame_width, col1);
        if (prefetch_words) {
            next0 = load_words(index0, 16u * first_step);
            next1 = load_words(index1, 16u * first_step);
        }
    }

    var sum16: ColumnsPair;
    var sum: ColumnsPair;
    for (var s = first_step; s < last_step; s++) {
        let t = 16u * s;
        var y0: Frames;
        var y1: Frames;
        if (noise) {
            y0 = noise_frames(offset, p0, t);
            y1 = noise_frames(offset, p1, t);
        } else {
            var words0 = next0;
            var words1 = next1;
            if (prefetch_words) {
                next0 = load_words(index0, t + 16u);
                next1 = load_words(index1, t + 16u);
            } else {
                words0 = load_words(index0, t);
                words1 = load_words(index1, t);
            }
            y0 = movie_frames(words0, col0, mean0, noise_std0, t);
            y1 = movie_frames(words1, col1, mean1, noise_std1, t);
        }
        sum = add_step(sum, y0, y1, b, 4u * s);
        if (s % 4u == 3u) {
            sum16 = add_columns_pair(sum16, sum);
            sum = ColumnsPair();
        }
    }
    let index = (wid.y * nwg.x + wid.x) * 2u * wg_size + lid;
    store_split_sums(add_columns(sum16.first, sum.first), index * n_columns4);
    if (has_p1) {
        store_split_sums(add_columns(sum16.second, sum.second), (index + wg_size) * n_columns4);
    }
}

// out_sketch of the chunks of a dispatch of block_sketch: the sum of the splits of each vec4 of split_sums, in order.
// Workgroup (x, y) computes the vec4s wg_size y:wg_size (y + 1) of chunk x, n_columns4 of each pixel of the chunk
@compute @workgroup_size(wg_size)
fn sketch_split_sums(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    let j = wid.y * wg_size + lid;
    let pixel = j / n_columns4;
    let chunk = chunks[wid.x];
    if (pixel >= 2u * wg_size || chunk.y + pixel >= n_pixels) {
        return;
    }
    // the vec4s of a split, and the index of this one in a split
    let n = nwg.x * 2u * wg_size * n_columns4;
    let i = wid.x * 2u * wg_size * n_columns4 + j;
    var sum = vec4<f32>();
    for (var split = 0u; split < n_splits; split++) {
        sum += split_sums[split * n + i];
    }
    out_sketch[(chunk.x * n_pixels + chunk.y + pixel) * n_columns4 + j % n_columns4] = sum;
}

// the row of w of a pixel, the vec4s w[index:index + n_columns4]
fn load_w_row(index: u32) -> Columns {
    var w_row: Columns;
    w_row.c0 = w[index];
    if (n_columns4 > 1u) {
        w_row.c1 = w[index + 1u];
    }
    if (n_columns4 > 2u) {
        w_row.c2 = w[index + 2u];
    }
    if (n_columns4 > 3u) {
        w_row.c3 = w[index + 3u];
    }
    if (n_columns4 > 4u) {
        w_row.c4 = w[index + 4u];
    }
    if (n_columns4 > 5u) {
        w_row.c5 = w[index + 5u];
    }
    if (n_columns4 > 6u) {
        w_row.c6 = w[index + 6u];
    }
    return w_row;
}

// x + y w_row
fn add_pixel(x: Columns, y: f32, w_row: Columns) -> Columns {
    let y4 = vec4<f32>(y);
    var z = x;
    z.c0 = fma(y4, w_row.c0, x.c0);
    if (n_columns4 > 1u) {
        z.c1 = fma(y4, w_row.c1, x.c1);
    }
    if (n_columns4 > 2u) {
        z.c2 = fma(y4, w_row.c2, x.c2);
    }
    if (n_columns4 > 3u) {
        z.c3 = fma(y4, w_row.c3, x.c3);
    }
    if (n_columns4 > 4u) {
        z.c4 = fma(y4, w_row.c4, x.c4);
    }
    if (n_columns4 > 5u) {
        z.c5 = fma(y4, w_row.c5, x.c5);
    }
    if (n_columns4 > 6u) {
        z.c6 = fma(y4, w_row.c6, x.c6);
    }
    return z;
}

// the words of 32 pixels of a row of a frame, see load_row_pixels; those of the pixels beyond the block are not used
struct RowWords {
    w0: vec4<u32>,
    w1: vec4<u32>,
    w2: vec4<u32>,
    w3: vec4<u32>,
    w4: vec4<u32>,
    w5: vec4<u32>,
    w6: vec4<u32>,
    w7: vec4<u32>,
}

// the words i:i + 4 of load_row
fn load_row_words4(t: u32, row: u32, col: u32, i: u32) -> vec4<u32> {
    return vec4<u32>(
        movie_word(word_index(t, row, col + i * pixels_per_word)),
        movie_word(word_index(t, row, col + (i + 1u) * pixels_per_word)),
        movie_word(word_index(t, row, col + (i + 2u) * pixels_per_word)),
        movie_word(word_index(t, row, col + (i + 3u) * pixels_per_word)),
    );
}

// the words that hold the pixels col:col + 32 of a row of frame t, word i the one of pixel col + i pixels_per_word
fn load_row(t: u32, row: u32, col: u32) -> RowWords {
    return RowWords(
        load_row_words4(t, row, col, 0u),
        load_row_words4(t, row, col, 4u),
        load_row_words4(t, row, col, 8u),
        load_row_words4(t, row, col, 12u),
        load_row_words4(t, row, col, 16u),
        load_row_words4(t, row, col, 20u),
        load_row_words4(t, row, col, 24u),
        load_row_words4(t, row, col, 28u),
    );
}

// words of int16 values from an odd column: the second pixel of each word and the first of the next one
fn realigned4(x: vec4<u32>, next: u32) -> vec4<u32> {
    return (x >> vec4<u32>(16u)) | (vec4<u32>(x.yzw, next) << vec4<u32>(16u));
}

// the words of the int16 values of 32 pixels from an odd column col, word i the pixels col + 2 i and col + 2 i + 1
fn realigned(x: RowWords) -> RowWords {
    return RowWords(
        realigned4(x.w0, x.w1.x),
        realigned4(x.w1, x.w2.x),
        realigned4(x.w2, x.w3.x),
        realigned4(x.w3, x.w4.x),
        x.w4,
        x.w5,
        x.w6,
        x.w7,
    );
}

// the words of the pixels col:col + 32 of a row of frame t: word i the int16 values of pixels col + 2 i and col + 2 i
// + 1, the first one in the low 16 bits, or the float32 value of pixel col + i
fn load_row_pixels(t: u32, row: u32, col: u32) -> RowWords {
    let words = load_row(t, row, col);
    if (int16_values && col % 2u == 1u) {
        return realigned(words);
    }
    return words;
}

fn row_word(x: RowWords, k: u32) -> u32 {
    switch (k / 4u) {
        case 0u: {
            return x.w0[k % 4u];
        }
        case 1u: {
            return x.w1[k % 4u];
        }
        case 2u: {
            return x.w2[k % 4u];
        }
        case 3u: {
            return x.w3[k % 4u];
        }
        case 4u: {
            return x.w4[k % 4u];
        }
        case 5u: {
            return x.w5[k % 4u];
        }
        case 6u: {
            return x.w6[k % 4u];
        }
        default: {
            return x.w7[k % 4u];
        }
    }
}

// x plus pixel j0 + k of a row of the block in two frames if it is in the block: words0 and words1 the words of the
// pixels j0:j0 + 32 of the row in each frame (load_row_pixels), pixel the index of pixel j0 in a frame of movie, index
// the vec4 of w of pixel j0. The row of w, the mean and the noise std of the pixel are loaded once for both frames.
fn add_row_pixel(
    x: ColumnsPair,
    words0: RowWords,
    words1: RowWords,
    j0: u32,
    k: u32,
    pixel: u32,
    index: u32,
) -> ColumnsPair {
    if (block_width > j0 + k) {
        let p = pixel + k;
        let mean = pixel_mean[p];
        let noise_std = pixel_noise_std[p];
        let w_row = load_w_row(index + k * n_columns4);
        let y0 = (word_value(row_word(words0, k / pixels_per_word), k) - mean) / noise_std;
        let y1 = (word_value(row_word(words1, k / pixels_per_word), k) - mean) / noise_std;
        return ColumnsPair(add_pixel(x.first, y0, w_row), add_pixel(x.second, y1, w_row));
    }
    return x;
}

fn add_row_pixels4(
    x: ColumnsPair,
    words0: RowWords,
    words1: RowWords,
    j0: u32,
    k: u32,
    pixel: u32,
    index: u32,
) -> ColumnsPair {
    var z = add_row_pixel(x, words0, words1, j0, k, pixel, index);
    z = add_row_pixel(z, words0, words1, j0, k + 1u, pixel, index);
    z = add_row_pixel(z, words0, words1, j0, k + 2u, pixel, index);
    return add_row_pixel(z, words0, words1, j0, k + 3u, pixel, index);
}

// x plus the pixels j0:j0 + 32 of a row of the block that are in the block, in order, in two frames, see add_row_pixel
fn add_row(x: ColumnsPair, words0: RowWords, words1: RowWords, j0: u32, pixel: u32, index: u32) -> ColumnsPair {
    var z = add_row_pixels4(x, words0, words1, j0, 0u, pixel, index);
    z = add_row_pixels4(z, words0, words1, j0, 4u, pixel, index);
    z = add_row_pixels4(z, words0, words1, j0, 8u, pixel, index);
    z = add_row_pixels4(z, words0, words1, j0, 12u, pixel, index);
    z = add_row_pixels4(z, words0, words1, j0, 16u, pixel, index);
    z = add_row_pixels4(z, words0, words1, j0, 20u, pixel, index);
    z = add_row_pixels4(z, words0, words1, j0, 24u, pixel, index);
    return add_row_pixels4(z, words0, words1, j0, 28u, pixel, index);
}

fn store_projection(x: vec4<f32>, b: u32, j4: u32, t: u32) {
    let row = b * 4u * n_columns4 + 4u * j4;
    out_projection[row * n_frames_padded + t] = x.x;
    out_projection[(row + 1u) * n_frames_padded + t] = x.y;
    out_projection[(row + 2u) * n_frames_padded + t] = x.z;
    out_projection[(row + 3u) * n_frames_padded + t] = x.w;
}

// the columns x of frame t of block b
fn store_projection_columns(x: Columns, b: u32, t: u32) {
    store_projection(x.c0, b, 0u, t);
    if (n_columns4 > 1u) {
        store_projection(x.c1, b, 1u, t);
    }
    if (n_columns4 > 2u) {
        store_projection(x.c2, b, 2u, t);
    }
    if (n_columns4 > 3u) {
        store_projection(x.c3, b, 3u, t);
    }
    if (n_columns4 > 4u) {
        store_projection(x.c4, b, 4u, t);
    }
    if (n_columns4 > 5u) {
        store_projection(x.c5, b, 5u, t);
    }
    if (n_columns4 > 6u) {
        store_projection(x.c6, b, 6u, t);
    }
}

// one invocation per two frames t0 and t0 + wg_size, workgroup x the blocks, workgroup y the chunks of 2 wg_size
// frames; each invocation loads the words of its frames of each row of the block (at most 64 pixels wide), with
// prefetch_rows the next row's during the products of a row
@compute @workgroup_size(wg_size)
fn block_projection(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let b = wid.x;
    let t0 = wid.y * 2u * wg_size + lid;
    let t1 = t0 + wg_size;
    let offset = block_offsets[b];
    let first_row = offset / frame_width;
    let col = offset % frame_width;
    // frames beyond the movie read its last frame, their sums are not stored
    let t0_load = min(t0, n_frames - 1u);
    let t1_load = min(t1, n_frames - 1u);

    var total: ColumnsPair;
    var next0: RowWords;
    var next1: RowWords;
    var next_right0: RowWords;
    var next_right1: RowWords;
    if (prefetch_rows) {
        next0 = load_row_pixels(t0_load, first_row, col);
        next1 = load_row_pixels(t1_load, first_row, col);
        if (block_width > 32u) {
            next_right0 = load_row_pixels(t0_load, first_row, col + 32u);
            next_right1 = load_row_pixels(t1_load, first_row, col + 32u);
        }
    }
    for (var row = 0u; row < block_height; row++) {
        var words0 = next0;
        var words1 = next1;
        var words_right0 = next_right0;
        var words_right1 = next_right1;
        if (prefetch_rows) {
            let next_row = first_row + min(row + 1u, block_height - 1u);
            next0 = load_row_pixels(t0_load, next_row, col);
            next1 = load_row_pixels(t1_load, next_row, col);
            if (block_width > 32u) {
                next_right0 = load_row_pixels(t0_load, next_row, col + 32u);
                next_right1 = load_row_pixels(t1_load, next_row, col + 32u);
            }
        } else {
            words0 = load_row_pixels(t0_load, first_row + row, col);
            words1 = load_row_pixels(t1_load, first_row + row, col);
            if (block_width > 32u) {
                words_right0 = load_row_pixels(t0_load, first_row + row, col + 32u);
                words_right1 = load_row_pixels(t1_load, first_row + row, col + 32u);
            }
        }
        let pixel = offset + row * frame_width;
        let index = (b * n_pixels + row * block_width) * n_columns4;
        var row_sum = add_row(ColumnsPair(), words0, words1, 0u, pixel, index);
        if (block_width > 32u) {
            row_sum = add_row(row_sum, words_right0, words_right1, 32u, pixel + 32u, index + 32u * n_columns4);
        }
        total = add_columns_pair(total, row_sum);
    }

    if (t0 < n_frames) {
        store_projection_columns(total.first, b, t0);
    }
    if (t1 < n_frames) {
        store_projection_columns(total.second, b, t1);
    }
}

// the projection of noise: one invocation per pair of frames, workgroup x the chunks of 2 wg_size frames, workgroup y
// the blocks, the values generated where they are used
@compute @workgroup_size(wg_size)
fn noise_projection(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let b = wid.y;
    let t = 2u * (wid.x * wg_size + lid);
    let seed = block_offsets[b];
    // the sums in registers, as in block_projection: with arrays that loops index, the RTX A1000 took 28 times longer
    var total: ColumnsPair;
    for (var row = 0u; row < block_height; row++) {
        // zeroed for each row explicitly: naga does not zero a var declared in a loop body in each iteration
        var row_sum = ColumnsPair();
        for (var c = 0u; c < block_width; c++) {
            let p = row * block_width + c;
            let y = standard_normal_pair(seed, (p * n_frames_padded + t) / 2u);
            let w_row = load_w_row((b * n_pixels + p) * n_columns4);
            row_sum = ColumnsPair(add_pixel(row_sum.first, y.x, w_row), add_pixel(row_sum.second, y.y, w_row));
        }
        total = add_columns_pair(total, row_sum);
    }
    if (t < n_frames) {
        store_projection_columns(total.first, b, t);
    }
    if (t + 1u < n_frames) {
        store_projection_columns(total.second, b, t + 1u);
    }
}
