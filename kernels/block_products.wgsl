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
// its values are the same for a whole workgroup. The sums are blocked: over 64 frames, 16 of them and in total, over a
// row of the block and in total.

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
// block_sketch: the block and the first pixel in it of the wg_size pixels of each workgroup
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

// 4 columns plus their products with 16 frames: index the vec4 of w of the first frame of the first column
fn add_frames16(x: vec4<f32>, y: Frames, index: u32) -> vec4<f32> {
    let i1 = index + n_frames4;
    let i2 = index + 2u * n_frames4;
    let i3 = index + 3u * n_frames4;
    var s = add_frames4(x, y.f0, w[index], w[i1], w[i2], w[i3]);
    s = add_frames4(s, y.f1, w[index + 1u], w[i1 + 1u], w[i2 + 1u], w[i3 + 1u]);
    s = add_frames4(s, y.f2, w[index + 2u], w[i1 + 2u], w[i2 + 2u], w[i3 + 2u]);
    return add_frames4(s, y.f3, w[index + 3u], w[i1 + 3u], w[i2 + 3u], w[i3 + 3u]);
}

// the columns of a pixel of block b plus their products with the 16 frames from 4 t4
fn add_step(x: Columns, y: Frames, b: u32, t4: u32) -> Columns {
    let index = b * 4u * n_columns4 * n_frames4 + t4;
    let column4 = 4u * n_frames4;
    var z = x;
    z.c0 = add_frames16(x.c0, y, index);
    if (n_columns4 > 1u) {
        z.c1 = add_frames16(x.c1, y, index + column4);
    }
    if (n_columns4 > 2u) {
        z.c2 = add_frames16(x.c2, y, index + 2u * column4);
    }
    if (n_columns4 > 3u) {
        z.c3 = add_frames16(x.c3, y, index + 3u * column4);
    }
    if (n_columns4 > 4u) {
        z.c4 = add_frames16(x.c4, y, index + 4u * column4);
    }
    if (n_columns4 > 5u) {
        z.c5 = add_frames16(x.c5, y, index + 5u * column4);
    }
    if (n_columns4 > 6u) {
        z.c6 = add_frames16(x.c6, y, index + 6u * column4);
    }
    return z;
}

fn store_sketch(x: Columns, index: u32) {
    out_sketch[index] = x.c0;
    if (n_columns4 > 1u) {
        out_sketch[index + 1u] = x.c1;
    }
    if (n_columns4 > 2u) {
        out_sketch[index + 2u] = x.c2;
    }
    if (n_columns4 > 3u) {
        out_sketch[index + 3u] = x.c3;
    }
    if (n_columns4 > 4u) {
        out_sketch[index + 4u] = x.c4;
    }
    if (n_columns4 > 5u) {
        out_sketch[index + 5u] = x.c5;
    }
    if (n_columns4 > 6u) {
        out_sketch[index + 6u] = x.c6;
    }
}

// one invocation per pixel of the chunks of wg_size pixels of the blocks, workgroup x the chunks. The frames in steps
// of 16, the words of the next step loaded during the products of a step.
@compute @workgroup_size(wg_size)
fn block_sketch(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let chunk = chunks[wid.x];
    let b = chunk.x;
    let p = chunk.y + lid;
    if (p >= n_pixels) {
        return;
    }
    let offset = block_offsets[b];
    let pixel = offset + (p / block_width) * frame_width + p % block_width;
    let col = pixel % frame_width;
    var mean = 0.0;
    var noise_std = 1.0;
    var index = 0u;
    var next: Words;
    if (!noise) {
        mean = pixel_mean[pixel];
        noise_std = pixel_noise_std[pixel];
        index = word_index(0u, pixel / frame_width, col);
        next = load_words(index, 0u);
    }

    var total: Columns;
    var sum16: Columns;
    var sum: Columns;
    let n_steps = (n_frames_padded + 15u) / 16u;
    for (var s = 0u; s < n_steps; s++) {
        let t = 16u * s;
        var y: Frames;
        if (noise) {
            y = noise_frames(offset, p, t);
        } else {
            let words = next;
            next = load_words(index, t + 16u);
            y = movie_frames(words, col, mean, noise_std, t);
        }
        sum = add_step(sum, y, b, 4u * s);
        if (s % 4u == 3u) {
            sum16 = add_columns(sum16, sum);
            sum = Columns();
            if (s % 64u == 63u) {
                total = add_columns(total, sum16);
                sum16 = Columns();
            }
        }
    }
    store_sketch(add_columns(total, add_columns(sum16, sum)), (b * n_pixels + p) * n_columns4);
}

// x + y w[index:index + n_columns4]
fn add_pixel(x: Columns, y: f32, index: u32) -> Columns {
    let y4 = vec4<f32>(y);
    var z = x;
    z.c0 = fma(y4, w[index], x.c0);
    if (n_columns4 > 1u) {
        z.c1 = fma(y4, w[index + 1u], x.c1);
    }
    if (n_columns4 > 2u) {
        z.c2 = fma(y4, w[index + 2u], x.c2);
    }
    if (n_columns4 > 3u) {
        z.c3 = fma(y4, w[index + 3u], x.c3);
    }
    if (n_columns4 > 4u) {
        z.c4 = fma(y4, w[index + 4u], x.c4);
    }
    if (n_columns4 > 5u) {
        z.c5 = fma(y4, w[index + 5u], x.c5);
    }
    if (n_columns4 > 6u) {
        z.c6 = fma(y4, w[index + 6u], x.c6);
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

// x plus pixel j0 + k of a row of the block if it is in the block: words the words of the pixels j0:j0 + 32 of the
// row (load_row_pixels), pixel the index of pixel j0 in a frame of movie, index the vec4 of w of pixel j0
fn add_row_pixel(x: Columns, words: RowWords, j0: u32, k: u32, pixel: u32, index: u32) -> Columns {
    if (block_width > j0 + k) {
        let p = pixel + k;
        let y = (word_value(row_word(words, k / pixels_per_word), k) - pixel_mean[p]) / pixel_noise_std[p];
        return add_pixel(x, y, index + k * n_columns4);
    }
    return x;
}

fn add_row_pixels4(x: Columns, words: RowWords, j0: u32, k: u32, pixel: u32, index: u32) -> Columns {
    var z = add_row_pixel(x, words, j0, k, pixel, index);
    z = add_row_pixel(z, words, j0, k + 1u, pixel, index);
    z = add_row_pixel(z, words, j0, k + 2u, pixel, index);
    return add_row_pixel(z, words, j0, k + 3u, pixel, index);
}

// x plus the pixels j0:j0 + 32 of a row of the block that are in the block, in order, see add_row_pixel
fn add_row(x: Columns, words: RowWords, j0: u32, pixel: u32, index: u32) -> Columns {
    var z = add_row_pixels4(x, words, j0, 0u, pixel, index);
    z = add_row_pixels4(z, words, j0, 4u, pixel, index);
    z = add_row_pixels4(z, words, j0, 8u, pixel, index);
    z = add_row_pixels4(z, words, j0, 12u, pixel, index);
    z = add_row_pixels4(z, words, j0, 16u, pixel, index);
    z = add_row_pixels4(z, words, j0, 20u, pixel, index);
    z = add_row_pixels4(z, words, j0, 24u, pixel, index);
    return add_row_pixels4(z, words, j0, 28u, pixel, index);
}

fn store_projection(x: vec4<f32>, b: u32, j4: u32, t: u32) {
    let row = b * 4u * n_columns4 + 4u * j4;
    out_projection[row * n_frames_padded + t] = x.x;
    out_projection[(row + 1u) * n_frames_padded + t] = x.y;
    out_projection[(row + 2u) * n_frames_padded + t] = x.z;
    out_projection[(row + 3u) * n_frames_padded + t] = x.w;
}

// one invocation per frame, workgroup x the blocks, workgroup y the chunks of wg_size frames; each invocation loads the
// words of its frame of each row of the block (at most 64 pixels wide), the next row's during the products of a row
@compute @workgroup_size(wg_size)
fn block_projection(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let b = wid.x;
    let t = wid.y * wg_size + lid;
    let offset = block_offsets[b];
    let first_row = offset / frame_width;
    let col = offset % frame_width;
    // frames beyond the movie read its last frame, their sums are not stored
    let t_load = min(t, n_frames - 1u);

    var total: Columns;
    var next = load_row_pixels(t_load, first_row, col);
    var next_right: RowWords;
    if (block_width > 32u) {
        next_right = load_row_pixels(t_load, first_row, col + 32u);
    }
    for (var row = 0u; row < block_height; row++) {
        let words = next;
        let words_right = next_right;
        let next_row = first_row + min(row + 1u, block_height - 1u);
        next = load_row_pixels(t_load, next_row, col);
        if (block_width > 32u) {
            next_right = load_row_pixels(t_load, next_row, col + 32u);
        }
        let pixel = offset + row * frame_width;
        let index = (b * n_pixels + row * block_width) * n_columns4;
        var row_sum = add_row(Columns(), words, 0u, pixel, index);
        if (block_width > 32u) {
            row_sum = add_row(row_sum, words_right, 32u, pixel + 32u, index + 32u * n_columns4);
        }
        total = add_columns(total, row_sum);
    }

    if (t < n_frames) {
        store_projection(total.c0, b, 0u, t);
        if (n_columns4 > 1u) {
            store_projection(total.c1, b, 1u, t);
        }
        if (n_columns4 > 2u) {
            store_projection(total.c2, b, 2u, t);
        }
        if (n_columns4 > 3u) {
            store_projection(total.c3, b, 3u, t);
        }
        if (n_columns4 > 4u) {
            store_projection(total.c4, b, 4u, t);
        }
        if (n_columns4 > 5u) {
            store_projection(total.c5, b, 5u, t);
        }
        if (n_columns4 > 6u) {
            store_projection(total.c6, b, 6u, t);
        }
    }
}

// the projection of noise: one invocation per pair of frames, workgroup x the chunks of 2 wg_size frames, workgroup y
// the blocks, the values generated where they are used
@compute @workgroup_size(wg_size)
fn noise_projection(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let b = wid.y;
    let t = 2u * (wid.x * wg_size + lid);
    let seed = block_offsets[b];

    var total0: array<vec4<f32>, max_columns4>;
    var total1: array<vec4<f32>, max_columns4>;
    // zeroed for each row explicitly: naga does not zero a var declared in a loop body in each iteration
    var row_sum0: array<vec4<f32>, max_columns4>;
    var row_sum1: array<vec4<f32>, max_columns4>;
    for (var row = 0u; row < block_height; row++) {
        for (var j4 = 0u; j4 < n_columns4; j4++) {
            row_sum0[j4] = vec4<f32>();
            row_sum1[j4] = vec4<f32>();
        }
        for (var c = 0u; c < block_width; c++) {
            let p = row * block_width + c;
            let y = standard_normal_pair(seed, (p * n_frames_padded + t) / 2u);
            let w_row = (b * n_pixels + p) * n_columns4;
            for (var j4 = 0u; j4 < n_columns4; j4++) {
                let w4 = w[w_row + j4];
                row_sum0[j4] = fma(vec4<f32>(y.x), w4, row_sum0[j4]);
                row_sum1[j4] = fma(vec4<f32>(y.y), w4, row_sum1[j4]);
            }
        }
        for (var j4 = 0u; j4 < n_columns4; j4++) {
            total0[j4] += row_sum0[j4];
            total1[j4] += row_sum1[j4];
        }
    }

    for (var j4 = 0u; j4 < n_columns4; j4++) {
        let row = b * 4u * n_columns4 + 4u * j4;
        if (t < n_frames) {
            out_projection[row * n_frames_padded + t] = total0[j4].x;
            out_projection[(row + 1u) * n_frames_padded + t] = total0[j4].y;
            out_projection[(row + 2u) * n_frames_padded + t] = total0[j4].z;
            out_projection[(row + 3u) * n_frames_padded + t] = total0[j4].w;
        }
        if (t + 1u < n_frames) {
            out_projection[row * n_frames_padded + t + 1u] = total1[j4].x;
            out_projection[(row + 1u) * n_frames_padded + t + 1u] = total1[j4].y;
            out_projection[(row + 2u) * n_frames_padded + t + 1u] = total1[j4].z;
            out_projection[(row + 3u) * n_frames_padded + t + 1u] = total1[j4].w;
        }
    }
}
