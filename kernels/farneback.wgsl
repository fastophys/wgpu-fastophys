// Farnebäck's dense optical flow from a template to each image of a group: OpenCV's calcOpticalFlowFarneback(template,
// image, None, 0.5, 3, 100, 15, 5, 0.24, 0) (optflowgf.cpp), with the arguments of the residual optical flow of the
// metrics of a motion correction. Each dispatch runs one step for all params.x images of the group. For each level
// of the pyramid, from the coarsest one:
//
// blur_rows: OpenCV's Gaussian of the level along the rows of each image at full resolution, 2 radius + 1 taps, with
// reflect-101 edges (index -1 is index 1). One invocation per pixel.
//
// resize_level: the Gaussian along the columns at the 2 x 2 source pixels of each pixel of the level, then OpenCV's
// bilinear resize (INTER_LINEAR, the rows first): the level image, minus the level image of the template if relative.
// One invocation per pixel of the level.
//
// polynomial_expansion: OpenCV's FarnebackPolyExp with poly_n 5: per pixel the coefficients of y, x, y^2, x^2 and xy,
// plus those of the template if relative. The expansion is linear: the expansion of the image minus the template plus
// that of the template is the expansion of the image, and the differences are small values, whose float32 sums cancel
// less. One workgroup per square of 16 x 16 pixels of the level, with the 5 pixels around it in workgroup memory.
//
// update_matrices: the flow of the coarser level resized bilinearly and doubled, or 0 at the coarsest level, then
// OpenCV's FarnebackUpdateMatrices: per pixel the 5 values G11, G12, G22, h1, h2 of matM. One invocation per pixel.
//
// box_columns and box_rows_solve: one iteration of OpenCV's FarnebackUpdateFlow_Blur: the sums of matM over a window
// of 101 x 101 pixels with replicated edges, the flow of each pixel from them, then the matM of the new flow, or the
// flow in the last iteration. OpenCV updates matM in stripes of rows that its sweep no longer reads: one Jacobi step.
// Each invocation sums the windows of 16 consecutive outputs of a line, a run: the values of the run summed backward,
// the 85 values that all 16 windows share, and the values after them summed forward. No sum subtracts, and the order of
// each sum depends only on the position of its output. box_columns: one invocation per run of a column of one plane of
// matM of one image, which reads its 116 values from storage: the invocations of a workgroup read 64 consecutive
// columns of each row, and the runs of a column share their rows through the caches. On the 780M this took half the
// time of a ring buffer of 192 rows of a strip of 16 columns in workgroup memory. box_rows_solve: one workgroup per
// group_rows rows of a tile of tile_cols columns of one image, with the 5 planes of their column sums in workgroup
// memory.

// the input of blur_rows (the images [image, rows, cols], from image params.z on), resize_level (their row blurs) and
// polynomial_expansion (the level images [image, height, width])
@group(0) @binding(0)
var<storage, read> values: array<f32>;
// the output of blur_rows, resize_level and polynomial_expansion ([image, 5, height, width])
@group(0) @binding(1)
var<storage, read_write> results: array<f32>;
// resize_level: the level image of the template [height, width]; polynomial_expansion: its coefficients [5, height,
// width]
@group(0) @binding(2)
var<storage, read> template_values: array<f32>;
// blur_rows and resize_level: the taps of the Gaussian from its center; polynomial_expansion: OpenCV's g, xg and xxg
// from the center, 6 each
@group(0) @binding(3)
var<storage, read> weights: array<f32>;
// resize_level and update_matrices: for each column and then for each row of the level, the first source sample and
// the weight of the next one
@group(0) @binding(4)
var<storage, read> samples: array<vec2<f32>>;
// the coefficients of the template [5, height, width] and of the images [image, 5, height, width]: of y, x, y^2, x^2
// and xy
@group(0) @binding(5)
var<storage, read> template_coefficients: array<f32>;
@group(0) @binding(6)
var<storage, read> coefficients: array<f32>;
// matM [image, 5, height, width]: G11, G12, G22, h1 and h2 of each pixel
@group(0) @binding(7)
var<storage, read_write> matrices: array<f32>;
// the sums of matM over 101 rows [image, 5, height, width]
@group(0) @binding(8)
var<storage, read_write> column_sums: array<f32>;
// the flow [image, 2, height, width], the x and then the y displacement: of the coarser level in update_matrices, of
// the level in box_rows_solve
@group(0) @binding(9)
var<storage, read_write> flow: array<f32>;
// x: the images of the dispatch; y: 1 in the last iteration of box_rows_solve; z: the first image of the input of
// blur_rows
@group(0) @binding(10)
var<uniform> params: vec4<u32>;

// poly_n, 5: the radius of the polynomial expansion, and the side of a square with the pixels around it
const expansion_radius: u32 = 5u;
const expansion_side: u32 = 26u;
// winsize, 100: OpenCV's window of 2 * 50 + 1 values, its scale 1 / 100^2, and the constant of the solve
const half_window: u32 = 50u;
const window: u32 = 101u;
const box_scale: f32 = 1e-4;
const regularization: f32 = 1e-3;
// the windows of an invocation of box_columns and box_rows_solve
const run: u32 = 16u;

// the level, and the images (blur_rows, resize_level) or the coarser level (update_matrices)
override height: u32;
override width: u32;
override source_height: u32 = height;
override source_width: u32 = width;
// blur_rows and resize_level: the Gaussian of the level has 2 radius + 1 taps
override radius: u32 = 1u;
// resize_level and polynomial_expansion: relative to the template
override relative: bool = false;
// update_matrices: the coarsest level, whose initial flow is 0
override coarsest: bool = false;
// polynomial_expansion: OpenCV's ig11, ig03, ig33 and ig55 (FarnebackPrepareGaussian)
override ig11: f32 = 0.0;
override ig03: f32 = 0.0;
override ig33: f32 = 0.0;
override ig55: f32 = 0.0;
// box_rows_solve: its invocations per workgroup, the columns of a tile, a multiple of run, and the rows of a workgroup
override rows_workgroup: u32 = 256u;
override tile_cols: u32 = run;
override group_rows: u32 = 1u;
override n_level: u32 = height * width;
override n_source: u32 = source_height * source_width;
// box_rows_solve: the words of a line in workgroup memory, its tile_cols + 100 values with one word after every 16,
// and the words of the lines of its 5 planes, rounded up to a multiple of 32 bytes
override line_stride: u32 = tile_cols + 2u * half_window + (tile_cols + 2u * half_window) / 16u + 1u;
override lines_size: u32 = (5u * group_rows * line_stride + 7u) / 8u * 8u;

// box_rows_solve, at most 16 KiB
var<workgroup> lines: array<f32, lines_size>;
// polynomial_expansion: the square and the 5 pixels around it (26 x 26, rounded up to a multiple of 32 bytes), and the
// vertical sums of its 16 rows in each of their columns: of g f, of xg (f below - f above), of xxg (f below + f above)
var<workgroup> expansion_tile: array<f32, 680>;
var<workgroup> column_terms: array<f32, 1248>;

// OpenCV's reflect-101 border of index i on an axis of n values (index -1 is index 1, index n is index n - 2)
fn reflect_101(i: i32, n: u32) -> u32 {
    let last = i32(n) - 1;
    var j = abs(i);
    if (j > last) {
        j = 2 * last - j;
    }
    return u32(clamp(j, 0, last));
}

// one invocation per pixel of each image, index (wid.y nwg.x + wid.x) 256 + li
@compute @workgroup_size(256)
fn blur_rows(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) li: u32,
) {
    let index = (wid.y * nwg.x + wid.x) * 256u + li;
    if (index >= params.x * n_source) {
        return;
    }
    let x = index % source_width;
    let row = params.z * n_source + index - x;
    var sum = weights[0] * values[row + x];
    for (var i = 1u; i <= radius; i++) {
        let left = reflect_101(i32(x) - i32(i), source_width);
        let right = reflect_101(i32(x) + i32(i), source_width);
        sum += weights[i] * (values[row + left] + values[row + right]);
    }
    results[index] = sum;
}

// the Gaussian along the column at row y, column x of the row blur of image
fn column_blur(image: u32, y: u32, x: u32) -> f32 {
    let column = image * n_source + x;
    var sum = weights[0] * values[column + y * source_width];
    for (var i = 1u; i <= radius; i++) {
        let up = reflect_101(i32(y) - i32(i), source_height);
        let down = reflect_101(i32(y) + i32(i), source_height);
        sum += weights[i] * (values[column + up * source_width] + values[column + down * source_width]);
    }
    return sum;
}

// one invocation per pixel of the level of each image, index (wid.y nwg.x + wid.x) 256 + li
@compute @workgroup_size(256)
fn resize_level(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) li: u32,
) {
    let index = (wid.y * nwg.x + wid.x) * 256u + li;
    if (index >= params.x * n_level) {
        return;
    }
    let image = index / n_level;
    let pixel = index % n_level;
    let y = pixel / width;
    let x = pixel % width;
    let column = samples[x];
    let row = samples[width + y];
    let x0 = u32(column.x);
    let y0 = u32(row.x);
    let x1 = min(x0 + 1u, source_width - 1u);
    let y1 = min(y0 + 1u, source_height - 1u);
    let top = column_blur(image, y0, x0) * (1.0 - column.y) + column_blur(image, y0, x1) * column.y;
    let bottom = column_blur(image, y1, x0) * (1.0 - column.y) + column_blur(image, y1, x1) * column.y;
    var value = top * (1.0 - row.y) + bottom * row.y;
    if (relative) {
        value -= template_values[pixel];
    }
    results[index] = value;
}

// one workgroup per square of 16 x 16 pixels of the level of each image, index wid.y nwg.x + wid.x; invocation (x, y)
// for pixel (y, x) of the square
@compute @workgroup_size(16, 16)
fn polynomial_expansion(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_id) lid: vec3u,
    @builtin(local_invocation_index) li: u32,
) {
    let squares_per_row = (width + 15u) / 16u;
    let squares = squares_per_row * ((height + 15u) / 16u);
    let index = wid.y * nwg.x + wid.x;
    if (index >= params.x * squares) {
        return;
    }
    let image = index / squares;
    let square = index % squares;
    let first_row = (square / squares_per_row) * 16u;
    let first_col = (square % squares_per_row) * 16u;
    // the square and the 5 pixels around it, the edge pixels of the level beyond it
    for (var i = li; i < expansion_side * expansion_side; i += 256u) {
        let y = clamp(i32(first_row + i / expansion_side) - i32(expansion_radius), 0, i32(height) - 1);
        let x = clamp(i32(first_col + i % expansion_side) - i32(expansion_radius), 0, i32(width) - 1);
        expansion_tile[i] = values[image * n_level + u32(y) * width + u32(x)];
    }
    workgroupBarrier();
    // OpenCV's vertical part of the convolution, in the 16 rows of the square and the 26 columns of the tile
    for (var i = li; i < 16u * expansion_side; i += 256u) {
        let center = (i / expansion_side + expansion_radius) * expansion_side + i % expansion_side;
        var t0 = expansion_tile[center] * weights[0];
        var t1 = 0.0;
        var t2 = 0.0;
        for (var k = 1u; k <= expansion_radius; k++) {
            let above = expansion_tile[center - k * expansion_side];
            let below = expansion_tile[center + k * expansion_side];
            let p = above + below;
            t0 += weights[k] * p;
            t1 += weights[6u + k] * (below - above);
            t2 += weights[12u + k] * p;
        }
        column_terms[i] = t0;
        column_terms[16u * expansion_side + i] = t1;
        column_terms[32u * expansion_side + i] = t2;
    }
    workgroupBarrier();
    let y = first_row + lid.y;
    let x = first_col + lid.x;
    if (y >= height || x >= width) {
        return;
    }
    // OpenCV's horizontal part: b1 ~ 1, b2 ~ x, b3 ~ y, b4 ~ x^2, b5 ~ y^2, b6 ~ xy
    let center = lid.y * expansion_side + lid.x + expansion_radius;
    var b1 = column_terms[center] * weights[0];
    var b2 = 0.0;
    var b3 = column_terms[16u * expansion_side + center] * weights[0];
    var b4 = 0.0;
    var b5 = column_terms[32u * expansion_side + center] * weights[0];
    var b6 = 0.0;
    for (var k = 1u; k <= expansion_radius; k++) {
        let right0 = column_terms[center + k];
        let left0 = column_terms[center - k];
        let right1 = column_terms[16u * expansion_side + center + k];
        let left1 = column_terms[16u * expansion_side + center - k];
        let right2 = column_terms[32u * expansion_side + center + k];
        let left2 = column_terms[32u * expansion_side + center - k];
        let tg = right0 + left0;
        b1 += tg * weights[k];
        b4 += tg * weights[12u + k];
        b2 += (right0 - left0) * weights[6u + k];
        b3 += (right1 + left1) * weights[k];
        b6 += (right1 - left1) * weights[6u + k];
        b5 += (right2 + left2) * weights[k];
    }
    var r0 = b3 * ig11;
    var r1 = b2 * ig11;
    var r2 = b1 * ig03 + b5 * ig33;
    var r3 = b1 * ig03 + b4 * ig33;
    var r4 = b6 * ig55;
    let pixel = y * width + x;
    if (relative) {
        r0 += template_values[pixel];
        r1 += template_values[n_level + pixel];
        r2 += template_values[2u * n_level + pixel];
        r3 += template_values[3u * n_level + pixel];
        r4 += template_values[4u * n_level + pixel];
    }
    let out = image * 5u * n_level + pixel;
    results[out] = r0;
    results[out + n_level] = r1;
    results[out + 2u * n_level] = r2;
    results[out + 3u * n_level] = r3;
    results[out + 4u * n_level] = r4;
}

// the bilinear value of the plane of the coefficients of an image whose pixel corner has the weights a00, its right
// neighbor a01, the pixel below a10 and the pixel below right a11, in OpenCV's order
fn bilinear_coefficient(corner: u32, a00: f32, a01: f32, a10: f32, a11: f32) -> f32 {
    return a00 * coefficients[corner] + a01 * coefficients[corner + 1u] + a10 * coefficients[corner + width]
        + a11 * coefficients[corner + width + 1u];
}

// OpenCV's weight of FarnebackUpdateMatrices for the pixel i < 5 pixels from an edge
fn edge_weight(i: u32) -> f32 {
    return select(0.4472, 0.14, i < 2u);
}

// OpenCV's FarnebackUpdateMatrices at pixel (y, x) of the level of image with the flow (u, v): its matM from the
// coefficients of the template at the pixel and those of the image at (x + u, y + v), bilinear if the 4 pixels around
// that position are in the level
fn store_matrices(image: u32, y: u32, x: u32, u: f32, v: f32) {
    let pixel = y * width + x;
    let t0 = template_coefficients[pixel];
    let t1 = template_coefficients[n_level + pixel];
    let t2 = template_coefficients[2u * n_level + pixel];
    let t3 = template_coefficients[3u * n_level + pixel];
    let t4 = template_coefficients[4u * n_level + pixel];
    let fx = f32(x) + u;
    let fy = f32(y) + v;
    let x1 = i32(floor(fx));
    let y1 = i32(floor(fy));
    var r2 = 0.0;
    var r3 = 0.0;
    var r4 = t2;
    var r5 = t3;
    var r6 = t4 * 0.5;
    if (x1 >= 0 && x1 < i32(width) - 1 && y1 >= 0 && y1 < i32(height) - 1) {
        let wx = fx - f32(x1);
        let wy = fy - f32(y1);
        let a00 = (1.0 - wx) * (1.0 - wy);
        let a01 = wx * (1.0 - wy);
        let a10 = (1.0 - wx) * wy;
        let a11 = wx * wy;
        let corner = image * 5u * n_level + u32(y1) * width + u32(x1);
        r2 = bilinear_coefficient(corner, a00, a01, a10, a11);
        r3 = bilinear_coefficient(corner + n_level, a00, a01, a10, a11);
        r4 = (t2 + bilinear_coefficient(corner + 2u * n_level, a00, a01, a10, a11)) * 0.5;
        r5 = (t3 + bilinear_coefficient(corner + 3u * n_level, a00, a01, a10, a11)) * 0.5;
        r6 = (t4 + bilinear_coefficient(corner + 4u * n_level, a00, a01, a10, a11)) * 0.25;
    }
    r2 = (t0 - r2) * 0.5;
    r3 = (t1 - r3) * 0.5;
    r2 += r4 * v + r6 * u;
    r3 += r6 * v + r5 * u;
    if (x < 5u || x + 5u >= width || y < 5u || y + 5u >= height) {
        let scale = select(1.0, edge_weight(x), x < 5u) * select(1.0, edge_weight(width - 1u - x), x + 5u >= width)
            * select(1.0, edge_weight(y), y < 5u) * select(1.0, edge_weight(height - 1u - y), y + 5u >= height);
        r2 *= scale;
        r3 *= scale;
        r4 *= scale;
        r5 *= scale;
        r6 *= scale;
    }
    let out = image * 5u * n_level + pixel;
    matrices[out] = r4 * r4 + r6 * r6;
    matrices[out + n_level] = (r4 + r5) * r6;
    matrices[out + 2u * n_level] = r5 * r5 + r6 * r6;
    matrices[out + 3u * n_level] = r4 * r2 + r6 * r3;
    matrices[out + 4u * n_level] = r6 * r2 + r5 * r3;
}

// the bilinear value at the pixel with the column and row samples of the plane of the flow of the coarser level that
// starts at plane, OpenCV's resize
fn coarse_flow(plane: u32, column: vec2<f32>, row: vec2<f32>) -> f32 {
    let x0 = u32(column.x);
    let y0 = u32(row.x);
    let x1 = min(x0 + 1u, source_width - 1u);
    let y1 = min(y0 + 1u, source_height - 1u);
    let top = flow[plane + y0 * source_width + x0] * (1.0 - column.y) + flow[plane + y0 * source_width + x1] * column.y;
    let bottom = flow[plane + y1 * source_width + x0] * (1.0 - column.y)
        + flow[plane + y1 * source_width + x1] * column.y;
    return top * (1.0 - row.y) + bottom * row.y;
}

// one invocation per pixel of the level of each image, index (wid.y nwg.x + wid.x) 256 + li
@compute @workgroup_size(256)
fn update_matrices(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) li: u32,
) {
    let index = (wid.y * nwg.x + wid.x) * 256u + li;
    if (index >= params.x * n_level) {
        return;
    }
    let image = index / n_level;
    let pixel = index % n_level;
    let y = pixel / width;
    let x = pixel % width;
    var u = 0.0;
    var v = 0.0;
    if (!coarsest) {
        // OpenCV: resize(prevFlow, flow, Size(width, height), 0, 0, INTER_LINEAR); flow *= 1./pyrScale
        let column = samples[x];
        let row = samples[width + y];
        u = coarse_flow(image * 2u * n_source, column, row) * 2.0;
        v = coarse_flow((image * 2u + 1u) * n_source, column, row) * 2.0;
    }
    store_matrices(image, y, x, u, v);
}

// the word of position p of line l of box_rows_solve in workgroup memory, after one word for every 16 positions
fn line_address(l: u32, p: u32) -> u32 {
    return l * line_stride + p + p / 16u;
}

fn line_value(l: u32, p: u32) -> f32 {
    return lines[line_address(l, p)];
}

// the window sums of the run of line l whose first window starts at position first: window i sums the positions first
// + i to first + i + 100, as the sum of the positions first + i to first + 15, summed backward, plus the 85 positions
// first + 16 to first + 100, plus the sum of the positions first + 101 to first + 100 + i, summed forward
fn get_run_sums(l: u32, first: u32) -> array<vec4<f32>, 4> {
    let h15 = line_value(l, first + 15u);
    let h14 = line_value(l, first + 14u) + h15;
    let h13 = line_value(l, first + 13u) + h14;
    let h12 = line_value(l, first + 12u) + h13;
    let h11 = line_value(l, first + 11u) + h12;
    let h10 = line_value(l, first + 10u) + h11;
    let h9 = line_value(l, first + 9u) + h10;
    let h8 = line_value(l, first + 8u) + h9;
    let h7 = line_value(l, first + 7u) + h8;
    let h6 = line_value(l, first + 6u) + h7;
    let h5 = line_value(l, first + 5u) + h6;
    let h4 = line_value(l, first + 4u) + h5;
    let h3 = line_value(l, first + 3u) + h4;
    let h2 = line_value(l, first + 2u) + h3;
    let h1 = line_value(l, first + 1u) + h2;
    let h0 = line_value(l, first) + h1;
    // the positions first + 16 to first + 99 in 4 interleaved sums, then first + 100
    var quads = vec4<f32>(0.0);
    for (var p = first + run; p < first + window - 1u; p += 4u) {
        quads += vec4<f32>(line_value(l, p), line_value(l, p + 1u), line_value(l, p + 2u), line_value(l, p + 3u));
    }
    let middle = ((quads.x + quads.y) + (quads.z + quads.w)) + line_value(l, first + window - 1u);
    let t1 = line_value(l, first + window);
    let t2 = t1 + line_value(l, first + window + 1u);
    let t3 = t2 + line_value(l, first + window + 2u);
    let t4 = t3 + line_value(l, first + window + 3u);
    let t5 = t4 + line_value(l, first + window + 4u);
    let t6 = t5 + line_value(l, first + window + 5u);
    let t7 = t6 + line_value(l, first + window + 6u);
    let t8 = t7 + line_value(l, first + window + 7u);
    let t9 = t8 + line_value(l, first + window + 8u);
    let t10 = t9 + line_value(l, first + window + 9u);
    let t11 = t10 + line_value(l, first + window + 10u);
    let t12 = t11 + line_value(l, first + window + 11u);
    let t13 = t12 + line_value(l, first + window + 12u);
    let t14 = t13 + line_value(l, first + window + 13u);
    let t15 = t14 + line_value(l, first + window + 14u);
    return array<vec4<f32>, 4>(
        vec4<f32>(h0 + middle, (h1 + middle) + t1, (h2 + middle) + t2, (h3 + middle) + t3),
        vec4<f32>((h4 + middle) + t4, (h5 + middle) + t5, (h6 + middle) + t6, (h7 + middle) + t7),
        vec4<f32>((h8 + middle) + t8, (h9 + middle) + t9, (h10 + middle) + t10, (h11 + middle) + t11),
        vec4<f32>((h12 + middle) + t12, (h13 + middle) + t13, (h14 + middle) + t14, (h15 + middle) + t15),
    );
}

// the column sums of rows y to y + 3 of column x of plane, those of rows of the level
fn store_column_quad(plane: u32, y: u32, x: u32, sums: vec4<f32>) {
    let index = plane * n_level + y * width + x;
    if (y < height) {
        column_sums[index] = sums.x;
    }
    if (y + 1u < height) {
        column_sums[index + width] = sums.y;
    }
    if (y + 2u < height) {
        column_sums[index + 2u * width] = sums.z;
    }
    if (y + 3u < height) {
        column_sums[index + 3u * width] = sums.w;
    }
}

// the value of matM at padded row p of the column of a plane that starts at base: row p - 50 of the level, the edge
// rows beyond it
fn column_value(base: u32, p: u32) -> f32 {
    return matrices[base + u32(clamp(i32(p) - i32(half_window), 0, i32(height) - 1)) * width];
}

// the window sums of the run of the column of matM at base whose first window starts at padded row first, as
// get_run_sums, read from storage
fn get_column_run_sums(base: u32, first: u32) -> array<vec4<f32>, 4> {
    let h15 = column_value(base, first + 15u);
    let h14 = column_value(base, first + 14u) + h15;
    let h13 = column_value(base, first + 13u) + h14;
    let h12 = column_value(base, first + 12u) + h13;
    let h11 = column_value(base, first + 11u) + h12;
    let h10 = column_value(base, first + 10u) + h11;
    let h9 = column_value(base, first + 9u) + h10;
    let h8 = column_value(base, first + 8u) + h9;
    let h7 = column_value(base, first + 7u) + h8;
    let h6 = column_value(base, first + 6u) + h7;
    let h5 = column_value(base, first + 5u) + h6;
    let h4 = column_value(base, first + 4u) + h5;
    let h3 = column_value(base, first + 3u) + h4;
    let h2 = column_value(base, first + 2u) + h3;
    let h1 = column_value(base, first + 1u) + h2;
    let h0 = column_value(base, first) + h1;
    var quads = vec4<f32>(0.0);
    for (var p = first + run; p < first + window - 1u; p += 4u) {
        quads += vec4<f32>(
            column_value(base, p),
            column_value(base, p + 1u),
            column_value(base, p + 2u),
            column_value(base, p + 3u),
        );
    }
    let middle = ((quads.x + quads.y) + (quads.z + quads.w)) + column_value(base, first + window - 1u);
    let t1 = column_value(base, first + window);
    let t2 = t1 + column_value(base, first + window + 1u);
    let t3 = t2 + column_value(base, first + window + 2u);
    let t4 = t3 + column_value(base, first + window + 3u);
    let t5 = t4 + column_value(base, first + window + 4u);
    let t6 = t5 + column_value(base, first + window + 5u);
    let t7 = t6 + column_value(base, first + window + 6u);
    let t8 = t7 + column_value(base, first + window + 7u);
    let t9 = t8 + column_value(base, first + window + 8u);
    let t10 = t9 + column_value(base, first + window + 9u);
    let t11 = t10 + column_value(base, first + window + 10u);
    let t12 = t11 + column_value(base, first + window + 11u);
    let t13 = t12 + column_value(base, first + window + 12u);
    let t14 = t13 + column_value(base, first + window + 13u);
    let t15 = t14 + column_value(base, first + window + 14u);
    return array<vec4<f32>, 4>(
        vec4<f32>(h0 + middle, (h1 + middle) + t1, (h2 + middle) + t2, (h3 + middle) + t3),
        vec4<f32>((h4 + middle) + t4, (h5 + middle) + t5, (h6 + middle) + t6, (h7 + middle) + t7),
        vec4<f32>((h8 + middle) + t8, (h9 + middle) + t9, (h10 + middle) + t10, (h11 + middle) + t11),
        vec4<f32>((h12 + middle) + t12, (h13 + middle) + t13, (h14 + middle) + t14, (h15 + middle) + t15),
    );
}

// one invocation per run of 16 rows of one column of one plane of matM of each image: workgroup ((image 5 + plane)
// blocks + block) runs + run, wid.y nwg.x + wid.x, invocation li for column 64 block + li
@compute @workgroup_size(64)
fn box_columns(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) li: u32,
) {
    let runs = (height + run - 1u) / run;
    let blocks = (width + 63u) / 64u;
    let index = wid.y * nwg.x + wid.x;
    if (index >= params.x * 5u * blocks * runs) {
        return;
    }
    let plane = index / (blocks * runs);
    let x = ((index / runs) % blocks) * 64u + li;
    if (x >= width) {
        return;
    }
    let y = (index % runs) * run;
    let sums = get_column_run_sums(plane * n_level + x, y);
    store_column_quad(plane, y, x, sums[0]);
    store_column_quad(plane, y + 4u, x, sums[1]);
    store_column_quad(plane, y + 8u, x, sums[2]);
    store_column_quad(plane, y + 12u, x, sums[3]);
}

// the sums of positions p to p + 3 of line l over their values
fn store_line_quad(l: u32, p: u32, sums: vec4<f32>) {
    lines[line_address(l, p)] = sums.x;
    lines[line_address(l, p + 1u)] = sums.y;
    lines[line_address(l, p + 2u)] = sums.z;
    lines[line_address(l, p + 3u)] = sums.w;
}

// one workgroup of rows_workgroup invocations per group_rows rows of a tile of tile_cols columns of each image, index
// (image row_groups + row group) tiles + tile, wid.y nwg.x + wid.x. Line plane group_rows + r holds row r of the plane:
// the column sums of the tile and of the 50 columns on each side, the edge columns beyond the level.
@compute @workgroup_size(rows_workgroup)
fn box_rows_solve(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(num_workgroups) nwg: vec3u,
    @builtin(local_invocation_index) li: u32,
) {
    let tiles = (width + tile_cols - 1u) / tile_cols;
    let row_groups = (height + group_rows - 1u) / group_rows;
    let index = wid.y * nwg.x + wid.x;
    if (index >= params.x * row_groups * tiles) {
        return;
    }
    let image = index / (row_groups * tiles);
    let first_y = ((index / tiles) % row_groups) * group_rows;
    let first_x = (index % tiles) * tile_cols;
    let line_length = tile_cols + 2u * half_window;
    for (var i = li; i < 5u * group_rows * line_length; i += rows_workgroup) {
        let l = i / line_length;
        let p = i % line_length;
        let y = min(first_y + l % group_rows, height - 1u);
        let x = u32(clamp(i32(first_x + p) - i32(half_window), 0, i32(width) - 1));
        lines[line_address(l, p)] = column_sums[(image * 5u + l / group_rows) * n_level + y * width + x];
    }
    workgroupBarrier();
    // one run of one line per invocation, its sums written over the values at the centers of its windows once all
    // runs are summed
    let runs = tile_cols / run;
    let has_run = li < 5u * group_rows * runs;
    let l = li / runs;
    let first = (li % runs) * run;
    var sums: array<vec4<f32>, 4>;
    if (has_run) {
        sums = get_run_sums(l, first);
    }
    workgroupBarrier();
    if (has_run) {
        store_line_quad(l, half_window + first, sums[0]);
        store_line_quad(l, half_window + first + 4u, sums[1]);
        store_line_quad(l, half_window + first + 8u, sums[2]);
        store_line_quad(l, half_window + first + 12u, sums[3]);
    }
    workgroupBarrier();
    // OpenCV's solve of each pixel with the window sums of its 5 planes, then the matM of its flow, or the flow
    for (var i = li; i < group_rows * tile_cols; i += rows_workgroup) {
        let r = i / tile_cols;
        let c = i % tile_cols;
        let y = first_y + r;
        let x = first_x + c;
        if (y < height && x < width) {
            let p = half_window + c;
            let g11 = line_value(r, p) * box_scale;
            let g12 = line_value(group_rows + r, p) * box_scale;
            let g22 = line_value(2u * group_rows + r, p) * box_scale;
            let h1 = line_value(3u * group_rows + r, p) * box_scale;
            let h2 = line_value(4u * group_rows + r, p) * box_scale;
            let idet = 1.0 / (g11 * g22 - g12 * g12 + regularization);
            let u = (g11 * h2 - g12 * h1) * idet;
            let v = (g22 * h1 - g12 * h2) * idet;
            if (params.y == 1u) {
                let out = image * 2u * n_level + y * width + x;
                flow[out] = u;
                flow[out + n_level] = v;
            } else {
                store_matrices(image, y, x, u, v);
            }
        }
    }
}
