// The FFTs of the columns of the half spectra that real_fft_rows.wgsl writes, [n_frames, height, n_half], lines
// adjacent columns at a time by wg_size / lines invocations each, with the FFTs of fft.wgsl:
//
//     fft_columns:  in place, times the conjugate of template_spectrum (the half spectra of the n_windows windows of
//                   the template, [n_windows, height, n_half]) if multiply_template, spectrum t with window t %
//                   n_windows: masknmf's fft2 of the frames or of their patches, with the template the fft_l2_objective
//                   of estimate_rigid_shifts or of _estimate_patchwise_rigid_shifts, fft2(frames) conj(fft2(template))
//     ifft_columns: the inverse FFTs, without the factor 1 / height, of the columns of the frames frames.y:frames.y +
//                   frames.x of spectrum into out [frames.x, height, n_half]
//
// With masknmf's pixel weighting w of the motion correction (weighted), template_spectrum holds the spectra of the
// windows of w^2 template, then those of w^2, [2, n_windows, height, n_half], and squared_spectrum the spectra of the
// squared frames after their own fft_columns: the fft_l2_objective is then 2 conj(fft2(w^2 template)) fft2(frames) -
// conj(fft2(w^2)) fft2(frames^2).
//
// lines is 2, or 1 where the workgroup memory of the device does not hold two columns: the same results, as each
// column has the same butterflies.

@group(0) @binding(0)
var<storage, read_write> spectrum: array<vec2<f32>>;
// exp(-2 pi i m / height)
@group(0) @binding(1)
var<storage, read> twiddles: array<vec2<f32>>;
@group(0) @binding(2)
var<storage, read> template_spectrum: array<vec2<f32>>;
@group(0) @binding(3)
var<storage, read_write> out: array<vec2<f32>>;
// x: frames, y: the first frame of spectrum (ifft_columns)
@group(0) @binding(4)
var<uniform> frames: vec4<u32>;
// the spectra of the squared frames, [n_frames, height, n_half], see weighted
@group(0) @binding(5)
var<storage, read> squared_spectrum: array<vec2<f32>>;

override height: u32;
override n_half: u32;
override multiply_template: bool;
override weighted: bool = false;
// the windows of the template, see real_fft_rows.wgsl
override n_windows: u32 = 1u;
// the columns of a workgroup, 1 or 2
override lines: u32 = 2u;
// invocations per workgroup, a multiple of lines
override wg_size: u32;
override max_length: u32 = height;

// the columns of a workgroup, 2 max_length values each, see fft.wgsl
var<workgroup> line: array<vec2<f32>, 2u * lines * max_length>;

// the columns first_column:first_column + lines of frame t of spectrum into the lines, adjacent invocations loading
// the values of a row; a column beyond the spectrum loads the last column
fn load_columns(t: u32, first_column: u32, lid: u32) {
    for (var e = lid; e < lines * height; e += wg_size) {
        let y = e / lines;
        let kk = e % lines;
        let column = min(first_column + kk, n_half - 1u);
        line[2u * max_length * kk + y] = spectrum[(t * height + y) * n_half + column];
    }
    workgroupBarrier();
}

// one workgroup per lines adjacent columns and frame
@compute @workgroup_size(wg_size)
fn fft_columns(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let first_column = lines * wid.x;
    let t = wid.y;
    load_columns(t, first_column, lid);
    let per_line = wg_size / lines;
    let result = transform(height, false, 0u, 2u * max_length * (lid / per_line), lid % per_line, per_line);
    for (var e = lid; e < lines * height; e += wg_size) {
        let y = e / lines;
        let kk = e % lines;
        let column = first_column + kk;
        if (column < n_half) {
            let index = (t * height + y) * n_half + column;
            var value = line[2u * max_length * kk + result + y];
            if (multiply_template) {
                let window = ((t % n_windows) * height + y) * n_half + column;
                let w = template_spectrum[window];
                value = complex_mul(value, vec2<f32>(w.x, -w.y));
                if (weighted) {
                    let w2 = template_spectrum[window + n_windows * height * n_half];
                    value = 2.0 * value - complex_mul(squared_spectrum[index], vec2<f32>(w2.x, -w2.y));
                }
            }
            spectrum[index] = value;
        }
    }
}

// one workgroup per lines adjacent columns and frame of out
@compute @workgroup_size(wg_size)
fn ifft_columns(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let first_column = lines * wid.x;
    let t = wid.y;
    load_columns(frames.y + t, first_column, lid);
    let per_line = wg_size / lines;
    let result = transform(height, true, 0u, 2u * max_length * (lid / per_line), lid % per_line, per_line);
    for (var e = lid; e < lines * height; e += wg_size) {
        let y = e / lines;
        let kk = e % lines;
        let column = first_column + kk;
        if (column < n_half) {
            out[(t * height + y) * n_half + column] = line[2u * max_length * kk + result + y];
        }
    }
}
