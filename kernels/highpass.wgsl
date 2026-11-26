// masknmf's spatial highpass of the frames of a compression (spatial_filter_compressed_array): each frame rescaled as
// masknmf's CompressionArray rescales it, x = frame * noise + mean, filtered with masknmf's kernel I - G of a Gaussian
// G (construct_gaussian_highpass_filter_kernel) with torch's reflect padding (image_filter), and clipped at 0:
// relu(x - G * x). G is the outer product of a normalized 1D Gaussian with itself: blur_rows blurs the rows of x into
// blurred, highpass blurs its columns and writes relu(x - blur) over the frames. The frames are [frames of the call,
// height, width], row-major, one invocation per pixel of a frame.

@group(0) @binding(0)
var<storage, read_write> frames: array<f32>;
@group(0) @binding(1)
var<storage, read> mean_image: array<f32>;
@group(0) @binding(2)
var<storage, read> noise_image: array<f32>;
// the normalized 1D Gaussian, [2 radius + 1]
@group(0) @binding(3)
var<storage, read> weights: array<f32>;
@group(0) @binding(4)
var<storage, read_write> blurred: array<f32>;
// x: frames of the call, a uniform since it changes with the calls
@group(0) @binding(5)
var<uniform> sizes: vec4<u32>;

override height: u32;
override width: u32;
override radius: u32;

const wg_size: u32 = 256u;

// torch's reflect padding of index q of n values, for indices less than n beyond them
fn reflect(q: i32, n: u32) -> u32 {
    let last = i32(n) - 1;
    return u32(last - abs(last - abs(q)));
}

// invocations indexed as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn blur_rows(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let e = gid.y * nwg.x * wg_size + gid.x;
    let n_pixels = height * width;
    if (e >= sizes.x * n_pixels) {
        return;
    }
    let col = e % width;
    let row_start = e - col;
    let image_start = e - e % n_pixels;
    var sum = 0.0;
    for (var k = 0u; k <= 2u * radius; k++) {
        let q = row_start + reflect(i32(col + k) - i32(radius), width);
        let p = q - image_start;
        sum = fma(weights[k], fma(frames[q], noise_image[p], mean_image[p]), sum);
    }
    blurred[e] = sum;
}

@compute @workgroup_size(wg_size)
fn highpass(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let e = gid.y * nwg.x * wg_size + gid.x;
    let n_pixels = height * width;
    if (e >= sizes.x * n_pixels) {
        return;
    }
    let p = e % n_pixels;
    let row = p / width;
    let col = p % width;
    let image_start = e - p;
    var sum = 0.0;
    for (var k = 0u; k <= 2u * radius; k++) {
        sum = fma(weights[k], blurred[image_start + reflect(i32(row + k) - i32(radius), height) * width + col], sum);
    }
    frames[e] = max(fma(frames[e], noise_image[p], mean_image[p]) - sum, 0.0);
}
