// The sums of each pixel of the out-of-core compression, over the chunks of a read of the movie, of its values y[t] =
// frames[t, i], the frames less the offset: sums[0][i] += sum of y[t], sums[1][i] += sum of y[t]^2 and sums[2][i] +=
// sum of (y[t] - y[t - 1])^2, the frames t of a chunk. The differences of a slow trend are small, so that the noise
// std from them keeps its precision (see get_mean_and_noise_std). The frame before the first one of a chunk is the last
// frame of the chunk before, which previous holds; the first frame of the movie has none (chunk.x = 0). One invocation
// per pixel, the frames in steps of 16 whose sums are summed first; the sums of the chunk are added with Kahan's
// compensation, the new sums through workgroup memory as in block_sketch.wgsl.

// [ring_frames, rows of the band, width]: the rows band.x:band.y of the frames in a ring buffer, frame t of the movie at
// slot t % ring_frames, one band of rows of it (FrameBands in _bands.py)
@group(0) @binding(0)
var<storage, read> frames: array<f32>;
// [n_pixels], the last frame of the chunk before; replaced with the last frame of this chunk
@group(0) @binding(2)
var<storage, read_write> previous: array<f32>;
// [3, n_pixels] of sums, then [3, n_pixels] of their compensation
@group(0) @binding(3)
var<storage, read_write> sums: array<f32>;
// x: 1 if a chunk came before, else 0, y: the first frame of the chunk in the movie
@group(0) @binding(4)
var<uniform> chunk: vec4<u32>;
// x: the first row of the band, y: its end row
@group(0) @binding(5)
var<uniform> band: vec4<u32>;

override n_pixels: u32;
override width: u32;
// the frames of the chunk
override n_frames: u32;
override ring_frames: u32;

const wg_size: u32 = 256u;
const frames_per_step: u32 = 16u;

var<workgroup> new_sums: array<vec4<f32>, wg_size>;

// one invocation per pixel of the band, as dispatch_grid's 2D grids
@compute @workgroup_size(wg_size)
fn pixel_sums(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let band_pixels = (band.y - band.x) * width;
    let i = gid.y * nwg.x * wg_size + gid.x;
    let in_range = i < band_pixels;
    let local = min(i, band_pixels - 1u);
    let pixel = band.x * width + local;
    var before = previous[pixel];
    var has_before = chunk.x == 1u;
    var total = vec3<f32>();
    for (var first = 0u; first < n_frames; first += frames_per_step) {
        var step = vec3<f32>();
        for (var t = first; t < min(first + frames_per_step, n_frames); t++) {
            let y = frames[((chunk.y + t) % ring_frames) * band_pixels + local];
            let difference = select(0.0, y - before, has_before);
            step += vec3<f32>(y, y * y, difference * difference);
            before = y;
            has_before = true;
        }
        total += step;
    }
    // Kahan's addition, the new sums through workgroup memory as in block_sketch.wgsl
    let old = vec3<f32>(sums[pixel], sums[n_pixels + pixel], sums[2u * n_pixels + pixel]);
    let compensation = vec3<f32>(
        sums[3u * n_pixels + pixel], sums[4u * n_pixels + pixel], sums[5u * n_pixels + pixel]
    );
    let added = total - compensation;
    new_sums[lid] = vec4<f32>(old + added, 0.0);
    workgroupBarrier();
    let updated = new_sums[lid].xyz;
    let new_compensation = (updated - old) - added;
    if (in_range) {
        sums[pixel] = updated.x;
        sums[n_pixels + pixel] = updated.y;
        sums[2u * n_pixels + pixel] = updated.z;
        sums[3u * n_pixels + pixel] = new_compensation.x;
        sums[4u * n_pixels + pixel] = new_compensation.y;
        sums[5u * n_pixels + pixel] = new_compensation.z;
        previous[pixel] = before;
    }
}
