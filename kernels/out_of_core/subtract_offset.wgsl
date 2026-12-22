// The offset subtracted in place from frames of a movie in the slots of the out-of-core compression, in one band of
// rows of them (FrameBands in _bands.py): the frames chunk.x:chunk.x + chunk.y of the movie, frame t at slot
// t % ring_frames. One invocation per pixel of the band.

// [ring_frames, rows of the band, width], the rows band.x:band.y of the frames
@group(0) @binding(0)
var<storage, read_write> frames: array<f32>;
// [height, width], the template of the motion correction
@group(0) @binding(1)
var<storage, read> offset: array<f32>;
// x: the first frame in the movie, y: the frames
@group(0) @binding(2)
var<uniform> chunk: vec4<u32>;
// x: the first row of the band, y: its end row
@group(0) @binding(3)
var<uniform> band: vec4<u32>;

override width: u32;
override ring_frames: u32;

// one invocation per pixel of the band, as dispatch_grid's 2D grids
@compute @workgroup_size(256)
fn subtract_offset(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let band_pixels = (band.y - band.x) * width;
    let i = gid.y * nwg.x * 256u + gid.x;
    if (i >= band_pixels) {
        return;
    }
    let o = offset[band.x * width + i];
    for (var t = 0u; t < chunk.y; t++) {
        frames[((chunk.x + t) % ring_frames) * band_pixels + i] -= o;
    }
}
