// The frames of a movie in tiles (see TILE_WIDTH in core/_tiles.py), as MotionCorrection.correct_frames writes them,
// less the offset, into the slots of the out-of-core compression, in one band of rows of them (FrameBands in
// _bands.py): frame t of the tiles is frame chunk.x + t of the movie, at slot (chunk.x + t) % ring_frames. One
// invocation per pixel of the band in a frame.

// [height, n_tiles, chunk.y, 16]
@group(0) @binding(0)
var<storage, read> tiles: array<f32>;
// [height, width], the template of the motion correction
@group(0) @binding(6)
var<storage, read> offset: array<f32>;
// [ring_frames, rows of the band, width], the rows band.x:band.y of the frames
@group(0) @binding(1)
var<storage, read_write> frames: array<f32>;
// x: the frame of the movie of the first frame of the tiles, y: the frames of the tiles
@group(0) @binding(2)
var<uniform> chunk: vec4<u32>;
// x: the first row of the band, y: its end row
@group(0) @binding(3)
var<uniform> band: vec4<u32>;

override width: u32;
override ring_frames: u32;
override n_tiles: u32 = (width + 15u) / 16u;

const tile_width: u32 = 16u;

// one invocation per pixel of the band in the frames, as dispatch_grid's 2D grids
@compute @workgroup_size(256)
fn untile_frames(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let band_pixels = (band.y - band.x) * width;
    let i = gid.y * nwg.x * 256u + gid.x;
    if (i >= chunk.y * band_pixels) {
        return;
    }
    let t = i / band_pixels;
    let local = i % band_pixels;
    let pixel = band.x * width + local;
    let row = pixel / width;
    let column = pixel % width;
    let value = tiles[((row * n_tiles + column / tile_width) * chunk.y + t) * tile_width + column % tile_width];
    frames[((chunk.x + t) % ring_frames) * band_pixels + local] = value - offset[pixel];
}
