// The frames of the blocks of simulated noise of masknmf's threshold_heuristic for the out-of-core compression, the
// values of the compressor in VRAM (noise_values4 of block_products.wgsl): pixel p of block b, its pixels row-major,
// has at frame t the standard normal of index p n_frames_padded + t of seed seeds[b] (random.wgsl). The blocks lie side
// by side in frames of block_height rows and n_blocks block_width columns. The frames chunk.x:chunk.x + chunk.y go to
// the slots of the out-of-core compression, in one band of rows of them (FrameBands in _bands.py), frame chunk.x + i at
// slot (chunk.z + i) % ring_frames. One invocation per pixel of the band in a frame.

// the seed of each block
@group(0) @binding(0)
var<storage, read> seeds: array<u32>;
// [ring_frames, rows of the band, n_blocks block_width], the rows band.x:band.y of the frames
@group(0) @binding(1)
var<storage, read_write> frames: array<f32>;
// x: the first frame, y: the frames, z: the slot of the first frame
@group(0) @binding(2)
var<uniform> chunk: vec4<u32>;
// x: the first row of the band, y: its end row
@group(0) @binding(3)
var<uniform> band: vec4<u32>;

override block_width: u32;
override n_blocks: u32;
// the frames of the movie rounded up to 4, of the indices of the random values
override n_frames_padded: u32;
override ring_frames: u32;

// one invocation per pixel of the band in the frames, as dispatch_grid's 2D grids
@compute @workgroup_size(256)
fn noise_frames(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let width = n_blocks * block_width;
    let band_pixels = (band.y - band.x) * width;
    let i = gid.y * nwg.x * 256u + gid.x;
    if (i >= chunk.y * band_pixels) {
        return;
    }
    let frame = i / band_pixels;
    let local = i % band_pixels;
    let pixel = band.x * width + local;
    let column = pixel % width;
    let block = column / block_width;
    let p = (pixel / width) * block_width + column % block_width;
    let value = standard_normal(seeds[block], p * n_frames_padded + chunk.x + frame);
    frames[((chunk.z + frame) % ring_frames) * band_pixels + local] = value;
}
