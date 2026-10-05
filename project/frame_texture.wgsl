// a frame of float32 values, its rows stride values apart, into an r32float texture of its height and width

@group(0) @binding(0)
var<storage, read> frame: array<f32>;
@group(0) @binding(1)
var texture: texture_storage_2d<r32float, write>;

// values from the start of a row of frame to the start of the next one
override stride: u32;

@compute @workgroup_size(16, 16)
fn frame_texture(@builtin(global_invocation_id) gid: vec3u) {
    let size = textureDimensions(texture);
    if (gid.x < size.x && gid.y < size.y) {
        textureStore(texture, gid.xy, vec4<f32>(frame[gid.y * stride + gid.x], 0.0, 0.0, 0.0));
    }
}
