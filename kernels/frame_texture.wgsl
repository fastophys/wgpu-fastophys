// frame_texture: a frame of float32 values, its rows stride values apart, into an r32float texture of its height and
// width. frame_mean_texture: the mean of the frames in the slots slots[0], ..., slots[n_slots.x - 1] of frame, each
// slot slot_size values after the one before it, for the rolling mean of the browser version (RollingFrames).

@group(0) @binding(0)
var<storage, read> frame: array<f32>;
@group(0) @binding(1)
var texture: texture_storage_2d<r32float, write>;
// frame_mean_texture: the slots of the frames of the mean, and their number in x, a uniform since it changes with every
// frame
@group(0) @binding(2)
var<storage, read> slots: array<u32>;
@group(0) @binding(3)
var<uniform> n_slots: vec4<u32>;

// values from the start of a row of frame to the start of the next one
override stride: u32;
// frame_mean_texture: values from the start of a slot of frame to the start of the next one
override slot_size: u32 = 0u;

@compute @workgroup_size(16, 16)
fn frame_texture(@builtin(global_invocation_id) gid: vec3u) {
    let size = textureDimensions(texture);
    if (gid.x < size.x && gid.y < size.y) {
        textureStore(texture, gid.xy, vec4<f32>(frame[gid.y * stride + gid.x], 0.0, 0.0, 0.0));
    }
}

@compute @workgroup_size(16, 16)
fn frame_mean_texture(@builtin(global_invocation_id) gid: vec3u) {
    let size = textureDimensions(texture);
    if (gid.x < size.x && gid.y < size.y) {
        var sum = 0.0;
        for (var i = 0u; i < n_slots.x; i++) {
            sum += frame[slots[i] * slot_size + gid.y * stride + gid.x];
        }
        textureStore(texture, gid.xy, vec4<f32>(sum / f32(n_slots.x), 0.0, 0.0, 0.0));
    }
}
