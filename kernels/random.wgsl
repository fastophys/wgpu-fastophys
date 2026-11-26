// standard normal values of a counter-based generator: the values of the indices 2 i and 2 i + 1 are the two normals of
// the Box-Muller transform of two uniforms from the PCG hash of the seed and i, so that the values do not depend on the
// dispatch and a pair of them costs one transform

// PCG hash, see Jarzynski and Olano, "Hash Functions for GPU Rendering", 2020
fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// uniform in (0, 1]
fn unit_interval(h: u32) -> f32 {
    return (f32(h >> 8u) + 1.0) / 16777216.0;
}

// the values of the indices 2 i and 2 i + 1
fn standard_normal_pair(seed: u32, i: u32) -> vec2<f32> {
    let h = pcg(seed ^ pcg(i));
    let radius = sqrt(-2.0 * log(unit_interval(h)));
    let angle = 6.283185307179586 * unit_interval(pcg(h));
    return radius * vec2<f32>(cos(angle), sin(angle));
}

fn standard_normal(seed: u32, index: u32) -> f32 {
    let pair = standard_normal_pair(seed, index / 2u);
    return select(pair.x, pair.y, index % 2u == 1u);
}
