// FFTs of lines of complex values in workgroup memory, appended to the kernels that use them (load_shader with fft):
// Stockham FFTs of radices 4, 2, 3, 5 and 7, of one line by all invocations of a workgroup or of two lines by half of
// them each. The kernel declares:
//
//     line:       var<workgroup> array<vec2<f32>, ...>, 2 max_length values per line, the line in the half at offset 0
//                 or max_length of its values
//     twiddles:   exp(-2 pi i m / n) for the length n of the transforms of the entry point, array<vec2<f32>>
//     max_length: the longest line, an override constant

// cos and sin of 2 pi k / 3, 5 and 7 for the butterflies of radix 3, 5 and 7
const c3: f32 = -0.5;
const s3: f32 = 0.8660254037844386;
const c5_1: f32 = 0.30901699437494745;
const c5_2: f32 = -0.8090169943749475;
const s5_1: f32 = 0.9510565162951535;
const s5_2: f32 = 0.5877852522924731;
const c7_1: f32 = 0.6234898018587336;
const c7_2: f32 = -0.22252093395631434;
const c7_3: f32 = -0.9009688679024191;
const s7_1: f32 = 0.7818314824680298;
const s7_2: f32 = 0.9749279121818236;
const s7_3: f32 = 0.4338837391175582;

fn complex_mul(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x);
}

// -i d x
fn minus_i(x: vec2<f32>, d: f32) -> vec2<f32> {
    return d * vec2<f32>(x.y, -x.x);
}

// line[index] times exp(-2 pi i m / n), or its conjugate for d = -1
fn twiddled(index: u32, m: u32, d: f32) -> vec2<f32> {
    let w = twiddles[m];
    return complex_mul(line[index], vec2<f32>(w.x, d * w.y));
}

// The butterflies of a stage: the inputs line[input + q n_r] times their twiddles exp(-2 pi i q tw / n), their DFT of
// size r (inverse for d = -1) in line[output + k ns]

fn butterfly2(input: u32, output: u32, n_r: u32, ns: u32, tw: u32, d: f32) {
    let v0 = line[input];
    let v1 = twiddled(input + n_r, tw, d);
    line[output] = v0 + v1;
    line[output + ns] = v0 - v1;
}

fn butterfly3(input: u32, output: u32, n_r: u32, ns: u32, tw: u32, d: f32) {
    let v0 = line[input];
    let v1 = twiddled(input + n_r, tw, d);
    let v2 = twiddled(input + 2u * n_r, 2u * tw, d);
    let a1 = v1 + v2;
    let b1 = minus_i(v1 - v2, d) * s3;
    let x1 = v0 + a1 * c3;
    line[output] = v0 + a1;
    line[output + ns] = x1 + b1;
    line[output + 2u * ns] = x1 - b1;
}

fn butterfly4(input: u32, output: u32, n_r: u32, ns: u32, tw: u32, d: f32) {
    let v0 = line[input];
    let v1 = twiddled(input + n_r, tw, d);
    let v2 = twiddled(input + 2u * n_r, 2u * tw, d);
    let v3 = twiddled(input + 3u * n_r, 3u * tw, d);
    let t0 = v0 + v2;
    let t1 = v0 - v2;
    let t2 = v1 + v3;
    let t3 = minus_i(v1 - v3, d);
    line[output] = t0 + t2;
    line[output + ns] = t1 + t3;
    line[output + 2u * ns] = t0 - t2;
    line[output + 3u * ns] = t1 - t3;
}

fn butterfly5(input: u32, output: u32, n_r: u32, ns: u32, tw: u32, d: f32) {
    let v0 = line[input];
    let v1 = twiddled(input + n_r, tw, d);
    let v2 = twiddled(input + 2u * n_r, 2u * tw, d);
    let v3 = twiddled(input + 3u * n_r, 3u * tw, d);
    let v4 = twiddled(input + 4u * n_r, 4u * tw, d);
    let a1 = v1 + v4;
    let a2 = v2 + v3;
    let b1 = minus_i(v1 - v4, d);
    let b2 = minus_i(v2 - v3, d);
    let x1 = v0 + a1 * c5_1 + a2 * c5_2;
    let x2 = v0 + a1 * c5_2 + a2 * c5_1;
    let y1 = b1 * s5_1 + b2 * s5_2;
    let y2 = b1 * s5_2 - b2 * s5_1;
    line[output] = v0 + a1 + a2;
    line[output + ns] = x1 + y1;
    line[output + 2u * ns] = x2 + y2;
    line[output + 3u * ns] = x2 - y2;
    line[output + 4u * ns] = x1 - y1;
}

fn butterfly7(input: u32, output: u32, n_r: u32, ns: u32, tw: u32, d: f32) {
    let v0 = line[input];
    let v1 = twiddled(input + n_r, tw, d);
    let v2 = twiddled(input + 2u * n_r, 2u * tw, d);
    let v3 = twiddled(input + 3u * n_r, 3u * tw, d);
    let v4 = twiddled(input + 4u * n_r, 4u * tw, d);
    let v5 = twiddled(input + 5u * n_r, 5u * tw, d);
    let v6 = twiddled(input + 6u * n_r, 6u * tw, d);
    let a1 = v1 + v6;
    let a2 = v2 + v5;
    let a3 = v3 + v4;
    let b1 = minus_i(v1 - v6, d);
    let b2 = minus_i(v2 - v5, d);
    let b3 = minus_i(v3 - v4, d);
    let x1 = v0 + a1 * c7_1 + a2 * c7_2 + a3 * c7_3;
    let x2 = v0 + a1 * c7_2 + a2 * c7_3 + a3 * c7_1;
    let x3 = v0 + a1 * c7_3 + a2 * c7_1 + a3 * c7_2;
    let y1 = b1 * s7_1 + b2 * s7_2 + b3 * s7_3;
    let y2 = b1 * s7_2 - b2 * s7_3 - b3 * s7_1;
    let y3 = b1 * s7_3 - b2 * s7_1 + b3 * s7_2;
    line[output] = v0 + a1 + a2 + a3;
    line[output + ns] = x1 + y1;
    line[output + 2u * ns] = x2 + y2;
    line[output + 3u * ns] = x3 + y3;
    line[output + 4u * ns] = x3 - y3;
    line[output + 5u * ns] = x2 - y2;
    line[output + 6u * ns] = x1 - y1;
}

// the DFT of the n values of the line at base of line from offset start, inverse (with conjugate twiddles) if
// inverse, by n_invocations invocations, lid the index of the invocation among them; returns the offset of the result.
// Each stage of radix r combines r transforms of length ns into one of length ns r (Stockham, natural order).
fn transform(n: u32, inverse: bool, start: u32, base: u32, lid: u32, n_invocations: u32) -> u32 {
    let d = select(1.0, -1.0, inverse);
    var source = start;
    var ns = 1u;
    var remaining = n;
    while (remaining > 1u) {
        var r = 7u;
        if (remaining % 4u == 0u) {
            r = 4u;
        } else if (remaining % 2u == 0u) {
            r = 2u;
        } else if (remaining % 3u == 0u) {
            r = 3u;
        } else if (remaining % 5u == 0u) {
            r = 5u;
        }
        let destination = max_length - source;
        let n_r = n / r;
        let stride = n / (ns * r);
        for (var j = lid; j < n_r; j += n_invocations) {
            let position = j % ns;
            let input = base + source + j;
            let output = base + destination + (j - position) * r + position;
            let tw = position * stride;
            if (r == 4u) {
                butterfly4(input, output, n_r, ns, tw, d);
            } else if (r == 2u) {
                butterfly2(input, output, n_r, ns, tw, d);
            } else if (r == 3u) {
                butterfly3(input, output, n_r, ns, tw, d);
            } else if (r == 5u) {
                butterfly5(input, output, n_r, ns, tw, d);
            } else {
                butterfly7(input, output, n_r, ns, tw, d);
            }
        }
        workgroupBarrier();
        source = destination;
        ns *= r;
        remaining /= r;
    }
    return source;
}
