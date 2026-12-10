// The kernel of the tests of fft.wgsl, which is appended to it: the DFT of each row of n complex values of x by
// transform, inverse (without the factor 1 / n) if inverse, one workgroup per row.

// [n_rows, n] complex values
@group(0) @binding(0)
var<storage, read> x: array<vec2<f32>>;
// exp(-2 pi i m / n)
@group(0) @binding(1)
var<storage, read> twiddles: array<vec2<f32>>;
// [n_rows, n] complex values
@group(0) @binding(2)
var<storage, read_write> spectrum: array<vec2<f32>>;

override n: u32;
override inverse: bool = false;
override wg_size: u32 = 64u;
override max_length: u32 = n;

var<workgroup> line: array<vec2<f32>, 2u * max_length>;

@compute @workgroup_size(wg_size)
fn transform_rows(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let row = wid.x;
    for (var i = lid; i < n; i += wg_size) {
        line[i] = x[row * n + i];
    }
    workgroupBarrier();
    let result = transform(n, inverse, 0u, 0u, lid, wg_size);
    for (var i = lid; i < n; i += wg_size) {
        spectrum[row * n + i] = line[result + i];
    }
}
