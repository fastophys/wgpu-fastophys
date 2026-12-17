//! oasis 0.3.2's deconvolve with an AR(2) process, in float64, for the browser version (js/src/demix/oasis_worker.js):
//! a port of oasis's Python code, since its NNLS needs float64, which WGSL does not have. The WASM module takes one
//! trace at a time: trace_buffer gives the place of the float32 trace in its memory, deconvolve_ar2 deconvolves it,
//! and calcium, spikes and parameters give the places of its outputs.

mod ar1;
pub mod ar2;
mod noise;
mod numpy;

use std::cell::RefCell;

/// the trace of deconvolve_ar2, its c and s as float32, and b, g0, g1, sn and lam
#[derive(Default)]
struct Buffers {
    trace: Vec<f32>,
    calcium: Vec<f32>,
    spikes: Vec<f32>,
    parameters: [f64; 5],
}

thread_local! {
    static BUFFERS: RefCell<Buffers> = RefCell::new(Buffers::default());
}

/// the place in the memory of the module of n_frames float32 values, for the trace that deconvolve_ar2 reads
#[no_mangle]
pub extern "C" fn trace_buffer(n_frames: usize) -> *mut f32 {
    BUFFERS.with(|cell| {
        let mut buffers = cell.borrow_mut();
        buffers.trace.resize(n_frames, 0.0);
        buffers.trace.as_mut_ptr()
    })
}

/// oasis's deconvolve(y, tau_d, tau_r, framerate) for AR(2) of the trace of trace_buffer, as float64: with the decay
/// and the rise time in s for tau_d > 0, else with g estimated, its roots out of range plus deviate_0, then deviate_1.
/// Returns 0, or the code of oasis's error (ar2::Error::code): 1 math domain, 2 shapes not aligned, 3 too few frames,
/// 4 zero division
#[no_mangle]
pub extern "C" fn deconvolve_ar2(tau_d: f64, tau_r: f64, frame_rate: f64, deviate_0: f64, deviate_1: f64) -> u32 {
    BUFFERS.with(|cell| {
        let mut buffers = cell.borrow_mut();
        let y: Vec<f64> = buffers.trace.iter().map(|&value| value as f64).collect();
        match ar2::deconvolve(&y, tau_d, tau_r, frame_rate, [deviate_0, deviate_1]) {
            Ok(result) => {
                buffers.calcium = result.c.iter().map(|&value| value as f32).collect();
                buffers.spikes = result.s.iter().map(|&value| value as f32).collect();
                buffers.parameters = [result.b, result.g[0], result.g[1], result.sn, result.lam];
                0
            }
            Err(error) => error.code(),
        }
    })
}

/// the place of c of the last deconvolve_ar2, n_frames float32 values
#[no_mangle]
pub extern "C" fn calcium() -> *const f32 {
    BUFFERS.with(|cell| cell.borrow().calcium.as_ptr())
}

/// the place of s of the last deconvolve_ar2, n_frames float32 values
#[no_mangle]
pub extern "C" fn spikes() -> *const f32 {
    BUFFERS.with(|cell| cell.borrow().spikes.as_ptr())
}

/// the place of b, g0, g1, sn and lam of the last deconvolve_ar2, 5 float64 values
#[no_mangle]
pub extern "C" fn parameters() -> *const f64 {
    BUFFERS.with(|cell| cell.borrow().parameters.as_ptr())
}
