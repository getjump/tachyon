//! Runs one kernel from the embedded `tachyon.metallib` on the default Metal
//! device.
//!
//! The FFI below is the Objective-C shim in `src/metal_shim.m`: it creates the
//! device, loads the library bytes, and dispatches one kernel with shared
//! buffers. A missing device is reported, never faked: `available()` returns
//! false and the parity test skips.
//!
//! Calls are serialized behind a mutex. Metal's per-process device and command
//! queue are shared, and `cargo test` runs tests on several threads; a lock is
//! cheaper than reasoning about cross-thread command-buffer semantics for a
//! handful of parity dispatches.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::Mutex;

use crate::METALLIB;

#[repr(C)]
#[derive(Clone, Copy)]
struct Dim3 {
    x: u32,
    y: u32,
    z: u32,
}

#[repr(C)]
struct RawBuffer {
    data: *mut c_void,
    len: usize,
}

unsafe extern "C" {
    fn tachyon_metal_available() -> c_int;
    fn tachyon_metal_run(
        lib: *const u8,
        lib_len: usize,
        kernel_name: *const c_char,
        buffers: *mut RawBuffer,
        buffer_count: usize,
        grid: Dim3,
        threadgroup: Dim3,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
}

static DEVICE_LOCK: Mutex<()> = Mutex::new(());

/// A buffer uploaded before the dispatch and copied back after it.
///
/// Bytes are little-endian, matching the host ABI Metal expects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Buffer {
    bytes: Vec<u8>,
}

impl Buffer {
    pub fn from_f32(values: &[f32]) -> Self {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        Self { bytes }
    }

    pub fn from_u32(values: &[u32]) -> Self {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        Self { bytes }
    }

    /// Zeroed output buffer of `elements` 32-bit words.
    pub fn zeroed(elements: usize) -> Self {
        Self {
            bytes: vec![0u8; elements * 4],
        }
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Decodes the buffer as `f32` values; panics on a non-multiple-of-4 length.
    pub fn to_f32(&self) -> Vec<f32> {
        assert_eq!(self.bytes.len() % 4, 0, "buffer is not f32-aligned");
        self.bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()
    }
}

/// Whether a Metal device exists on this machine.
pub fn available() -> bool {
    let _guard = DEVICE_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // SAFETY: the shim creates its own device and touches only its arguments.
    unsafe { tachyon_metal_available() != 0 }
}

/// Dispatches `kernel` over `grid` threadgroups of `threadgroup` threads.
///
/// Buffers are bound in order: `buffers[i]` is `[[buffer(i)]]`.
pub fn run(
    kernel: &str,
    buffers: &mut [Buffer],
    grid: (u32, u32, u32),
    threadgroup: (u32, u32, u32),
) -> Result<(), String> {
    let _guard = DEVICE_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if buffers.is_empty() {
        return Err("no buffers".to_string());
    }
    if buffers.iter().any(Buffer::is_empty) {
        return Err("empty buffer".to_string());
    }
    let name = CString::new(kernel).map_err(|_| "kernel name contains NUL".to_string())?;

    let mut raw: Vec<RawBuffer> = buffers
        .iter_mut()
        .map(|buffer| RawBuffer {
            data: buffer.bytes.as_mut_ptr().cast(),
            len: buffer.bytes.len(),
        })
        .collect();

    let mut error = [0 as c_char; 256];
    let status = unsafe {
        tachyon_metal_run(
            METALLIB.as_ptr(),
            METALLIB.len(),
            name.as_ptr(),
            raw.as_mut_ptr(),
            raw.len(),
            Dim3 {
                x: grid.0,
                y: grid.1,
                z: grid.2,
            },
            Dim3 {
                x: threadgroup.0,
                y: threadgroup.1,
                z: threadgroup.2,
            },
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if status == 0 {
        Ok(())
    } else {
        // SAFETY: the shim always writes a NUL-terminated message.
        let message = unsafe { CStr::from_ptr(error.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Err(format!("metal {status}: {message}"))
    }
}
