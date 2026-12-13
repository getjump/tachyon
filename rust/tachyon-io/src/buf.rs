use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr::NonNull;
use std::sync::Arc;

use crate::file::ALIGN;

/// A buffer aligned to [`ALIGN`], as `O_DIRECT` requires for the user
/// buffer. Its length is rounded up to a multiple of [`ALIGN`].
///
/// On Unix a buffer of [`MAP_MIN`] or more is an anonymous mapping, unmapped
/// on drop: expert reads allocate and free hundreds of MB per layer, and the
/// macOS allocator kept freed large blocks in the process footprint (the 8 GB
/// gate peaked 1.5-2.6 GB above MLX's own bytes).
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    /// Read by the Unix `Drop`; on Windows every buffer comes from the
    /// allocator, so nothing reads it.
    #[cfg_attr(not(unix), allow(dead_code))]
    mapped: bool,
}

/// Buffers at least this large come from `mmap` on Unix.
#[cfg_attr(not(unix), allow(dead_code))]
pub const MAP_MIN: usize = 64 * 1024;

// The buffer is plain bytes owned by this value.
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    /// Zero-initialised buffer of at least `len` bytes.
    pub fn new(len: usize) -> Self {
        let len = round_up(len.max(1), ALIGN);
        #[cfg(unix)]
        if len >= MAP_MIN {
            // Anonymous mappings are zero-filled and page-aligned (>= ALIGN).
            let raw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            };
            if raw != libc::MAP_FAILED
                && let Some(ptr) = NonNull::new(raw.cast::<u8>())
            {
                return Self {
                    ptr,
                    len,
                    mapped: true,
                };
            }
        }
        let layout = Layout::from_size_align(len, ALIGN).expect("aligned layout");
        // Zeroed so a short read can never expose stale heap bytes.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        Self {
            ptr,
            len,
            mapped: false,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        #[cfg(unix)]
        if self.mapped {
            unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.len) };
            return;
        }
        let layout = Layout::from_size_align(self.len, ALIGN).expect("aligned layout");
        unsafe { dealloc(self.ptr.as_ptr(), layout) };
    }
}

pub(crate) fn round_up(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

/// The bytes of one requested range. Several chunks may share one buffer
/// when their ranges were coalesced into a single read.
#[derive(Clone)]
pub struct Chunk {
    buf: Arc<AlignedBuf>,
    start: usize,
    len: usize,
}

impl Chunk {
    pub(crate) fn new(buf: Arc<AlignedBuf>, start: usize, len: usize) -> Self {
        debug_assert!(start + len <= buf.len());
        Self { buf, start, len }
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.buf.as_slice()[self.start..self.start + self.len]
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// A sub-range of this chunk sharing its buffer.
    pub(crate) fn sub(&self, offset: usize, len: usize) -> Chunk {
        assert!(offset + len <= self.len, "sub-chunk out of range");
        Chunk::new(Arc::clone(&self.buf), self.start + offset, len)
    }

    /// Bytes the backing buffer holds (>= `len` after alignment/coalescing).
    pub fn backing_bytes(&self) -> usize {
        self.buf.len()
    }
}

impl std::fmt::Debug for Chunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Chunk")
            .field("start", &self.start)
            .field("len", &self.len)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_and_rounded() {
        let b = AlignedBuf::new(10);
        assert_eq!(b.len(), ALIGN);
        assert_eq!(b.as_slice().as_ptr() as usize % ALIGN, 0);
        assert!(b.as_slice().iter().all(|&x| x == 0));
        let mut big = AlignedBuf::new(MAP_MIN + 1);
        assert_eq!(big.len(), MAP_MIN + ALIGN);
        assert_eq!(big.as_slice().as_ptr() as usize % ALIGN, 0);
        assert!(big.as_slice().iter().all(|&x| x == 0));
        big.as_mut_slice()[MAP_MIN] = 7;
        assert_eq!(big.as_slice()[MAP_MIN], 7);
    }
}
