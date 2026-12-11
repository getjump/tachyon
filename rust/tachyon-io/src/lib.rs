//! Backend-neutral positioned reads for weights that live on disk.
//!
//! The engine keeps a bounded set of weights resident and streams the rest
//! from the checkpoint. This crate is the disk half of that: it reads byte
//! ranges into host buffers and knows nothing about MLX, Torch or CUDA, so
//! every backend uploads the same [`Chunk`]s through its own API.
//!
//! - [`ReadFile`]: one open checkpoint shard. [`CacheMode::Direct`] bypasses
//!   the OS page cache so a streamed expert is not held twice (once in the
//!   page cache, once in the device buffer): `O_DIRECT` on Linux with aligned
//!   bounce reads, `F_NOCACHE` + no read-ahead on macOS.
//! - [`IoPool`]: a reader thread pool with two priorities. A batch of
//!   [`Segment`]s is coalesced (adjacent ranges in one file become one large
//!   read), split across the workers and returned as one [`Ticket`].
//! - [`probe`]: raw sequential / random read bandwidth of a device, the
//!   ceiling the streaming path is measured against.

mod buf;
mod file;
mod pool;
pub mod probe;

pub use buf::{AlignedBuf, Chunk};
pub use file::{ALIGN, CacheMode, ReadFile};
pub use pool::{IoPool, IoStats, Priority, Segment, Ticket, coalesce};
