use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;

use crate::buf::{AlignedBuf, Chunk};

/// Alignment of offsets, lengths and buffers for direct reads. 4096 covers
/// every NVMe logical block size in practice (512 and 4096).
pub const ALIGN: usize = 4096;

/// Whether reads may populate the OS page cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheMode {
    /// Plain `pread`; the kernel caches and reads ahead as it likes.
    Buffered,
    /// Bypass the page cache: `O_DIRECT` on Linux, `F_NOCACHE` and no
    /// read-ahead on macOS. Streamed weights are copied into a device buffer
    /// right after the read, so a page-cache copy would only double the
    /// footprint and evict something useful. Elsewhere (Windows) there is no
    /// alignment-free way to opt out of the cache, so it reads buffered.
    Direct,
}

impl CacheMode {
    /// `TACHYON_IO_DIRECT=0` selects [`CacheMode::Buffered`]; anything else,
    /// unset included, is [`CacheMode::Direct`].
    pub fn from_env() -> Self {
        match std::env::var("TACHYON_IO_DIRECT") {
            Ok(v) if v == "0" => Self::Buffered,
            _ => Self::Direct,
        }
    }
}

/// One open file for positioned reads, shared by every reader thread
/// (`pread` has no file position, so no locking is needed).
pub struct ReadFile {
    file: File,
    path: PathBuf,
    len: u64,
    /// `O_DIRECT` is active: offsets, lengths and buffers must be aligned,
    /// which [`ReadFile::read_at`] handles with an aligned superset read.
    aligned: bool,
    mode: CacheMode,
}

impl ReadFile {
    pub fn open(path: impl AsRef<Path>, mode: CacheMode) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let (file, aligned) = open_with_mode(&path, mode)?;
        let len = file.metadata()?.len();
        Ok(Self {
            file,
            path,
            len,
            aligned,
            mode,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn mode(&self) -> CacheMode {
        self.mode
    }

    /// `O_DIRECT` is in effect (Linux only).
    pub fn is_aligned(&self) -> bool {
        self.aligned
    }

    /// Read exactly `len` bytes at `offset`.
    pub fn read_at(&self, offset: u64, len: usize) -> io::Result<Chunk> {
        let end = offset
            .checked_add(len as u64)
            .filter(|&e| e <= self.len)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!(
                        "{}: range {offset}+{len} past end {}",
                        self.path.display(),
                        self.len
                    ),
                )
            })?;
        if !self.aligned {
            let mut buf = AlignedBuf::new(len);
            pread_exact(&self.file, &mut buf.as_mut_slice()[..len], offset)?;
            return Ok(Chunk::new(Arc::new(buf), 0, len));
        }
        let start = offset & !(ALIGN as u64 - 1);
        let stop = round_up_u64(end, ALIGN as u64).max(start + ALIGN as u64);
        let span = usize::try_from(stop - start).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{}: aligned read of {len} bytes at {offset} exceeds the address space",
                    self.path.display()
                ),
            )
        })?;
        let mut buf = AlignedBuf::new(span);
        // The aligned superset may run past EOF; only the requested range must
        // be covered.
        let need = (end - start) as usize;
        pread_at_least(&self.file, &mut buf.as_mut_slice()[..span], start, need)?;
        Ok(Chunk::new(Arc::new(buf), (offset - start) as usize, len))
    }

    /// Like [`Self::read_at`] into a caller buffer (one extra copy when
    /// `O_DIRECT` needs the aligned bounce buffer).
    pub fn read_into(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        if !self.aligned {
            if offset + dst.len() as u64 > self.len {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "read past end of file",
                ));
            }
            return pread_exact(&self.file, dst, offset);
        }
        let chunk = self.read_at(offset, dst.len())?;
        dst.copy_from_slice(chunk.as_slice());
        Ok(())
    }

    pub fn try_clone(&self) -> io::Result<Self> {
        Ok(Self {
            file: self.file.try_clone()?,
            path: self.path.clone(),
            len: self.len,
            aligned: self.aligned,
            mode: self.mode,
        })
    }
}

/// `v` rounded up to a multiple of `align`, in u64 (the address space of a
/// file may exceed usize on 32-bit).
fn round_up_u64(v: u64, align: u64) -> u64 {
    v.div_ceil(align) * align
}

/// Positioned read into `buf` at `offset`: `pread` on Unix and `seek_read` on
/// Windows. Neither moves the file position, so one handle serves every
/// reader thread without locking.
#[cfg(unix)]
fn pread(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    file.read_at(buf, offset)
}

#[cfg(windows)]
fn pread(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    // `seek_read` is the CRT's `_read` with an offset; a short read is not an
    // error and the callers loop, exactly as they do over `pread`.
    file.seek_read(buf, offset)
}

fn pread_exact(file: &File, mut out: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !out.is_empty() {
        match pread(file, out, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short positioned read",
                ));
            }
            Ok(n) => {
                offset += n as u64;
                out = &mut out[n..];
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Fill `out` from `offset`, stopping early at EOF once `need` bytes are in.
fn pread_at_least(file: &File, out: &mut [u8], offset: u64, need: usize) -> io::Result<()> {
    let mut done = 0usize;
    while done < out.len() {
        match pread(file, &mut out[done..], offset + done as u64) {
            Ok(0) => break,
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    if done < need {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "short direct read",
        ));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn open_with_mode(path: &Path, mode: CacheMode) -> io::Result<(File, bool)> {
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::io::AsRawFd;
    if mode == CacheMode::Direct {
        match std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
        {
            Ok(file) => return Ok((file, true)),
            // tmpfs, some overlay and FUSE mounts refuse O_DIRECT: fall back
            // to buffered reads that drop their pages right away.
            Err(e) if e.raw_os_error() == Some(libc::EINVAL) => {}
            Err(e) => return Err(e),
        }
    }
    let file = File::open(path)?;
    let advice = if mode == CacheMode::Direct {
        libc::POSIX_FADV_RANDOM
    } else {
        libc::POSIX_FADV_NORMAL
    };
    unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, advice) };
    Ok((file, false))
}

#[cfg(target_os = "macos")]
fn open_with_mode(path: &Path, mode: CacheMode) -> io::Result<(File, bool)> {
    use std::os::unix::io::AsRawFd;
    let file = File::open(path)?;
    if mode == CacheMode::Direct {
        let fd = file.as_raw_fd();
        // Best effort: both are hints and fail only on exotic file systems.
        unsafe {
            libc::fcntl(fd, libc::F_NOCACHE, 1);
            libc::fcntl(fd, libc::F_RDAHEAD, 0);
        }
    }
    Ok((file, false))
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn open_with_mode(path: &Path, _mode: CacheMode) -> io::Result<(File, bool)> {
    // Windows (and any other OS): no page-cache bypass, so no alignment
    // requirement; `read_at` takes the plain branch.
    Ok((File::open(path)?, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    pub(crate) fn temp_file(name: &str, len: usize) -> (PathBuf, Vec<u8>) {
        let dir = std::env::temp_dir().join(format!("tachyon-io-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        let data: Vec<u8> = (0..len).map(|i| (i * 31 % 251) as u8).collect();
        let mut f = File::create(&path).unwrap();
        f.write_all(&data).unwrap();
        (path, data)
    }

    #[test]
    fn unaligned_ranges_match_both_modes() {
        let (path, data) = temp_file("ranges.bin", 3 * ALIGN + 123);
        for mode in [CacheMode::Buffered, CacheMode::Direct] {
            let f = ReadFile::open(&path, mode).unwrap();
            for (off, len) in [
                (0u64, 1usize),
                (1, 4095),
                (4095, 2),
                (5000, 7000),
                (3 * ALIGN as u64, 123),
                (0, 3 * ALIGN + 123),
            ] {
                let c = f.read_at(off, len).unwrap();
                assert_eq!(
                    c.as_slice(),
                    &data[off as usize..off as usize + len],
                    "{mode:?} {off}+{len}"
                );
                let mut dst = vec![0u8; len];
                f.read_into(off, &mut dst).unwrap();
                assert_eq!(dst, &data[off as usize..off as usize + len]);
            }
            assert!(f.read_at(3 * ALIGN as u64, 124).is_err());
        }
    }
}
