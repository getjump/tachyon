//! Device read ceiling: sequential and random bandwidth per block size and
//! queue depth, one JSON line per cell.
//!
//!     disk_probe [--mode direct|buffered] [--blocks 4k,64k,512k,1536k,8m]
//!                [--threads 1,4,8,16] [--pattern seq,rand] [--bytes 2g]
//!                [--secs 3] [--make 4g] FILE...
//!
//! `--make SIZE` first writes FILE (one path) without leaving it in the page
//! cache, so the probe measures the device and not RAM. Files that another
//! process recently read may be partly cached; prefer a fresh `--make` file
//! for the ceiling and the real checkpoint only as a cross-check.

use std::io::{self, Write};
use std::path::PathBuf;

use tachyon_io::probe::{self, Pattern};
use tachyon_io::{CacheMode, ReadFile};

fn parse_size(s: &str) -> u64 {
    let s = s.trim().to_ascii_lowercase();
    let (num, mul) = if let Some(n) = s.strip_suffix('g') {
        (n, 1u64 << 30)
    } else if let Some(n) = s.strip_suffix('m') {
        (n, 1 << 20)
    } else if let Some(n) = s.strip_suffix('k') {
        (n, 1 << 10)
    } else {
        (s.as_str(), 1)
    };
    (num.parse::<f64>().expect("size") * mul as f64) as u64
}

fn make_file(path: &PathBuf, size: u64) -> io::Result<()> {
    let mut f = std::fs::File::create(path)?;
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::io::AsRawFd;
        unsafe { libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1) };
    }
    let mut block = vec![0u8; 8 << 20];
    let mut x = 0x1234_5678_9abc_def0u64;
    let mut written = 0u64;
    while written < size {
        for w in block.chunks_mut(8) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            w.copy_from_slice(&x.to_le_bytes()[..w.len()]);
        }
        let n = ((size - written) as usize).min(block.len());
        f.write_all(&block[..n])?;
        written += n as u64;
    }
    f.sync_all()?;
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let mut mode = CacheMode::Direct;
    let mut blocks = vec![4 << 10, 64 << 10, 512 << 10, 1536 << 10, 8 << 20];
    let mut threads = vec![1usize, 4, 8, 16];
    let mut patterns = vec![Pattern::Sequential, Pattern::Random];
    let mut bytes = 2u64 << 30;
    let mut secs = 3.0f64;
    let mut make = None;
    let mut paths = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().expect("missing value");
        match a.as_str() {
            "--mode" => {
                mode = match val().as_str() {
                    "buffered" => CacheMode::Buffered,
                    _ => CacheMode::Direct,
                }
            }
            "--blocks" => blocks = val().split(',').map(|s| parse_size(s) as usize).collect(),
            "--threads" => threads = val().split(',').map(|s| s.parse().unwrap()).collect(),
            "--pattern" => {
                patterns = val()
                    .split(',')
                    .map(|p| {
                        if p == "seq" {
                            Pattern::Sequential
                        } else {
                            Pattern::Random
                        }
                    })
                    .collect()
            }
            "--bytes" => bytes = parse_size(&val()),
            "--secs" => secs = val().parse().unwrap(),
            "--make" => make = Some(parse_size(&val())),
            _ => paths.push(PathBuf::from(a)),
        }
    }
    if paths.is_empty() {
        eprintln!("usage: disk_probe [options] FILE...");
        std::process::exit(2);
    }
    if let Some(size) = make {
        if !paths[0].exists() {
            eprintln!("writing {} ({} MB) ...", paths[0].display(), size >> 20);
            make_file(&paths[0], size)?;
        }
    }
    let files = paths
        .iter()
        .map(|p| ReadFile::open(p, mode))
        .collect::<io::Result<Vec<_>>>()?;
    let total: u64 = files.iter().map(ReadFile::len).sum();
    eprintln!(
        "{} files, {:.2} GB, mode {:?}, O_DIRECT {}",
        files.len(),
        total as f64 / 1e9,
        mode,
        files[0].is_aligned()
    );
    let mut seed = 1u64;
    for &pattern in &patterns {
        for &block in &blocks {
            for &t in &threads {
                seed += 1;
                let r = probe::run(&files, block, t, pattern, bytes, secs, seed)?;
                println!("{}", r.json());
            }
        }
    }
    Ok(())
}
