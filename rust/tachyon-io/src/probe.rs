//! Raw read bandwidth of the device under the model files: the ceiling the
//! streaming path is judged against.

use std::io;
use std::sync::Arc;
use std::time::Instant;

use crate::file::{ALIGN, ReadFile};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pattern {
    /// Each thread reads its own contiguous region front to back.
    Sequential,
    /// Uniform random `ALIGN`-aligned offsets over all files.
    Random,
}

impl Pattern {
    pub fn name(self) -> &'static str {
        match self {
            Self::Sequential => "seq",
            Self::Random => "rand",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ProbeResult {
    pub pattern: Pattern,
    pub block: usize,
    pub threads: usize,
    pub bytes: u64,
    pub secs: f64,
    pub mb_s: f64,
    pub iops: f64,
    pub p50_us: f64,
    pub p99_us: f64,
}

impl ProbeResult {
    pub fn json(&self) -> String {
        format!(
            "{{\"pattern\":\"{}\",\"block\":{},\"threads\":{},\"bytes\":{},\"secs\":{:.3},\"mb_s\":{:.1},\"iops\":{:.0},\"p50_us\":{:.1},\"p99_us\":{:.1}}}",
            self.pattern.name(),
            self.block,
            self.threads,
            self.bytes,
            self.secs,
            self.mb_s,
            self.iops,
            self.p50_us,
            self.p99_us
        )
    }
}

/// xorshift64*: deterministic, dependency-free.
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub(crate) fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}

/// Read `block`-sized ranges with `threads` concurrent readers until
/// `max_bytes` or `max_secs`, whichever comes first. Bytes are MB = 1e6.
pub fn run(
    files: &[ReadFile],
    block: usize,
    threads: usize,
    pattern: Pattern,
    max_bytes: u64,
    max_secs: f64,
    seed: u64,
) -> io::Result<ProbeResult> {
    let files: Arc<Vec<ReadFile>> = Arc::new(
        files
            .iter()
            .map(ReadFile::try_clone)
            .collect::<io::Result<Vec<_>>>()?,
    );
    let usable: Vec<u64> = files
        .iter()
        .map(|f| f.len().saturating_sub(block as u64))
        .collect();
    if usable.iter().all(|&u| u == 0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "files are smaller than one block",
        ));
    }
    let total: u64 = usable.iter().sum();
    let threads = threads.max(1);
    let per_thread = (max_bytes / threads as u64).max(block as u64);
    let start = Instant::now();
    let handles: Vec<_> = (0..threads)
        .map(|t| {
            let files = Arc::clone(&files);
            let usable = usable.clone();
            std::thread::spawn(move || -> io::Result<(u64, Vec<f64>)> {
                let mut rng = Rng::new(seed ^ (t as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                let mut done = 0u64;
                let mut lat = Vec::new();
                // Sequential: thread `t` owns the t-th slice of the
                // concatenated files.
                let mut cursor = total / threads as u64 * t as u64;
                let t0 = Instant::now();
                while done < per_thread && t0.elapsed().as_secs_f64() < max_secs {
                    let global = match pattern {
                        Pattern::Random => rng.next() % total,
                        Pattern::Sequential => {
                            let g = cursor % total;
                            cursor += block as u64;
                            g
                        }
                    };
                    let (mut fi, mut off) = (0usize, global);
                    while off >= usable[fi] {
                        off -= usable[fi];
                        fi += 1;
                    }
                    let off = off & !(ALIGN as u64 - 1);
                    let r0 = Instant::now();
                    let chunk = files[fi].read_at(off, block)?;
                    lat.push(r0.elapsed().as_secs_f64() * 1e6);
                    std::hint::black_box(chunk.as_slice()[0]);
                    done += block as u64;
                }
                Ok((done, lat))
            })
        })
        .collect();
    let mut bytes = 0u64;
    let mut lat = Vec::new();
    for h in handles {
        let (b, l) = h
            .join()
            .map_err(|_| io::Error::other("probe thread panicked"))??;
        bytes += b;
        lat.extend(l);
    }
    let secs = start.elapsed().as_secs_f64();
    lat.sort_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| {
        if lat.is_empty() {
            0.0
        } else {
            lat[((lat.len() - 1) as f64 * p) as usize]
        }
    };
    Ok(ProbeResult {
        pattern,
        block,
        threads,
        bytes,
        secs,
        mb_s: bytes as f64 / 1e6 / secs,
        iops: lat.len() as f64 / secs,
        p50_us: pct(0.5),
        p99_us: pct(0.99),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::file::CacheMode;
    use std::io::Write;

    #[test]
    fn probe_runs_on_a_small_file() {
        let dir = std::env::temp_dir().join(format!("tachyon-io-probe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("p.bin");
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&vec![7u8; 64 * ALIGN])
            .unwrap();
        let f = ReadFile::open(&path, CacheMode::Direct).unwrap();
        for pattern in [Pattern::Sequential, Pattern::Random] {
            let r = run(
                std::slice::from_ref(&f),
                ALIGN,
                2,
                pattern,
                32 * ALIGN as u64,
                2.0,
                1,
            )
            .unwrap();
            assert!(r.bytes >= ALIGN as u64);
            assert!(r.mb_s > 0.0);
        }
    }
}
