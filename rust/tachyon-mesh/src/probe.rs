//! Measure a link before splitting a model over it: round trips that carry
//! one boundary's worth of bytes each way to a running worker, which answers
//! without loading anything.

use std::io;
use std::time::{Duration, Instant};

use crate::link::{Link, wait_ready};
use crate::wire::{Msg, PROBE_SPAN, WorkerInfo};

/// Boundary bytes of one decode token of Qwen4-35B-A3B: four bf16 streams
/// of 2048 plus the pending residual pair.
pub const DEFAULT_PROBE_BYTES: usize = 24 << 10;

pub struct ProbeReport {
    pub info: WorkerInfo,
    pub bytes: usize,
    /// Round trips in microseconds, sorted.
    pub rtt_us: Vec<u64>,
}

impl ProbeReport {
    pub fn quantile_ms(&self, q: f64) -> f64 {
        let i = ((self.rtt_us.len() - 1) as f64 * q).round() as usize;
        self.rtt_us[i] as f64 / 1e3
    }
}

pub fn probe(
    addr: &str,
    token: &[u8],
    bytes: usize,
    count: usize,
    timeout: Duration,
) -> io::Result<ProbeReport> {
    let pending = Link::connect(addr, token, timeout)?;
    let info = pending.info.clone();
    let mut link = pending.assign(&info.fingerprint, PROBE_SPAN)?;
    wait_ready(&mut link, PROBE_SPAN, None)?;
    link.set_timeout(Some(timeout))?;
    let pad = vec![0x5a; bytes];
    let warmup = 3;
    let mut rtt_us = Vec::with_capacity(count);
    for seq in 0..(count + warmup) as u64 {
        let t = Instant::now();
        link.send(&Msg::Ping(seq, pad.clone()))?;
        match link.recv()? {
            Msg::Pong(s, p) if s == seq && p.len() == bytes => {}
            Msg::Error(e) => return Err(io::Error::other(format!("worker {addr}: {e}"))),
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("worker {addr} answered {} to a ping", other.name()),
                ));
            }
        }
        if seq >= warmup as u64 {
            rtt_us.push(t.elapsed().as_micros() as u64);
        }
    }
    rtt_us.sort_unstable();
    Ok(ProbeReport {
        info,
        bytes,
        rtt_us,
    })
}
