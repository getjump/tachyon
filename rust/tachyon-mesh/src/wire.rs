//! The wire format between a head and its stage workers.
//!
//! A frame is `u32 length | u8 tag | payload`, little-endian, `length`
//! counting the tag and the payload. Activations travel as raw tensor bytes
//! in the dtype the sending stage produced, so a boundary between two stages
//! of the same backend is lossless.

use std::io::{self, Read, Write};

pub const MAGIC: [u8; 4] = *b"TMSH";
pub const VERSION: u16 = 3;
/// The span a head asks for to measure the link: no layers, no checkpoint
/// check, only [`Msg::Ping`] answered.
pub const PROBE_SPAN: (u32, u32) = (0, 0);

/// Largest frame either side accepts (a long prefill chunk of activations
/// is tens of MB; full-vocabulary logits are ~1 MB).
pub const MAX_FRAME: usize = 1 << 30;
/// Frames of the handshake: hello, welcome, info, auth.
pub const MAX_HANDSHAKE_FRAME: usize = 64 << 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireDType {
    F32 = 0,
    BF16 = 1,
    F16 = 2,
}

impl WireDType {
    pub fn size(self) -> usize {
        match self {
            WireDType::F32 => 4,
            WireDType::BF16 | WireDType::F16 => 2,
        }
    }

    fn from_u8(v: u8) -> io::Result<Self> {
        match v {
            0 => Ok(WireDType::F32),
            1 => Ok(WireDType::BF16),
            2 => Ok(WireDType::F16),
            _ => Err(invalid(format!("unknown dtype tag {v}"))),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub dtype: WireDType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

/// What the last stage returns for a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    /// Nothing but completion (a prefill chunk that is not the last).
    Nothing = 0,
    /// The greedy token of the last position.
    Greedy = 1,
    /// Full logits of the last position.
    Logits = 2,
}

/// One forward step of `ids.len()` positions starting at `offset`.
#[derive(Clone, Debug, PartialEq)]
pub struct StepIn {
    pub offset: u64,
    pub ids: Vec<u32>,
    pub want: Want,
    /// The previous stage's output; empty for the first stage.
    pub act: Vec<Tensor>,
    /// The prompt length, on the first step of a prefill: the stage reserves
    /// sequence room for it and its decode headroom, as one machine does.
    /// 0 leaves the room as it is.
    pub reserve: u64,
    /// Keep a snapshot of the state after this step under this id (0: none),
    /// to continue a later prompt from ([`Msg::Restore`]).
    pub snapshot: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum StepOut {
    /// Activations for the next stage.
    Act(Vec<Tensor>),
    /// A last stage's answer to [`Want::Nothing`].
    Done,
    Greedy(u32),
    Logits(Vec<f32>),
}

/// What a worker tells the head before the head authenticates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkerInfo {
    pub backend: String,
    pub host: String,
    pub fingerprint: String,
    pub n_layers: u32,
    /// The layers it holds now, if any.
    pub span: Option<(u32, u32)>,
    /// Bytes it offers for weights and state.
    pub mem_bytes: u64,
    /// It keeps layers a head sends ([`crate::deliver`]), so it needs no
    /// copy of the head's checkpoint.
    pub cache: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Msg {
    /// head -> worker, in the clear: open a session with the first Noise
    /// handshake message.
    Hello {
        version: u16,
        noise: Vec<u8>,
    },
    /// worker -> head, in the clear: the second Noise handshake message.
    Welcome {
        version: u16,
        noise: Vec<u8>,
    },
    /// worker -> head, sealed: describe the worker.
    Info(WorkerInfo),
    /// head -> worker, sealed: assign layers of this checkpoint.
    Auth {
        fingerprint: String,
        span: (u32, u32),
    },
    /// worker -> head: the assigned layers are loaded.
    Ready {
        span: (u32, u32),
        load_ms: u64,
    },
    Step(StepIn),
    /// worker -> head: a step's output and the worker's compute time.
    Result {
        out: StepOut,
        compute_us: u64,
    },
    /// head -> worker: drop the sequence state and the snapshots.
    Reset,
    /// head -> worker: continue from the snapshot with this id; 0 starts an
    /// empty sequence and keeps the snapshots.
    Restore(u64),
    Ok,
    Error(String),
    /// A round trip carrying `pad` both ways: the link probe and keepalive.
    Ping(u64, Vec<u8>),
    Pong(u64, Vec<u8>),
    /// worker -> head, after `Auth`: the size of each named part of the
    /// head's checkpoint ([`crate::deliver`]) the worker lacks.
    SizeOf(Vec<String>),
    /// head -> worker: the sizes asked for, in order.
    Sizes(Vec<u64>),
    /// worker -> head: send this part from byte `from` on.
    Fetch {
        part: String,
        from: u64,
    },
    /// head -> worker: the next bytes of the part being fetched.
    Chunk(Vec<u8>),
    /// head -> worker, after a part's last chunk: SHA-256 of the whole part.
    Sum(Vec<u8>),
}

impl Msg {
    /// A short label for logs and errors, never the payload.
    pub fn name(&self) -> &'static str {
        match self {
            Msg::Hello { .. } => "hello",
            Msg::Welcome { .. } => "welcome",
            Msg::Info(_) => "info",
            Msg::Auth { .. } => "auth",
            Msg::Ready { .. } => "ready",
            Msg::Step(_) => "step",
            Msg::Result { out, .. } => out.name(),
            Msg::Reset => "reset",
            Msg::Restore(_) => "restore",
            Msg::Ok => "ok",
            Msg::Error(_) => "error",
            Msg::Ping(..) => "ping",
            Msg::Pong(..) => "pong",
            Msg::SizeOf(_) => "size request",
            Msg::Sizes(_) => "sizes",
            Msg::Fetch { .. } => "fetch",
            Msg::Chunk(_) => "chunk",
            Msg::Sum(_) => "checksum",
        }
    }
}

impl StepOut {
    pub fn name(&self) -> &'static str {
        match self {
            StepOut::Act(_) => "activations",
            StepOut::Done => "done",
            StepOut::Greedy(_) => "token",
            StepOut::Logits(_) => "logits",
        }
    }
}

const T_HELLO: u8 = 1;
const T_WELCOME: u8 = 2;
const T_AUTH: u8 = 3;
const T_READY: u8 = 4;
const T_STEP: u8 = 5;
const T_RESULT: u8 = 6;
const T_RESET: u8 = 7;
const T_OK: u8 = 8;
const T_ERROR: u8 = 9;
const T_PING: u8 = 10;
const T_PONG: u8 = 11;
const T_RESTORE: u8 = 12;
const T_INFO: u8 = 13;
const T_SIZEOF: u8 = 14;
const T_SIZES: u8 = 15;
const T_FETCH: u8 = 16;
const T_CHUNK: u8 = 17;
const T_SUM: u8 = 18;

const O_ACT: u8 = 0;
const O_DONE: u8 = 1;
const O_GREEDY: u8 = 2;
const O_LOGITS: u8 = 3;

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

#[derive(Default)]
struct Enc(Vec<u8>);

impl Enc {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn raw(&mut self, v: &[u8]) {
        self.0.extend_from_slice(v);
    }
    fn bytes(&mut self, v: &[u8]) {
        self.u64(v.len() as u64);
        self.raw(v);
    }
    fn str(&mut self, v: &str) {
        self.bytes(v.as_bytes());
    }
    fn span(&mut self, v: (u32, u32)) {
        self.u32(v.0);
        self.u32(v.1);
    }
    fn tensor(&mut self, t: &Tensor) {
        self.u8(t.dtype as u8);
        self.u8(t.shape.len() as u8);
        for &d in &t.shape {
            self.u64(d as u64);
        }
        self.bytes(&t.bytes);
    }
    fn tensors(&mut self, ts: &[Tensor]) {
        self.u8(ts.len() as u8);
        for t in ts {
            self.tensor(t);
        }
    }
}

struct Dec<'a> {
    buf: &'a [u8],
}

impl<'a> Dec<'a> {
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.buf.len() < n {
            return Err(invalid(format!(
                "frame ends early: need {n} bytes, {} left",
                self.buf.len()
            )));
        }
        let (head, tail) = self.buf.split_at(n);
        self.buf = tail;
        Ok(head)
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn arr<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        Ok(self.take(N)?.try_into().unwrap())
    }
    fn len(&mut self) -> io::Result<usize> {
        let n = self.u64()?;
        usize::try_from(n)
            .ok()
            .filter(|&n| n <= self.buf.len())
            .ok_or_else(|| invalid(format!("length {n} exceeds the frame")))
    }
    /// Everything left in the frame.
    fn rest(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.buf).to_vec()
    }
    fn bytes(&mut self) -> io::Result<Vec<u8>> {
        let n = self.len()?;
        Ok(self.take(n)?.to_vec())
    }
    fn str(&mut self) -> io::Result<String> {
        String::from_utf8(self.bytes()?).map_err(|e| invalid(format!("string: {e}")))
    }
    fn span(&mut self) -> io::Result<(u32, u32)> {
        Ok((self.u32()?, self.u32()?))
    }
    fn tensor(&mut self) -> io::Result<Tensor> {
        let dtype = WireDType::from_u8(self.u8()?)?;
        let ndim = self.u8()? as usize;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(usize::try_from(self.u64()?).map_err(|_| invalid("dim".into()))?);
        }
        let bytes = self.bytes()?;
        let numel = shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or_else(|| invalid(format!("shape {shape:?} overflows")))?;
        if numel.checked_mul(dtype.size()) != Some(bytes.len()) {
            return Err(invalid(format!(
                "tensor {shape:?} {dtype:?} carries {} bytes",
                bytes.len()
            )));
        }
        Ok(Tensor {
            dtype,
            shape,
            bytes,
        })
    }
    fn tensors(&mut self) -> io::Result<Vec<Tensor>> {
        let n = self.u8()? as usize;
        (0..n).map(|_| self.tensor()).collect()
    }
    fn end(&self) -> io::Result<()> {
        if self.buf.is_empty() {
            Ok(())
        } else {
            Err(invalid(format!("{} trailing bytes", self.buf.len())))
        }
    }
}

impl Msg {
    /// The whole frame, length prefix included.
    pub fn encode(&self) -> Vec<u8> {
        let mut e = Enc::default();
        e.u32(0);
        match self {
            Msg::Hello { version, noise } | Msg::Welcome { version, noise } => {
                e.u8(if matches!(self, Msg::Hello { .. }) {
                    T_HELLO
                } else {
                    T_WELCOME
                });
                e.raw(&MAGIC);
                e.u16(*version);
                e.raw(noise);
            }
            Msg::Info(info) => {
                e.u8(T_INFO);
                e.str(&info.backend);
                e.str(&info.host);
                e.str(&info.fingerprint);
                e.u32(info.n_layers);
                match info.span {
                    Some(s) => {
                        e.u8(1);
                        e.span(s);
                    }
                    None => e.u8(0),
                }
                e.u64(info.mem_bytes);
                e.u8(u8::from(info.cache));
            }
            Msg::Auth { fingerprint, span } => {
                e.u8(T_AUTH);
                e.str(fingerprint);
                e.span(*span);
            }
            Msg::Ready { span, load_ms } => {
                e.u8(T_READY);
                e.span(*span);
                e.u64(*load_ms);
            }
            Msg::Step(step) => {
                e.u8(T_STEP);
                e.u64(step.offset);
                e.u32(step.ids.len() as u32);
                for &id in &step.ids {
                    e.u32(id);
                }
                e.u8(step.want as u8);
                e.u64(step.reserve);
                e.u64(step.snapshot);
                e.tensors(&step.act);
            }
            Msg::Result { out, compute_us } => {
                e.u8(T_RESULT);
                e.u64(*compute_us);
                match out {
                    StepOut::Act(ts) => {
                        e.u8(O_ACT);
                        e.tensors(ts);
                    }
                    StepOut::Done => e.u8(O_DONE),
                    StepOut::Greedy(id) => {
                        e.u8(O_GREEDY);
                        e.u32(*id);
                    }
                    StepOut::Logits(v) => {
                        e.u8(O_LOGITS);
                        e.u64(v.len() as u64);
                        for x in v {
                            e.raw(&x.to_le_bytes());
                        }
                    }
                }
            }
            Msg::Reset => e.u8(T_RESET),
            Msg::Restore(len) => {
                e.u8(T_RESTORE);
                e.u64(*len);
            }
            Msg::Ok => e.u8(T_OK),
            Msg::Error(s) => {
                e.u8(T_ERROR);
                e.str(s);
            }
            Msg::Ping(v, pad) => {
                e.u8(T_PING);
                e.u64(*v);
                e.bytes(pad);
            }
            Msg::Pong(v, pad) => {
                e.u8(T_PONG);
                e.u64(*v);
                e.bytes(pad);
            }
            Msg::SizeOf(parts) => {
                e.u8(T_SIZEOF);
                e.u32(parts.len() as u32);
                for p in parts {
                    e.str(p);
                }
            }
            Msg::Sizes(sizes) => {
                e.u8(T_SIZES);
                e.u32(sizes.len() as u32);
                for &n in sizes {
                    e.u64(n);
                }
            }
            Msg::Fetch { part, from } => {
                e.u8(T_FETCH);
                e.str(part);
                e.u64(*from);
            }
            Msg::Chunk(bytes) => {
                e.u8(T_CHUNK);
                e.bytes(bytes);
            }
            Msg::Sum(sum) => {
                e.u8(T_SUM);
                e.bytes(sum);
            }
        }
        let len = (e.0.len() - 4) as u32;
        e.0[..4].copy_from_slice(&len.to_le_bytes());
        e.0
    }

    /// Decode one frame body (tag and payload, without the length prefix).
    pub fn decode(body: &[u8]) -> io::Result<Self> {
        let mut d = Dec { buf: body };
        let magic = |d: &mut Dec| -> io::Result<()> {
            if d.arr::<4>()? != MAGIC {
                return Err(invalid("not a tachyon mesh peer".into()));
            }
            Ok(())
        };
        let msg = match d.u8()? {
            T_HELLO => {
                magic(&mut d)?;
                Msg::Hello {
                    version: d.u16()?,
                    noise: d.rest(),
                }
            }
            T_WELCOME => {
                magic(&mut d)?;
                Msg::Welcome {
                    version: d.u16()?,
                    noise: d.rest(),
                }
            }
            T_INFO => Msg::Info(WorkerInfo {
                backend: d.str()?,
                host: d.str()?,
                fingerprint: d.str()?,
                n_layers: d.u32()?,
                span: match d.u8()? {
                    0 => None,
                    _ => Some(d.span()?),
                },
                mem_bytes: d.u64()?,
                cache: d.u8()? != 0,
            }),
            T_AUTH => Msg::Auth {
                fingerprint: d.str()?,
                span: d.span()?,
            },
            T_READY => Msg::Ready {
                span: d.span()?,
                load_ms: d.u64()?,
            },
            T_STEP => {
                let offset = d.u64()?;
                let n = d.u32()? as usize;
                if n > d.buf.len() / 4 {
                    return Err(invalid(format!("{n} ids exceed the frame")));
                }
                let ids = (0..n).map(|_| d.u32()).collect::<io::Result<_>>()?;
                let want = match d.u8()? {
                    0 => Want::Nothing,
                    1 => Want::Greedy,
                    2 => Want::Logits,
                    v => return Err(invalid(format!("unknown want {v}"))),
                };
                let reserve = d.u64()?;
                let snapshot = d.u64()?;
                Msg::Step(StepIn {
                    offset,
                    ids,
                    want,
                    act: d.tensors()?,
                    reserve,
                    snapshot,
                })
            }
            T_RESULT => {
                let compute_us = d.u64()?;
                let out = match d.u8()? {
                    O_ACT => StepOut::Act(d.tensors()?),
                    O_DONE => StepOut::Done,
                    O_GREEDY => StepOut::Greedy(d.u32()?),
                    O_LOGITS => {
                        let n = d.u64()? as usize;
                        if n > d.buf.len() / 4 {
                            return Err(invalid(format!("{n} logits exceed the frame")));
                        }
                        let raw = d.take(n * 4)?;
                        StepOut::Logits(
                            raw.as_chunks::<4>()
                                .0
                                .iter()
                                .map(|c| f32::from_le_bytes(*c))
                                .collect(),
                        )
                    }
                    v => return Err(invalid(format!("unknown step output {v}"))),
                };
                Msg::Result { out, compute_us }
            }
            T_RESET => Msg::Reset,
            T_RESTORE => Msg::Restore(d.u64()?),
            T_OK => Msg::Ok,
            T_ERROR => Msg::Error(d.str()?),
            T_PING => Msg::Ping(d.u64()?, d.bytes()?),
            T_PONG => Msg::Pong(d.u64()?, d.bytes()?),
            T_SIZEOF => {
                let n = d.u32()? as usize;
                if n > d.buf.len() / 8 {
                    return Err(invalid(format!("{n} part names exceed the frame")));
                }
                Msg::SizeOf((0..n).map(|_| d.str()).collect::<io::Result<_>>()?)
            }
            T_SIZES => {
                let n = d.u32()? as usize;
                if n > d.buf.len() / 8 {
                    return Err(invalid(format!("{n} sizes exceed the frame")));
                }
                Msg::Sizes((0..n).map(|_| d.u64()).collect::<io::Result<_>>()?)
            }
            T_FETCH => Msg::Fetch {
                part: d.str()?,
                from: d.u64()?,
            },
            T_CHUNK => Msg::Chunk(d.bytes()?),
            T_SUM => Msg::Sum(d.bytes()?),
            t => return Err(invalid(format!("unknown frame tag {t}"))),
        };
        d.end()?;
        Ok(msg)
    }
}

/// Write one message; returns the bytes written.
pub fn write_msg(w: &mut impl Write, msg: &Msg) -> io::Result<usize> {
    let frame = msg.encode();
    if frame.len() - 4 > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{} frame of {} bytes is over the limit",
                msg.name(),
                frame.len()
            ),
        ));
    }
    w.write_all(&frame)?;
    w.flush()?;
    Ok(frame.len())
}

/// Read one message; returns it and the bytes read.
pub fn read_msg(r: &mut impl Read) -> io::Result<(Msg, usize)> {
    read_msg_max(r, MAX_FRAME)
}

/// [`read_msg`] refusing frames longer than `max` before allocating them.
///
/// The body grows with the bytes that arrive, never to the declared length:
/// a peer that sends four bytes and stops costs a few KiB, not [`MAX_FRAME`]
/// (a len of a gigabyte would otherwise be allocated on the strength of the
/// prefix alone). A frame that ends early is [`io::ErrorKind::UnexpectedEof`]
/// as it was when the body was read in one go.
pub fn read_msg_max(r: &mut impl Read, max: usize) -> io::Result<(Msg, usize)> {
    const STEP: usize = 8 << 10;
    let mut len = [0u8; 4];
    r.read_exact(&mut len)?;
    let len = u32::from_le_bytes(len) as usize;
    if len == 0 || len > max.min(MAX_FRAME) {
        return Err(invalid(format!("frame length {len} out of range")));
    }
    let mut body = Vec::with_capacity(len.min(STEP));
    while body.len() < len {
        let at = body.len();
        body.resize(at + (len - at).min(STEP), 0);
        r.read_exact(&mut body[at..])?;
    }
    Ok((Msg::decode(&body)?, len + 4))
}

/// Feed `bytes` to the frame reader and the decoder as a peer would send
/// them: the entry point of `fuzz/fuzz_targets/wire_read.rs`.
///
/// Every input must end in an error or in frames, never in a panic, and the
/// reader never buffers more than the bytes that are actually there.
pub fn fuzz_read(bytes: &[u8]) {
    let _ = Msg::decode(bytes);
    let mut at = 0;
    while at < bytes.len() {
        let mut rest = &bytes[at..];
        match read_msg(&mut rest) {
            Ok((msg, n)) => {
                // The decoder's output goes back through the encoder too.
                let _ = msg.encode();
                at += n;
            }
            Err(_) => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round(msg: Msg) {
        let frame = msg.encode();
        let (back, n) = read_msg(&mut &frame[..]).unwrap();
        assert_eq!(n, frame.len());
        assert_eq!(back, msg);
    }

    #[test]
    fn every_message_round_trips() {
        let t = Tensor {
            dtype: WireDType::BF16,
            shape: vec![1, 3, 8192],
            bytes: (0..3 * 8192 * 2).map(|i| i as u8).collect(),
        };
        round(Msg::Hello {
            version: VERSION,
            noise: vec![7; 48],
        });
        round(Msg::Welcome {
            version: VERSION,
            noise: vec![1; 48],
        });
        round(Msg::Info(WorkerInfo {
            backend: "mlx".into(),
            host: "box".into(),
            fingerprint: "abc".into(),
            n_layers: 40,
            span: Some((20, 40)),
            mem_bytes: 1 << 34,
            cache: true,
        }));
        round(Msg::Auth {
            fingerprint: "abc".into(),
            span: (0, 20),
        });
        round(Msg::Ready {
            span: (20, 40),
            load_ms: 1234,
        });
        round(Msg::Step(StepIn {
            offset: 17,
            ids: vec![1, 2, 3],
            want: Want::Greedy,
            act: vec![t.clone(), t.clone(), t],
            reserve: 4096,
            snapshot: 7,
        }));
        round(Msg::Result {
            out: StepOut::Logits(vec![0.5, -1.25, f32::MIN]),
            compute_us: 9,
        });
        round(Msg::Result {
            out: StepOut::Greedy(198),
            compute_us: 9,
        });
        round(Msg::Result {
            out: StepOut::Done,
            compute_us: 0,
        });
        round(Msg::Reset);
        round(Msg::Restore(1234));
        round(Msg::Ok);
        round(Msg::Error("boom".into()));
        round(Msg::Ping(5, vec![]));
        round(Msg::Pong(5, vec![7; 300]));
        round(Msg::SizeOf(vec!["config".into(), "layer.20".into()]));
        round(Msg::Sizes(vec![1234, 1 << 33]));
        round(Msg::Fetch {
            part: "layer.20".into(),
            from: 77,
        });
        round(Msg::Chunk(vec![3; 1000]));
        round(Msg::Sum(vec![9; 32]));
    }

    #[test]
    fn rejects_bad_frames() {
        let mut frame = Msg::Ping(1, vec![]).encode();
        frame[4] = 99;
        assert!(read_msg(&mut &frame[..]).is_err());

        let t = Tensor {
            dtype: WireDType::F32,
            shape: vec![2, 2],
            bytes: vec![0; 15],
        };
        let frame = Msg::Result {
            out: StepOut::Act(vec![t]),
            compute_us: 0,
        }
        .encode();
        assert!(read_msg(&mut &frame[..]).is_err());

        let huge = (MAX_FRAME as u32 + 1).to_le_bytes();
        assert!(read_msg(&mut &huge[..]).is_err());
        let big = Msg::Ping(1, vec![0; MAX_HANDSHAKE_FRAME]).encode();
        assert!(read_msg_max(&mut &big[..], MAX_HANDSHAKE_FRAME).is_err());
        assert!(read_msg(&mut &big[..]).is_ok());

        let mut short = Msg::Ping(1, vec![1, 2]).encode();
        short.truncate(short.len() - 1);
        assert!(read_msg(&mut &short[..]).is_err());

        let mut many = Msg::SizeOf(vec![]).encode();
        many[5..9].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(read_msg(&mut &many[..]).is_err());
    }

    /// The bytes are the protocol: a peer reads the same frames before and
    /// after any change to the reader.
    #[test]
    fn valid_frames_keep_their_bytes() {
        assert_eq!(Msg::Ok.encode(), [1, 0, 0, 0, T_OK]);
        assert_eq!(
            Msg::Hello {
                version: VERSION,
                noise: vec![1, 2],
            }
            .encode(),
            [9, 0, 0, 0, T_HELLO, b'T', b'M', b'S', b'H', 3, 0, 1, 2]
        );
        assert_eq!(
            Msg::Ping(5, vec![0xaa]).encode(),
            [
                18, 0, 0, 0, T_PING, 5, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0xaa
            ]
        );
        assert_eq!(
            Msg::Chunk(vec![7]).encode(),
            [10, 0, 0, 0, T_CHUNK, 1, 0, 0, 0, 0, 0, 0, 0, 7]
        );
    }

    /// A reader over `data` that records the largest buffer it is asked for.
    struct Recorder<'a> {
        data: &'a [u8],
        at: usize,
        biggest: usize,
    }

    impl Read for Recorder<'_> {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            self.biggest = self.biggest.max(out.len());
            let n = (self.data.len() - self.at).min(out.len());
            out[..n].copy_from_slice(&self.data[self.at..self.at + n]);
            self.at += n;
            Ok(n)
        }
    }

    /// A four-byte length must not become [`MAX_FRAME`] of memory before its
    /// bytes arrive: the reader grows with what the peer sends.
    #[test]
    fn a_declared_length_is_not_allocated_up_front() {
        let declared = (MAX_FRAME as u32).to_le_bytes();
        let mut r = Recorder {
            data: &declared,
            at: 0,
            biggest: 0,
        };
        let err = read_msg_max(&mut r, MAX_FRAME).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof, "{err}");
        assert!(
            r.biggest <= 8 << 10,
            "asked for {} bytes at once",
            r.biggest
        );
    }
}
