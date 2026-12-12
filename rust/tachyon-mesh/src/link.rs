//! A framed, encrypted TCP connection between a head and a worker.
//!
//! Every connection opens with the Noise handshake
//! `Noise_NNpsk0_25519_AESGCM_BLAKE2s`: fresh X25519 keys on both ends,
//! with the shared token (`TACHYON_MESH_TOKEN`) mixed in as the pre-shared
//! key. A peer without the token fails it, a replayed handshake gets no
//! further than the first encrypted frame, and the token never crosses the
//! network. After it every frame travels in AES-256-GCM records, so traffic
//! can be neither read nor altered on the way. AES-GCM (ring's assembly) runs
//! on the AES and carry-less multiply instructions of ARMv8 and x86-64 CPUs,
//! two to four times faster than ChaCha20-Poly1305 there.

use std::io::{self, BufReader, BufWriter, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

use sha2::{Digest, Sha256};

use crate::wire::{MAX_HANDSHAKE_FRAME, Msg, VERSION, WorkerInfo, read_msg_max, write_msg};

/// How long a head waits for a worker to load its layers.
pub const LOAD_TIMEOUT: Duration = Duration::from_secs(600);
/// The longest a head waits for one step's answer. A dead peer is found
/// sooner by TCP keepalive.
pub const STEP_TIMEOUT: Duration = Duration::from_secs(300);

const NOISE: &str = "Noise_NNpsk0_25519_AESGCM_BLAKE2s";
/// Binds the handshake to this protocol version.
const PROLOGUE: &[u8] = b"tachyon-mesh/3";
const TAG: usize = 16;
/// Plaintext bytes per record: the largest Noise message less its tag.
const RECORD: usize = 65535 - TAG;

/// The pre-shared key: 32 bytes from the token of any length.
fn psk(token: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"tachyon-mesh/2 psk");
    h.update(token);
    let mut out = [0u8; 32];
    out.copy_from_slice(h.finalize().as_slice());
    out
}

fn handshake(token: &[u8], initiator: bool) -> io::Result<snow::HandshakeState> {
    let key = psk(token);
    let params = NOISE.parse().map_err(noise)?;
    let b = snow::Builder::new(params)
        .psk(0, &key)
        .and_then(|b| b.prologue(PROLOGUE))
        .map_err(noise)?;
    if initiator {
        b.build_initiator()
    } else {
        b.build_responder()
    }
    .map_err(noise)
}

fn noise(e: snow::Error) -> io::Error {
    io::Error::other(format!("noise: {e}"))
}

/// Find a peer that died without closing (sleep, power loss, cable) in
/// about a minute instead of never.
fn keepalive(stream: &TcpStream) -> io::Result<()> {
    let ka = socket2::TcpKeepalive::new()
        .with_time(Duration::from_secs(20))
        .with_interval(Duration::from_secs(5));
    socket2::SockRef::from(stream).set_tcp_keepalive(&ka)
}

fn protocol(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Byte and frame counters of one link (frames before encryption).
#[derive(Clone, Copy, Debug, Default)]
pub struct LinkStats {
    pub frames_out: u64,
    pub frames_in: u64,
    pub bytes_out: u64,
    pub bytes_in: u64,
}

pub struct Link {
    reader: BufReader<TcpStream>,
    writer: BufWriter<TcpStream>,
    /// `None` until the handshake completes.
    noise: Option<snow::TransportState>,
    /// The last opened record and how much of it was read.
    plain: Vec<u8>,
    at: usize,
    scratch: Vec<u8>,
    pub peer: SocketAddr,
    pub stats: LinkStats,
}

/// Writes each piece of up to [`RECORD`] bytes as a sealed record
/// `u16 length | ciphertext`.
struct Seal<'a, W> {
    out: &'a mut W,
    noise: &'a mut snow::TransportState,
    buf: &'a mut Vec<u8>,
}

impl<W: Write> Write for Seal<'_, W> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let n = data.len().min(RECORD);
        if n == 0 {
            return Ok(0);
        }
        self.buf.resize(n + TAG, 0);
        let len = self
            .noise
            .write_message(&data[..n], self.buf)
            .map_err(noise)?;
        self.out.write_all(&(len as u16).to_le_bytes())?;
        self.out.write_all(&self.buf[..len])?;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}

/// Reads the plaintext of sealed records; a record that fails
/// authentication is an error, never data.
struct Open<'a, R> {
    inp: &'a mut R,
    noise: &'a mut snow::TransportState,
    plain: &'a mut Vec<u8>,
    at: &'a mut usize,
    buf: &'a mut Vec<u8>,
}

impl<R: Read> Read for Open<'_, R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        while *self.at == self.plain.len() {
            let mut len = [0u8; 2];
            self.inp.read_exact(&mut len)?;
            let len = u16::from_le_bytes(len) as usize;
            if len < TAG {
                return Err(protocol(format!("a record of {len} bytes")));
            }
            self.buf.resize(len, 0);
            self.inp.read_exact(self.buf)?;
            self.plain.resize(len, 0);
            let n = self.noise.read_message(self.buf, self.plain).map_err(|_| {
                protocol("a record failed authentication: the link was altered".into())
            })?;
            self.plain.truncate(n);
            *self.at = 0;
        }
        let n = out.len().min(self.plain.len() - *self.at);
        out[..n].copy_from_slice(&self.plain[*self.at..*self.at + n]);
        *self.at += n;
        Ok(n)
    }
}

impl Link {
    fn new(stream: TcpStream) -> io::Result<Self> {
        stream.set_nodelay(true)?;
        keepalive(&stream)?;
        let peer = stream.peer_addr()?;
        Ok(Self {
            reader: BufReader::with_capacity(1 << 20, stream.try_clone()?),
            writer: BufWriter::with_capacity(1 << 20, stream),
            noise: None,
            plain: Vec::new(),
            at: 0,
            scratch: Vec::new(),
            peer,
            stats: LinkStats::default(),
        })
    }

    pub fn send(&mut self, msg: &Msg) -> io::Result<()> {
        let n = match self.noise.as_mut() {
            None => write_msg(&mut self.writer, msg)?,
            Some(noise) => {
                let mut seal = Seal {
                    out: &mut self.writer,
                    noise,
                    buf: &mut self.scratch,
                };
                write_msg(&mut seal, msg)?
            }
        };
        self.stats.frames_out += 1;
        self.stats.bytes_out += n as u64;
        Ok(())
    }

    pub fn recv(&mut self) -> io::Result<Msg> {
        self.recv_max(crate::wire::MAX_FRAME)
    }

    fn recv_max(&mut self, max: usize) -> io::Result<Msg> {
        let (msg, n) = match self.noise.as_mut() {
            None => read_msg_max(&mut self.reader, max)?,
            Some(noise) => {
                let mut open = Open {
                    inp: &mut self.reader,
                    noise,
                    plain: &mut self.plain,
                    at: &mut self.at,
                    buf: &mut self.scratch,
                };
                read_msg_max(&mut open, max)?
            }
        };
        self.stats.frames_in += 1;
        self.stats.bytes_in += n as u64;
        Ok(msg)
    }

    /// `None` waits forever.
    pub fn set_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        self.writer.get_ref().set_read_timeout(timeout)?;
        self.writer.get_ref().set_write_timeout(timeout)
    }

    /// Head side, first half: connect, run the handshake, read the
    /// worker's description.
    pub fn connect(addr: &str, token: &[u8], timeout: Duration) -> io::Result<Pending> {
        let mut last = io::Error::other(format!("{addr} resolves to nothing"));
        let mut stream = None;
        for target in addr.to_socket_addrs()? {
            match TcpStream::connect_timeout(&target, timeout) {
                Ok(s) => {
                    stream = Some(s);
                    break;
                }
                Err(e) => last = e,
            }
        }
        let stream = stream.ok_or(last)?;
        let mut link = Self::new(stream)?;
        link.set_timeout(Some(timeout))?;
        let mut hs = handshake(token, true)?;
        let mut buf = [0u8; 256];
        let n = hs.write_message(&[], &mut buf).map_err(noise)?;
        link.send(&Msg::Hello {
            version: VERSION,
            noise: buf[..n].to_vec(),
        })?;
        let answer = match link.recv_max(MAX_HANDSHAKE_FRAME)? {
            Msg::Welcome { version, .. } if version != VERSION => {
                return Err(protocol(format!(
                    "worker {addr} speaks mesh protocol {version}, this head {VERSION}"
                )));
            }
            Msg::Welcome { noise, .. } => noise,
            Msg::Error(e) => return Err(io::Error::other(format!("worker {addr}: {e}"))),
            other => {
                return Err(protocol(format!("worker {addr} answered {}", other.name())));
            }
        };
        if hs.read_message(&answer, &mut buf).is_err() {
            return Err(protocol(format!(
                "worker {addr} does not hold this mesh token"
            )));
        }
        link.noise = Some(hs.into_transport_mode().map_err(noise)?);
        match link.recv_max(MAX_HANDSHAKE_FRAME)? {
            Msg::Info(info) => Ok(Pending { link, info }),
            Msg::Error(e) => Err(io::Error::other(format!("worker {addr}: {e}"))),
            other => Err(protocol(format!("worker {addr} answered {}", other.name()))),
        }
    }

    /// Worker side: run the handshake, describe the worker, read the head's
    /// request (fingerprint, span). The request is the first frame only a
    /// live head holding the token can seal.
    pub fn accept(
        stream: TcpStream,
        token: &[u8],
        info: &WorkerInfo,
        timeout: Duration,
    ) -> io::Result<(Self, String, (u32, u32))> {
        let mut link = Self::new(stream)?;
        link.set_timeout(Some(timeout))?;
        let hello = match link.recv_max(MAX_HANDSHAKE_FRAME)? {
            Msg::Hello { version, noise } if version == VERSION => noise,
            Msg::Hello { version, .. } => {
                let msg = format!("this worker speaks mesh protocol {VERSION}, the head {version}");
                let _ = link.send(&Msg::Error(msg.clone()));
                return Err(protocol(msg));
            }
            other => return Err(protocol(format!("expected hello, got {}", other.name()))),
        };
        let mut hs = handshake(token, false)?;
        let mut buf = [0u8; 256];
        if hs.read_message(&hello, &mut buf).is_err() {
            let _ = link.send(&Msg::Error(
                "this worker holds a different mesh token".into(),
            ));
            return Err(protocol("the head holds a different mesh token".into()));
        }
        let n = hs.write_message(&[], &mut buf).map_err(noise)?;
        link.send(&Msg::Welcome {
            version: VERSION,
            noise: buf[..n].to_vec(),
        })?;
        link.noise = Some(hs.into_transport_mode().map_err(noise)?);
        link.send(&Msg::Info(info.clone()))?;
        match link.recv_max(MAX_HANDSHAKE_FRAME)? {
            Msg::Auth { fingerprint, span } => Ok((link, fingerprint, span)),
            other => Err(protocol(format!("expected auth, got {}", other.name()))),
        }
    }
}

/// An encrypted connection whose worker described itself; it has no layers
/// assigned yet.
pub struct Pending {
    link: Link,
    pub info: WorkerInfo,
}

impl Pending {
    /// Assign `span`; the worker starts loading.
    pub fn assign(mut self, fingerprint: &str, span: (u32, u32)) -> io::Result<Link> {
        self.link.send(&Msg::Auth {
            fingerprint: fingerprint.to_string(),
            span,
        })?;
        Ok(self.link)
    }
}

/// Wait for the worker's `Ready` after [`Pending::assign`], sending it
/// from `source` the parts of its span it asks for; without a source such a
/// request fails.
pub fn wait_ready(
    link: &mut Link,
    span: (u32, u32),
    source: Option<&crate::deliver::Source>,
) -> io::Result<u64> {
    link.set_timeout(Some(LOAD_TIMEOUT))?;
    let range = span.0 as usize..span.1 as usize;
    let mut sent = crate::deliver::Progress::default();
    let msg = loop {
        match link.recv()? {
            m @ (Msg::SizeOf(_) | Msg::Fetch { .. }) => match source {
                Some(src) => src.answer(link, m, &range, &mut sent)?,
                None => {
                    let why = "this head sends no layers".to_string();
                    let _ = link.send(&Msg::Error(why.clone()));
                    return Err(protocol(format!(
                        "worker {} asked for layers; {why}",
                        link.peer
                    )));
                }
            },
            m => break m,
        }
    };
    let out = match msg {
        Msg::Ready { span: got, load_ms } if got == span => Ok(load_ms),
        Msg::Ready { span: got, .. } => Err(protocol(format!(
            "worker {} loaded layers {}..{}, asked for {}..{}",
            link.peer, got.0, got.1, span.0, span.1
        ))),
        Msg::Error(e) => Err(io::Error::other(format!("worker {}: {e}", link.peer))),
        other => Err(protocol(format!(
            "worker {} answered {}",
            link.peer,
            other.name()
        ))),
    };
    link.set_timeout(Some(STEP_TIMEOUT))?;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::read_msg;

    fn info() -> WorkerInfo {
        WorkerInfo {
            backend: "test".into(),
            host: "here".into(),
            fingerprint: "fp".into(),
            n_layers: 4,
            span: None,
            mem_bytes: 0,
            cache: false,
        }
    }

    #[test]
    fn handshake_needs_the_same_token() {
        use std::net::TcpListener;
        for (worker_token, head_token, ok) in [
            (b"good".as_slice(), b"good".as_slice(), true),
            (b"good".as_slice(), b"evil".as_slice(), false),
            (b"".as_slice(), b"good".as_slice(), false),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap().to_string();
            let worker = std::thread::spawn(move || {
                let (stream, _) = listener.accept().unwrap();
                Link::accept(stream, worker_token, &info(), Duration::from_secs(5))
                    .map(|(_, fp, span)| (fp, span))
            });
            match Link::connect(&addr, head_token, Duration::from_secs(5)) {
                Ok(pending) => {
                    assert!(ok, "a head with the wrong token passed the handshake");
                    assert_eq!(pending.info, info());
                    let _link = pending.assign("fp", (2, 4)).unwrap();
                    assert_eq!(worker.join().unwrap().unwrap(), ("fp".to_string(), (2, 4)));
                }
                Err(e) => {
                    assert!(!ok, "handshake failed: {e}");
                    assert!(e.to_string().contains("token"), "{e}");
                    assert!(worker.join().unwrap().is_err());
                }
            }
        }
    }

    fn transport_pair() -> (snow::TransportState, snow::TransportState) {
        let mut head = handshake(b"tok", true).unwrap();
        let mut worker = handshake(b"tok", false).unwrap();
        let (mut m, mut p) = ([0u8; 256], [0u8; 256]);
        let n = head.write_message(&[], &mut m).unwrap();
        worker.read_message(&m[..n], &mut p).unwrap();
        let n = worker.write_message(&[], &mut m).unwrap();
        head.read_message(&m[..n], &mut p).unwrap();
        (
            head.into_transport_mode().unwrap(),
            worker.into_transport_mode().unwrap(),
        )
    }

    fn seal(noise: &mut snow::TransportState, msg: &Msg) -> Vec<u8> {
        let mut wire = Vec::new();
        let mut buf = Vec::new();
        let mut s = Seal {
            out: &mut wire,
            noise,
            buf: &mut buf,
        };
        write_msg(&mut s, msg).unwrap();
        wire
    }

    fn open(noise: &mut snow::TransportState, wire: &[u8]) -> io::Result<Msg> {
        let (mut plain, mut at, mut buf) = (Vec::new(), 0, Vec::new());
        let mut o = Open {
            inp: &mut &wire[..],
            noise,
            plain: &mut plain,
            at: &mut at,
            buf: &mut buf,
        };
        read_msg(&mut o).map(|(m, _)| m)
    }

    #[test]
    fn sealed_frames_hide_their_bytes_and_refuse_edits_and_replays() {
        let secret = b"tachyon-secret-".repeat(20_000);
        let msg = Msg::Ping(7, secret.clone());
        let (mut head, mut worker) = transport_pair();

        let wire = seal(&mut head, &msg);
        assert!(wire.len() > 4 * RECORD, "several records");
        assert!(!wire.windows(15).any(|w| w == b"tachyon-secret-"));
        assert_eq!(open(&mut worker, &wire).unwrap(), msg);

        let err = open(&mut worker, &wire).unwrap_err();
        assert!(err.to_string().contains("authentication"), "replay: {err}");

        let (mut head, mut worker) = transport_pair();
        let mut wire = seal(&mut head, &msg);
        let mid = wire.len() / 2;
        wire[mid] ^= 1;
        let err = open(&mut worker, &wire).unwrap_err();
        assert!(err.to_string().contains("authentication"), "edit: {err}");
    }
}
