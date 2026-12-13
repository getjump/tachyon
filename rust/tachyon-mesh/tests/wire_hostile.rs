//! A hostile peer on a real socket: the wire reader answers a bad frame
//! with an error and the process keeps running.

use std::io::{self, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

use tachyon_mesh::wire::{MAX_FRAME, Msg, read_msg};

/// Read one frame from the first connection to a loopback listener.
fn serve_one() -> (String, thread::JoinHandle<io::Result<Msg>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept()?;
        read_msg(&mut stream).map(|(msg, _)| msg)
    });
    (addr, handle)
}

fn connect(addr: &str) -> TcpStream {
    let stream = TcpStream::connect(addr).unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream
}

/// Send `bytes`, half-close, and expect the reader to answer with `kind`
/// instead of panicking, aborting or waiting for the rest of a frame.
fn refused(kind: io::ErrorKind, bytes: &[u8]) {
    let (addr, handle) = serve_one();
    let mut stream = connect(&addr);
    stream.write_all(bytes).unwrap();
    let _ = stream.shutdown(Shutdown::Write);
    let err = handle
        .join()
        .expect("the reader panicked")
        .expect_err("the frame was accepted");
    assert_eq!(err.kind(), kind, "{err}");
}

#[test]
fn a_valid_frame_still_passes() {
    let (addr, handle) = serve_one();
    let mut stream = connect(&addr);
    stream
        .write_all(&Msg::Ping(7, vec![1, 2, 3]).encode())
        .unwrap();
    let _ = stream.shutdown(Shutdown::Write);
    assert_eq!(handle.join().unwrap().unwrap(), Msg::Ping(7, vec![1, 2, 3]));
}

#[test]
fn an_oversized_length_is_refused() {
    let mut frame = u32::MAX.to_le_bytes().to_vec();
    frame.extend_from_slice(&[1, 2, 3]);
    refused(io::ErrorKind::InvalidData, &frame);
}

#[test]
fn a_length_at_the_cap_that_sends_nothing_ends_as_eof() {
    let mut frame = (MAX_FRAME as u32).to_le_bytes().to_vec();
    frame.push(8);
    refused(io::ErrorKind::UnexpectedEof, &frame);
}

#[test]
fn a_truncated_header_is_an_error() {
    refused(io::ErrorKind::UnexpectedEof, &[7, 0]);
}

#[test]
fn a_garbage_body_is_an_error() {
    let mut frame = 4u32.to_le_bytes().to_vec();
    frame.extend_from_slice(&[99, 1, 2, 3]);
    refused(io::ErrorKind::InvalidData, &frame);
}
