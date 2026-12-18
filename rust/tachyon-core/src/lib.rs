//! Pure types shared by the engine. No MLX, no IO.

pub mod architecture;
pub mod config;
pub mod fs;
pub mod knobs;
pub mod memory_plan;
pub mod mlx_env;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F16,
    BF16,
    F32,
    I8,
    I32,
    U32,
}

impl DType {
    pub const fn bytes(self) -> usize {
        match self {
            DType::I8 => 1,
            DType::F16 | DType::BF16 => 2,
            DType::F32 | DType::I32 | DType::U32 => 4,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape(pub Vec<usize>);

impl Shape {
    pub fn new(dims: impl Into<Vec<usize>>) -> Self {
        Self(dims.into())
    }

    pub fn numel(&self) -> usize {
        self.0.iter().product()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantSpec {
    pub group_size: usize,
    pub bits: u8,
    pub mode: String,
}

impl QuantSpec {
    pub fn affine_4bit_g64() -> Self {
        Self {
            group_size: 64,
            bits: 4,
            mode: "affine".into(),
        }
    }

    pub fn bytes_per_param(&self) -> f64 {
        self.bits as f64 / 8.0 + 2.0 / self.group_size as f64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    Gpu,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub kind: DeviceKind,
    pub index: usize,
    pub name: String,
    pub architecture: String,
}

#[derive(Debug)]
pub enum Error {
    ShapeOverflow(Vec<usize>),
    UnsupportedDType(DType),
    InvalidQuant(String),
    Mlx(String),
    Io(String),
    InvalidConfig(String),
    /// The caller asked to stop (client gone, request aborted) and the work
    /// ended at a safe point.
    Cancelled,
    /// A GPU command buffer exceeded the system's time limit
    /// (`kIOGPUCommandBufferCallbackErrorTimeout`) while other work held
    /// the device. Only the step that ran it failed; a caller that runs
    /// chunked work may retry it with a smaller chunk.
    CommandBufferTimeout(String),
    /// A libtorch backend failure (the `tachyon-torch` crate).
    Torch(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::ShapeOverflow(d) => write!(f, "shape overflow: {d:?}"),
            Error::UnsupportedDType(d) => write!(f, "unsupported dtype {d:?}"),
            Error::InvalidQuant(s) => write!(f, "invalid quant spec: {s}"),
            Error::Mlx(s) => write!(f, "mlx: {s}"),
            Error::Io(s) => write!(f, "io: {s}"),
            Error::InvalidConfig(s) => write!(f, "invalid config: {s}"),
            Error::Cancelled => write!(f, "cancelled"),
            Error::CommandBufferTimeout(s) => write!(f, "gpu command-buffer timeout: {s}"),
            Error::Torch(s) => write!(f, "torch: {s}"),
        }
    }
}

impl std::error::Error for Error {}

impl Error {
    /// Whether this error is a GPU command-buffer timeout: a typed
    /// [`Error::CommandBufferTimeout`], or a backend message naming one
    /// (the MLX bridge loses the error code, so its text is all there is
    /// to classify on the way up).
    pub fn is_command_buffer_timeout(&self) -> bool {
        match self {
            Error::CommandBufferTimeout(_) => true,
            Error::Mlx(s) | Error::Torch(s) => command_buffer_timeout_message(s),
            _ => false,
        }
    }
}

/// Whether a backend error message reports a command-buffer timeout: it
/// names the command buffer (or IOGPU) and a timeout.
pub fn command_buffer_timeout_message(message: &str) -> bool {
    let m = message.to_ascii_lowercase();
    (m.contains("commandbuffer")
        || m.contains("command buffer")
        || m.contains("command-buffer")
        || m.contains("iogpu"))
        && (m.contains("timeout") || m.contains("timed out"))
}

#[cfg(test)]
mod timeout_tests {
    use super::{Error, command_buffer_timeout_message};

    #[test]
    fn command_buffer_timeout_is_typed_and_classified_from_messages() {
        assert!(
            Error::CommandBufferTimeout("kIOGPUCommandBufferCallbackErrorTimeout".into())
                .is_command_buffer_timeout()
        );
        for message in [
            "kIOGPUCommandBufferCallbackErrorTimeout",
            "command buffer timed out after 10s",
            "GPU Command-Buffer TIMEOUT",
        ] {
            assert!(command_buffer_timeout_message(message), "{message}");
            assert!(
                Error::Mlx(message.into()).is_command_buffer_timeout(),
                "{message}"
            );
        }
        for message in [
            "out of memory",
            "command buffer completed with error",
            "fence_wait timed out",
        ] {
            assert!(!command_buffer_timeout_message(message), "{message}");
        }
        assert!(!Error::Cancelled.is_command_buffer_timeout());
        assert!(!Error::Mlx("boom".into()).is_command_buffer_timeout());
    }
}
