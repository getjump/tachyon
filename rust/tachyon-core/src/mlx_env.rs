//! MLX command-buffer caps the speed work was measured with.

/// `MLX_MAX_MB_PER_BUFFER=2048` is +11.9-13.7% on MoE decode (docs/CONFIG.md).
/// MLX reads both once, when its Metal device is created, so a value set later
/// is never seen.
pub const BUFFER_CAPS: [(&str, &str); 2] = [
    ("MLX_MAX_MB_PER_BUFFER", "2048"),
    ("MLX_MAX_OPS_PER_BUFFER", "60"),
];

/// Set [`BUFFER_CAPS`] for MLX. A value already in the environment wins, so an
/// A/B run needs no rebuild.
///
/// Call this before MLX initialises and before any other thread starts, which
/// holds when it is the first statement of `main`: [`std::env::set_var`] is
/// unsafe because another thread may read the environment concurrently.
pub fn init_buffer_caps() {
    for (key, value) in BUFFER_CAPS {
        if std::env::var_os(key).is_none() {
            // SAFETY: the caller guarantees no other thread exists yet and
            // that MLX has not read its environment.
            unsafe { std::env::set_var(key, value) };
        }
    }
}
