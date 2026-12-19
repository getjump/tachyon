//! Decode loop, prefill, prefix store, speculative rounds, nice mode.

// Decode and sampling code: wide signatures mirror the kernels, index loops walk
// several arrays in step, `!(a < b)` keeps NaN on the intended side, and the
// drafter enum is held once per session.
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::type_complexity,
    clippy::large_enum_variant
)]

#[cfg(feature = "mlx")]
pub mod decode;
#[cfg(feature = "mlx")]
pub mod dflash_rounds;
#[cfg(feature = "mlx")]
pub mod glimmer_dflash;
#[cfg(feature = "mlx")]
pub mod mtp_rounds;
pub mod nice;
pub mod prefill;
pub mod prefix_obs;
#[cfg(feature = "mlx")]
pub mod prefix_store;
pub mod sample;
pub mod spec;
#[cfg(feature = "mlx")]
pub mod spec_sample;

#[cfg(feature = "mlx")]
pub mod glimmer;
pub mod worker;
#[cfg(feature = "mlx")]
pub mod zaya;
