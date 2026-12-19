//! Muse Glimmer 1.5: a dense text decoder with sliding-window and full
//! attention layers (the vision tower is not read).

#[cfg(feature = "mlx")]
pub mod cache;
pub mod config;
pub mod family;
pub mod fixture;
#[cfg(feature = "mlx")]
pub mod model;
pub mod template;
pub mod weights;

#[cfg(test)]
mod tests;
