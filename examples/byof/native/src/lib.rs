#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "python"), allow(unused_crate_dependencies))]

pub mod kernels;

#[cfg(feature = "python")]
mod python;
