//! # The WAM2layers engine
//!
//! WAM2layers follows moisture through the atmosphere on a latitude/longitude grid with two
//! layers. This crate holds all of the model. Three small programs around it (the "hosts") make
//! it available as a command, a Python package and a web page.
//!
//! The first two modules are the science, and use nothing but plain arrays:
//! - [`layers`]: from many model or pressure levels to two layers;
//! - [`tracking`]: move tracked water around, one time step at a time.
//!
//! The others read and write files, and decide what happens when:
//! - [`grid`], [`calendar`], [`config`], [`netcdf`], [`files`];
//! - [`preprocess`] and [`experiment`]: the two stages of the model.
//!
//! ## If you know Python but not Rust
//! - `let x = 1` is a variable that can't change, `let mut x = 1` is one that can.
//! - `&x` lends `x` to a function to read, `&mut x` lends it to change. Without `&` you give it
//!   away. The compiler checks this, which is why threads can't overwrite each other's data here.
//! - `Vec<Real>` is a 1D array of numbers. A 2D field is one `Vec` with the rows behind each
//!   other, starting in the north, like a numpy array after `.ravel()`.
//! - `for i in 0..n` is `for i in range(n)`. Loops are fast, so formulas are written for one grid
//!   cell, and there is no need for array tricks like `np.where`.
//! - A `struct` is like a dataclass. The functions in the `impl` block below it are its methods.
//! - `Result<T>` is either a value or an error. A `?` behind a call means: if this is an error,
//!   stop and pass it on to the caller.
//! - The last line of a function without `;` is its return value.

pub mod calendar;
pub mod config;
pub mod experiment;
pub mod files;
pub mod grid;
pub mod layers;
pub mod netcdf;
pub mod preprocess;
pub mod tracking;

/// The kind of number that the model calculates with: single precision, unless the crate is built
/// with the feature `double`.
#[cfg(not(feature = "double"))]
pub type Real = f32;
#[cfg(feature = "double")]
pub type Real = f64;

/// Errors are messages for the user.
#[derive(Debug, Clone)]
pub struct Error(pub String);
pub type Result<T> = std::result::Result<T, Error>;

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

/// Stop with a message, like `raise ValueError(f"...")` in Python.
#[macro_export]
macro_rules! fail {
    ($($message:tt)*) => { return Err($crate::Error(format!($($message)*))) };
}
