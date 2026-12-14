//! The diffusion score model's arithmetic, a variant its bodies are generic over (`--precision`).
//!
//! - [`Fast`]: upstream under CPU BF16 autocast: BF16 operands, results rounded to BF16 where autocast rounds them.
//! - [`Faithful`]: upstream on CUDA, in FP32. The contraction engine multiplies only BF16 operands, so each FP32
//! operand   `x` enters as two BF16 halves `x_hi = bf16(x)` and `x_lo = bf16(x − x_hi)`, and a product is
//!   `x_hi·w_hi + x_lo·w_hi + x_hi·w_lo` summed in FP32. Results stay FP32.
//!
//! The variants never meet in one body, because 0.10.0 lowers both arms of an `if`.
use furiosa_opt_std::prelude::*;

/// A score model arithmetic.
pub trait Precision: 'static {
    type Stored: MaterializableScalar;
}

/// Upstream under CPU BF16 autocast.
pub struct Fast;

/// Upstream on CUDA: FP32, from two BF16 halves per operand.
pub struct Faithful;

impl Precision for Fast {
    type Stored = bf16;
}

impl Precision for Faithful {
    type Stored = f32;
}

/// A weight as its two BF16 halves, `high = bf16(w)` and `low = bf16(w − high)` of the FP32 checkpoint, in one
/// packing: a [`Faithful`] contraction's weight.
#[derive(DeviceSend)]
pub struct Halves<Weight> {
    pub high: Weight,
    pub low: Weight,
}
