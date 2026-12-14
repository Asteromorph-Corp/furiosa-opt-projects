//! Boltz-2's `TriangleMultiplicationOutgoing` and `…Incoming` (`boltz/model/layers/triangular_mult.py`), BF16 weights,
//! FP32 LayerNorm, every product rounded to BF16 once and the residual added in FP32. One schedule per token bucket:
//! [`tokens128`] and [`tokens256`] in one launch per direction, [`tokens512`] in three launches, and [`streamed512`]
//! for the MSA and template stacks, which stream their pair rows.

pub mod tokens128;

pub mod tokens256;

pub mod tokens512;

pub mod streamed512;
