//! Boltz-2's `TriangleAttention` (`boltz/model/layers/triangular_attention`) around the starting and the ending node:
//! `z_ij + o(sigmoid(g) · softmax(q_ij · k_ikᵀ / √32 + b_jk + mask_ik) · v_ik)`, four heads of 32 channels, every
//! product rounded to BF16 once. The ending node is the same program on a transposed view of `z` with the transposed
//! mask ([`transposed_mask`]). One schedule per token bucket: [`row_per_slice`] (128), [`two_waves`] (256),
//! [`four_waves`] (512).
use furiosa_opt_std::prelude::*;

/// `sqrt(32)`, applied as a division as upstream does (`q /= math.sqrt(c_hidden)`).
const SQRT_D: f32 = 5.656_854;

pub mod row_per_slice;
pub mod two_waves;
pub mod four_waves;
pub mod tiled256;

/// Oriented ending-node mask `M[i,k] = pair_mask[k,i]` on device, computed once per forward pass.
pub mod transposed_mask;
