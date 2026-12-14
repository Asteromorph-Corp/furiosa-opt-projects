//! Leaf ops: the only code that issues engine commands.
//!
//! An op takes its operands in DM under any cluster and slice mapping, and the composition that calls it picks them, so
//! no op body holds a size. A vector-engine pass that several ops share is a function from DM tensors to a DM tensor,
//! not an extension trait on stream types: 0.10.0 refuses a stream that crosses a function call (see [`crate::nn`]).
use crate::nn::Chip;
use furiosa_opt_std::prelude::*;

pub(crate) mod add;
pub mod attention;
mod broadcast_add;
mod cast;
pub mod fourier;
pub mod gate;
mod gated_product;
pub(crate) mod layer_norm;
pub(crate) mod linear;
mod outer_product;
mod pair_weighted_average;
pub mod pointwise;
mod store;
mod streamed_outer_product;
pub mod switch;
mod swiglu;
pub mod transpose;

pub use add::{Add, AddBiasedUpdate, AddHalves, AddZipped};
pub(crate) use add::AddInChunks;
pub use attention::{
    AttentionContext, AttentionScores, BiasOnly, MaskedSoftmax, RowRegisters, Unscaled, bias_only_logits, normalized,
    row_maximum, row_sum, shifted_exponentials,
};
pub use broadcast_add::BroadcastAdd;
pub use cast::Cast;
pub use fourier::{FourierCosine, MaskAndShift};
pub use gate::{Multiply, Sigmoid, SigmoidGate};
pub use gated_product::{GatedProduct, PairedGatedProduct};
pub use layer_norm::{
    Direct, Divided, DividedFirst, KeepsFp32, LayerNorm, NormParameters, NormWeights, Packed, Rounding,
    ScaledFirst, ScaledFirstReciprocalPass, Separate, Unrounded,
};
pub use linear::{
    AcrossSlices, BiasedOutputChunks, Chunks, Linear, OneSum, OutputBlock, OutputChunks, Paired, PieceSums, RoundedAtCommit,
    RoundedPartials,
};
pub use outer_product::{MaskedOperands, OuterProduct};
pub use pair_weighted_average::{AverageLayout, InBlocks, InBlocksResident, PairWeightedAverage};
pub use pointwise::{
    AddBf16, AddFp32, AddFp32InChunks, AddWidened, AddWidenedTwice, RoundedSum, ToBf16, ToFp32,
};
pub use store::Store;
pub use streamed_outer_product::{
    FusedOuterProductMean, MeanProjection, PairCounts, PairSums, ProjectedMean, ProjectionWeights, RelabeledWeights,
    ResidentProducts,
};
pub(crate) use swiglu::SwiGlu;
pub use transpose::Transpose;

pub(crate) type Spread<D, Cluster, Slice, Rows, Columns> =
    DmTensor<D, Chip, Cluster, Slice, m![{ Rows }, { Columns }]>;

pub(crate) type Time<Rows, Features> = m![{ Rows }, Features / 8];

pub(crate) type Lanes<Features> = m![Features % 8];

pub(crate) type Narrow<Rows, Features> = m![{ Rows }, Features / 4];

pub(crate) type Half<Features> = m![Features % 4];

/// An FP32 DM view copied into every slice's vector registers, read as `Time` flits of `Packet`.
pub(crate) fn registers<Time: M, Packet: M, Cluster: M, Slice: M, Element: M, Registers: M>(
    device: &mut Device,
    tensor: DmTensorView<'_, f32, Chip, Cluster, Slice, Element>,
) -> VrfTensor<f32, Chip, Cluster, Slice, Registers> {
    device
        .sub
        .begin(tensor)
        .fetch::<Time, Packet>()
        .collect::<Time, Packet>()
        .to_vrf()
}
