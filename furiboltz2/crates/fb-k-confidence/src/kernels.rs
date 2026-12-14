//! Per-bucket kernel dispatch for the confidence module: each bucket's [`TokenLayout`] implements
//! [`ConfidenceKernels`], returning the concrete `#[device]` entry for each kernel; buckets with dynamic ligand frames
//! also implement [`FrameOverlayKernels`].
use crate::conditioning::{self, Channels};
use crate::frames::{self, ChainRows, FrameSlots, TokenFrames};
use crate::geometry::{
    self, AtomOffsets, BinOffsets, Boundaries, Distances, Embedding, PairDistances, Points, Present, Table,
};
use crate::heads::{self, BinLogits, BinValues, Bins, ChainMask, LogitWeight, Single, TokenLogits, Values};
use crate::layout::TokenLayout;
use crate::samples::{Coordinates, Score};
use crate::scores::{self, FrameIndices, PairMap, Rows as TokenValues};
use fb_prim::shape::{tokens128, tokens256, tokens512};
use furiosa_opt_std::prelude::*;

use fb_prim::nn::Chip;

pub type TokenProjection<T> = HbmTensor<bf16, Chip, m![T, Channels]>;

pub type PairGrid<T, P, D> = HbmTensor<D, Chip, m![T, P, Channels]>;

pub type DistogramView<'a, P> = HbmTensorView<'a, bf16, Chip, m![P, Bins]>;

pub trait ConfidenceKernels: TokenLayout {
    fn broadcast_rows() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a TokenProjection<Self>),
        Output = PairGrid<Self, Self::Partners, bf16>,
    >;
    fn broadcast_columns() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a TokenProjection<Self::Partners>),
        Output = PairGrid<Self, Self::Partners, bf16>,
    >;
    fn outer_product() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a TokenProjection<Self>, &'a TokenProjection<Self::Partners>),
        Output = PairGrid<Self, Self::Partners, f32>,
    >;

    fn gather_representatives() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a Coordinates, &'a AtomOffsets<Self>, &'a Present<Self>),
        Output = Points<Self>,
    >;
    fn round_representatives() -> impl for<'a> DeviceFn<(&'a mut Device, &'a Points<Self>), Output = Points<Self>>;
    fn token_distances() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a Points<Self>),
        Output = Distances<Self, Self::Partners>,
    >;
    fn distance_bins() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a PairDistances<Self::Pairs>, &'a Boundaries),
        Output = BinOffsets<Self::Pairs>,
    >;
    fn embed_bins() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a Table, &'a BinOffsets<Self::Pairs>),
        Output = Embedding<Self::Pairs>,
    >;

    fn token_logits() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a Single<Self>, &'a LogitWeight),
        Output = TokenLogits<Self>,
    >;
    /// `f32(intra)·same + f32(inter)·different`: each pair's logits from the projection of its chain relation.
    fn chain_selected_logits() -> impl for<'a> DeviceFn<
        (
            &'a mut Device,
            &'a BinLogits<bf16, Self::Pairs>,
            &'a BinLogits<bf16, Self::Pairs>,
            &'a ChainMask<Self::Pairs>,
            &'a ChainMask<Self::Pairs>,
        ),
        Output = BinLogits<f32, Self::Pairs>,
    >;
    fn pair_expectation() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a BinLogits<f32, Self::Pairs>, &'a BinValues, &'a BinValues),
        Output = Values<Self::Pairs>,
    >;
    fn contact_expectation() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a BinLogits<bf16, Self::Pairs>, &'a BinValues, &'a BinValues),
        Output = Values<Self::Pairs>,
    >;
    fn token_expectation() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a TokenLogits<Self>, &'a BinValues, &'a BinValues),
        Output = Values<Self>,
    >;
    fn copy_distogram() -> impl for<'a> DeviceFn<
        (&'a mut Device, DistogramView<'a, Self::Pairs>),
        Output = BinLogits<bf16, Self::Pairs>,
    >;
    fn round_contact() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a PairMap<Self, Self::Partners>),
        Output = PairMap<Self, Self::Partners>,
    >;

    fn weighted_values() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a TokenValues<Self>, &'a TokenValues<Self>),
        Output = TokenValues<Self>,
    >;
    fn ratio() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a TokenValues<Self>, &'a TokenValues<Self>, &'a Score),
        Output = Score,
    >;
    fn pde_row_sums() -> impl for<'a> DeviceFn<
        (
            &'a mut Device,
            &'a PairMap<Self, Self::Partners>,
            &'a PairMap<Self, Self::Partners>,
            &'a PairMap<Self, Self::Partners>,
        ),
        Output = (TokenValues<Self>, TokenValues<Self>),
    >;
    /// The interface pLDDT weight of each token: `9·max_j 1[d < 8]·search + base`, times the pad mask.
    fn interface_plddt_weights() -> impl for<'a> DeviceFn<
        (
            &'a mut Device,
            &'a PairMap<Self, Self::Partners>,
            &'a PairMap<Self, Self::Partners>,
            &'a TokenValues<Self>,
            &'a TokenValues<Self>,
        ),
        Output = TokenValues<Self>,
    >;
    fn frame_validity() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a Coordinates, &'a FrameIndices<Self>, &'a TokenValues<Self>),
        Output = TokenValues<Self>,
    >;
    fn tm_rows() -> impl for<'a> DeviceFn<
        (
            &'a mut Device,
            &'a PairMap<Self, Self::Partners>,
            &'a PairMap<Self, Self::Partners>,
            &'a TokenValues<Self>,
        ),
        Output = TokenValues<Self>,
    >;
    fn max_rows() -> impl for<'a> DeviceFn<(&'a mut Device, &'a TokenValues<Self>), Output = Score>;
    fn chain_pair_mask() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a TokenValues<Self>, &'a TokenValues<Self>),
        Output = PairMap<Self, Self::Partners>,
    >;
}

pub trait FrameOverlayKernels: TokenLayout {
    fn overlay_frames() -> impl for<'a> DeviceFn<
        (
            &'a mut Device,
            &'a TokenFrames<Self>,
            &'a FrameSlots,
            &'a ChainRows<Self>,
            &'a TokenFrames<Self>,
        ),
        Output = TokenFrames<Self>,
    >;
    fn frame_indices() -> impl for<'a> DeviceFn<(&'a mut Device, &'a TokenFrames<Self>), Output = FrameIndices<Self>>;
}

macro_rules! impl_confidence_kernels {
    ($tokens:ty, $bucket:ident) => {
        impl ConfidenceKernels for $tokens {
            fn broadcast_rows() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a TokenProjection<Self>),
                Output = PairGrid<Self, Self::Partners, bf16>,
            > {
                conditioning::$bucket::broadcast_rows
            }
            fn broadcast_columns() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a TokenProjection<Self::Partners>),
                Output = PairGrid<Self, Self::Partners, bf16>,
            > {
                conditioning::$bucket::broadcast_columns
            }
            fn outer_product() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a TokenProjection<Self>, &'a TokenProjection<Self::Partners>),
                Output = PairGrid<Self, Self::Partners, f32>,
            > {
                conditioning::$bucket::outer_product
            }

            fn gather_representatives() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a Coordinates, &'a AtomOffsets<Self>, &'a Present<Self>),
                Output = Points<Self>,
            > {
                geometry::$bucket::gather_representatives
            }
            fn round_representatives() -> impl for<'a> DeviceFn<(&'a mut Device, &'a Points<Self>), Output = Points<Self>> {
                geometry::$bucket::round_representatives
            }
            fn token_distances() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a Points<Self>),
                Output = Distances<Self, Self::Partners>,
            > {
                geometry::$bucket::token_distances
            }
            fn distance_bins() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a PairDistances<Self::Pairs>, &'a Boundaries),
                Output = BinOffsets<Self::Pairs>,
            > {
                geometry::$bucket::distance_bins
            }
            fn embed_bins() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a Table, &'a BinOffsets<Self::Pairs>),
                Output = Embedding<Self::Pairs>,
            > {
                geometry::$bucket::embed_bins
            }

            fn token_logits() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a Single<Self>, &'a LogitWeight),
                Output = TokenLogits<Self>,
            > {
                heads::$bucket::token_logits
            }
            fn chain_selected_logits() -> impl for<'a> DeviceFn<
                (
                    &'a mut Device,
                    &'a BinLogits<bf16, Self::Pairs>,
                    &'a BinLogits<bf16, Self::Pairs>,
                    &'a ChainMask<Self::Pairs>,
                    &'a ChainMask<Self::Pairs>,
                ),
                Output = BinLogits<f32, Self::Pairs>,
            > {
                heads::$bucket::chain_selected_logits
            }
            fn pair_expectation() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a BinLogits<f32, Self::Pairs>, &'a BinValues, &'a BinValues),
                Output = Values<Self::Pairs>,
            > {
                heads::$bucket::pair_expectation
            }
            fn contact_expectation() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a BinLogits<bf16, Self::Pairs>, &'a BinValues, &'a BinValues),
                Output = Values<Self::Pairs>,
            > {
                heads::$bucket::contact_expectation
            }
            fn token_expectation() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a TokenLogits<Self>, &'a BinValues, &'a BinValues),
                Output = Values<Self>,
            > {
                heads::$bucket::token_expectation
            }
            fn copy_distogram() -> impl for<'a> DeviceFn<
                (&'a mut Device, DistogramView<'a, Self::Pairs>),
                Output = BinLogits<bf16, Self::Pairs>,
            > {
                heads::$bucket::copy_distogram
            }
            fn round_contact() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a PairMap<Self, Self::Partners>),
                Output = PairMap<Self, Self::Partners>,
            > {
                heads::$bucket::round_contact
            }

            fn weighted_values() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a TokenValues<Self>, &'a TokenValues<Self>),
                Output = TokenValues<Self>,
            > {
                scores::$bucket::weighted_values
            }
            fn ratio() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a TokenValues<Self>, &'a TokenValues<Self>, &'a Score),
                Output = Score,
            > {
                scores::$bucket::ratio
            }
            fn pde_row_sums() -> impl for<'a> DeviceFn<
                (
                    &'a mut Device,
                    &'a PairMap<Self, Self::Partners>,
                    &'a PairMap<Self, Self::Partners>,
                    &'a PairMap<Self, Self::Partners>,
                ),
                Output = (TokenValues<Self>, TokenValues<Self>),
            > {
                scores::$bucket::pde_row_sums
            }
            fn interface_plddt_weights() -> impl for<'a> DeviceFn<
                (
                    &'a mut Device,
                    &'a PairMap<Self, Self::Partners>,
                    &'a PairMap<Self, Self::Partners>,
                    &'a TokenValues<Self>,
                    &'a TokenValues<Self>,
                ),
                Output = TokenValues<Self>,
            > {
                scores::$bucket::interface_plddt_weights
            }
            fn frame_validity() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a Coordinates, &'a FrameIndices<Self>, &'a TokenValues<Self>),
                Output = TokenValues<Self>,
            > {
                scores::$bucket::frame_validity
            }
            fn tm_rows() -> impl for<'a> DeviceFn<
                (
                    &'a mut Device,
                    &'a PairMap<Self, Self::Partners>,
                    &'a PairMap<Self, Self::Partners>,
                    &'a TokenValues<Self>,
                ),
                Output = TokenValues<Self>,
            > {
                scores::$bucket::tm_rows
            }
            fn max_rows() -> impl for<'a> DeviceFn<(&'a mut Device, &'a TokenValues<Self>), Output = Score> {
                scores::$bucket::max_rows
            }
            fn chain_pair_mask() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a TokenValues<Self>, &'a TokenValues<Self>),
                Output = PairMap<Self, Self::Partners>,
            > {
                scores::$bucket::chain_pair_mask
            }
        }
    };
}

macro_rules! impl_frame_overlay_kernels {
    ($tokens:ty, $bucket:ident) => {
        impl FrameOverlayKernels for $tokens {
            fn overlay_frames() -> impl for<'a> DeviceFn<
                (
                    &'a mut Device,
                    &'a TokenFrames<Self>,
                    &'a FrameSlots,
                    &'a ChainRows<Self>,
                    &'a TokenFrames<Self>,
                ),
                Output = TokenFrames<Self>,
            > {
                frames::$bucket::overlay_frames
            }
            fn frame_indices() -> impl for<'a> DeviceFn<(&'a mut Device, &'a TokenFrames<Self>), Output = FrameIndices<Self>> {
                frames::$bucket::frame_indices
            }
        }
    };
}

impl_confidence_kernels!(tokens128::Tokens, n128);
impl_confidence_kernels!(tokens256::Tokens, n256);
impl_frame_overlay_kernels!(tokens256::Tokens, n256);
impl_confidence_kernels!(tokens512::Tokens, n512);
impl_frame_overlay_kernels!(tokens512::Tokens, n512);
