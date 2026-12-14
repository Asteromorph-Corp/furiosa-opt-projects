//! What the confidence module differs in between token buckets: its kernel entries (each binding is one launch of a
//! `fb_k_confidence` entry), the LayerNorm of its inputs, the frames it predicts and the trunk it accepts.
use super::frames::{FixedFrames, LigandFrames, PredictedFrames};
use crate::host::pairformer::{SingleState, Tokens128, Tokens256, Tokens512};
use crate::host::values::HbmValues;
use crate::kernel::ops_trunk::{PairChannels, Projected, SingleChannels};
use crate::model::input_embedding::EmbeddedState;
use crate::model::trunk::{Rows, TrunkBucket, TrunkState, Vector, pipeline::TrunkStorage};
use crate::pairformer::residual_stream;
use eyre::Result;
use fb_k_confidence::conditioning::{self as cd, Channels};
use fb_k_confidence::frames::{ChainRows, FrameSlots, TokenFrames};
use fb_k_confidence::geometry::{
    AtomOffsets, BinOffsets, Boundaries, Distances, Embedding, PairDistances, Points, Present, Table,
};
use fb_k_confidence::heads::{BinLogits, BinValues, Bins, ChainMask, LogitWeight, Single, TokenLogits, Values};
use fb_k_confidence::kernels::{ConfidenceKernels, FrameOverlayKernels};
use fb_k_confidence::layout::TokenLayout;
use fb_k_confidence::samples::{Coordinates, Score};
use fb_k_confidence::scores::{FrameIndices, PairMap, Rows as TokenValues};
use fb_prim::shape::Bucket as ShapeBucket;
use furiosa_opt_std::prelude::*;

use fb_prim::nn::Chip;

pub type TokenAxis<B> = <B as ConfidenceBucket>::Layout;

pub type PartnerAxis<B> = <TokenAxis<B> as ShapeBucket>::Partners;

pub type PairAxis<B> = <TokenAxis<B> as TokenLayout>::Pairs;

type PairBins<P> = m![P, Bins];

pub type TokenProjection<T> = HbmTensor<bf16, Chip, m![T, Channels]>;

pub type PairChannelGrid<B, D> = Grid<TokenAxis<B>, PartnerAxis<B>, D>;

type Grid<T, P, D> = HbmTensor<D, Chip, m![T, P, Channels]>;

/// A token bucket of the confidence module: the trunk bucket plus the confidence kernels at that bucket.
#[allow(async_fn_in_trait)]
pub trait ConfidenceBucket: TrunkBucket {
    type Layout: ConfidenceKernels + TokenLayout<Pairs: Send + Sync, Partners: Send + Sync> + Send + Sync;
    type Frames: PredictedFrames<Self>;

    fn trunk(storage: &TrunkStorage) -> Option<&TrunkState<Self>>;

    fn accepts(storage: &TrunkStorage) -> bool {
        Self::trunk(storage).is_some()
    }

    /// The trunk's states for a bucket whose trunk ran one size up: the 128-token module of an input whose trunk ran
    /// at 256 tokens crops them. The other buckets accept only their own trunk.
    async fn cropped(
        _: &mut Device,
        _: &EmbeddedState,
        _: &TrunkStorage,
    ) -> Result<Option<super::TrunkInputs<'static, Self>>> {
        Ok(None)
    }

    async fn normalize_single(
        device: &mut Device,
        s: &Rows<Self::Tokens, SingleChannels>,
        weight: &Vector<SingleChannels>,
        bias: &Vector<SingleChannels>,
    ) -> Result<Rows<Self::Tokens, SingleChannels>> {
        Self::norm_single(device, s, weight, bias).await
    }

    async fn normalize_pair(
        device: &mut Device,
        z: &Rows<Self::Pairs, PairChannels>,
        weight: &Vector<PairChannels>,
        bias: &Vector<PairChannels>,
    ) -> Result<Rows<Self::Pairs, PairChannels>> {
        Self::norm_pair(device, z, weight, bias).await
    }

    async fn add_single_update(
        device: &mut Device,
        s: Rows<Self::Tokens, SingleChannels>,
        update: Rows<Self::Tokens, Projected, bf16>,
    ) -> Result<SingleState<Self>>;

    async fn broadcast_rows(
        device: &mut Device,
        rows: &TokenProjection<TokenAxis<Self>>,
    ) -> Result<PairChannelGrid<Self, bf16>> {
        Ok(launch(Self::Layout::broadcast_rows(), (&mut *device, rows)).await?)
    }

    async fn broadcast_columns(
        device: &mut Device,
        columns: &TokenProjection<PartnerAxis<Self>>,
    ) -> Result<PairChannelGrid<Self, bf16>> {
        Ok(launch(Self::Layout::broadcast_columns(), (&mut *device, columns)).await?)
    }

    /// `f32(bf16(a_i · b_j))` of every pair, per channel.
    async fn outer_product(
        device: &mut Device,
        a: &TokenProjection<TokenAxis<Self>>,
        b: &TokenProjection<PartnerAxis<Self>>,
    ) -> Result<PairChannelGrid<Self, f32>> {
        Ok(launch(Self::Layout::outer_product(), (&mut *device, a, b)).await?)
    }

    async fn gather_representatives(
        device: &mut Device,
        atoms: &Coordinates,
        offsets: &AtomOffsets<TokenAxis<Self>>,
        present: &Present<TokenAxis<Self>>,
    ) -> Result<Points<TokenAxis<Self>>> {
        Ok(launch(Self::Layout::gather_representatives(), (&mut *device, atoms, offsets, present)).await?)
    }

    /// `f32(bf16(x))` of each representative coordinate.
    async fn round_representatives(
        device: &mut Device,
        points: &Points<TokenAxis<Self>>,
    ) -> Result<Points<TokenAxis<Self>>> {
        Ok(launch(Self::Layout::round_representatives(), (&mut *device, points)).await?)
    }

    async fn token_distances(
        device: &mut Device,
        points: &Points<TokenAxis<Self>>,
    ) -> Result<Distances<TokenAxis<Self>, PartnerAxis<Self>>> {
        Ok(launch(Self::Layout::token_distances(), (&mut *device, points)).await?)
    }

    async fn distance_bins(
        device: &mut Device,
        distances: &PairDistances<PairAxis<Self>>,
        boundaries: &Boundaries,
    ) -> Result<BinOffsets<PairAxis<Self>>> {
        Ok(launch(Self::Layout::distance_bins(), (&mut *device, distances, boundaries)).await?)
    }

    async fn embed_bins(
        device: &mut Device,
        table: &Table,
        offsets: &BinOffsets<PairAxis<Self>>,
    ) -> Result<Embedding<PairAxis<Self>>> {
        Ok(launch(Self::Layout::embed_bins(), (&mut *device, table, offsets)).await?)
    }

    /// A token head's BF16 logits `bf16(bf16(s) · Wᵀ)`.
    async fn token_logits(
        device: &mut Device,
        s: &Single<TokenAxis<Self>>,
        weight: &LogitWeight,
    ) -> Result<TokenLogits<TokenAxis<Self>>> {
        Ok(launch(Self::Layout::token_logits(), (&mut *device, s, weight)).await?)
    }

    async fn chain_selected_logits(
        device: &mut Device,
        intra: &BinLogits<bf16, PairAxis<Self>>,
        inter: &BinLogits<bf16, PairAxis<Self>>,
        same: &ChainMask<PairAxis<Self>>,
        different: &ChainMask<PairAxis<Self>>,
    ) -> Result<BinLogits<f32, PairAxis<Self>>> {
        Ok(launch(Self::Layout::chain_selected_logits(), (&mut *device, intra, inter, same, different)).await?)
    }

    async fn pair_expectation(
        device: &mut Device,
        logits: &BinLogits<f32, PairAxis<Self>>,
        offset: &BinValues,
        weights: &BinValues,
    ) -> Result<Values<PairAxis<Self>>> {
        Ok(launch(Self::Layout::pair_expectation(), (&mut *device, logits, offset, weights)).await?)
    }

    /// The same of BF16 distogram logits, the probabilities rounded to BF16.
    async fn contact_expectation(
        device: &mut Device,
        logits: &BinLogits<bf16, PairAxis<Self>>,
        offset: &BinValues,
        weights: &BinValues,
    ) -> Result<Values<PairAxis<Self>>> {
        Ok(launch(Self::Layout::contact_expectation(), (&mut *device, logits, offset, weights)).await?)
    }

    /// The same of each token's BF16 logits, the probabilities rounded to BF16.
    async fn token_expectation(
        device: &mut Device,
        logits: &TokenLogits<TokenAxis<Self>>,
        offset: &BinValues,
        weights: &BinValues,
    ) -> Result<Values<TokenAxis<Self>>> {
        Ok(launch(Self::Layout::token_expectation(), (&mut *device, logits, offset, weights)).await?)
    }

    async fn copy_distogram(
        device: &mut Device,
        distogram: HbmTensorView<'_, bf16, Chip, PairBins<PairAxis<Self>>>,
    ) -> Result<BinLogits<bf16, PairAxis<Self>>> {
        Ok(launch(Self::Layout::copy_distogram(), (&mut *device, distogram)).await?)
    }

    /// `f32(bf16(p))` of each contact probability.
    async fn round_contact(
        device: &mut Device,
        contact: &PairMap<TokenAxis<Self>, PartnerAxis<Self>>,
    ) -> Result<PairMap<TokenAxis<Self>, PartnerAxis<Self>>> {
        Ok(launch(Self::Layout::round_contact(), (&mut *device, contact)).await?)
    }

    async fn weighted_values(
        device: &mut Device,
        values: &TokenValues<TokenAxis<Self>>,
        weights: &TokenValues<TokenAxis<Self>>,
    ) -> Result<TokenValues<TokenAxis<Self>>> {
        Ok(launch(Self::Layout::weighted_values(), (&mut *device, values, weights)).await?)
    }

    async fn ratio(
        device: &mut Device,
        numerator: &TokenValues<TokenAxis<Self>>,
        denominator: &TokenValues<TokenAxis<Self>>,
        epsilon: &Score,
    ) -> Result<Score> {
        Ok(launch(Self::Layout::ratio(), (&mut *device, numerator, denominator, epsilon)).await?)
    }

    async fn pde_row_sums(
        device: &mut Device,
        pde: &PairMap<TokenAxis<Self>, PartnerAxis<Self>>,
        contact: &PairMap<TokenAxis<Self>, PartnerAxis<Self>>,
        mask: &PairMap<TokenAxis<Self>, PartnerAxis<Self>>,
    ) -> Result<(TokenValues<TokenAxis<Self>>, TokenValues<TokenAxis<Self>>)> {
        Ok(launch(Self::Layout::pde_row_sums(), (&mut *device, pde, contact, mask)).await?)
    }

    /// The interface pLDDT weight of each token: `9·max_j 1[d < 8]·search + base`, times the pad mask.
    async fn interface_plddt_weights(
        device: &mut Device,
        distance: &PairMap<TokenAxis<Self>, PartnerAxis<Self>>,
        search: &PairMap<TokenAxis<Self>, PartnerAxis<Self>>,
        base: &TokenValues<TokenAxis<Self>>,
        pad: &TokenValues<TokenAxis<Self>>,
    ) -> Result<TokenValues<TokenAxis<Self>>> {
        Ok(launch(Self::Layout::interface_plddt_weights(), (&mut *device, distance, search, base, pad)).await?)
    }

    async fn frame_validity(
        device: &mut Device,
        coordinates: &Coordinates,
        frames: &FrameIndices<TokenAxis<Self>>,
        pad: &TokenValues<TokenAxis<Self>>,
    ) -> Result<TokenValues<TokenAxis<Self>>> {
        Ok(launch(Self::Layout::frame_validity(), (&mut *device, coordinates, frames, pad)).await?)
    }

    async fn tm_rows(
        device: &mut Device,
        expected: &PairMap<TokenAxis<Self>, PartnerAxis<Self>>,
        mask: &PairMap<TokenAxis<Self>, PartnerAxis<Self>>,
        frames: &TokenValues<TokenAxis<Self>>,
    ) -> Result<TokenValues<TokenAxis<Self>>> {
        Ok(launch(Self::Layout::tm_rows(), (&mut *device, expected, mask, frames)).await?)
    }

    async fn max_rows(device: &mut Device, rows: &TokenValues<TokenAxis<Self>>) -> Result<Score> {
        Ok(launch(Self::Layout::max_rows(), (&mut *device, rows)).await?)
    }

    async fn chain_pair_mask(
        device: &mut Device,
        row: &TokenValues<TokenAxis<Self>>,
        column: &TokenValues<TokenAxis<Self>>,
    ) -> Result<PairMap<TokenAxis<Self>, PartnerAxis<Self>>> {
        Ok(launch(Self::Layout::chain_pair_mask(), (&mut *device, row, column)).await?)
    }
}

/// The kernels that place one ligand chain's recomputed frames over the static ones, at the buckets that run them.
#[allow(async_fn_in_trait)]
pub trait FrameOverlay: ConfidenceBucket<Layout: FrameOverlayKernels> {
    async fn overlay_frames(
        device: &mut Device,
        frames: &TokenFrames<TokenAxis<Self>>,
        chain: &FrameSlots,
        rows: &ChainRows<TokenAxis<Self>>,
        mask: &TokenFrames<TokenAxis<Self>>,
    ) -> Result<TokenFrames<TokenAxis<Self>>> {
        Ok(launch(Self::Layout::overlay_frames(), (&mut *device, frames, chain, rows, mask)).await?)
    }

    async fn frame_indices(
        device: &mut Device,
        frames: &TokenFrames<TokenAxis<Self>>,
    ) -> Result<FrameIndices<TokenAxis<Self>>> {
        Ok(launch(Self::Layout::frame_indices(), (&mut *device, frames)).await?)
    }
}

/// 128 tokens: the module's own LayerNorm, `(x − μ)·rsqrt(σ² + ε)`, and fixed frames. It also runs on the first 128
/// tokens of a 256-token trunk.
impl ConfidenceBucket for Tokens128 {
    type Layout = fb_prim::shape::tokens128::Tokens;
    type Frames = FixedFrames<Self>;

    fn trunk(storage: &TrunkStorage) -> Option<&TrunkState<Self>> {
        match storage {
            TrunkStorage::N128(trunk) => Some(trunk),
            _ => None,
        }
    }

    fn accepts(storage: &TrunkStorage) -> bool {
        matches!(storage, TrunkStorage::N128(_) | TrunkStorage::N256(_))
    }

    async fn cropped(
        device: &mut Device,
        embedded: &EmbeddedState,
        storage: &TrunkStorage,
    ) -> Result<Option<super::TrunkInputs<'static, Self>>> {
        match storage {
            TrunkStorage::N256(trunk) => Ok(Some(super::crop::first_tokens(device, embedded, trunk).await?)),
            _ => Ok(None),
        }
    }

    async fn normalize_single(
        device: &mut Device,
        s: &Rows<Self::Tokens, SingleChannels>,
        weight: &Vector<SingleChannels>,
        bias: &Vector<SingleChannels>,
    ) -> Result<Rows<Self::Tokens, SingleChannels>> {
        Ok(launch(cd::n128::normalize_single, (&mut *device, s, weight, bias)).await?)
    }

    async fn normalize_pair(
        device: &mut Device,
        z: &Rows<Self::Pairs, PairChannels>,
        weight: &Vector<PairChannels>,
        bias: &Vector<PairChannels>,
    ) -> Result<Rows<Self::Pairs, PairChannels>> {
        Ok(launch(cd::n128::normalize_pair, (&mut *device, z, weight, bias)).await?)
    }

    async fn add_single_update(
        device: &mut Device,
        s: Rows<Self::Tokens, SingleChannels>,
        update: Rows<Self::Tokens, Projected, bf16>,
    ) -> Result<SingleState<Self>> {
        let (s, update) = (s.relabel(), update.relabel());
        Ok(launch(residual_stream::single128::add, (&mut *device, &s, &update)).await?)
    }
}

/// 256 tokens: the trunk's LayerNorm, `(x − μ)/σ`, and recomputed ligand frames.
impl ConfidenceBucket for Tokens256 {
    type Layout = fb_prim::shape::tokens256::Tokens;
    type Frames = LigandFrames<Self>;

    fn trunk(storage: &TrunkStorage) -> Option<&TrunkState<Self>> {
        match storage {
            TrunkStorage::N256(trunk) => Some(trunk),
            _ => None,
        }
    }

    async fn add_single_update(
        device: &mut Device,
        s: Rows<Self::Tokens, SingleChannels>,
        update: Rows<Self::Tokens, Projected, bf16>,
    ) -> Result<SingleState<Self>> {
        let (s, update) = (s.relabel(), update.relabel());
        Ok(launch(residual_stream::single256::add, (&mut *device, &s, &update)).await?)
    }
}

impl FrameOverlay for Tokens256 {}

/// 512 tokens: as 256.
impl ConfidenceBucket for Tokens512 {
    type Layout = fb_prim::shape::tokens512::Tokens;
    type Frames = LigandFrames<Self>;

    fn trunk(storage: &TrunkStorage) -> Option<&TrunkState<Self>> {
        match storage {
            TrunkStorage::N512(trunk) => Some(trunk),
            _ => None,
        }
    }

    async fn add_single_update(
        device: &mut Device,
        s: Rows<Self::Tokens, SingleChannels>,
        update: Rows<Self::Tokens, Projected, bf16>,
    ) -> Result<SingleState<Self>> {
        let (s, update) = (s.relabel(), update.relabel());
        Ok(launch(residual_stream::single512::add, (&mut *device, &s, &update)).await?)
    }
}

impl FrameOverlay for Tokens512 {}
