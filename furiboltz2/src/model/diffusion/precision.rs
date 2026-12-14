//! The score model's precision on the host (`--precision`): which kernels a sampling call launches and which weights
//! they read. `fast` reads the bucket's [`super::Weights`]; `faithful` also reads [`FaithfulWeights`] on request.
use super::conditioning::TokenConditioning;
use super::sampler::StepScalars;
use super::shape::{
    AtomInputs, AtomLanes, AtomPair, AtomRows, AtomSingle, AtomToTokenRows, AtomTokens, AtomUpdate, AtomWindows,
    ConditionedPair, Element, EncoderRows, Hbm, LayerInputs, PairInputs, PairOutputs, PairTable, PairTableWritten,
    PairTerms, SamplerAtoms, Single, SingleBase, SingleTable, TimeRows, TokenAtoms, TokenBucket, TokenKernels,
    TokenPairs, TokenToAtomRows, Track, WindowTokens, Windows128, relabel, upload,
};
use super::shape::Chip;
use super::weights::{
    AtomConditioning, AtomTransformer, AtomWeights, FaithfulWeights, HostPrecision, SingleConditioner, TokenLayer,
    Weights, bf16_remainder,
};
use crate::api::{DenoiserPrecision, PrecisionSelection};
use crate::kernel::ops_atom::{
    AtomToTokenWeights, AttentionTableAt, BridgeChannels, BridgeTokens, ChunkedAtoms, Chunks as AtomChunks,
    ConditioningTokens, DiffusionWindows, Position, StoredRows, TermsAt, TokenToAtomWeights, Two, Update, WeightAt,
    w128,
};
use crate::kernel::ops_diffusion_step::{FaithfulSToA, FaithfulSingleConditioner, Vec768, W768};
use crate::kernel::tiled_chunks::{self as token_chunks, TiledChunks};
use crate::model::runtime::ParameterCache;
use eyre::Result;
use fb_k_atom::kernel::precision::{AtomPrecision, ConditioningPrecision, CoordinateWeights};
use fb_k_diffusion::kernel::ops_diffusion_attention::window::{Channels, Query};
use fb_k_diffusion::sampler::chunks::{
    self as glue, Chunks as ChunkSlots, Query as ChunkQuery, Update as ChunkUpdate, Window as ChunkWindow,
};
use fb_k_diffusion::sampler::{
    Coordinates, EncoderCoordinates, NoiseTape, PositionUpdate, PrecisionKernels, SamplerPrecision, Schedule,
};
use fb_k_diffusion::transformer::faithful::FaithfulLayer;
use fb_prim::nn::precision::Halves;
use fb_prim::shape::{tokens128, tokens256, tokens512};
use furiosa_opt_std::prelude::*;

pub use fb_prim::nn::precision::{Faithful, Fast, Precision};

/// The position head's LayerNorm `[γ, β]`.
pub type HeadNorm = HbmTensor<f32, Chip, m![Two, Channels]>;
pub type ChunkUpdateRows<D> = HbmTensor<<D as Precision>::Stored, Chip, m![ChunkWindow, ChunkQuery, ChunkUpdate]>;
pub type ChunkUpdates<D> =
    HbmTensor<<D as Precision>::Stored, Chip, m![ChunkSlots, ChunkWindow, ChunkQuery, ChunkUpdate]>;
pub type ChunkUpdateTable<D> = HbmTensor<<D as Precision>::Stored, Chip, m![AtomChunks, Windows128, Query, Update]>;
pub type GatheredUpdate<D> = HbmTensor<<D as Precision>::Stored, Chip, m![ChunkedAtoms, Update]>;
pub type ChunkTokenRows<Slots, D> =
    HbmTensor<<D as Precision>::Stored, Chip, m![Slots, Windows128, Query, BridgeChannels]>;

/// The arguments of a diffusion layer launch, in the kernel's order.
macro_rules! layer_arguments {
    ($device:ident, $rows:ident, $normed:ident, $inputs:ident, $weights:ident, $layer:expr, $($tail:expr),+) => {{
        let attention = &$weights.pair_bias_attn[$layer];
        (
            $device,
            $rows,
            $normed,
            $inputs.terms,
            $inputs.bias,
            $inputs.keys,
            $inputs.key_blocks,
            &attention.qkvg,
            &attention.q_bias,
            &attention.proj_o,
            &$weights.transition.swish_gate,
            &$weights.transition.a_to_b,
            &$weights.transition.b_to_a,
            $($tail),+
        )
    }};
}

/// A precision's atom-side and sampler launches and buffers, the same for every token bucket. The launches need
/// concrete argument types, so `atom_denoiser!` writes each precision's once.
#[allow(async_fn_in_trait)]
pub trait AtomDenoiser:
    AtomPrecision
    + ConditioningPrecision
    + SamplerPrecision
    + HostPrecision
    + Precision<Stored: Into<f32> + Element>
    + Sized
    + 'static
{
    async fn pair_table<W: WindowTokens<B>, B: TokenBucket>(
        device: &mut Device, pair: ConditionedPair<B>, pairs: &TokenPairs<W>, weights: &AtomConditioning<Self>,
    ) -> Result<(PairTable<W, Self>, ConditionedPair<B>)>;
    async fn single_table<W: WindowTokens<B>, B: TokenBucket>(
        device: &mut Device, s_trunk: Single<B>, weights: &AtomConditioning<Self>, single: &mut SingleTable<W, B, Self>,
    ) -> Result<Single<B>>;
    async fn atom_conditioning<W: WindowTokens<B>, B: TokenBucket>(
        device: &mut Device, inputs: &AtomInputs<'_, W, Self>, single: &SingleTable<W, B, Self>,
        weights: &AtomConditioning<Self>, queries: &mut StoredRows<W, m![Channels], Self>,
        conditioning: &mut StoredRows<W, m![Channels], Self>,
    ) -> Result<()>;
    async fn pair_terms<W: AtomWindows>(
        device: &mut Device, conditioning: &StoredRows<W, m![Channels], Self>, positions: &AtomLanes<W, Position>,
        weights: &AtomConditioning<Self>, terms: &mut PairTerms<W, Self>,
    ) -> Result<()>;
    async fn pair_conditioning<W: AtomWindows>(
        device: &mut Device, inputs: &PairInputs<'_, W, Self>, weights: &AtomConditioning<Self>,
        out: PairOutputs<'_, W>,
    ) -> Result<()>;
    /// `noisy = x + σ_noise · ε_k`, and `c_in · noisy` into the encoder input.
    async fn precondition<A: SamplerAtoms>(
        device: &mut Device, coords: &Coordinates<A>, noise: &NoiseTape<A>, schedule: &Schedule,
        step: &HbmScalar<usize>, encoder: &mut EncoderCoordinates<A>,
    ) -> Result<Coordinates<A>>;
    /// `denoised = c_skip · noisy + c_out · update`.
    async fn denoise<A: SamplerAtoms>(
        device: &mut Device, noisy: &Coordinates<A>, update: &PositionUpdate<A, Self>, schedule: &Schedule,
        step: &HbmScalar<usize>,
    ) -> Result<Coordinates<A>>;
    async fn layer_terms<W: AtomWindows>(
        device: &mut Device, conditioning: &StoredRows<W, m![Channels], Self>, weights: &AtomTransformer<Self>,
        terms: &mut TermsAt<W, Self>,
    ) -> Result<()>;
    async fn encoder_input<W: AtomWindows>(
        device: &mut Device, queries: &AtomRows<W>, terms: &TermsAt<W, Self>, coords: &EncoderRows<W>,
        r_to_q: &CoordinateWeights, rows: &mut AtomRows<W>, normed: &mut AttentionTableAt<W, Self>,
    ) -> Result<()>;
    async fn decoder_input<W: AtomWindows>(
        device: &mut Device, queries: &AtomRows<W>, terms: &TermsAt<W, Self>, normed: &mut AttentionTableAt<W, Self>,
    ) -> Result<()>;
    /// A middle atom layer `layer` (0 or 1, device index `index`).
    async fn atom_layer<W: AtomWindows>(
        device: &mut Device, layer: usize, index: &HbmScalar<usize>, rows: &AtomRows<W>,
        normed: &AttentionTableAt<W, Self>, inputs: &LayerInputs<'_, W, Self>, weights: &AtomTransformer<Self>,
        rows_out: &mut AtomRows<W>, normed_out: &mut AttentionTableAt<W, Self>,
    ) -> Result<()>;
    async fn encoder_output<W: AtomWindows>(
        device: &mut Device, rows: &AtomRows<W>, normed: &AttentionTableAt<W, Self>, inputs: &LayerInputs<'_, W, Self>,
        weights: &AtomTransformer<Self>, skip: &mut AtomRows<W>,
    ) -> Result<()>;
    async fn decoder_output<W: AtomWindows>(
        device: &mut Device, rows: &AtomRows<W>, normed: &AttentionTableAt<W, Self>, inputs: &LayerInputs<'_, W, Self>,
        weights: &AtomTransformer<Self>, norm: &HeadNorm, head: &<Self as AtomPrecision>::PositionHead,
        update: &mut AtomUpdate<W, Self>,
    ) -> Result<()>;
    async fn atom_to_token_rows<W: AtomWindows>(
        device: &mut Device, skip: &AtomRows<W>, weights: &WeightAt<AtomToTokenWeights, Self>,
        rows: &mut AtomToTokenRows<W, Self>,
    ) -> Result<()>;
    async fn atoms_to_tokens<W: WindowTokens<B>, B: TokenBucket>(
        device: &mut Device, rows: &AtomToTokenRows<W, Self>, index: &TokenAtoms<i32, W, B>,
        weights: &TokenAtoms<f32, W, B>, tokens: &mut AtomTokens<W, B>,
    ) -> Result<()>;
    async fn token_to_atom_rows<W: WindowTokens<B>, B: TokenBucket>(
        device: &mut Device, tokens: &AtomTokens<W, B>, weights: &WeightAt<TokenToAtomWeights, Self>,
        rows: &mut TokenToAtomRows<W, B>,
    ) -> Result<()>;
    async fn atom_to_token_chunk(
        device: &mut Device, skip: &AtomRows<Windows128>, weights: &WeightAt<AtomToTokenWeights, Self>,
        chunk: &HbmScalar<usize>, table: &mut ChunkTokenRows<AtomChunks, Self>,
    ) -> Result<()>;
    async fn chunks_to_tokens(
        device: &mut Device, table: &ChunkTokenRows<AtomChunks, Self>,
        index: &TokenAtoms<i32, Windows128, tokens512::Tokens>,
        weights: &TokenAtoms<f32, Windows128, tokens512::Tokens>,
        tokens: &mut AtomTokens<Windows128, tokens512::Tokens>,
    ) -> Result<()>;
    async fn atom_to_token_tile(
        device: &mut Device, skip: &AtomRows<Windows128>, weights: &WeightAt<AtomToTokenWeights, Self>,
        chunk: &HbmScalar<usize>, table: &mut ChunkTokenRows<TiledChunks, Self>,
    ) -> Result<()>;
    async fn tiles_to_tokens(
        device: &mut Device, table: &ChunkTokenRows<TiledChunks, Self>,
        index: &TokenAtoms<i32, Windows128, tokens256::Tokens>,
        weights: &TokenAtoms<f32, Windows128, tokens256::Tokens>,
        tokens: &mut AtomTokens<Windows128, tokens256::Tokens>,
    ) -> Result<()>;
    async fn store_update(
        device: &mut Device, update: &ChunkUpdateRows<Self>, chunk: &HbmScalar<usize>, table: &mut ChunkUpdates<Self>,
    ) -> Result<()>;
    async fn gather_update(
        device: &mut Device, chunks: &ChunkUpdateTable<Self>, index: &HbmTensor<i32, Chip, m![ChunkedAtoms]>,
        out: &mut GatheredUpdate<Self>,
    ) -> Result<()>;
}

/// [`AtomDenoiser`] of `$precision`, with the launch arguments in kernel order.
macro_rules! atom_denoiser {
    (
        $precision:ty,
        chunks: ($atom_to_token_chunk:path, $chunks_to_tokens:path),
        tiles: ($atom_to_token_tile:path, $tiles_to_tokens:path),
        updates: ($store_update:path, $gather_update:path) $(,)?
    ) => {
        impl AtomDenoiser for $precision {
            async fn pair_table<W: WindowTokens<B>, B: TokenBucket>(
                device: &mut Device, pair: ConditionedPair<B>, pairs: &TokenPairs<W>, weights: &AtomConditioning<Self>,
            ) -> Result<(PairTable<W, Self>, ConditionedPair<B>)> {
                let pair: AtomPair<W, B> = unsafe { relabel(pair) };
                let mut table = <PairTableWritten<W, Self> as Hbm>::zeros(device).await?;
                let kernel = <<W as WindowTokens<B>>::Tok as ConditioningTokens<Self>>::pair_table();
                launch(kernel, (&mut *device, &pair, pairs, &weights.z_to_p_norm, &weights.z_to_p, &mut table)).await?;
                Ok(unsafe { (relabel(table), relabel(pair)) })
            }
            async fn single_table<W: WindowTokens<B>, B: TokenBucket>(
                device: &mut Device, s_trunk: Single<B>, weights: &AtomConditioning<Self>,
                single: &mut SingleTable<W, B, Self>,
            ) -> Result<Single<B>> {
                let trunk: AtomSingle<W, B> = unsafe { relabel(s_trunk) };
                let kernel = <<W as WindowTokens<B>>::Tok as ConditioningTokens<Self>>::single_table();
                launch(kernel, (&mut *device, &trunk, &weights.s_to_c_norm, &weights.s_to_c, single)).await?;
                Ok(unsafe { relabel(trunk) })
            }
            async fn atom_conditioning<W: WindowTokens<B>, B: TokenBucket>(
                device: &mut Device, inputs: &AtomInputs<'_, W, Self>, single: &SingleTable<W, B, Self>,
                weights: &AtomConditioning<Self>, queries: &mut StoredRows<W, m![Channels], Self>,
                conditioning: &mut StoredRows<W, m![Channels], Self>,
            ) -> Result<()> {
                let kernel = <<W as WindowTokens<B>>::Tok as ConditioningTokens<Self>>::atom_conditioning();
                let arguments = (
                    device,
                    inputs.features,
                    &weights.embed_atom_features,
                    &weights.embed_atom_features_bias,
                    single,
                    inputs.atom_token,
                    inputs.atom_mask,
                    queries,
                    conditioning,
                );
                Ok(launch(kernel, arguments).await?)
            }
            async fn pair_terms<W: AtomWindows>(
                device: &mut Device, conditioning: &StoredRows<W, m![Channels], Self>,
                positions: &AtomLanes<W, Position>, weights: &AtomConditioning<Self>, terms: &mut PairTerms<W, Self>,
            ) -> Result<()> {
                let arguments = (
                    device,
                    conditioning,
                    positions,
                    &weights.c_to_p,
                    &weights.embed_atompair_ref_pos,
                    &weights.pair_vectors,
                    &mut terms.key_conditioning,
                    &mut terms.key_position,
                    &mut terms.query_conditioning,
                    &mut terms.query_position,
                );
                Ok(launch(<W as DiffusionWindows<Self>>::pair_terms(), arguments).await?)
            }
            async fn pair_conditioning<W: AtomWindows>(
                device: &mut Device, inputs: &PairInputs<'_, W, Self>, weights: &AtomConditioning<Self>,
                out: PairOutputs<'_, W>,
            ) -> Result<()> {
                let arguments = (
                    device,
                    inputs.query_geometry,
                    inputs.key_geometry,
                    inputs.keys,
                    inputs.geometry_index,
                    inputs.c_index,
                    inputs.weight_index,
                    &inputs.terms.key_conditioning,
                    &inputs.terms.key_position,
                    &inputs.terms.query_conditioning,
                    &inputs.terms.query_position,
                    &weights.pair_vectors,
                    &weights.geometry_select,
                    &weights.p_mlp,
                    &weights.proj_z,
                    inputs.pair_table,
                    inputs.pair_index,
                    inputs.atom_mask,
                    out.p,
                    out.encoder_bias,
                    out.decoder_bias,
                );
                Ok(launch(<W as DiffusionWindows<Self>>::pair_conditioning(), arguments).await?)
            }
            async fn precondition<A: SamplerAtoms>(
                device: &mut Device, coords: &Coordinates<A>, noise: &NoiseTape<A>, schedule: &Schedule,
                step: &HbmScalar<usize>, encoder: &mut EncoderCoordinates<A>,
            ) -> Result<Coordinates<A>> {
                let kernel = <A as PrecisionKernels<Self>>::precondition();
                Ok(launch(kernel, (device, coords, noise, schedule, step, encoder)).await?)
            }
            async fn denoise<A: SamplerAtoms>(
                device: &mut Device, noisy: &Coordinates<A>, update: &PositionUpdate<A, Self>, schedule: &Schedule,
                step: &HbmScalar<usize>,
            ) -> Result<Coordinates<A>> {
                Ok(launch(<A as PrecisionKernels<Self>>::denoise(), (device, noisy, update, schedule, step)).await?)
            }
            async fn layer_terms<W: AtomWindows>(
                device: &mut Device, conditioning: &StoredRows<W, m![Channels], Self>, weights: &AtomTransformer<Self>,
                terms: &mut TermsAt<W, Self>,
            ) -> Result<()> {
                let arguments = (device, conditioning, &weights.terms_weights, &weights.terms_vectors, terms);
                Ok(launch(<W as DiffusionWindows<Self>>::layer_terms(), arguments).await?)
            }
            async fn encoder_input<W: AtomWindows>(
                device: &mut Device, queries: &AtomRows<W>, terms: &TermsAt<W, Self>, coords: &EncoderRows<W>,
                r_to_q: &CoordinateWeights, rows: &mut AtomRows<W>, normed: &mut AttentionTableAt<W, Self>,
            ) -> Result<()> {
                let arguments = (device, queries, terms, coords, r_to_q, rows, normed);
                Ok(launch(<W as DiffusionWindows<Self>>::encoder_input(), arguments).await?)
            }
            async fn decoder_input<W: AtomWindows>(
                device: &mut Device, queries: &AtomRows<W>, terms: &TermsAt<W, Self>,
                normed: &mut AttentionTableAt<W, Self>,
            ) -> Result<()> {
                Ok(launch(<W as DiffusionWindows<Self>>::decoder_input(), (device, queries, terms, normed)).await?)
            }
            async fn atom_layer<W: AtomWindows>(
                device: &mut Device, layer: usize, index: &HbmScalar<usize>, rows: &AtomRows<W>,
                normed: &AttentionTableAt<W, Self>, inputs: &LayerInputs<'_, W, Self>, weights: &AtomTransformer<Self>,
                rows_out: &mut AtomRows<W>, normed_out: &mut AttentionTableAt<W, Self>,
            ) -> Result<()> {
                let arguments = layer_arguments!(device, rows, normed, inputs, weights, layer, index, rows_out, normed_out);
                Ok(launch(<W as DiffusionWindows<Self>>::layer(), arguments).await?)
            }
            async fn encoder_output<W: AtomWindows>(
                device: &mut Device, rows: &AtomRows<W>, normed: &AttentionTableAt<W, Self>,
                inputs: &LayerInputs<'_, W, Self>, weights: &AtomTransformer<Self>, skip: &mut AtomRows<W>,
            ) -> Result<()> {
                let arguments = layer_arguments!(device, rows, normed, inputs, weights, 2, skip);
                Ok(launch(<W as DiffusionWindows<Self>>::encoder_output(), arguments).await?)
            }
            async fn decoder_output<W: AtomWindows>(
                device: &mut Device, rows: &AtomRows<W>, normed: &AttentionTableAt<W, Self>,
                inputs: &LayerInputs<'_, W, Self>, weights: &AtomTransformer<Self>, norm: &HeadNorm,
                head: &<Self as AtomPrecision>::PositionHead, update: &mut AtomUpdate<W, Self>,
            ) -> Result<()> {
                let arguments = layer_arguments!(device, rows, normed, inputs, weights, 2, norm, head, update);
                Ok(launch(<W as DiffusionWindows<Self>>::decoder_output(), arguments).await?)
            }
            async fn atom_to_token_rows<W: AtomWindows>(
                device: &mut Device, skip: &AtomRows<W>, weights: &WeightAt<AtomToTokenWeights, Self>,
                rows: &mut AtomToTokenRows<W, Self>,
            ) -> Result<()> {
                Ok(launch(<W as DiffusionWindows<Self>>::atom_to_token_rows(), (device, skip, weights, rows)).await?)
            }
            async fn atoms_to_tokens<W: WindowTokens<B>, B: TokenBucket>(
                device: &mut Device, rows: &AtomToTokenRows<W, Self>, index: &TokenAtoms<i32, W, B>,
                weights: &TokenAtoms<f32, W, B>, tokens: &mut AtomTokens<W, B>,
            ) -> Result<()> {
                let kernel = <<W as WindowTokens<B>>::Tok as BridgeTokens<Self>>::atoms_to_tokens();
                Ok(launch(kernel, (device, rows, index, weights, tokens)).await?)
            }
            async fn token_to_atom_rows<W: WindowTokens<B>, B: TokenBucket>(
                device: &mut Device, tokens: &AtomTokens<W, B>, weights: &WeightAt<TokenToAtomWeights, Self>,
                rows: &mut TokenToAtomRows<W, B>,
            ) -> Result<()> {
                let kernel = <<W as WindowTokens<B>>::Tok as BridgeTokens<Self>>::token_to_atom_rows();
                Ok(launch(kernel, (device, tokens, weights, rows)).await?)
            }
            async fn atom_to_token_chunk(
                device: &mut Device, skip: &AtomRows<Windows128>, weights: &WeightAt<AtomToTokenWeights, Self>,
                chunk: &HbmScalar<usize>, table: &mut ChunkTokenRows<AtomChunks, Self>,
            ) -> Result<()> {
                Ok(launch($atom_to_token_chunk, (device, skip, weights, chunk, table)).await?)
            }
            async fn chunks_to_tokens(
                device: &mut Device, table: &ChunkTokenRows<AtomChunks, Self>,
                index: &TokenAtoms<i32, Windows128, tokens512::Tokens>,
                weights: &TokenAtoms<f32, Windows128, tokens512::Tokens>,
                tokens: &mut AtomTokens<Windows128, tokens512::Tokens>,
            ) -> Result<()> {
                Ok(launch($chunks_to_tokens, (device, table, index, weights, tokens)).await?)
            }
            async fn atom_to_token_tile(
                device: &mut Device, skip: &AtomRows<Windows128>, weights: &WeightAt<AtomToTokenWeights, Self>,
                chunk: &HbmScalar<usize>, table: &mut ChunkTokenRows<TiledChunks, Self>,
            ) -> Result<()> {
                Ok(launch($atom_to_token_tile, (device, skip, weights, chunk, table)).await?)
            }
            async fn tiles_to_tokens(
                device: &mut Device, table: &ChunkTokenRows<TiledChunks, Self>,
                index: &TokenAtoms<i32, Windows128, tokens256::Tokens>,
                weights: &TokenAtoms<f32, Windows128, tokens256::Tokens>,
                tokens: &mut AtomTokens<Windows128, tokens256::Tokens>,
            ) -> Result<()> {
                Ok(launch($tiles_to_tokens, (device, table, index, weights, tokens)).await?)
            }
            async fn store_update(
                device: &mut Device, update: &ChunkUpdateRows<Self>, chunk: &HbmScalar<usize>,
                table: &mut ChunkUpdates<Self>,
            ) -> Result<()> {
                Ok(launch($store_update, (device, update, chunk, table)).await?)
            }
            async fn gather_update(
                device: &mut Device, chunks: &ChunkUpdateTable<Self>, index: &HbmTensor<i32, Chip, m![ChunkedAtoms]>,
                out: &mut GatheredUpdate<Self>,
            ) -> Result<()> {
                Ok(launch($gather_update, (device, chunks, index, out)).await?)
            }
        }
    };
}

atom_denoiser!(
    Fast,
    chunks: (w128::atom_to_token_chunk, w128::n512::chunks_to_tokens),
    tiles: (token_chunks::atom_to_token_chunk, token_chunks::chunks_to_tokens),
    updates: (glue::store_update, w128::gather_update),
);
atom_denoiser!(
    Faithful,
    chunks: (w128::faithful_atom_to_token_chunk, w128::n512::faithful_chunks_to_tokens),
    tiles: (token_chunks::faithful_atom_to_token_chunk, token_chunks::faithful_chunks_to_tokens),
    updates: (glue::faithful_store_update, w128::faithful_gather_update),
);

/// What a precision reads and builds on the host at token bucket `B`.
#[allow(async_fn_in_trait)]
pub trait DenoiserWeights<B: TokenBucket>: AtomDenoiser {
    type Weights: Send + Sync + 'static;
    type SingleBase;
    type StepTime;
    type SingleConditioner;
    type SToA;
    type Layer;

    fn weights(cache: &ParameterCache) -> Result<&Self::Weights>;
    fn coordinate_weights<'w>(atoms: &'w AtomWeights, own: &'w Self::Weights) -> &'w CoordinateWeights;
    fn position_head<'w>(atoms: &'w AtomWeights, own: &'w Self::Weights) -> &'w <Self as AtomPrecision>::PositionHead;
    fn atom_transformers<'w>(
        atoms: &'w AtomWeights, own: &'w Self::Weights,
    ) -> (&'w AtomTransformer<Self>, &'w AtomTransformer<Self>);
    fn conditioning_weights<'w>(atoms: &'w AtomWeights, own: &'w Self::Weights) -> &'w AtomConditioning<Self>;
    fn atom_to_token_weights<'w>(
        atoms: &'w AtomWeights, own: &'w Self::Weights,
    ) -> &'w WeightAt<AtomToTokenWeights, Self>;
    fn a_to_q_weights<'w>(atoms: &'w AtomWeights, own: &'w Self::Weights) -> &'w WeightAt<TokenToAtomWeights, Self>;
    fn single_conditioner<'w>(weights: &'w Weights<B>, own: &'w Self::Weights) -> &'w Self::SingleConditioner;
    fn s_to_a<'w>(weights: &'w Weights<B>, own: &'w Self::Weights) -> &'w Self::SToA;
    fn token_layer<'w>(weights: &'w Weights<B>, own: &'w Self::Weights, layer: usize) -> &'w Self::Layer;

    /// One atom's encoder row `[32]` of `r = c_in · scaled`, as the host builds it (tiled sampler) and as the device
    /// writes it (`SamplerPrecision::encoder_rows`).
    fn encoder_row(scaled: [f32; 3], row: &mut [f32]);
    async fn step_times(device: &mut Device, rows: &[StepScalars], own: &Self::Weights) -> Result<Vec<Self::StepTime>>;
    async fn five_samples(device: &mut Device, tracks: &[Track<B>]) -> Result<Option<B::FiveSamples>>;
}

/// A precision's launches of the token side at bucket `B`, written once over [`TokenKernels`].
#[allow(async_fn_in_trait)]
pub trait Denoiser<B: TokenBucket>: DenoiserWeights<B> {
    async fn embed_single(
        device: &mut Device, s_cat: &Track<B>, weights: &Weights<B>, own: &Self::Weights,
    ) -> Result<Self::SingleBase>;
    async fn single_conditioning(
        device: &mut Device, s0: &Self::SingleBase, time: &Self::StepTime, weights: &Weights<B>, own: &Self::Weights,
    ) -> Result<Track<B>>;
    async fn add_s_to_a(
        device: &mut Device, track: &Track<B>, single: &Track<B>, weights: &Weights<B>, own: &Self::Weights,
    ) -> Result<Track<B>>;
    async fn layer(
        device: &mut Device, track: &Track<B>, single: &Track<B>, tokens: &TokenConditioning<B>, layer: usize,
        weights: &Weights<B>, own: &Self::Weights,
    ) -> Result<Track<B>>;
}

impl<B: TokenKernels<D>, D: DenoiserWeights<B>> Denoiser<B> for D {
    async fn embed_single(
        device: &mut Device, s_cat: &Track<B>, weights: &Weights<B>, own: &D::Weights,
    ) -> Result<D::SingleBase> {
        B::embed_single(device, s_cat, D::single_conditioner(weights, own)).await
    }
    async fn single_conditioning(
        device: &mut Device, s0: &D::SingleBase, time: &D::StepTime, weights: &Weights<B>, own: &D::Weights,
    ) -> Result<Track<B>> {
        B::single_conditioning(device, s0, time, D::single_conditioner(weights, own)).await
    }
    async fn add_s_to_a(
        device: &mut Device, track: &Track<B>, single: &Track<B>, weights: &Weights<B>, own: &D::Weights,
    ) -> Result<Track<B>> {
        B::add_s_to_a(device, track, single, D::s_to_a(weights, own)).await
    }
    async fn layer(
        device: &mut Device, track: &Track<B>, single: &Track<B>, tokens: &TokenConditioning<B>, layer: usize,
        weights: &Weights<B>, own: &D::Weights,
    ) -> Result<Track<B>> {
        let index = &tokens.layer_index[layer];
        B::layer(device, track, single, &tokens.bias, index, &tokens.mask, D::token_layer(weights, own, layer)).await
    }
}

pub trait PipelineDenoiser:
    Denoiser<tokens128::Tokens> + Denoiser<tokens256::Tokens> + Denoiser<tokens512::Tokens>
{
}
impl<D: Denoiser<tokens128::Tokens> + Denoiser<tokens256::Tokens> + Denoiser<tokens512::Tokens>> PipelineDenoiser for D {}

impl<B: TokenBucket> DenoiserWeights<B> for Fast {
    type Weights = ();
    type SingleBase = SingleBase<B>;
    type StepTime = TimeRows<B>;
    type SingleConditioner = SingleConditioner;
    type SToA = (Vec768, Vec768, W768);
    type Layer = TokenLayer<B>;

    fn weights(_: &ParameterCache) -> Result<&()> {
        Ok(&())
    }
    fn coordinate_weights<'w>(atoms: &'w AtomWeights, _: &'w ()) -> &'w CoordinateWeights {
        &atoms.r_to_q_trans
    }
    fn position_head<'w>(atoms: &'w AtomWeights, _: &'w ()) -> &'w <Self as AtomPrecision>::PositionHead {
        &atoms.position_head.linear
    }
    fn atom_transformers<'w>(atoms: &'w AtomWeights, _: &'w ()) -> (&'w AtomTransformer, &'w AtomTransformer) {
        (&atoms.encoder, &atoms.decoder)
    }
    fn conditioning_weights<'w>(atoms: &'w AtomWeights, _: &'w ()) -> &'w AtomConditioning {
        &atoms.conditioning
    }
    fn atom_to_token_weights<'w>(atoms: &'w AtomWeights, _: &'w ()) -> &'w AtomToTokenWeights {
        &atoms.atom_to_token_trans
    }
    fn a_to_q_weights<'w>(atoms: &'w AtomWeights, _: &'w ()) -> &'w TokenToAtomWeights {
        &atoms.a_to_q_trans
    }
    fn single_conditioner<'w>(weights: &'w Weights<B>, _: &'w ()) -> &'w SingleConditioner {
        &weights.token.single_conditioner
    }
    fn s_to_a<'w>(weights: &'w Weights<B>, _: &'w ()) -> &'w (Vec768, Vec768, W768) {
        &weights.token.s_to_a_linear
    }
    fn token_layer<'w>(weights: &'w Weights<B>, _: &'w (), layer: usize) -> &'w TokenLayer<B> {
        &weights.token.layers[layer]
    }

    /// `r` in lanes 0 to 2.
    fn encoder_row(scaled: [f32; 3], row: &mut [f32]) {
        row[..3].copy_from_slice(&scaled);
    }

    /// The rows `[bf16(c_noise), 1, 0, …]` of every token, which the device's Fourier GEMM reads.
    async fn step_times(device: &mut Device, rows: &[StepScalars], _: &()) -> Result<Vec<TimeRows<B>>> {
        let tokens = <B::Tok as AxisName>::SIZE;
        let mut times = Vec::with_capacity(rows.len());
        for row in rows {
            let mut time = vec![bf16::from_f32(0.0); tokens * 32];
            for token in 0..tokens {
                time[token * 32] = bf16::from_f32(row.c_noise as f32);
                time[token * 32 + 1] = bf16::from_f32(1.0);
            }
            times.push(upload(device, time).await?);
        }
        Ok(times)
    }
    async fn five_samples(device: &mut Device, tracks: &[Track<B>]) -> Result<Option<B::FiveSamples>> {
        B::five_samples(device, tracks).await
    }
}

impl<B: TokenBucket> DenoiserWeights<B> for Faithful {
    type Weights = FaithfulWeights<B>;
    type SingleBase = Track<B>;
    type StepTime = Vec768;
    type SingleConditioner = FaithfulSingleConditioner;
    type SToA = FaithfulSToA;
    type Layer = FaithfulLayer;

    fn weights(cache: &ParameterCache) -> Result<&FaithfulWeights<B>> {
        cache.get::<FaithfulWeights<B>>(&FaithfulWeights::<B>::slot())
    }
    fn coordinate_weights<'w>(_: &'w AtomWeights, own: &'w FaithfulWeights<B>) -> &'w CoordinateWeights {
        &own.r_to_q_trans
    }
    fn position_head<'w>(_: &'w AtomWeights, own: &'w FaithfulWeights<B>) -> &'w <Self as AtomPrecision>::PositionHead {
        &own.position_head
    }
    fn atom_transformers<'w>(
        _: &'w AtomWeights, own: &'w FaithfulWeights<B>,
    ) -> (&'w AtomTransformer<Faithful>, &'w AtomTransformer<Faithful>) {
        (&own.encoder, &own.decoder)
    }
    fn conditioning_weights<'w>(_: &'w AtomWeights, own: &'w FaithfulWeights<B>) -> &'w AtomConditioning<Faithful> {
        &own.conditioning
    }
    fn atom_to_token_weights<'w>(
        _: &'w AtomWeights, own: &'w FaithfulWeights<B>,
    ) -> &'w Halves<AtomToTokenWeights> {
        &own.atom_to_token_trans
    }
    fn a_to_q_weights<'w>(_: &'w AtomWeights, own: &'w FaithfulWeights<B>) -> &'w Halves<TokenToAtomWeights> {
        &own.a_to_q_trans
    }
    fn single_conditioner<'w>(_: &'w Weights<B>, own: &'w FaithfulWeights<B>) -> &'w FaithfulSingleConditioner {
        &own.single_conditioner
    }
    fn s_to_a<'w>(_: &'w Weights<B>, own: &'w FaithfulWeights<B>) -> &'w FaithfulSToA {
        &own.s_to_a
    }
    fn token_layer<'w>(_: &'w Weights<B>, own: &'w FaithfulWeights<B>, layer: usize) -> &'w FaithfulLayer {
        &own.layers[layer]
    }

    /// `r` in lanes 0 to 2 and 8 to 10, and `r − bf16(r)` in lanes 16 to 18.
    fn encoder_row(scaled: [f32; 3], row: &mut [f32]) {
        for (axis, &value) in scaled.iter().enumerate() {
            row[axis] = value;
            row[8 + axis] = value;
            row[16 + axis] = bf16_remainder(value);
        }
    }

    /// Each step's Fourier term, computed on the host in FP32.
    async fn step_times(device: &mut Device, rows: &[StepScalars], own: &FaithfulWeights<B>) -> Result<Vec<Vec768>> {
        let mut times = Vec::with_capacity(rows.len());
        for row in rows {
            times.push(upload(device, own.fourier.term(row.c_noise)).await?);
        }
        Ok(times)
    }
    /// None: the faithful layers run one sample at a time.
    async fn five_samples(_: &mut Device, _: &[Track<B>]) -> Result<Option<B::FiveSamples>> {
        Ok(None)
    }
}

/// `fast`: upstream under CPU BF16 autocast.
const FAST: PrecisionSelection = PrecisionSelection { mode: DenoiserPrecision::Fast, variant: "vamp-bf16" };
/// `faithful`: upstream's FP32, every contraction operand in two BF16 halves.
const FAITHFUL: PrecisionSelection = PrecisionSelection { mode: DenoiserPrecision::Faithful, variant: "bf16-halves" };

/// The selection a run of `mode` loads.
pub fn selection(mode: DenoiserPrecision) -> PrecisionSelection {
    match mode {
        DenoiserPrecision::Fast => FAST,
        DenoiserPrecision::Faithful => FAITHFUL,
    }
}
