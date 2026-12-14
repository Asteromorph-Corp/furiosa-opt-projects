//! The atom attention encoder and decoder around the token transformer, for targets of at most 4096 atoms in one
//! window set (larger targets run in chunks, `chunks.rs`). [`AtomPath`] is what the sampler needs from them.
use super::conditioning::WindowConditioning;
use super::precision::{AtomDenoiser, Denoiser, HeadNorm};
use super::scratch::SameBytes;
use super::shape::{
    upload, zeros, AtomRows, AtomToTokenRows, AtomTokens, AtomUpdate, AtomWindows, ConditionedPair, EncoderRows,
    SamplerAtoms, Single, TokenAtoms, TokenBucket, TokenToAtomRows, Track, WindowTokens,
};
use super::weights::{AtomTransformer, AtomWeights};
use crate::kernel::ops_atom::AttentionTableAt;
use fb_k_atom::kernel::precision::{AtomPrecision, CoordinateWeights};
use fb_prim::nn::precision::Precision;
use crate::model::atom::{self, AtomFeatures, TokenFeatures};
use eyre::Result;
use fb_k_diffusion::sampler::{EncoderCoordinates, PositionUpdate};
use furiosa_opt_std::prelude::*;

/// The atom attention encoder and decoder over a target's atoms at token bucket `B` and precision `D`.
#[allow(async_fn_in_trait)]
pub trait AtomPath<B: TokenBucket>: Sized + 'static {
    type Atoms: SamplerAtoms;
    type Conditioning<D: Denoiser<B>>;
    type Sample;
    type Shared<D: Denoiser<B>>;

    fn fits(a_up: usize) -> bool;
    /// The conditioning of `atoms`; gives `s_trunk` and `z` back.
    async fn condition<D: Denoiser<B>>(
        device: &mut Device, w: &AtomWeights, own: &D::Weights, atoms: &AtomFeatures, tokens: &TokenFeatures,
        z: ConditionedPair<B>, s_trunk: Single<B>,
    ) -> Result<(Self::Conditioning<D>, ConditionedPair<B>, Single<B>)>;
    async fn sample_buffers(device: &mut Device) -> Result<Self::Sample>;
    async fn shared_buffers<D: Denoiser<B>>(device: &mut Device) -> Result<Self::Shared<D>>;
    fn encoder_input<D: Denoiser<B>>(shared: &mut Self::Shared<D>) -> &mut EncoderCoordinates<Self::Atoms>;
    async fn encode<D: Denoiser<B>>(
        device: &mut Device, w: &AtomWeights, own: &D::Weights, c: &Self::Conditioning<D>,
        layers: &[HbmScalar<usize>], sample: &mut Self::Sample, shared: &mut Self::Shared<D>,
    ) -> Result<()>;
    fn tokens(sample: &mut Self::Sample) -> &Track<B>;
    async fn decode<D: Denoiser<B>>(
        device: &mut Device, w: &AtomWeights, own: &D::Weights, c: &Self::Conditioning<D>,
        layers: &[HbmScalar<usize>], a: Track<B>, sample: &mut Self::Sample, shared: &mut Self::Shared<D>,
    ) -> Result<()>;
    fn update<D: Denoiser<B>>(shared: &mut Self::Shared<D>) -> &PositionUpdate<Self::Atoms, D>;
}

/// The layers' row buffers at precision `D`. A launch never gathers a table written in the same launch, so each layer
/// reads rows an earlier launch wrote.
pub struct LayerRows<W: AtomWindows, D: AtomDenoiser> {
    pub rows: [AtomRows<W>; 2],
    pub adaln: [AttentionTableAt<W, D>; 3],
}

impl<W: AtomWindows, D: AtomDenoiser> LayerRows<W, D> {
    pub async fn new(device: &mut Device) -> Result<Self> {
        Ok(Self {
            rows: [zeros(device).await?, zeros(device).await?],
            adaln: [D::attention_table(device).await?, D::attention_table(device).await?, D::attention_table(device).await?],
        })
    }

    /// `q + r_to_q_trans(r)`, then three layers, into the skip rows.
    pub async fn encode(
        &mut self, device: &mut Device, encoder: &AtomTransformer<D>, r_to_q: &CoordinateWeights,
        c: &WindowConditioning<W, D>, layers: &[HbmScalar<usize>], r: &EncoderRows<W>, skip: &mut AtomRows<W>,
    ) -> Result<()> {
        let x = c.encoder_inputs();
        let ([a0, a1], [b0, b1, b2]) = (&mut self.rows, &mut self.adaln);
        D::encoder_input::<W>(device, &c.queries, x.terms, r, r_to_q, a0, b0).await?;
        D::atom_layer::<W>(device, 0, &layers[0], a0, b0, &x, encoder, a1, b1).await?;
        D::atom_layer::<W>(device, 1, &layers[1], a1, b1, &x, encoder, a0, b2).await?;
        D::encoder_output::<W>(device, a0, b2, &x, encoder, skip).await
    }

    /// Three layers and `atom_feat_to_atom_pos_update` on `q`, into the update.
    pub async fn decode(
        &mut self, device: &mut Device, decoder: &AtomTransformer<D>, head_norm: &HeadNorm,
        head: &<D as AtomPrecision>::PositionHead, c: &WindowConditioning<W, D>, layers: &[HbmScalar<usize>],
        q: &AtomRows<W>, update: &mut AtomUpdate<W, D>,
    ) -> Result<()> {
        let x = c.decoder_inputs();
        let ([a0, a1], [b0, b1, b2]) = (&mut self.rows, &mut self.adaln);
        D::decoder_input::<W>(device, q, x.terms, b0).await?;
        D::atom_layer::<W>(device, 0, &layers[0], q, b0, &x, decoder, a0, b1).await?;
        D::atom_layer::<W>(device, 1, &layers[1], a0, b1, &x, decoder, a1, b2).await?;
        D::decoder_output::<W>(device, a1, b2, &x, decoder, head_norm, head, update).await
    }
}

pub struct InBucket<W: WindowTokens<B>, B: TokenBucket, D: AtomDenoiser> {
    pub windows: WindowConditioning<W, D>,
    pub pool_index: TokenAtoms<i32, W, B>,
    pub pool_weights: TokenAtoms<f32, W, B>,
}

pub struct InBucketSample<W: WindowTokens<B>, B: TokenBucket> {
    skip: AtomRows<W>,
    tokens: SameBytes<AtomTokens<W, B>, Track<B>>,
}

pub struct InBucketShared<W: WindowTokens<B>, B: TokenBucket, D: Denoiser<B>> {
    input: SameBytes<EncoderCoordinates<<W as AtomWindows>::Atoms>, EncoderRows<W>>,
    layers: LayerRows<W, D>,
    token_rows: AtomToTokenRows<W, D>,
    broadcast_rows: TokenToAtomRows<W, B>,
    decoder_input: AtomRows<W>,
    update: SameBytes<AtomUpdate<W, D>, PositionUpdate<<W as AtomWindows>::Atoms, D>>,
}

impl<B: TokenBucket, W: WindowTokens<B>> AtomPath<B> for W {
    type Atoms = <W as AtomWindows>::Atoms;
    type Conditioning<D: Denoiser<B>> = InBucket<W, B, D>;
    type Sample = InBucketSample<W, B>;
    type Shared<D: Denoiser<B>> = InBucketShared<W, B, D>;

    fn fits(a_up: usize) -> bool {
        a_up <= <W as AxisName>::SIZE * 32
    }

    async fn condition<D: Denoiser<B>>(
        device: &mut Device, w: &AtomWeights, own: &D::Weights, atoms: &AtomFeatures, tokens: &TokenFeatures,
        z: ConditionedPair<B>, s_trunk: Single<B>,
    ) -> Result<(InBucket<W, B, D>, ConditionedPair<B>, Single<B>)> {
        let transformers = D::atom_transformers(w, own);
        let (windows, z, s_trunk) =
            WindowConditioning::new::<B>(device, D::conditioning_weights(w, own), transformers, atoms, tokens, z, s_trunk)
                .await?;
        let row_bytes = 768 * size_of::<<D as Precision>::Stored>();
        let tokens_size = <<W as WindowTokens<B>>::Tok as AxisName>::SIZE;
        let (index, weights) = atom::pool_tables(tokens, tokens_size, row_bytes, D::autocast_operand);
        let pool_index = upload(device, index).await?;
        let pool_weights = upload(device, weights).await?;
        Ok((InBucket { windows, pool_index, pool_weights }, z, s_trunk))
    }

    async fn sample_buffers(device: &mut Device) -> Result<InBucketSample<W, B>> {
        Ok(InBucketSample { skip: zeros(device).await?, tokens: unsafe { SameBytes::zeros(device).await? } })
    }

    async fn shared_buffers<D: Denoiser<B>>(device: &mut Device) -> Result<InBucketShared<W, B, D>> {
        Ok(InBucketShared {
            input: unsafe { SameBytes::zeros(device).await? },
            layers: LayerRows::new(device).await?,
            token_rows: zeros(device).await?,
            broadcast_rows: zeros(device).await?,
            decoder_input: zeros(device).await?,
            update: unsafe { SameBytes::zeros(device).await? },
        })
    }

    fn encoder_input<D: Denoiser<B>>(shared: &mut InBucketShared<W, B, D>) -> &mut EncoderCoordinates<<W as AtomWindows>::Atoms> {
        shared.input.first()
    }

    async fn encode<D: Denoiser<B>>(
        device: &mut Device, w: &AtomWeights, own: &D::Weights, c: &InBucket<W, B, D>, layers: &[HbmScalar<usize>],
        sample: &mut InBucketSample<W, B>, shared: &mut InBucketShared<W, B, D>,
    ) -> Result<()> {
        let r = shared.input.second();
        let (encoder, _) = D::atom_transformers(w, own);
        let r_to_q = D::coordinate_weights(w, own);
        shared.layers.encode(device, encoder, r_to_q, &c.windows, layers, r, &mut sample.skip).await?;
        let atom_to_token = D::atom_to_token_weights(w, own);
        D::atom_to_token_rows::<W>(device, &sample.skip, atom_to_token, &mut shared.token_rows).await?;
        D::atoms_to_tokens::<W, B>(device, &shared.token_rows, &c.pool_index, &c.pool_weights, sample.tokens.first())
            .await
    }

    fn tokens(sample: &mut InBucketSample<W, B>) -> &Track<B> {
        sample.tokens.second()
    }

    async fn decode<D: Denoiser<B>>(
        device: &mut Device, w: &AtomWeights, own: &D::Weights, c: &InBucket<W, B, D>, layers: &[HbmScalar<usize>],
        a: Track<B>, sample: &mut InBucketSample<W, B>, shared: &mut InBucketShared<W, B, D>,
    ) -> Result<()> {
        let a = W::transformer_tokens(a);
        D::token_to_atom_rows::<W, B>(device, &a, D::a_to_q_weights(w, own), &mut shared.broadcast_rows).await?;
        W::tokens_to_atoms(device, &shared.broadcast_rows, &c.windows, &sample.skip, &mut shared.decoder_input)
            .await?;
        let update = shared.update.first();
        let (_, decoder) = D::atom_transformers(w, own);
        let head = D::position_head(w, own);
        let head_norm = &w.position_head.norm;
        shared.layers.decode(device, decoder, head_norm, head, &c.windows, layers, &shared.decoder_input, update).await
    }

    fn update<D: Denoiser<B>>(shared: &mut InBucketShared<W, B, D>) -> &PositionUpdate<<W as AtomWindows>::Atoms, D> {
        shared.update.second()
    }
}
