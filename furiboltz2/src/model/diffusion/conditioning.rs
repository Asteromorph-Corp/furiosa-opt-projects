//! Once-per-prediction conditioning that does not depend on the noise level: the pair conditioning, the token layers'
//! inputs ([`TokenConditioning`]) and each window set's atom queries, conditioning and biases ([`WindowConditioning`]).
use super::precision::AtomDenoiser;
use super::scratch::Relabel;
use super::shape::{
    LayerBias, upload, zeros, AtomInputs, AtomPairBias, AtomRows, AtomWindows, ConditionedPair, Hbm, KeyBlocks,
    KeyMask, KeyTable, LayerInputs, PairBias, PairInput, PairInputs, PairOutputs, PairTerms, PerAtom, Single,
    TokenBucket, Track, WindowTokens,
};
use super::tables;
use super::weights::{AtomConditioning, AtomTransformer, PairConditioner, plain};
use crate::kernel::ops_atom::{AtomWindows as AtomPlacement, FeatureRows, PairChannels, TermsAt};
use fb_k_atom::kernel::precision::AtomPrecision;
use fb_prim::nn::precision::Precision;
use crate::model::atom::{self, AtomFeatures, TokenFeatures};
use eyre::{Result, bail};
use furiosa_opt_std::prelude::*;

impl PairConditioner {
    /// Boltz-2's `PairwiseConditioning` of the trunk's pair `z` and the BF16 relative position encoding; `z` is rounded
    /// to BF16 between the two transitions.
    pub async fn condition<B: TokenBucket>(
        &self, device: &mut Device, z: PairInput<'_, f32, B>, relative: PairInput<'_, bf16, B>,
    ) -> Result<(ConditionedPair<B>, PairBias<B>)> {
        let [first, second] = &self.transitions;
        let x = B::pair_input(device, z, relative, &self.init_norm, &self.init).await?;
        let x = B::pair_transition(device, x, first).await?;
        let x = B::round_widen(device, &x).await?;
        let x = B::pair_transition(device, x, second).await?;
        let pair = B::round_to_bf16(device, &x).await?;
        let bias = B::pair_bias(device, &pair, &self.bias_norms, &self.bias_weights).await?;
        Ok((pair, bias))
    }
}

pub struct TokenConditioning<B: TokenBucket> {
    pub s_cat: Track<B>,
    pub mask: KeyMask<B>,
    pub layer_index: Vec<HbmScalar<usize>>,
    pub bias: LayerBias<B>,
}

impl<B: TokenBucket> TokenConditioning<B> {
    pub async fn new(
        device: &mut Device, s_trunk: &Single<B>, s_inputs: &Single<B>, tokens: usize, bias: PairBias<B>,
    ) -> Result<Self> {
        let s_cat = B::concat_single(device, s_trunk, s_inputs).await?;
        let mut mask = vec![0f32; <B::Key as AxisName>::SIZE];
        mask[..tokens].fill(1.0);
        let mask = upload(device, mask).await?;
        let mut layer_index = Vec::with_capacity(24);
        for l in 0..24 {
            layer_index.push(HbmScalar::from_host(l, &mut device.pdma).await?);
        }
        // The pair conditioning and the token layers name the bias heads' bytes with their own axes.
        let bias = unsafe { bias.relabel() };
        Ok(Self { s_cat, mask, layer_index, bias })
    }
}

pub struct TransformerConditioning<W: AtomWindows, D: AtomPrecision> {
    pub terms: TermsAt<W, D>,
    pub bias: AtomPairBias<W>,
}

pub struct WindowConditioning<W: AtomWindows, D: AtomPrecision> {
    pub queries: AtomRows<W>,
    pub encoder: TransformerConditioning<W, D>,
    pub decoder: TransformerConditioning<W, D>,
    pub keys: KeyTable<W>,
    pub key_blocks: KeyBlocks<W>,
    pub atom_token: PerAtom<i32, W>,
    pub atom_mask: PerAtom<f32, W>,
}

impl<W: AtomWindows, D: AtomDenoiser> WindowConditioning<W, D> {
    pub fn encoder_inputs(&self) -> LayerInputs<'_, W, D> {
        LayerInputs {
            terms: &self.encoder.terms,
            bias: &self.encoder.bias,
            keys: &self.keys,
            key_blocks: &self.key_blocks,
        }
    }

    pub fn decoder_inputs(&self) -> LayerInputs<'_, W, D> {
        LayerInputs {
            terms: &self.decoder.terms,
            bias: &self.decoder.bias,
            keys: &self.keys,
            key_blocks: &self.key_blocks,
        }
    }

    pub fn bytes() -> usize {
        2 * TermsAt::<W, D>::bytes() + 2 * AtomPairBias::<W>::bytes() + AtomRows::<W>::bytes()
    }

    /// Boltz-2's `AtomEncoder` in structure mode, then both atom transformers' terms and pair biases.
    pub async fn new<B: TokenBucket>(
        device: &mut Device, weights: &AtomConditioning<D>,
        (encoder, decoder): (&AtomTransformer<D>, &AtomTransformer<D>), atoms: &AtomFeatures, tokens: &TokenFeatures,
        z: ConditionedPair<B>, s_trunk: Single<B>,
    ) -> Result<(Self, ConditionedPair<B>, Single<B>)>
    where
        W: WindowTokens<B>,
    {
        // Tables between launches hold precision `D`'s element.
        let element_bytes = std::mem::size_of::<<D as Precision>::Stored>();
        let (windows, a_up) = (<W as AxisName>::SIZE, atoms.a_up);
        let token_count = <<W as WindowTokens<B>>::Tok as AxisName>::SIZE;
        let pair_slots = <<W as AtomPlacement>::PairChunks as M>::SIZE;
        let pair_row_bytes = <PairChannels as AxisName>::SIZE * element_bytes;
        let Some((pairs, pair_index)) = tables::token_pairs(tokens, a_up, windows, token_count, pair_slots, pair_row_bytes)
        else {
            bail!("touched token pairs exceed the pair table")
        };
        let packed = atom::pack(atoms, windows, element_bytes);
        let pairs = upload(device, pairs).await?;
        let (pair_table, z) = D::pair_table::<W, B>(device, z, &pairs, weights).await?;
        let features = D::weight::<FeatureRows<W>>(device, packed.feat, plain).await?;
        let (single_row, atom_mask) = tables::atom_tokens(tokens, windows, 128 * element_bytes);
        let (single_row, atom_mask) = (upload(device, single_row).await?, upload(device, atom_mask).await?);
        let (mut q, mut c) = (zeros(device).await?, zeros(device).await?);
        let mut single = zeros(device).await?;
        let s_trunk = D::single_table::<W, B>(device, s_trunk, weights, &mut single).await?;
        let inputs = AtomInputs { features: &features, atom_token: &single_row, atom_mask: &atom_mask };
        D::atom_conditioning::<W, B>(device, &inputs, &single, weights, &mut q, &mut c).await?;
        let keys = upload(device, atom::key_tab(atoms, windows)).await?;
        let positions = upload(device, packed.pos).await?;
        let query_geometry = upload(device, packed.query_geo).await?;
        let key_geometry = upload(device, packed.key_geo).await?;
        let geometry_index = upload(device, packed.index_geo).await?;
        let c_index = upload(device, packed.index_c).await?;
        let weight_index = upload(device, packed.index_w).await?;
        let pair_index = upload(device, pair_index).await?;
        let mut pair_terms = PairTerms::zeros(device).await?;
        D::pair_terms::<W>(device, &c, &positions, weights, &mut pair_terms).await?;
        let mut p = zeros(device).await?;
        let (mut encoder_bias, mut decoder_bias) = (zeros(device).await?, zeros(device).await?);
        let inputs = PairInputs {
            terms: &pair_terms,
            query_geometry: &query_geometry,
            key_geometry: &key_geometry,
            keys: &keys,
            geometry_index: &geometry_index,
            c_index: &c_index,
            weight_index: &weight_index,
            pair_table: &pair_table,
            pair_index: &pair_index,
            atom_mask: &atom_mask,
        };
        let outputs = PairOutputs { p: &mut p, encoder_bias: &mut encoder_bias, decoder_bias: &mut decoder_bias };
        D::pair_conditioning::<W>(device, &inputs, weights, outputs).await?;
        let mut encoder_terms = zeros(device).await?;
        D::layer_terms::<W>(device, &c, encoder, &mut encoder_terms).await?;
        let mut decoder_terms = zeros(device).await?;
        D::layer_terms::<W>(device, &c, decoder, &mut decoder_terms).await?;
        let queries = D::queries::<W>(device, q).await?;
        let key_blocks = upload(device, atom::index_hb_b16(windows, a_up)).await?;
        let (atom_token, _) = tables::atom_tokens(tokens, windows, 128 * 4);
        let conditioning = Self {
            queries,
            encoder: TransformerConditioning { terms: encoder_terms, bias: encoder_bias },
            decoder: TransformerConditioning { terms: decoder_terms, bias: decoder_bias },
            keys,
            key_blocks,
            atom_token: upload(device, atom_token).await?,
            atom_mask,
        };
        Ok((conditioning, z, s_trunk))
    }
}
