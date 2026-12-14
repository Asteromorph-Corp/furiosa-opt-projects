use super::super::conditioning::WindowConditioning;
use super::super::precision::AtomDenoiser;
use super::{AtomRows, AtomWindows, Chip, PerAtom, TokenBucket, Track, Windows8, Windows128, relabel};
use crate::kernel::ops_atom::{
    BridgeChannels, BridgeTokens, ConditioningTokens, FeatureRows, SingleChannels, TokenAtoms as TokenAtomSlots,
    TokenPlacement, WeightAt, w8, w128,
};
use fb_prim::nn::precision::{Faithful, Fast, Precision};
use eyre::Result;
use fb_k_diffusion::kernel::ops_diffusion_attention::window::Channels;
use fb_prim::shape::{tokens128, tokens256, tokens512};
use furiosa_opt_std::prelude::*;

pub type AtomTokens<W, B> = TokenRows<<W as WindowTokens<B>>::Tok, BridgeChannels>;
pub type TokenRows<Tok, X> = HbmTensor<f32, Chip, m![Tok, X]>;
/// The decoder's `a_to_q_trans` rows `[Tok, 128]`, FP32: the table each atom's row is gathered from.
pub type TokenToAtomRows<W, B> = TokenRows<<W as WindowTokens<B>>::Tok, Channels>;
pub type AtomSingle<W, B> = TokenRows<<W as WindowTokens<B>>::Tok, SingleChannels>;
pub type AtomPair<W, B> = AtomPairOf<<W as WindowTokens<B>>::Tok>;
pub type AtomPairOf<Tok> = HbmTensor<bf16, Chip, m![Tok, { <Tok as TokenPlacement>::Partners }, Channels]>;
pub type SingleTable<W, B, D> = SingleTableOf<<W as WindowTokens<B>>::Tok, D>;
pub type SingleTableOf<Tok, D> = HbmTensor<<D as Precision>::Stored, Chip, m![Tok, Channels]>;
pub type TokenAtoms<D, W, B> = TokenAtomsOf<D, <W as WindowTokens<B>>::Tok>;
pub type TokenAtomsOf<D, Tok> = HbmTensor<D, Chip, m![Tok, TokenAtomSlots]>;

pub struct AtomInputs<'a, W: AtomWindows, D: AtomDenoiser> {
    pub features: &'a WeightAt<FeatureRows<W>, D>,
    pub atom_token: &'a PerAtom<i32, W>,
    pub atom_mask: &'a PerAtom<f32, W>,
}

/// The kernels between a window count and a token bucket.
#[allow(async_fn_in_trait)]
pub trait WindowTokens<B: TokenBucket>: AtomWindows {
    type Tok: AxisName
        + BridgeTokens<Fast, Windows = Self>
        + BridgeTokens<Faithful, Windows = Self>
        + ConditioningTokens<Fast, Windows = Self>
        + ConditioningTokens<Faithful, Windows = Self>;

    /// The token transformer's output rows as these kernels name them: the same bytes.
    fn transformer_tokens(track: Track<B>) -> AtomTokens<Self, B> {
        unsafe { relabel(track) }
    }
    async fn tokens_to_atoms<D: AtomDenoiser>(
        device: &mut Device, rows: &TokenToAtomRows<Self, B>, cond: &WindowConditioning<Self, D>, skip: &AtomRows<Self>,
        queries: &mut AtomRows<Self>,
    ) -> Result<()>;
}

impl WindowTokens<tokens128::Tokens> for Windows8 {
    type Tok = w8::n128::Tok;

    async fn tokens_to_atoms<D: AtomDenoiser>(
        device: &mut Device, rows: &TokenToAtomRows<Self, tokens128::Tokens>, cond: &WindowConditioning<Self, D>,
        skip: &AtomRows<Self>, queries: &mut AtomRows<Self>,
    ) -> Result<()> {
        Ok(launch(w8::n128::tokens_to_atoms, (device, rows, &cond.atom_token, &cond.atom_mask, skip, queries)).await?)
    }
}

impl WindowTokens<tokens128::Tokens> for Windows128 {
    type Tok = w128::n128::Tok;

    async fn tokens_to_atoms<D: AtomDenoiser>(
        device: &mut Device, rows: &TokenToAtomRows<Self, tokens128::Tokens>, cond: &WindowConditioning<Self, D>,
        skip: &AtomRows<Self>, queries: &mut AtomRows<Self>,
    ) -> Result<()> {
        Ok(launch(w128::n128::tokens_to_atoms, (device, rows, &cond.atom_token, &cond.atom_mask, skip, queries))
            .await?)
    }
}

impl WindowTokens<tokens256::Tokens> for Windows128 {
    type Tok = w128::n256::Tok;

    async fn tokens_to_atoms<D: AtomDenoiser>(
        device: &mut Device, rows: &TokenToAtomRows<Self, tokens256::Tokens>, cond: &WindowConditioning<Self, D>,
        skip: &AtomRows<Self>, queries: &mut AtomRows<Self>,
    ) -> Result<()> {
        Ok(launch(w128::n256::tokens_to_atoms, (device, rows, &cond.atom_token, &cond.atom_mask, skip, queries))
            .await?)
    }
}

impl WindowTokens<tokens512::Tokens> for Windows128 {
    type Tok = w128::n512::Tok;

    async fn tokens_to_atoms<D: AtomDenoiser>(
        device: &mut Device, rows: &TokenToAtomRows<Self, tokens512::Tokens>, cond: &WindowConditioning<Self, D>,
        skip: &AtomRows<Self>, queries: &mut AtomRows<Self>,
    ) -> Result<()> {
        Ok(launch(w128::n512::tokens_to_atoms, (device, rows, &cond.atom_token, &cond.atom_mask, skip, queries))
            .await?)
    }
}
