use super::super::precision::{DenoiserWeights, Faithful, Fast};
use super::super::weights::{PairTransition, PlanWeight, SingleConditioner, TokenLayer};
use super::{Chip, relabel};
use crate::kernel::ops_diffusion_conditioning::{self as pair, In, Layer, Pack};
use crate::kernel::ops_diffusion_step::{self as step, FaithfulSToA, FaithfulSingleConditioner, Vec768, W768};
use crate::kernel::ops_diffusion_step_layout::{Ach, Head};
use crate::ops_transition_layer::{self as pair_transition, n128::C as TransitionChannels};
use eyre::Result;
use fb_k_diffusion::transformer::{self, faithful::FaithfulLayer};
use fb_prim::shape::{Bucket, tokens128, tokens256, tokens512};
use furiosa_opt_std::prelude::*;
use std::convert::Infallible;

pub type Track<B> = step::Track<<B as TokenBucket>::Tok>;
pub type Single<B> = step::Single<<B as TokenBucket>::Tok>;
pub type SingleBase<B> = step::S0H<<B as TokenBucket>::Tok>;
/// One step's Fourier time rows `[bf16(c_noise), 1, 0, …]` for every token.
pub type TimeRows<B> = step::TimeRows<<B as TokenBucket>::Tok>;
pub type KeyMask<B> = KeyMaskOf<<B as TokenBucket>::Key>;
pub type KeyMaskOf<Key> = HbmTensor<f32, Chip, m![Key]>;
pub type PairOf<D, Tok, Key> = HbmTensor<D, Chip, m![Tok, Key, Ach]>;
pub type PairF32<B> = PairOf<f32, <B as TokenBucket>::Tok, <B as TokenBucket>::Key>;
pub type ConditionedPair<B> = PairOf<bf16, <B as TokenBucket>::Tok, <B as TokenBucket>::Key>;
pub type PairBiasOf<Tok, Key> = HbmTensor<bf16, Chip, m![Layer, Head, Tok % 32, Tok / 32, Key]>;
pub type PairBias<B> = PairBiasOf<<B as TokenBucket>::Tok, <B as TokenBucket>::Key>;
pub type PairInput<'a, D, B> = PairViewOf<'a, D, <B as TokenBucket>::Tok, <B as TokenBucket>::Key>;
pub type PairViewOf<'a, D, Tok, Key> = HbmTensorView<'a, D, Chip, m![Tok, Key, Ach]>;

pub type LayerBias<B> = transformer::BiasPack<<B as TokenBucket>::Tok, <B as TokenBucket>::Key>;

/// A token bucket: the token transformer's and the pair conditioning's kernels at one padded token count.
#[allow(async_fn_in_trait)]
pub trait TokenBucket: Bucket + Sized + 'static {
    type Tok: transformer::TokenBucket<Transition: PlanWeight>;
    type Key: AxisName;
    const BUCKET: &'static str;
    const SLOT: &'static str;
    const PACKING: &'static str;
    const UPLOADS: usize;
    /// Five samples' token rows in one state, for the five-sample layer; [`Infallible`] where the bucket has none.
    type FiveSamples;

    async fn concat_single(device: &mut Device, s_trunk: &Single<Self>, s_inputs: &Single<Self>)
    -> Result<Track<Self>>;
    /// Five samples' rows in one state; `None` where the bucket has no five-sample layer.
    async fn five_samples(device: &mut Device, tracks: &[Track<Self>]) -> Result<Option<Self::FiveSamples>>;
    async fn layer_five(
        device: &mut Device, samples: &Self::FiveSamples, single: &Track<Self>, bias: &LayerBias<Self>,
        index: &HbmScalar<usize>, mask: &KeyMask<Self>, layer: &TokenLayer<Self>,
    ) -> Result<Self::FiveSamples>;
    async fn split_five(device: &mut Device, samples: &Self::FiveSamples) -> Result<Vec<Track<Self>>>;
    async fn normalize_a(device: &mut Device, track: &Track<Self>, weights: &(Vec768, Vec768)) -> Result<Track<Self>>;

    async fn pair_input(
        device: &mut Device, pair: PairInput<'_, f32, Self>, relative: PairInput<'_, bf16, Self>,
        norm: &HbmTensor<f32, Chip, m![Pack, In]>, weights: &HbmTensor<bf16, Chip, m![Ach, In]>,
    ) -> Result<PairF32<Self>>;
    async fn pair_transition(
        device: &mut Device, pair: PairF32<Self>, weights: &PairTransition,
    ) -> Result<PairF32<Self>>;
    /// `f32(bf16(z))`, between the two transitions.
    async fn round_widen(device: &mut Device, pair: &PairF32<Self>) -> Result<PairF32<Self>>;
    async fn round_to_bf16(device: &mut Device, pair: &PairF32<Self>) -> Result<ConditionedPair<Self>>;
    async fn pair_bias(
        device: &mut Device, pair: &ConditionedPair<Self>, norms: &HbmTensor<f32, Chip, m![Layer, Pack, Ach]>,
        weights: &HbmTensor<bf16, Chip, m![Layer, Head, Ach]>,
    ) -> Result<PairBias<Self>>;
}

/// A token bucket's single conditioning, `s_to_a` and token layer launches at precision `D`: [`Fast`]'s BF16 kernels or
/// [`Faithful`]'s FP32 ones from two BF16 halves. The weights are `D`'s own ([`DenoiserWeights`]).
#[allow(async_fn_in_trait)]
pub trait TokenKernels<D: DenoiserWeights<Self>>: TokenBucket {
    async fn embed_single(
        device: &mut Device, s_cat: &Track<Self>, weights: &D::SingleConditioner,
    ) -> Result<D::SingleBase>;
    async fn single_conditioning(
        device: &mut Device, s0: &D::SingleBase, time: &D::StepTime, weights: &D::SingleConditioner,
    ) -> Result<Track<Self>>;
    async fn add_s_to_a(
        device: &mut Device, track: &Track<Self>, single: &Track<Self>, weights: &D::SToA,
    ) -> Result<Track<Self>>;
    async fn layer(
        device: &mut Device, track: &Track<Self>, single: &Track<Self>, bias: &LayerBias<Self>,
        index: &HbmScalar<usize>, mask: &KeyMask<Self>, layer: &D::Layer,
    ) -> Result<Track<Self>>;
}

impl TokenBucket for tokens128::Tokens {
    type Tok = step::n128::Tok;
    type Key = step::n128::Key;
    const BUCKET: &'static str = "n128";
    const SLOT: &'static str = "denoiser/v2/n128";
    const PACKING: &'static str = "denoiser-v2/tok128/C-fast-attn,D-or-C-CT,E-atom-vamp,bf16-linear-bias";
    const UPLOADS: usize = 24 * 15 + 30 + 2 * 60;
    type FiveSamples = transformer::n128::FiveSamples;

    async fn concat_single(
        device: &mut Device, s_trunk: &Single<Self>, s_inputs: &Single<Self>,
    ) -> Result<Track<Self>> {
        Ok(launch(step::n128::concat_single, (device, s_trunk, s_inputs)).await?)
    }
    async fn five_samples(device: &mut Device, tracks: &[Track<Self>]) -> Result<Option<Self::FiveSamples>> {
        let [a0, a1, a2, a3, a4] = tracks else {
            return Ok(None);
        };
        Ok(Some(launch(transformer::n128::pack_five_samples, (device, a0, a1, a2, a3, a4)).await?))
    }
    async fn layer_five(
        device: &mut Device, samples: &Self::FiveSamples, single: &Track<Self>, bias: &LayerBias<Self>,
        index: &HbmScalar<usize>, mask: &KeyMask<Self>, layer: &TokenLayer<Self>,
    ) -> Result<Self::FiveSamples> {
        Ok(launch(
            transformer::n128::five_sample_layer,
            (device, samples, single, bias, index, mask, &layer.weights, &layer.conditioning),
        )
        .await?)
    }
    async fn split_five(device: &mut Device, samples: &Self::FiveSamples) -> Result<Vec<Track<Self>>> {
        let (a0, a1, a2, a3, a4) = launch(transformer::n128::unpack_five_samples, (device, samples)).await?;
        Ok(vec![a0, a1, a2, a3, a4])
    }
    async fn normalize_a(device: &mut Device, track: &Track<Self>, weights: &(Vec768, Vec768)) -> Result<Track<Self>> {
        Ok(launch(step::n128::normalize_a, (device, track, weights)).await?)
    }
    async fn pair_input(
        device: &mut Device, pair: PairInput<'_, f32, Self>, relative: PairInput<'_, bf16, Self>,
        norm: &HbmTensor<f32, Chip, m![Pack, In]>, weights: &HbmTensor<bf16, Chip, m![Ach, In]>,
    ) -> Result<PairF32<Self>> {
        let (pair, relative) = unsafe { (pair.reshape(), relative.reshape()) };
        Ok(launch(pair::n128::initialize_bf16_relative, (device, pair, relative, norm, weights)).await?)
    }
    async fn pair_transition(
        device: &mut Device, pair: PairF32<Self>, weights: &PairTransition,
    ) -> Result<PairF32<Self>> {
        let rows: TransitionRows<pair_transition::n128::Rows> = unsafe { relabel(pair) };
        let updated = launch(
            pair_transition::n128::forward_cached_amp,
            (device, &rows, &weights.norm, &weights.fc1, &weights.fc2, &weights.fc3),
        )
        .await?;
        Ok(unsafe { relabel(updated) })
    }
    async fn round_widen(device: &mut Device, pair: &PairF32<Self>) -> Result<PairF32<Self>> {
        Ok(launch(pair::n128::round_widen, (device, pair)).await?)
    }
    async fn round_to_bf16(device: &mut Device, pair: &PairF32<Self>) -> Result<ConditionedPair<Self>> {
        Ok(launch(pair::n128::round_to_bf16, (device, pair)).await?)
    }
    async fn pair_bias(
        device: &mut Device, pair: &ConditionedPair<Self>, norms: &HbmTensor<f32, Chip, m![Layer, Pack, Ach]>,
        weights: &HbmTensor<bf16, Chip, m![Layer, Head, Ach]>,
    ) -> Result<PairBias<Self>> {
        Ok(launch(pair::n128::token_bias, (device, pair, norms, weights)).await?)
    }
}

impl TokenBucket for tokens256::Tokens {
    type Tok = step::n256::Tok;
    type Key = step::n256::Key;
    const BUCKET: &'static str = "n256";
    const SLOT: &'static str = "denoiser/v2/n256";
    const PACKING: &'static str = "denoiser-v2/tok256/C-fast-attn,D-or-C-CT,E-atom-vamp,bf16-linear-bias";
    const UPLOADS: usize = 24 * 15 + 30 + 60;
    type FiveSamples = transformer::n256::FiveSamples;

    async fn concat_single(
        device: &mut Device, s_trunk: &Single<Self>, s_inputs: &Single<Self>,
    ) -> Result<Track<Self>> {
        Ok(launch(step::n256::concat_single, (device, s_trunk, s_inputs)).await?)
    }
    async fn five_samples(device: &mut Device, tracks: &[Track<Self>]) -> Result<Option<Self::FiveSamples>> {
        let [a0, a1, a2, a3, a4] = tracks else {
            return Ok(None);
        };
        Ok(Some(launch(transformer::n256::pack_five_samples, (device, a0, a1, a2, a3, a4)).await?))
    }
    async fn layer_five(
        device: &mut Device, samples: &Self::FiveSamples, single: &Track<Self>, bias: &LayerBias<Self>,
        index: &HbmScalar<usize>, mask: &KeyMask<Self>, layer: &TokenLayer<Self>,
    ) -> Result<Self::FiveSamples> {
        Ok(launch(
            transformer::n256::five_sample_layer,
            (device, samples, single, bias, index, mask, &layer.weights, &layer.conditioning),
        )
        .await?)
    }
    async fn split_five(device: &mut Device, samples: &Self::FiveSamples) -> Result<Vec<Track<Self>>> {
        let (a0, a1, a2, a3, a4) = launch(transformer::n256::unpack_five_samples, (device, samples)).await?;
        Ok(vec![a0, a1, a2, a3, a4])
    }
    async fn normalize_a(device: &mut Device, track: &Track<Self>, weights: &(Vec768, Vec768)) -> Result<Track<Self>> {
        Ok(launch(step::n256::normalize_a, (device, track, weights)).await?)
    }
    async fn pair_input(
        device: &mut Device, pair: PairInput<'_, f32, Self>, relative: PairInput<'_, bf16, Self>,
        norm: &HbmTensor<f32, Chip, m![Pack, In]>, weights: &HbmTensor<bf16, Chip, m![Ach, In]>,
    ) -> Result<PairF32<Self>> {
        let (pair, relative) = unsafe { (pair.reshape(), relative.reshape()) };
        Ok(launch(pair::n256::initialize_bf16_relative, (device, pair, relative, norm, weights)).await?)
    }
    async fn pair_transition(
        device: &mut Device, pair: PairF32<Self>, weights: &PairTransition,
    ) -> Result<PairF32<Self>> {
        let rows: TransitionRows<pair_transition::n256::Rows> = unsafe { relabel(pair) };
        let updated = launch(
            pair_transition::n256::forward_cached_amp,
            (device, &rows, &weights.norm, &weights.fc1, &weights.fc2, &weights.fc3),
        )
        .await?;
        Ok(unsafe { relabel(updated) })
    }
    async fn round_widen(device: &mut Device, pair: &PairF32<Self>) -> Result<PairF32<Self>> {
        Ok(launch(pair::n256::round_widen, (device, pair)).await?)
    }
    async fn round_to_bf16(device: &mut Device, pair: &PairF32<Self>) -> Result<ConditionedPair<Self>> {
        Ok(launch(pair::n256::round_to_bf16, (device, pair)).await?)
    }
    async fn pair_bias(
        device: &mut Device, pair: &ConditionedPair<Self>, norms: &HbmTensor<f32, Chip, m![Layer, Pack, Ach]>,
        weights: &HbmTensor<bf16, Chip, m![Layer, Head, Ach]>,
    ) -> Result<PairBias<Self>> {
        Ok(launch(pair::n256::token_bias, (device, pair, norms, weights)).await?)
    }
}

impl TokenBucket for tokens512::Tokens {
    type Tok = step::n512::Tok;
    type Key = step::n512::Key;
    const BUCKET: &'static str = "n512";
    const SLOT: &'static str = "denoiser/v2/n512";
    const PACKING: &'static str = "denoiser-v2/tok512/C-fast-attn,D-or-C-CT,E-atom-vamp,bf16-linear-bias";
    const UPLOADS: usize = 24 * 15 + 30 + 2 * 60 + 7;
    type FiveSamples = Infallible;

    async fn concat_single(
        device: &mut Device, s_trunk: &Single<Self>, s_inputs: &Single<Self>,
    ) -> Result<Track<Self>> {
        Ok(launch(step::n512::concat_single, (device, s_trunk, s_inputs)).await?)
    }
    async fn five_samples(_: &mut Device, _: &[Track<Self>]) -> Result<Option<Infallible>> {
        Ok(None)
    }
    async fn layer_five(
        _: &mut Device, samples: &Infallible, _: &Track<Self>, _: &LayerBias<Self>, _: &HbmScalar<usize>,
        _: &KeyMask<Self>, _: &TokenLayer<Self>,
    ) -> Result<Infallible> {
        match *samples {}
    }
    async fn split_five(_: &mut Device, samples: &Infallible) -> Result<Vec<Track<Self>>> {
        match *samples {}
    }
    async fn normalize_a(device: &mut Device, track: &Track<Self>, weights: &(Vec768, Vec768)) -> Result<Track<Self>> {
        Ok(launch(step::n512::normalize_a, (device, track, weights)).await?)
    }
    async fn pair_input(
        device: &mut Device, pair: PairInput<'_, f32, Self>, relative: PairInput<'_, bf16, Self>,
        norm: &HbmTensor<f32, Chip, m![Pack, In]>, weights: &HbmTensor<bf16, Chip, m![Ach, In]>,
    ) -> Result<PairF32<Self>> {
        let (pair, relative) = unsafe { (pair.reshape(), relative.reshape()) };
        Ok(launch(pair::n512::initialize_bf16_relative, (device, pair, relative, norm, weights)).await?)
    }
    async fn pair_transition(
        device: &mut Device, pair: PairF32<Self>, weights: &PairTransition,
    ) -> Result<PairF32<Self>> {
        let rows: TransitionRows<pair_transition::n512::Rows> = unsafe { relabel(pair) };
        let updated = launch(
            pair_transition::n512::forward_cached_amp,
            (device, &rows, &weights.norm, &weights.fc1, &weights.fc2, &weights.fc3),
        )
        .await?;
        Ok(unsafe { relabel(updated) })
    }
    async fn round_widen(device: &mut Device, pair: &PairF32<Self>) -> Result<PairF32<Self>> {
        Ok(launch(pair::n512::round_widen, (device, pair)).await?)
    }
    async fn round_to_bf16(device: &mut Device, pair: &PairF32<Self>) -> Result<ConditionedPair<Self>> {
        Ok(launch(pair::n512::round_to_bf16, (device, pair)).await?)
    }
    async fn pair_bias(
        device: &mut Device, pair: &ConditionedPair<Self>, norms: &HbmTensor<f32, Chip, m![Layer, Pack, Ach]>,
        weights: &HbmTensor<bf16, Chip, m![Layer, Head, Ach]>,
    ) -> Result<PairBias<Self>> {
        Ok(launch(pair::n512::token_bias, (device, pair, norms, weights)).await?)
    }
}

impl TokenKernels<Fast> for tokens128::Tokens {
    async fn embed_single(
        device: &mut Device, s_cat: &Track<Self>, weights: &SingleConditioner,
    ) -> Result<SingleBase<Self>> {
        Ok(launch(step::n128::embed_single, (device, s_cat, &weights.0)).await?)
    }
    async fn single_conditioning(
        device: &mut Device, s0: &SingleBase<Self>, time: &TimeRows<Self>, weights: &SingleConditioner,
    ) -> Result<Track<Self>> {
        Ok(launch(step::n128::single_conditioning, (device, s0, time, &weights.0)).await?)
    }
    async fn add_s_to_a(
        device: &mut Device, track: &Track<Self>, single: &Track<Self>, weights: &(Vec768, Vec768, W768),
    ) -> Result<Track<Self>> {
        Ok(launch(step::n128::add_s_to_a, (device, track, single, weights)).await?)
    }
    async fn layer(
        device: &mut Device, track: &Track<Self>, single: &Track<Self>, bias: &LayerBias<Self>,
        index: &HbmScalar<usize>, mask: &KeyMask<Self>, layer: &TokenLayer<Self>,
    ) -> Result<Track<Self>> {
        Ok(launch(
            transformer::n128::layer,
            (device, track, single, bias, index, mask, &layer.weights, &layer.conditioning),
        )
        .await?)
    }
}

impl TokenKernels<Faithful> for tokens128::Tokens {
    async fn embed_single(
        device: &mut Device, s_cat: &Track<Self>, weights: &FaithfulSingleConditioner,
    ) -> Result<Track<Self>> {
        Ok(launch(step::n128::faithful_embed_single, (device, s_cat, weights)).await?)
    }
    async fn single_conditioning(
        device: &mut Device, s0: &Track<Self>, fourier: &Vec768, weights: &FaithfulSingleConditioner,
    ) -> Result<Track<Self>> {
        Ok(launch(step::n128::faithful_single_conditioning, (device, s0, fourier, weights)).await?)
    }
    async fn add_s_to_a(
        device: &mut Device, track: &Track<Self>, single: &Track<Self>, weights: &FaithfulSToA,
    ) -> Result<Track<Self>> {
        Ok(launch(step::n128::faithful_add_s_to_a, (device, track, single, weights)).await?)
    }
    async fn layer(
        device: &mut Device, track: &Track<Self>, single: &Track<Self>, bias: &LayerBias<Self>,
        index: &HbmScalar<usize>, mask: &KeyMask<Self>, layer: &FaithfulLayer,
    ) -> Result<Track<Self>> {
        Ok(launch(transformer::n128::faithful_layer, (device, track, single, bias, index, mask, layer)).await?)
    }
}

impl TokenKernels<Fast> for tokens256::Tokens {
    async fn embed_single(
        device: &mut Device, s_cat: &Track<Self>, weights: &SingleConditioner,
    ) -> Result<SingleBase<Self>> {
        Ok(launch(step::n256::embed_single, (device, s_cat, &weights.0)).await?)
    }
    async fn single_conditioning(
        device: &mut Device, s0: &SingleBase<Self>, time: &TimeRows<Self>, weights: &SingleConditioner,
    ) -> Result<Track<Self>> {
        Ok(launch(step::n256::single_conditioning, (device, s0, time, &weights.0)).await?)
    }
    async fn add_s_to_a(
        device: &mut Device, track: &Track<Self>, single: &Track<Self>, weights: &(Vec768, Vec768, W768),
    ) -> Result<Track<Self>> {
        Ok(launch(step::n256::add_s_to_a, (device, track, single, weights)).await?)
    }
    async fn layer(
        device: &mut Device, track: &Track<Self>, single: &Track<Self>, bias: &LayerBias<Self>,
        index: &HbmScalar<usize>, mask: &KeyMask<Self>, layer: &TokenLayer<Self>,
    ) -> Result<Track<Self>> {
        Ok(launch(
            transformer::n256::layer,
            (device, track, single, bias, index, mask, &layer.weights, &layer.conditioning),
        )
        .await?)
    }
}

impl TokenKernels<Faithful> for tokens256::Tokens {
    async fn embed_single(
        device: &mut Device, s_cat: &Track<Self>, weights: &FaithfulSingleConditioner,
    ) -> Result<Track<Self>> {
        Ok(launch(step::n256::faithful_embed_single, (device, s_cat, weights)).await?)
    }
    async fn single_conditioning(
        device: &mut Device, s0: &Track<Self>, fourier: &Vec768, weights: &FaithfulSingleConditioner,
    ) -> Result<Track<Self>> {
        Ok(launch(step::n256::faithful_single_conditioning, (device, s0, fourier, weights)).await?)
    }
    async fn add_s_to_a(
        device: &mut Device, track: &Track<Self>, single: &Track<Self>, weights: &FaithfulSToA,
    ) -> Result<Track<Self>> {
        Ok(launch(step::n256::faithful_add_s_to_a, (device, track, single, weights)).await?)
    }
    async fn layer(
        device: &mut Device, track: &Track<Self>, single: &Track<Self>, bias: &LayerBias<Self>,
        index: &HbmScalar<usize>, mask: &KeyMask<Self>, layer: &FaithfulLayer,
    ) -> Result<Track<Self>> {
        Ok(launch(transformer::n256::faithful_layer, (device, track, single, bias, index, mask, layer)).await?)
    }
}

impl TokenKernels<Fast> for tokens512::Tokens {
    async fn embed_single(
        device: &mut Device, s_cat: &Track<Self>, weights: &SingleConditioner,
    ) -> Result<SingleBase<Self>> {
        Ok(launch(step::n512::embed_single, (device, s_cat, &weights.0)).await?)
    }
    async fn single_conditioning(
        device: &mut Device, s0: &SingleBase<Self>, time: &TimeRows<Self>, weights: &SingleConditioner,
    ) -> Result<Track<Self>> {
        Ok(launch(step::n512::single_conditioning, (device, s0, time, &weights.0)).await?)
    }
    async fn add_s_to_a(
        device: &mut Device, track: &Track<Self>, single: &Track<Self>, weights: &(Vec768, Vec768, W768),
    ) -> Result<Track<Self>> {
        Ok(launch(step::n512::add_s_to_a, (device, track, single, weights)).await?)
    }
    async fn layer(
        device: &mut Device, track: &Track<Self>, single: &Track<Self>, bias: &LayerBias<Self>,
        index: &HbmScalar<usize>, mask: &KeyMask<Self>, layer: &TokenLayer<Self>,
    ) -> Result<Track<Self>> {
        Ok(launch(
            transformer::n512::layer,
            (device, track, single, bias, index, mask, &layer.weights, &layer.conditioning),
        )
        .await?)
    }
}

impl TokenKernels<Faithful> for tokens512::Tokens {
    async fn embed_single(
        device: &mut Device, s_cat: &Track<Self>, weights: &FaithfulSingleConditioner,
    ) -> Result<Track<Self>> {
        Ok(launch(step::n512::faithful_embed_single, (device, s_cat, weights)).await?)
    }
    async fn single_conditioning(
        device: &mut Device, s0: &Track<Self>, fourier: &Vec768, weights: &FaithfulSingleConditioner,
    ) -> Result<Track<Self>> {
        Ok(launch(step::n512::faithful_single_conditioning, (device, s0, fourier, weights)).await?)
    }
    async fn add_s_to_a(
        device: &mut Device, track: &Track<Self>, single: &Track<Self>, weights: &FaithfulSToA,
    ) -> Result<Track<Self>> {
        Ok(launch(step::n512::faithful_add_s_to_a, (device, track, single, weights)).await?)
    }
    async fn layer(
        device: &mut Device, track: &Track<Self>, single: &Track<Self>, bias: &LayerBias<Self>,
        index: &HbmScalar<usize>, mask: &KeyMask<Self>, layer: &FaithfulLayer,
    ) -> Result<Track<Self>> {
        Ok(launch(transformer::n512::faithful_layer, (device, track, single, bias, index, mask, layer)).await?)
    }
}

pub type TransitionRows<Rows> = HbmTensor<f32, Chip, m![Rows, TransitionChannels]>;
