//! Boltz-2's `DiffusionTransformerLayer` (`boltz/model/modules/transformersv2.py`), the 24 layers of the token
//! transformer, with no post-LN: `b = AdaLN(a, s)`, `b = AttentionPairBias(b, bias_l, mask)`, `a = a + sigmoid(W_o · s
//! + b_o) ⊙ b`, `a = a + ConditionedTransition(a, s)`. Under CPU autocast the gate and the attention output are BF16,
//! their product rounds to BF16, and both residual adds are FP32. The layer index is an `HbmScalar` that selects the
//! pair bias from the 24-layer pack, so one kernel serves every layer.
use crate::kernel::ops_diffusion_step::{
    W768, Track, Vec768, adaln_apply, bias_sigmoid_b, row_stats, to_bf16, widen, zip_shards,
};
use crate::kernel::ops_diffusion_step_layout::{
    self, BiasTile, Ch, Chip, Grp, Head, Hid, KeyMask, TokRep, TokShard,
};
use core::marker::PhantomData;
use fb_prim::nn::Module;
use fb_prim::nn::ops::Multiply;
use fb_prim::nn::ops::gate::{Block, Interleaved};
use fb_prim::nn::precision::{Faithful, Fast, Precision};
use furiosa_opt_std::prelude::*;
use projection::{Outputs, RingCluster, RingSlice};
use transition::TransitionPlan;

pub mod attention;
pub mod faithful;
pub mod projection;
pub mod samples;
pub mod tiled256;
pub mod transition;

axes![Layers = 24, Operands = 2];

pub trait TokenBucket: AxisName {
    type Lanes: M;
    type Groups: M + Count;
    type Transition: TransitionPlan;
}

pub trait Rows {
    type Tokens: TokenBucket;
    type Stored: M;
    type Streamed: M;
    type Ring: M;
}

pub struct OneSample<Tok>(PhantomData<Tok>);

impl<Tok: TokenBucket> Rows for OneSample<Tok> {
    type Tokens = Tok;
    type Stored = m![Tok / 32];
    type Streamed = Tok::Groups;
    type Ring = m![Tok % 32];
}

pub type Lanes<R> = <<R as Rows>::Tokens as TokenBucket>::Lanes;
pub type Groups<R> = <<R as Rows>::Tokens as TokenBucket>::Groups;
pub type Stored<R> = <R as Rows>::Stored;
pub type Streamed<R> = <R as Rows>::Streamed;
pub type Ring<R> = <R as Rows>::Ring;

pub type Shard<R, T> = DmTensor<T, Chip, m![Ch / 384], m![Ch / 48 % 8, { Ring<R> }], m![{ Stored<R> }, Ch % 48]>;
pub type Hidden<R, T> = DmTensor<T, Chip, m![Hid / 768], m![Hid / 96 % 8, { Ring<R> }], m![{ Stored<R> }, Hid % 96]>;

/// The 24 layers' pair-bias heads (`ops_diffusion_conditioning::token_bias`) in BF16, each layer in [`BiasTile`] order.
pub type BiasPack<Tok, Key> = HbmTensor<bf16, Chip, m![Layers, Head, Tok % 32, Tok / 32, Key]>;
pub type Mask<Key> = HbmTensor<f32, Chip, m![Key]>;

#[derive(DeviceSend)]
pub struct LinearWeights<Weight> {
    pub weight: Weight,
    pub bias: Vec768,
}

#[derive(DeviceSend)]
pub struct AdaLnWeights<Weight> {
    pub s_norm: Vec768,
    pub s_scale: LinearWeights<Weight>,
    pub s_bias: Weight,
}

#[derive(DeviceSend)]
pub struct AttentionWeights {
    pub proj_qkvg: HbmTensor<bf16, Chip, attention::ProjectionShape>,
    pub proj_q_bias: HbmTensor<bf16, Chip, projection::BiasShape>,
    pub proj_o: HbmTensor<bf16, Chip, projection::GatheredWeightShape>,
}

#[derive(DeviceSend)]
pub struct TransitionWeights<Weight> {
    pub adaln: AdaLnWeights<Weight>,
    pub swish_gate_values: HbmTensor<bf16, Chip, transition::UpShape>,
    pub swish_gate_gates: HbmTensor<bf16, Chip, transition::UpShape>,
    pub a_to_b: HbmTensor<bf16, Chip, transition::UpShape>,
    pub b_to_a: HbmTensor<bf16, Chip, transition::DownShape>,
    pub output_projection: LinearWeights<Weight>,
}

#[derive(DeviceSend)]
pub struct LayerWeights<Weight> {
    pub adaln: AdaLnWeights<W768>,
    pub pair_bias_attn: AttentionWeights,
    pub output_projection_linear: LinearWeights<W768>,
    pub transition: TransitionWeights<Weight>,
}

pub type Layer<Tok> = LayerWeights<<<Tok as TokenBucket>::Transition as TransitionPlan>::Weight>;

#[derive(DeviceSend)]
pub struct ConditioningWeights {
    pub adaln: AdaLnWeights<projection::Weight>,
    pub output_projection_linear: LinearWeights<projection::Weight>,
    pub transition_adaln: AdaLnWeights<projection::Weight>,
    pub transition_output_projection: LinearWeights<projection::Weight>,
}

pub struct Terms<Tok: TokenBucket> {
    pub(super) attention_scale: TokShard<Tok, bf16>,
    pub(super) attention_shift: TokShard<Tok, bf16>,
    pub(super) attention_gate: TokShard<Tok, bf16>,
    pub(super) transition_scale: TokShard<Tok, bf16>,
    pub(super) transition_shift: TokShard<Tok, bf16>,
    pub(super) transition_gate: TokShard<Tok, bf16>,
}

impl<Tok: TokenBucket> Terms<Tok> {
    pub(super) fn new(device: &mut Device, s: &Track<Tok>, weights: &ConditioningWeights) -> Self {
        let s: TokRep<Tok, f32> = s.to_dm(&mut device.tdma);
        let (attention_scale, attention_shift) = adaln_terms(device, &s, &weights.adaln);
        let (transition_scale, transition_shift) = adaln_terms(device, &s, &weights.transition_adaln);
        let rows = to_bf16(device, &s);
        let cache = projection::cache_rows::<OneSample<Tok>, _>(device, rows);
        let attention_gate = output_gate(device, &cache, &weights.output_projection_linear);
        let transition_gate = output_gate(device, &cache, &weights.transition_output_projection);
        Self { attention_scale, attention_shift, attention_gate, transition_scale, transition_shift, transition_gate }
    }
}

fn adaln_terms<Tok: TokenBucket>(
    device: &mut Device,
    s: &TokRep<Tok, f32>,
    weights: &AdaLnWeights<projection::Weight>,
) -> (TokShard<Tok, bf16>, TokShard<Tok, bf16>) {
    let normalized = normalize_scaled(device, s, &weights.s_norm);
    let cache = projection::cache_rows::<OneSample<Tok>, _>(device, normalized);
    let scale = projection::contract::<OneSample<Tok>, projection::Outputs, Ch>(device, &cache, weights.s_scale.weight.view());
    let scale = projection::to_shard_fp32::<OneSample<Tok>>(device, &scale);
    let scale = bias_sigmoid_b(device, &scale, &weights.s_scale.bias);
    (scale, projection::project::<OneSample<Tok>>(device, &cache, weights.s_bias.view()))
}

fn output_gate<Tok: TokenBucket>(
    device: &mut Device,
    cache: &projection::RowCache<OneSample<Tok>, Ch>,
    weights: &LinearWeights<projection::Weight>,
) -> TokShard<Tok, bf16> {
    let sums = projection::contract::<OneSample<Tok>, projection::Outputs, Ch>(device, cache, weights.weight.view());
    let sums = projection::to_shard_fp32::<OneSample<Tok>>(device, &sums);
    bias_sigmoid_b(device, &sums, &weights.bias)
}

type ScaleCopy<Tok> = DmTensor<f32, Chip, m![Grp / 8], m![Grp % 8, Tok % 32], m![Ch % 24 / 8, Ch / 24, Ch % 8]>;

fn scale_copy<Tok: TokenBucket>(device: &mut Device, gamma: &Vec768) -> ScaleCopy<Tok> {
    let source: DmTensor<f32, Chip, m![Grp / 8], m![Grp % 8, Ch / 24], m![Ch % 24]> = gamma.to_dm(&mut device.tdma);
    device
        .main
        .begin(source.view())
        .fetch::<m![Ch % 24 / 8], m![Ch % 8]>()
        .switch::<m![Grp % 8, Tok % 32], m![Ch % 24 / 8, Ch / 24]>(SwitchConfig::Broadcast1 { slice1: 32, slice0: 1 })
        .collect::<m![Ch % 24 / 8, Ch / 24], m![Ch % 8]>()
        .commit_trim::<m![Ch % 8]>()
        .commit()
}

fn normalize_scaled<Tok: TokenBucket>(device: &mut Device, s: &TokRep<Tok, f32>, gamma: &Vec768) -> TokRep<Tok, bf16> {
    let (mean, deviation) = row_stats(device, s);
    let gamma = scale_copy::<Tok>(device, gamma);
    let gamma: VrfTensor<f32, Chip, m![Grp / 8], m![Grp % 8, Tok % 32], m![Ch]> =
        device.sub.begin(gamma.view()).fetch::<m![Ch / 8], m![Ch % 8]>().collect::<m![Ch / 8], m![Ch % 8]>().to_vrf();
    device
        .main
        .begin(s.view())
        .fetch::<m![Tok / 32, Ch / 8], m![Ch % 8]>()
        .collect::<m![Tok / 32, Ch / 8], m![Ch % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tok / 32, Ch / 4], m![Ch % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &mean)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gamma)
        .vector_fp_div(&deviation)
        .vector_widen_concat::<m![Tok / 32, Ch / 8], m![Ch % 8]>()
        .vector_final()
        .cast::<bf16, m![Ch % 8 # 16]>()
        .commit_trim::<m![Ch % 8]>()
        .commit()
}

pub(super) fn layer_bias<Tok: TokenBucket, Key: AxisName>(
    device: &mut Device,
    pack: &BiasPack<Tok, Key>,
    index: usize,
) -> BiasTile<Tok, Key, f32> {
    let bias: BiasTile<Tok, Key, bf16> = pack
        .view()
        .tile::<m![Layers], 1, m![1 # 24, Head, Tok % 32, Tok / 32, Key]>(index)
        .to_dm(&mut device.tdma);
    device
        .main
        .begin(bias.view())
        .fetch::<m![Tok / 32, Key / 16], m![Key % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tok / 32, Key / 8], m![Key % 8]>()
        .commit_trim::<m![Key % 8]>()
        .commit()
}

pub(super) fn gather_rows<Tok: TokenBucket>(device: &mut Device, a: &TokShard<Tok, f32>) -> TokRep<Tok, f32> {
    let peer: DmTensor<f32, Chip, m![Grp / 8], m![Ch / 48 % 8, Tok % 32], m![Tok / 32, Ch / 384, Ch % 48]> =
        a.to_dm(&mut device.tdma);
    device
        .main
        .begin(peer.view())
        .fetch::<m![Tok / 32, Ch / 384, Ch % 48 / 8], m![Ch % 8]>()
        .switch::<m![Grp % 8, Tok % 32], m![Tok / 32, Ch / 384, Ch % 48 / 8, Ch / 48 % 8]>(SwitchConfig::Broadcast1 {
            slice1: 8,
            slice0: 32,
        })
        .collect::<m![Tok / 32, Ch / 384, Ch % 48 / 8, Ch / 48 % 8], m![Ch % 8]>()
        .commit_trim::<m![Ch % 8]>()
        .commit()
}

pub(super) fn add<Tok: TokenBucket>(device: &mut Device, x: &TokShard<Tok, f32>, y: &TokShard<Tok, f32>) -> TokShard<Tok, f32> {
    zip_shards::<Tok, Ch>(device, x, y, FpBinaryOp::AddF)
}

/// `f32(bf16(x ⊙ y))` of two BF16-valued FP32 channel shards: the product is multiplied in FP32 and rounded once.
pub(super) fn multiply<Tok: TokenBucket>(device: &mut Device, x: &TokShard<Tok, f32>, y: &TokShard<Tok, f32>) -> TokShard<Tok, f32> {
    let product = Multiply::<m![Tok / 32], Block<m![Ch % 48], Interleaved>>::new().forward(device, (x, y));
    widen(device, &product)
}

pub trait TokenPrecision: Precision {
    type Weights<'weights, Tok: TokenBucket>: Copy
    where
        Tok: 'weights;
    type Terms<Tok: TokenBucket>;
    type HiddenRows<'rows, Tok: TokenBucket>: Copy
    where
        Tok: 'rows;
    type DownWeight<'weight>: Copy;

    fn terms<Tok: TokenBucket>(
        device: &mut Device,
        s: &Track<Tok>,
        weights: Self::Weights<'_, Tok>,
    ) -> Self::Terms<Tok>;

    fn attention_input<Tok: TokenBucket>(
        device: &mut Device,
        a: &TokShard<Tok, f32>,
        terms: &Self::Terms<Tok>,
    ) -> TokRep<Tok, f32>;

    fn attend<Tok: TokenBucket, Key: AxisName>(
        device: &mut Device,
        normalized: &TokRep<Tok, f32>,
        bias: &BiasTile<Tok, Key, f32>,
        mask: &KeyMask<Key>,
        weights: Self::Weights<'_, Tok>,
    ) -> TokShard<Tok, f32>;

    fn residual_and_transition<Tok: TokenBucket>(
        device: &mut Device,
        a: &TokShard<Tok, f32>,
        update: &TokShard<Tok, f32>,
        terms: &Self::Terms<Tok>,
        weights: Self::Weights<'_, Tok>,
    ) -> TokShard<Tok, f32>;

    fn down_group<Tok: TokenBucket>(
        device: &mut Device,
        hidden: Self::HiddenRows<'_, Tok>,
        weight: Self::DownWeight<'_>,
        update: &mut DmTensor<Self::Stored, Chip, RingCluster, RingSlice, m![Tok / 32, Outputs]>,
        group: usize,
    );
}

impl TokenPrecision for Fast {
    type Weights<'weights, Tok: TokenBucket>
        = (&'weights Layer<Tok>, &'weights ConditioningWeights)
    where
        Tok: 'weights;
    type Terms<Tok: TokenBucket> = Terms<Tok>;
    type HiddenRows<'rows, Tok: TokenBucket>
        = &'rows transition::GatheredHidden<Tok>
    where
        Tok: 'rows;
    type DownWeight<'weight> = &'weight transition::DownWeight;

    fn terms<Tok: TokenBucket>(
        device: &mut Device,
        s: &Track<Tok>,
        (_, conditioning): Self::Weights<'_, Tok>,
    ) -> Terms<Tok> {
        Terms::new(device, s, conditioning)
    }

    fn attention_input<Tok: TokenBucket>(
        device: &mut Device,
        a: &TokShard<Tok, f32>,
        terms: &Terms<Tok>,
    ) -> TokRep<Tok, f32> {
        let rows = gather_rows(device, a);
        let scale = widen(device, &terms.attention_scale);
        let shift = widen(device, &terms.attention_shift);
        let normalized = adaln_apply(device, &rows, a, &scale, &shift);
        gather_rows(device, &normalized)
    }

    fn attend<Tok: TokenBucket, Key: AxisName>(
        device: &mut Device,
        normalized: &TokRep<Tok, f32>,
        bias: &BiasTile<Tok, Key, f32>,
        mask: &KeyMask<Key>,
        (layer, _): Self::Weights<'_, Tok>,
    ) -> TokShard<Tok, f32> {
        attention::attend(device, normalized, bias, mask, &layer.pair_bias_attn)
    }

    fn residual_and_transition<Tok: TokenBucket>(
        device: &mut Device,
        a: &TokShard<Tok, f32>,
        update: &TokShard<Tok, f32>,
        terms: &Terms<Tok>,
        (layer, _): Self::Weights<'_, Tok>,
    ) -> TokShard<Tok, f32> {
        let gate = widen(device, &terms.attention_gate);
        let gated = multiply(device, &gate, update);
        let a = add(device, a, &gated);
        let rows = gather_rows(device, &a);
        let scale = widen(device, &terms.transition_scale);
        let shift = widen(device, &terms.transition_shift);
        let update =
            Tok::Transition::update(device, &rows, &a, &scale, &shift, &terms.transition_gate, &layer.transition);
        add(device, &a, &update)
    }

    fn down_group<Tok: TokenBucket>(
        device: &mut Device,
        hidden: &transition::GatheredHidden<Tok>,
        weight: &transition::DownWeight,
        update: &mut DmTensor<bf16, Chip, RingCluster, RingSlice, m![Tok / 32, Outputs]>,
        group: usize,
    ) {
        transition::down_group::<Tok>(device, hidden, weight, update, group)
    }
}

pub fn layer<P: TokenPrecision, Tok: TokenBucket, Key: AxisName>(
    device: &mut Device,
    a: &Track<Tok>,
    s: &Track<Tok>,
    bias: &BiasPack<Tok, Key>,
    index: &HbmScalar<usize>,
    mask: &Mask<Key>,
    weights: P::Weights<'_, Tok>,
) -> Track<Tok> {
    let index = index.to_spm(&mut device.tdma);
    let a: TokShard<Tok, f32> = a.to_dm(&mut device.tdma);
    let terms = P::terms::<Tok>(device, s, weights);
    let bias = layer_bias(device, bias, index);
    let mask: KeyMask<Key> = mask.to_dm(&mut device.tdma);
    let normalized = P::attention_input(device, &a, &terms);
    let update = P::attend::<Tok, Key>(device, &normalized, &bias, &mask, weights);
    P::residual_and_transition(device, &a, &update, &terms, weights).to_hbm(&mut device.tdma)
}

macro_rules! entries {
    () => {
        pub type Track = super::Track<Tok>;
        pub type BiasPack = super::BiasPack<Tok, Key>;
        pub type Mask = super::Mask<Key>;
        pub type Layer = super::Layer<Tok>;

        #[device(chip = 1)]
        pub fn layer(
            device: &mut Device,
            a: &Track,
            s: &Track,
            bias: &BiasPack,
            index: &HbmScalar<usize>,
            mask: &Mask,
            weights: &Layer,
            conditioning: &ConditioningWeights,
        ) -> Track {
            super::layer::<Fast, Tok, Key>(device, a, s, bias, index, mask, (weights, conditioning))
        }

        #[device(chip = 1)]
        pub fn faithful_layer(
            device: &mut Device,
            a: &Track,
            s: &Track,
            bias: &BiasPack,
            index: &HbmScalar<usize>,
            mask: &Mask,
            weights: &super::faithful::FaithfulLayer,
        ) -> Track {
            super::layer::<Faithful, Tok, Key>(device, a, s, bias, index, mask, weights)
        }
    };
}

macro_rules! five_sample_entries {
    () => {
        pub type FiveSamples = super::samples::State<Tok>;

        #[device(chip = 1)]
        pub fn five_sample_layer(
            device: &mut Device,
            state: &FiveSamples,
            s: &Track,
            bias: &BiasPack,
            index: &HbmScalar<usize>,
            mask: &Mask,
            weights: &Layer,
            conditioning: &ConditioningWeights,
        ) -> FiveSamples {
            super::samples::layer::<Tok, Key>(device, state, s, bias, index, mask, weights, conditioning)
        }

        #[device(chip = 1)]
        pub fn pack_five_samples(
            device: &mut Device,
            a0: &Track,
            a1: &Track,
            a2: &Track,
            a3: &Track,
            a4: &Track,
        ) -> FiveSamples {
            super::samples::pack::<Tok>(device, a0, a1, a2, a3, a4)
        }

        #[device(chip = 1)]
        pub fn unpack_five_samples(device: &mut Device, state: &FiveSamples) -> (Track, Track, Track, Track, Track) {
            super::samples::unpack::<Tok>(device, state)
        }
    };
}

pub mod n128 {
    pub use super::*;
    pub use super::ops_diffusion_step_layout::n128::{Key, Tok};

    impl TokenBucket for Tok {
        type Lanes = m![Tok / 32 % 4];
        type Groups = m![Tok / 128];
        type Transition = transition::Replicated;
    }

    entries!();
    five_sample_entries!();
}

pub mod n256 {
    pub use super::*;
    pub use super::ops_diffusion_step_layout::n256::{Key, Tok};

    impl TokenBucket for Tok {
        type Lanes = m![Tok / 32 % 8];
        type Groups = m![Tok / 256];
        type Transition = transition::Bucketed<transition::OneGroup>;
    }

    entries!();
    five_sample_entries!();
}

pub mod n512 {
    pub use super::*;
    pub use super::ops_diffusion_step_layout::n512::{Key, Tok};

    impl TokenBucket for Tok {
        type Lanes = m![Tok / 32 % 8];
        type Groups = m![Tok / 256];
        type Transition = transition::Bucketed<transition::TwoGroups>;
    }

    entries!();
}
