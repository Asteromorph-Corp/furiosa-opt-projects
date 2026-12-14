//! The faithful token layer (`--precision faithful`): [`super::layer`] as upstream runs it on CUDA, in FP32. Every
//! contraction reads its FP32 operand as two BF16 halves against the weight's two halves, `x_hi·W_hi + x_lo·W_hi +
//! x_hi·W_lo`, the three summed in FP32; nothing rounds.
use super::attention::{self, Heads, ProjectionShape, broadcast_keys, section};
use super::projection::{self, Gathered, GatheredRows, Outputs, RingCluster, RingSlice, RowCache, Up};
use super::transition::{
    DownShape, DownWeight, GatheredHidden, GroupRows, RowGroups, TransitionPlan, UpShape, cache_hidden,
    contract_down_sums, group_rows, store_group,
};
use super::{OneSample, Operands, TokenBucket, TokenPrecision, Track, add, gather_rows};
use crate::kernel::ops_diffusion_attention::token::{
    self, Cl as HeadCluster, Dim, KvOperandDm, MaskDm, Sl as HeadSlice,
};
use crate::kernel::ops_diffusion_step::{
    Vec768, add_channels, adaln_apply, halves_product, norm_scaled_unrounded, rows_halves, widen, zip_rows, zip_shards,
};
use crate::kernel::ops_diffusion_step_layout::{BiasTile, Ch, Chip, Hid, HidRep, HidShard, KeyMask, TokRep, TokShard};
use fb_prim::nn::precision::{Faithful, Halves};
use fb_prim::{ve_unary_f32, ve_widen_f32, ve_zip_to_bf16};
use furiosa_opt_std::prelude::*;

#[derive(DeviceSend)]
pub struct FaithfulAdaLn {
    pub s_norm: Vec768,
    pub s_scale: Halves<projection::Weight>,
    pub s_scale_bias: Vec768,
    pub s_bias: Halves<projection::Weight>,
}

#[derive(DeviceSend)]
pub struct FaithfulGate {
    pub weight: Halves<projection::Weight>,
    pub bias: Vec768,
}

#[derive(DeviceSend)]
pub struct FaithfulLayer {
    pub adaln: FaithfulAdaLn,
    pub output_gate: FaithfulGate,
    pub transition_adaln: FaithfulAdaLn,
    pub transition_gate: FaithfulGate,
    pub projections: Halves<HbmTensor<bf16, Chip, ProjectionShape>>,
    pub query_bias: Vec768,
    pub output: Halves<HbmTensor<bf16, Chip, projection::GatheredWeightShape>>,
    pub swish_values: Halves<HbmTensor<bf16, Chip, UpShape>>,
    pub swish_gates: Halves<HbmTensor<bf16, Chip, UpShape>>,
    pub a_to_b: Halves<HbmTensor<bf16, Chip, UpShape>>,
    pub b_to_a: Halves<HbmTensor<bf16, Chip, DownShape>>,
}

struct Caches<Tok: TokenBucket, Input: AxisName> {
    high: RowCache<OneSample<Tok>, Input>,
    low: RowCache<OneSample<Tok>, Input>,
}

impl<Tok: TokenBucket> Caches<Tok, Ch> {
    fn of_rows<Element: M>(
        device: &mut Device,
        high: GatheredRows<OneSample<Tok>, Element>,
        low: GatheredRows<OneSample<Tok>, Element>,
    ) -> Self {
        Self {
            high: projection::cache_rows::<OneSample<Tok>, _>(device, high),
            low: projection::cache_rows::<OneSample<Tok>, _>(device, low),
        }
    }
}

impl<Tok: TokenBucket> Caches<Tok, Gathered> {
    fn of_gathered(device: &mut Device, high: &TokShard<Tok, bf16>, low: &TokShard<Tok, bf16>) -> Self {
        Self { high: gathered_cache(device, high), low: gathered_cache(device, low) }
    }
}

fn cache_halves<Tok: TokenBucket>(device: &mut Device, rows: &TokRep<Tok, f32>) -> Caches<Tok, Ch> {
    let (high, low) = rows_halves::<Tok, Ch>(device, rows);
    Caches::of_rows(device, high, low)
}

fn shard_halves<Tok: TokenBucket>(
    device: &mut Device,
    shard: &TokShard<Tok, f32>,
) -> (TokShard<Tok, bf16>, TokShard<Tok, bf16>) {
    let high = super::transition::round::<OneSample<Tok>>(device, shard);
    let wide = widen(device, &high);
    let low =
        ve_zip_to_bf16!(device.main, shard.view(), wide.view(), FpBinaryOp::SubF, Operands, [Tok / 32], [Ch % 48], Ch);
    (high, low)
}

fn hidden_halves<Tok: TokenBucket>(
    device: &mut Device,
    shard: &HidShard<Tok, f32>,
) -> (HidShard<Tok, bf16>, HidShard<Tok, bf16>) {
    let high: HidShard<Tok, bf16> = device
        .main
        .begin(shard.view())
        .fetch::<m![Tok / 32, Hid % 96 / 8], m![Hid % 8]>()
        .collect::<m![Tok / 32, Hid % 96 / 8], m![Hid % 8]>()
        .cast::<bf16, m![Hid % 8 # 16]>()
        .commit_trim::<m![Hid % 8]>()
        .commit();
    let wide: HidShard<Tok, f32> = ve_widen_f32!(device.sub, high.view(), [Tok / 32], [Hid % 96], Hid);
    let low = ve_zip_to_bf16!(
        device.main, shard.view(), wide.view(), FpBinaryOp::SubF, Operands, [Tok / 32], [Hid % 96], Hid
    );
    (high, low)
}

fn contract_to_shard<Tok: TokenBucket, Input: AxisName>(
    device: &mut Device,
    cache: &RowCache<OneSample<Tok>, Input>,
    weight: HbmTensorView<'_, bf16, Chip, impl M>,
) -> TokShard<Tok, f32> {
    let sums = projection::contract::<OneSample<Tok>, Outputs, Input>(device, cache, weight);
    projection::to_shard_fp32::<OneSample<Tok>>(device, &sums)
}

fn contract_to_hidden<Tok: TokenBucket>(
    device: &mut Device,
    cache: &RowCache<OneSample<Tok>, Ch>,
    weight: HbmTensorView<'_, bf16, Chip, impl M>,
) -> HidShard<Tok, f32> {
    let sums = projection::contract::<OneSample<Tok>, Up, Ch>(device, cache, weight);
    projection::to_hidden_fp32::<OneSample<Tok>>(device, &sums)
}

fn project<Tok: TokenBucket, Input: AxisName>(
    device: &mut Device,
    caches: &Caches<Tok, Input>,
    weights: &Halves<HbmTensor<bf16, Chip, impl M>>,
) -> TokShard<Tok, f32> {
    halves_product(
        device,
        (&caches.high, &caches.low),
        (&weights.high, &weights.low),
        |device, cache, weight| contract_to_shard::<Tok, Input>(device, cache, weight.view()),
        |device, lhs, rhs| zip_shards::<Tok, Ch>(device, lhs, rhs, FpBinaryOp::AddF),
    )
}

fn project_section<Tok: TokenBucket>(
    device: &mut Device,
    caches: &Caches<Tok, Ch>,
    projections: &Halves<HbmTensor<bf16, Chip, ProjectionShape>>,
    index: usize,
) -> TokShard<Tok, f32> {
    halves_product(
        device,
        (&caches.high, &caches.low),
        (&projections.high, &projections.low),
        |device, cache, weight| contract_to_shard::<Tok, Ch>(device, cache, section(&weight.view(), index)),
        |device, lhs, rhs| zip_shards::<Tok, Ch>(device, lhs, rhs, FpBinaryOp::AddF),
    )
}

fn project_up<Tok: TokenBucket>(
    device: &mut Device,
    caches: &Caches<Tok, Ch>,
    weights: &Halves<HbmTensor<bf16, Chip, UpShape>>,
) -> HidShard<Tok, f32> {
    halves_product(
        device,
        (&caches.high, &caches.low),
        (&weights.high, &weights.low),
        |device, cache, weight| contract_to_hidden::<Tok>(device, cache, weight.view()),
        |device, lhs, rhs| zip_shards::<Tok, Hid>(device, lhs, rhs, FpBinaryOp::AddF),
    )
}

fn sigmoid<Tok: TokenBucket>(device: &mut Device, shard: &TokShard<Tok, f32>) -> TokShard<Tok, f32> {
    ve_unary_f32!(device.main, shard.view(), FpUnaryOp::Sigmoid, f32, [Tok / 32], [Ch % 48], Ch)
}

pub struct Terms<Tok: TokenBucket> {
    attention_scale: TokShard<Tok, f32>,
    attention_shift: TokShard<Tok, f32>,
    attention_gate: TokShard<Tok, f32>,
    transition_scale: TokShard<Tok, f32>,
    transition_shift: TokShard<Tok, f32>,
    transition_gate: TokShard<Tok, f32>,
}

impl<Tok: TokenBucket> Terms<Tok> {
    pub(super) fn new(device: &mut Device, s: &Track<Tok>, weights: &FaithfulLayer) -> Self {
        let s: TokRep<Tok, f32> = s.to_dm(&mut device.tdma);
        let (attention_scale, attention_shift) = adaln_terms(device, &s, &weights.adaln);
        let (transition_scale, transition_shift) = adaln_terms(device, &s, &weights.transition_adaln);
        let caches = cache_halves(device, &s);
        let attention_gate = gate(device, &caches, &weights.output_gate);
        let transition_gate = gate(device, &caches, &weights.transition_gate);
        Self { attention_scale, attention_shift, attention_gate, transition_scale, transition_shift, transition_gate }
    }
}

fn adaln_terms<Tok: TokenBucket>(
    device: &mut Device,
    s: &TokRep<Tok, f32>,
    weights: &FaithfulAdaLn,
) -> (TokShard<Tok, f32>, TokShard<Tok, f32>) {
    let normalized = norm_scaled_unrounded(device, s, &weights.s_norm);
    let caches = cache_halves(device, &normalized);
    let scale = project(device, &caches, &weights.s_scale);
    let scale = add_channels(device, &scale, &weights.s_scale_bias);
    let scale = sigmoid(device, &scale);
    (scale, project(device, &caches, &weights.s_bias))
}

fn gate<Tok: TokenBucket>(device: &mut Device, caches: &Caches<Tok, Ch>, weights: &FaithfulGate) -> TokShard<Tok, f32> {
    let sums = project(device, caches, &weights.weight);
    let sums = add_channels(device, &sums, &weights.bias);
    sigmoid(device, &sums)
}

pub(super) fn head_halves<Tok: TokenBucket>(
    device: &mut Device,
    heads: Heads<OneSample<Tok>, f32>,
) -> (Heads<OneSample<Tok>, bf16>, Heads<OneSample<Tok>, bf16>) {
    let heads: DmTensor<f32, Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, Dim]> = unsafe { heads.reshape() };
    let (high, low) = token::halves::<Tok, Dim>(device, &heads);
    unsafe { (high.reshape(), low.reshape()) }
}

fn key_halves<Tok: TokenBucket, Key: AxisName>(
    device: &mut Device,
    heads: Heads<OneSample<Tok>, f32>,
) -> (KvOperandDm<Tok, Key>, KvOperandDm<Tok, Key>) {
    let (high, low) = head_halves(device, heads);
    (broadcast_keys::<Tok, Key>(device, high), broadcast_keys::<Tok, Key>(device, low))
}

pub(super) struct Projected<Tok: TokenBucket> {
    pub(super) queries: Heads<OneSample<Tok>, f32>,
    pub(super) gates: Heads<OneSample<Tok>, f32>,
    pub(super) keys: Heads<OneSample<Tok>, f32>,
    pub(super) values: Heads<OneSample<Tok>, f32>,
}

pub(super) fn project_heads<Tok: TokenBucket>(
    device: &mut Device,
    rows: &TokRep<Tok, f32>,
    weights: &FaithfulLayer,
) -> Projected<Tok> {
    let caches = cache_halves(device, rows);
    let queries = project_section(device, &caches, &weights.projections, 0);
    let queries = add_channels(device, &queries, &weights.query_bias);
    let queries = attention::shard_to_heads::<OneSample<Tok>, f32>(device, queries);
    let gates = project_section(device, &caches, &weights.projections, 3);
    let gates = attention::shard_to_heads::<OneSample<Tok>, f32>(device, gates);
    let keys = project_section(device, &caches, &weights.projections, 1);
    let keys = attention::shard_to_heads::<OneSample<Tok>, f32>(device, keys);
    let values = project_section(device, &caches, &weights.projections, 2);
    let values = attention::shard_to_heads::<OneSample<Tok>, f32>(device, values);
    Projected { queries, gates, keys, values }
}

pub(super) fn output_projection<Tok: TokenBucket>(
    device: &mut Device,
    gated: Heads<OneSample<Tok>, f32>,
    weights: &FaithfulLayer,
) -> TokShard<Tok, f32> {
    let gated = attention::heads_to_shard::<Tok, f32>(device, gated);
    let (gated_high, gated_low) = shard_halves(device, &gated);
    let caches = Caches::of_gathered(device, &gated_high, &gated_low);
    project(device, &caches, &weights.output)
}

fn attend<Tok: TokenBucket, Key: AxisName>(
    device: &mut Device,
    rows: &TokRep<Tok, f32>,
    bias: &BiasTile<Tok, Key, f32>,
    mask: &KeyMask<Key>,
    weights: &FaithfulLayer,
) -> TokShard<Tok, f32> {
    let projected = project_heads(device, rows, weights);
    let keys = key_halves::<Tok, Key>(device, projected.keys);
    let values = key_halves::<Tok, Key>(device, projected.values);
    let queries: token::ProjectedDm<Tok> = unsafe { projected.queries.reshape() };
    let gates: token::ProjectedDm<Tok> = unsafe { projected.gates.reshape() };
    let scores = token::faithful_scores::<Tok, Key>(device, &queries, &keys);
    let mask: KeyMask<Key> = mask.to_dm(&mut device.tdma);
    let mask: MaskDm<Tok, Key> = unsafe { mask.reshape() };
    let probabilities = token::faithful_softmax::<Tok, Key>(device, &scores, bias, &mask);
    let context = token::faithful_context::<Tok, Key>(device, &probabilities, &values);
    let gated = token::faithful_gate::<Tok>(device, &context, &gates);
    output_projection(device, unsafe { gated.reshape() }, weights)
}

fn gathered_cache<Tok: TokenBucket>(
    device: &mut Device,
    shard: &TokShard<Tok, bf16>,
) -> RowCache<OneSample<Tok>, Gathered> {
    let rows = projection::gather::<OneSample<Tok>>(device, shard);
    let rows = projection::in_gathered_order::<OneSample<Tok>>(rows);
    projection::cache_gathered::<OneSample<Tok>, _>(device, rows)
}

fn hidden_product<Tok: TokenBucket>(
    device: &mut Device,
    caches: &Caches<Tok, Ch>,
    weights: &FaithfulLayer,
) -> HidShard<Tok, f32> {
    let values = project_up(device, caches, &weights.swish_values);
    let gates = project_up(device, caches, &weights.swish_gates);
    let a_to_b = project_up(device, caches, &weights.a_to_b);
    let sigmoid: HidShard<Tok, f32> =
        ve_unary_f32!(device.main, gates.view(), FpUnaryOp::Sigmoid, f32, [Tok / 32], [Hid % 96], Hid);
    let silu = zip_shards::<Tok, Hid>(device, &gates, &sigmoid, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let product = zip_shards::<Tok, Hid>(device, &silu, &values, FpBinaryOp::MulF(FpMulAlu::Mul0));
    zip_shards::<Tok, Hid>(device, &product, &a_to_b, FpBinaryOp::MulF(FpMulAlu::Mul0))
}

type DownRows<R> = DmTensor<f32, Chip, RingCluster, RingSlice, m![{ super::Stored<R> }, Outputs]>;

/// The down projection's three products of one row block's cached hidden halves, each as FP32 ring rows' transpose;
/// [`halves_product`]'s order of contract and add cannot express this.
fn down<R: super::Rows>(
    device: &mut Device,
    high: &RowCache<R, Hid>,
    low: &RowCache<R, Hid>,
    weight_high: &DownWeight,
    weight_low: &DownWeight,
) -> (DownRows<R>, DownRows<R>, DownRows<R>) {
    let sums = contract_down_sums::<R>(device, high, weight_high);
    let low_sums = contract_down_sums::<R>(device, low, weight_high);
    let low_weight_sums = contract_down_sums::<R>(device, high, weight_low);
    (
        projection::transpose_fp32::<R, Outputs>(device, &sums),
        projection::transpose_fp32::<R, Outputs>(device, &low_sums),
        projection::transpose_fp32::<R, Outputs>(device, &low_weight_sums),
    )
}

pub(super) fn replicated_transition<Tok: TokenBucket>(
    device: &mut Device,
    a1: &TokShard<Tok, f32>,
    weights: &FaithfulLayer,
) -> TokShard<Tok, f32> {
    let (high, low) = shard_halves(device, a1);
    let high: TokRep<Tok, bf16> = high.to_dm(&mut device.tdma);
    let low: TokRep<Tok, bf16> = low.to_dm(&mut device.tdma);
    let caches = Caches::of_rows(device, high, low);
    let hidden = hidden_product(device, &caches, weights);
    let (high, low) = hidden_halves(device, &hidden);
    let high: HidRep<Tok, bf16> = high.to_dm(&mut device.tdma);
    let low: HidRep<Tok, bf16> = low.to_dm(&mut device.tdma);
    let high: DmTensor<bf16, Chip, RingCluster, RingSlice, m![Tok / 32, Hid]> = unsafe { high.reshape() };
    let low: DmTensor<bf16, Chip, RingCluster, RingSlice, m![Tok / 32, Hid]> = unsafe { low.reshape() };
    let high = cache_hidden::<OneSample<Tok>, _>(device, &high);
    let low = cache_hidden::<OneSample<Tok>, _>(device, &low);
    let weight_high: DownWeight = weights.b_to_a.high.to_dm(&mut device.tdma);
    let weight_low: DownWeight = weights.b_to_a.low.to_dm(&mut device.tdma);
    let (sums, low_sums, low_weight_sums) = down::<OneSample<Tok>>(device, &high, &low, &weight_high, &weight_low);
    let (sums, low_sums, low_weight_sums): (TokShard<Tok, f32>, TokShard<Tok, f32>, TokShard<Tok, f32>) =
        unsafe { (sums.reshape(), low_sums.reshape(), low_weight_sums.reshape()) };
    sum_halves(device, (&sums, &low_sums, &low_weight_sums), |device, lhs, rhs| {
        zip_shards::<Tok, Ch>(device, lhs, rhs, FpBinaryOp::AddF)
    })
}

fn sum_halves<Sums>(
    device: &mut Device,
    (sums, low_sums, low_weight_sums): (&Sums, &Sums, &Sums),
    add: impl Fn(&mut Device, &Sums, &Sums) -> Sums,
) -> Sums {
    let sums = add(device, sums, low_sums);
    add(device, &sums, low_weight_sums)
}

pub(super) fn bucketed_transition<Tok: TokenBucket, Groups: RowGroups>(
    device: &mut Device,
    a1: &TokShard<Tok, f32>,
    weights: &FaithfulLayer,
) -> TokShard<Tok, f32> {
    let (high, low) = shard_halves(device, a1);
    let high = projection::gather::<OneSample<Tok>>(device, &high);
    let low = projection::gather::<OneSample<Tok>>(device, &low);
    let caches = Caches::of_rows(device, high, low);
    let hidden = hidden_product(device, &caches, weights);
    let (high, low) = hidden_halves(device, &hidden);
    let high: GatheredHidden<Tok> = projection::gather_hidden::<OneSample<Tok>>(device, &high);
    let low: GatheredHidden<Tok> = projection::gather_hidden::<OneSample<Tok>>(device, &low);
    let weight_high: DownWeight = weights.b_to_a.high.to_dm(&mut device.tdma);
    let weight_low: DownWeight = weights.b_to_a.low.to_dm(&mut device.tdma);
    let mut update: DmTensor<f32, Chip, RingCluster, RingSlice, m![Tok / 32, Outputs]> = DmTensor::new();
    Groups::down::<Faithful, Tok>(device, (&high, &low), (&weight_high, &weight_low), &mut update);
    unsafe { update.reshape() }
}

fn down_group<Tok: TokenBucket>(
    device: &mut Device,
    (high, low): (&GatheredHidden<Tok>, &GatheredHidden<Tok>),
    (weight_high, weight_low): (&DownWeight, &DownWeight),
    update: &mut DmTensor<f32, Chip, RingCluster, RingSlice, m![Tok / 32, Outputs]>,
    group: usize,
) {
    let high = group_rows::<Tok>(device, high, group);
    let low = group_rows::<Tok>(device, low, group);
    let high = cache_hidden::<GroupRows<Tok>, _>(device, &high);
    let low = cache_hidden::<GroupRows<Tok>, _>(device, &low);
    let (sums, low_sums, low_weight_sums) = down::<GroupRows<Tok>>(device, &high, &low, weight_high, weight_low);
    let sums = sum_halves(device, (&sums, &low_sums, &low_weight_sums), |device, lhs, rhs| {
        sum_rows::<Tok>(device, lhs, rhs)
    });
    store_group::<Tok, f32>(device, &sums, update, group);
}

fn sum_rows<Tok: TokenBucket>(
    device: &mut Device,
    lhs: &DmTensor<f32, Chip, RingCluster, RingSlice, m![{ Tok::Lanes }, Outputs]>,
    rhs: &DmTensor<f32, Chip, RingCluster, RingSlice, m![{ Tok::Lanes }, Outputs]>,
) -> DmTensor<f32, Chip, RingCluster, RingSlice, m![{ Tok::Lanes }, Outputs]> {
    zip_rows::<
        RingCluster,
        RingSlice,
        m![{ Tok::Lanes }, Outputs],
        m![{ Tok::Lanes }, Outputs / 8],
        m![{ Tok::Lanes }, Outputs / 4],
        Outputs,
    >(device, lhs, rhs, FpBinaryOp::AddF)
}

impl TokenPrecision for Faithful {
    type Weights<'weights, Tok: TokenBucket>
        = &'weights FaithfulLayer
    where
        Tok: 'weights;
    type Terms<Tok: TokenBucket> = Terms<Tok>;
    type HiddenRows<'rows, Tok: TokenBucket>
        = (&'rows GatheredHidden<Tok>, &'rows GatheredHidden<Tok>)
    where
        Tok: 'rows;
    type DownWeight<'weight> = (&'weight DownWeight, &'weight DownWeight);

    fn terms<Tok: TokenBucket>(device: &mut Device, s: &Track<Tok>, weights: &FaithfulLayer) -> Terms<Tok> {
        Terms::new(device, s, weights)
    }

    fn attention_input<Tok: TokenBucket>(
        device: &mut Device,
        a: &TokShard<Tok, f32>,
        terms: &Terms<Tok>,
    ) -> TokRep<Tok, f32> {
        let rows = gather_rows(device, a);
        let normalized = adaln_apply(device, &rows, a, &terms.attention_scale, &terms.attention_shift);
        gather_rows(device, &normalized)
    }

    fn attend<Tok: TokenBucket, Key: AxisName>(
        device: &mut Device,
        normalized: &TokRep<Tok, f32>,
        bias: &BiasTile<Tok, Key, f32>,
        mask: &KeyMask<Key>,
        weights: &FaithfulLayer,
    ) -> TokShard<Tok, f32> {
        attend(device, normalized, bias, mask, weights)
    }

    fn residual_and_transition<Tok: TokenBucket>(
        device: &mut Device,
        a: &TokShard<Tok, f32>,
        update: &TokShard<Tok, f32>,
        terms: &Terms<Tok>,
        weights: &FaithfulLayer,
    ) -> TokShard<Tok, f32> {
        let gated = zip_shards::<Tok, Ch>(device, &terms.attention_gate, update, FpBinaryOp::MulF(FpMulAlu::Mul0));
        let a = add(device, a, &gated);
        let rows = gather_rows(device, &a);
        let a1 = adaln_apply(device, &rows, &a, &terms.transition_scale, &terms.transition_shift);
        let update = Tok::Transition::faithful_update(device, &a1, weights);
        let gated = zip_shards::<Tok, Ch>(device, &terms.transition_gate, &update, FpBinaryOp::MulF(FpMulAlu::Mul0));
        add(device, &a, &gated)
    }

    fn down_group<Tok: TokenBucket>(
        device: &mut Device,
        hidden: (&GatheredHidden<Tok>, &GatheredHidden<Tok>),
        weight: (&DownWeight, &DownWeight),
        update: &mut DmTensor<f32, Chip, RingCluster, RingSlice, m![Tok / 32, Outputs]>,
        group: usize,
    ) {
        down_group::<Tok>(device, hidden, weight, update, group)
    }
}
