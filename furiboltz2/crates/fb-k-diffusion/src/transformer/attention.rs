//! Boltz-2's `AttentionPairBias` (`boltz/model/layers/attentionv2.py`) in the token transformer: 16 heads of 48
//! channels over every token of a bucket, with the layer's pair bias and the key mask. The arithmetic is PyTorch's
//! under CPU autocast: every projection, the scores, the probabilities, the context and the gated context round to
//! BF16; the softmax is FP32.
use super::projection::{self, Outputs, RingCluster, RingSlice, RowElement};
use super::{OneSample, Rows, Shard, Stored, TokenBucket};
use crate::kernel::ops_diffusion_attention::token::{
    self, Cl as HeadCluster, Dim, KSl as KeySlice, KvOperandDm, MaskDm, ProjectedDm, Sl as HeadSlice,
};
use crate::kernel::ops_diffusion_step::{to_bf16, widen};
use crate::kernel::ops_diffusion_step_layout::{BiasTile, Ch, Chip, Grp, KeyMask, TokRep, TokShard};
use fb_prim::nn::Module;
use fb_prim::nn::ops::attention::Whole;
use fb_prim::nn::ops::gate::Interleaved;
use fb_prim::nn::ops::{AttentionContext, AttentionScores, Multiply, Sigmoid, Transpose};
use furiosa_opt_std::prelude::*;

axes![Sections = 4];

pub type ProjectionShape = m![Sections, Grp, Outputs % 2, Ch / 96, Ch / 16 % 2, Outputs / 2, Ch / 32 % 3, Ch % 16];

pub type Heads<R, T> = DmTensor<T, Chip, HeadCluster, HeadSlice<<R as Rows>::Tokens>, m![{ Stored<R> }, Dim]>;

pub fn section<'w>(
    weights: &HbmTensorView<'w, bf16, Chip, ProjectionShape>,
    index: usize,
) -> HbmTensorView<'w, bf16, Chip, m![1 # 4, Grp, Outputs % 2, Ch / 96, Ch / 16 % 2, Outputs / 2, Ch / 32 % 3, Ch % 16]> {
    weights.tile::<m![Sections], 1, m![1 # 4, Grp, Outputs % 2, Ch / 96, Ch / 16 % 2, Outputs / 2, Ch / 32 % 3, Ch % 16]>(index)
}

pub(super) fn ring_to_heads<Tok: TokenBucket>(
    device: &mut Device,
    x: &projection::RingRows<OneSample<Tok>, Outputs, bf16>,
) -> Heads<OneSample<Tok>, bf16> {
    let mut padded: DmTensor<bf16, Chip, RingCluster, RingSlice, m![Tok / 32, Dim]> = DmTensor::new();
    padded.view_mut().memset(const { bf16::from_f32(0.) }, &mut device.sub);
    let mut live: DmTensor<bf16, Chip, RingCluster, RingSlice, m![Tok / 32, Outputs # 64]> = unsafe { padded.reshape() };
    device
        .sub
        .begin(x.view())
        .fetch::<m![Outputs / 4, { Tok::Groups }, Outputs % 4], m![{ Tok::Lanes }]>()
        .collect::<m![Outputs / 4, { Tok::Groups }, Outputs % 4], m![{ Tok::Lanes } # 16]>()
        .transpose::<m![Outputs / 4, { Tok::Groups }, { Tok::Lanes }], m![Outputs % 4 # 16]>()
        .commit_trim::<m![Outputs % 4]>()
        .commit_view(live.view_mut());
    unsafe { live.reshape() }
}

pub(super) fn ring_to_heads_fp32<Tok: TokenBucket>(
    device: &mut Device,
    x: &projection::RingRows<OneSample<Tok>, Outputs, bf16>,
) -> ProjectedDm<Tok> {
    let heads = ring_to_heads(device, x);
    device
        .sub
        .begin(heads.view())
        .fetch::<m![Tok / 32, Dim / 16], m![Dim % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tok / 32, Dim / 8], m![Dim % 8]>()
        .commit_trim::<m![Dim % 8]>()
        .commit()
}

pub fn broadcast_keys<Tok: TokenBucket, Key: AxisName>(
    device: &mut Device,
    x: Heads<OneSample<Tok>, bf16>,
) -> KvOperandDm<Tok, Key> {
    let keys: DmTensor<bf16, Chip, HeadCluster, KeySlice<Key>, m![Key / 32, Dim]> = unsafe { x.reshape() };
    device
        .main
        .begin(keys.view())
        .fetch::<m![Key / 32, Dim / 16], m![Dim % 16]>()
        .switch::<HeadSlice<Tok>, m![Key / 32, Dim / 16, Key % 32]>(SwitchConfig::Broadcast1 { slice1: 32, slice0: 1 })
        .collect::<m![Key / 32, Dim / 16, Key % 32], m![Dim % 16]>()
        .commit_trim::<m![Dim % 16]>()
        .commit()
}

pub fn heads_to_shard<Tok: TokenBucket, Element: RowElement>(
    device: &mut Device,
    heads: Heads<OneSample<Tok>, Element>,
) -> TokShard<Tok, Element> {
    let heads: DmTensor<Element, Chip, RingCluster, RingSlice, m![Tok / 32, Outputs # 64]> = unsafe { heads.reshape() };
    let rows: DmTensor<Element, Chip, RingCluster, RingSlice, m![Tok / 32, Outputs]> = device
        .sub
        .begin(heads.view())
        .fetch::<m![Tok / 32, { <Element as RowElement>::Packets }], <Element as RowElement>::Packet>()
        .collect::<m![Tok / 32, { <Element as RowElement>::Packets }], <Element as RowElement>::Packet>()
        .commit_trim::<<Element as RowElement>::Packet>()
        .commit();
    unsafe { rows.reshape() }
}

pub(super) fn heads_to_shard_rounded<Tok: TokenBucket>(device: &mut Device, x: &ProjectedDm<Tok>) -> TokShard<Tok, bf16> {
    let rounded: Heads<OneSample<Tok>, bf16> = device
        .main
        .begin(x.view())
        .fetch::<m![Tok / 32, Dim / 8], m![Dim % 8]>()
        .collect::<m![Tok / 32, Dim / 8], m![Dim % 8]>()
        .cast::<bf16, m![Dim % 8 # 16]>()
        .commit_trim::<m![Dim % 8]>()
        .commit();
    heads_to_shard::<Tok, bf16>(device, rounded)
}

pub fn attend<Tok: TokenBucket, Key: AxisName>(
    device: &mut Device,
    x: &TokRep<Tok, f32>,
    bias: &BiasTile<Tok, Key, f32>,
    mask: &KeyMask<Key>,
    weights: &super::AttentionWeights,
) -> TokShard<Tok, f32> {
    let projections = weights.proj_qkvg.view();
    let query_bias = weights.proj_q_bias.view();
    let output = weights.proj_o.view();
    let query_weight = section(&projections, 0);
    let key_weight = section(&projections, 1);
    let value_weight = section(&projections, 2);
    let gate_weight = section(&projections, 3);
    let rows = to_bf16(device, x);
    let cache = projection::cache_rows::<OneSample<Tok>, _>(device, rows);
    let queries = projection::contract_biased::<OneSample<Tok>>(device, &cache, query_weight, query_bias);
    let queries = ring_to_heads_fp32(device, &queries);
    let gates = projection::contract_rounded::<OneSample<Tok>, Outputs, Ch>(device, &cache, gate_weight);
    let gates = ring_to_heads_fp32(device, &gates);
    let keys = projection::contract_rounded::<OneSample<Tok>, Outputs, Ch>(device, &cache, key_weight);
    let keys = ring_to_heads(device, &keys);
    let keys = broadcast_keys::<Tok, Key>(device, keys);
    let values = projection::contract_rounded::<OneSample<Tok>, Outputs, Ch>(device, &cache, value_weight);
    let values = ring_to_heads(device, &values);
    let values = broadcast_keys::<Tok, Key>(device, values);
    let scores = token::scores::<Tok, Key>(device, &queries, &keys);
    let mask: KeyMask<Key> = mask.to_dm(&mut device.tdma);
    let mask: MaskDm<Tok, Key> = unsafe { mask.reshape() };
    let probabilities = token::softmax::<Tok, Key>(device, &scores, bias, &mask);
    let context = token::context::<Tok, Key>(device, &probabilities, &values);
    let gated = token::gate::<Tok>(device, &context, &gates);
    let gated = heads_to_shard_rounded(device, &gated);
    let rows = projection::gather::<OneSample<Tok>>(device, &gated);
    let rows = projection::in_gathered_order::<OneSample<Tok>>(rows);
    let cache = projection::cache_gathered::<OneSample<Tok>, _>(device, rows);
    let update = projection::project_gathered::<OneSample<Tok>>(device, &cache, output);
    widen(device, &update)
}

pub fn shard_to_heads<R: Rows, Element: RowElement>(device: &mut Device, rows: Shard<R, Element>) -> Heads<R, Element> {
    let rows: DmTensor<Element, Chip, RingCluster, RingSlice, m![{ Stored<R> }, Outputs]> = unsafe { rows.reshape() };
    let mut padded: DmTensor<Element, Chip, RingCluster, RingSlice, m![{ Stored<R> }, Dim]> = DmTensor::new();
    padded.view_mut().memset(<Element as RowElement>::ZERO, &mut device.sub);
    let mut live: DmTensor<Element, Chip, RingCluster, RingSlice, m![{ Stored<R> }, Outputs # 64]> =
        unsafe { padded.reshape() };
    device
        .main
        .begin(rows.view())
        .fetch::<m![{ Stored<R> }, { <Element as RowElement>::Packets }], <Element as RowElement>::Packet>()
        .collect::<m![{ Stored<R> }, { <Element as RowElement>::Packets }], <Element as RowElement>::Packet>()
        .commit_trim::<<Element as RowElement>::Packet>()
        .commit_view(live.view_mut());
    unsafe { live.reshape() }
}

/// One head's attention from BF16 head rows: `bf16(bf16(p · v) ⊙ bf16(sigmoid(g)))` with `p = softmax(bf16(q · kᵀ) /
/// √48 + bias, mask)`; the scores widen to FP32 for the softmax and the probabilities round back.
pub fn attend_head<Tok: TokenBucket, Key: AxisName>(
    device: &mut Device,
    queries: &Heads<OneSample<Tok>, bf16>,
    keys: &KvOperandDm<Tok, Key>,
    values: &KvOperandDm<Tok, Key>,
    gates: &Heads<OneSample<Tok>, bf16>,
    bias: &BiasTile<Tok, Key, f32>,
    mask: &MaskDm<Tok, Key>,
) -> Heads<OneSample<Tok>, bf16> {
    let scores = AttentionScores::<m![Tok / 32], Whole>::new().forward(device, (queries, keys));
    let scores: token::BiasDm<Tok, Key> = device
        .sub
        .begin(scores.view())
        .fetch::<m![Tok / 32, Key / 16], m![Key % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tok / 32, Key / 8], m![Key % 8]>()
        .commit_trim::<m![Key % 8]>()
        .commit();
    let probabilities = token::softmax::<Tok, Key>(device, &scores, bias, mask);
    let probabilities: DmTensor<bf16, Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, Key]> = device
        .main
        .begin(probabilities.view())
        .fetch::<m![Tok / 32, Key / 8], m![Key % 8]>()
        .collect::<m![Tok / 32, Key / 8], m![Key % 8]>()
        .cast::<bf16, m![Key % 8 # 16]>()
        .commit_trim::<m![Key % 8]>()
        .commit();
    let values = Transpose::<Key, Dim>::new().forward(device, values);
    let context = AttentionContext::<m![Tok / 32]>::new().forward(device, (&probabilities, &values));
    let gates = Sigmoid::<m![Tok / 32], Dim>::new().forward(device, gates.view());
    Multiply::<m![Tok / 32], Interleaved>::new().forward(device, (&context, &gates))
}
