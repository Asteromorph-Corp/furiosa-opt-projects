//! The token layer of five samples in lockstep (128 and 256 tokens) on one shared `s`: the weights stream once past all
//! five samples' rows and each sample's attention runs over its own keys, with its one-sample layer's arithmetic. The
//! five residual streams stay in HBM between layers as one [`State`].
use super::attention::{self, Heads, broadcast_keys, heads_to_shard, section, shard_to_heads};
use super::projection::{self, Outputs, RingCluster, RingSlice, RowCache};
use super::transition::{self, DownShape, DownWeight};
use super::{BiasPack, ConditioningWeights, Layer, Mask, Operands, Rows, Shard, Terms, TokenBucket, layer_bias};
use crate::kernel::ops_diffusion_attention::token::{Dim, MaskDm};
use crate::kernel::ops_diffusion_step::{Track, row_stats, widen};
use crate::kernel::ops_diffusion_step_layout::{BiasTile, Ch, Chip, Grp, Hid, KeyMask, TokRep, TokShard};
use core::marker::PhantomData;
use fb_prim::nn::Module;
use fb_prim::nn::ops::Multiply;
use fb_prim::nn::ops::gate::{Block, Registered};
use furiosa_opt_std::prelude::*;

axes![Sample = 5, SamplePair = 2];

pub struct FiveSamples<Tok>(PhantomData<Tok>);

impl<Tok: TokenBucket> Rows for FiveSamples<Tok> {
    type Tokens = Tok;
    type Stored = m![Sample, Tok / 32];
    type Streamed = m![Sample, { Tok::Groups }];
    type Ring = m![Tok % 32];
}

pub struct SamplePairs<Tok>(PhantomData<Tok>);

impl<Tok: TokenBucket> Rows for SamplePairs<Tok> {
    type Tokens = Tok;
    type Stored = m![SamplePair, Tok / 32];
    type Streamed = m![SamplePair, { Tok::Groups }];
    type Ring = m![Tok % 32];
}

/// Five samples' FP32 residual streams in the channel shard's order, not row-major: read it only through [`unpack`].
pub type State<Tok> = HbmTensor<f32, Chip, m![Ch / 384, Ch / 48 % 8, Tok % 32, Sample, Tok / 32, Ch % 48]>;

type Samples<Tok, T> = Shard<FiveSamples<Tok>, T>;

type SampleRows<Tok> = m![Sample, Tok / 32];

type PairRowsOf<Tok> = m![SamplePair, Tok / 32];

type Peer<Tok, T> = DmTensor<T, Chip, RingCluster, m![Tok % 32, Ch / 48 % 8], m![Tok / 32, Ch / 384, Ch % 48]>;

type PeerStatistic<Tok> = VrfTensor<f32, Chip, RingCluster, m![Tok % 32, Ch / 48 % 8], m![Tok / 32, 1 # 8]>;

pub fn pack<Tok: TokenBucket>(
    device: &mut Device,
    a0: &Track<Tok>,
    a1: &Track<Tok>,
    a2: &Track<Tok>,
    a3: &Track<Tok>,
    a4: &Track<Tok>,
) -> State<Tok> {
    let mut state: Samples<Tok, f32> = DmTensor::new();
    put_sample(device, &mut state, a0, 0);
    put_sample(device, &mut state, a1, 1);
    put_sample(device, &mut state, a2, 2);
    put_sample(device, &mut state, a3, 3);
    put_sample(device, &mut state, a4, 4);
    state.to_hbm(&mut device.tdma)
}

pub fn unpack<Tok: TokenBucket>(
    device: &mut Device,
    state: &State<Tok>,
) -> (Track<Tok>, Track<Tok>, Track<Tok>, Track<Tok>, Track<Tok>) {
    let state: Samples<Tok, f32> = state.to_dm(&mut device.tdma);
    (
        get_sample(device, &state, 0),
        get_sample(device, &state, 1),
        get_sample(device, &state, 2),
        get_sample(device, &state, 3),
        get_sample(device, &state, 4),
    )
}

fn put_sample<Tok: TokenBucket>(device: &mut Device, state: &mut Samples<Tok, f32>, track: &Track<Tok>, sample: usize) {
    let shard: TokShard<Tok, f32> = track.to_dm(&mut device.tdma);
    device
        .main
        .begin(shard.view())
        .fetch::<m![Tok / 32, Ch % 48 / 8], m![Ch % 8]>()
        .collect::<m![Tok / 32, Ch % 48 / 8], m![Ch % 8]>()
        .commit_trim::<m![Ch % 8]>()
        .commit_view(state.view_mut().tile::<m![Sample], 1, m![1 #{!} 5, Tok / 32, Ch % 48]>(sample));
}

fn get_sample<Tok: TokenBucket>(device: &mut Device, state: &Samples<Tok, f32>, sample: usize) -> Track<Tok> {
    let one: TokShard<Tok, f32> = device
        .main
        .begin(state.view().tile::<m![Sample], 1, m![1 # 5, Tok / 32, Ch % 48]>(sample))
        .fetch::<m![Tok / 32, Ch % 48 / 8], m![Ch % 8]>()
        .collect::<m![Tok / 32, Ch % 48 / 8], m![Ch % 8]>()
        .commit_trim::<m![Ch % 8]>()
        .commit();
    one.to_hbm(&mut device.tdma)
}

pub fn layer<Tok: TokenBucket, Key: AxisName>(
    device: &mut Device,
    state: &State<Tok>,
    s: &Track<Tok>,
    bias: &BiasPack<Tok, Key>,
    index: &HbmScalar<usize>,
    mask: &Mask<Key>,
    weights: &Layer<Tok>,
    conditioning: &ConditioningWeights,
) -> State<Tok> {
    let index = index.to_spm(&mut device.tdma);
    let terms = Terms::new(device, s, conditioning);
    let bias = layer_bias(device, bias, index);
    let mask: KeyMask<Key> = mask.to_dm(&mut device.tdma);
    let state: Samples<Tok, f32> = state.to_dm(&mut device.tdma);
    let attention_scale = widen(device, &terms.attention_scale);
    let attention_shift = widen(device, &terms.attention_shift);
    let transition_scale = widen(device, &terms.transition_scale);
    let transition_shift = widen(device, &terms.transition_shift);
    let attention = &weights.pair_bias_attn;
    let projections = attention.proj_qkvg.view();
    let projections = [section(&projections, 0), section(&projections, 1), section(&projections, 2), section(&projections, 3)];
    let query_bias = attention.proj_q_bias.view();
    let output = attention.proj_o.view();
    let values = weights.transition.swish_gate_values.view();
    let gates = weights.transition.swish_gate_gates.view();
    let a_to_b = weights.transition.a_to_b.view();
    let b_to_a = weights.transition.b_to_a.view();
    let cache = normalize(device, &state, &attention_scale, &attention_shift);
    let update = attend(device, &cache, &bias, &mask, projections, query_bias, output);
    let state = gate_residual(device, &state, &update, &terms.attention_gate);
    let cache = normalize(device, &state, &transition_scale, &transition_shift);
    let hidden = transition::swish_gate::<FiveSamples<Tok>>(device, &cache, values, gates, a_to_b);
    let update = down_in_pairs(device, &hidden, b_to_a);
    gate_residual(device, &state, &update, &terms.transition_gate).to_hbm(&mut device.tdma)
}

fn normalize<Tok: TokenBucket>(
    device: &mut Device,
    state: &Samples<Tok, f32>,
    scale: &TokShard<Tok, f32>,
    shift: &TokShard<Tok, f32>,
) -> RowCache<FiveSamples<Tok>, Ch> {
    let scale: Peer<Tok, f32> = scale.to_dm(&mut device.tdma);
    let shift: Peer<Tok, f32> = shift.to_dm(&mut device.tdma);
    let mut normalized: Normalized<Tok> = DmTensor::new();
    normalize_sample(device, state, &scale, &shift, &mut normalized, 0);
    normalize_sample(device, state, &scale, &shift, &mut normalized, 1);
    normalize_sample(device, state, &scale, &shift, &mut normalized, 2);
    normalize_sample(device, state, &scale, &shift, &mut normalized, 3);
    normalize_sample(device, state, &scale, &shift, &mut normalized, 4);
    let rows = projection::gather_peers::<FiveSamples<Tok>>(device, &normalized);
    projection::cache_rows::<FiveSamples<Tok>, _>(device, rows)
}

type Normalized<Tok> =
    DmTensor<bf16, Chip, RingCluster, m![Tok % 32, Ch / 48 % 8], m![{ SampleRows<Tok> }, Ch / 384, Ch % 48]>;

fn normalize_sample<Tok: TokenBucket>(
    device: &mut Device,
    state: &Samples<Tok, f32>,
    scale: &Peer<Tok, f32>,
    shift: &Peer<Tok, f32>,
    normalized: &mut Normalized<Tok>,
    sample: usize,
) {
    let mut x: Peer<Tok, f32> = DmTensor::new();
    state
        .view()
        .tile::<m![Sample], 1, m![1 # 5, Tok / 32, Ch % 48]>(sample)
        .to_dm_view(&mut device.tdma, x.view_mut());
    let rows: DmTensor<f32, Chip, RingCluster, m![Tok % 32, Grp % 8], m![Tok / 32, Ch]> = device
        .main
        .begin(x.view())
        .fetch::<m![Tok / 32, Ch / 384, Ch % 48 / 8], m![Ch % 8]>()
        .switch::<m![Tok % 32, Grp % 8], m![Tok / 32, Ch / 384, Ch % 48 / 8, Ch / 48 % 8]>(SwitchConfig::Broadcast1 {
            slice1: 8,
            slice0: 1,
        })
        .collect::<m![Tok / 32, Ch / 384, Ch % 48 / 8, Ch / 48 % 8], m![Ch % 8]>()
        .commit_trim::<m![Ch % 8]>()
        .commit();
    let rows: TokRep<Tok, f32> = unsafe { rows.reshape() };
    let (mean, deviation) = row_stats(device, &rows);
    let mean: PeerStatistic<Tok> = unsafe { mean.reshape() };
    let deviation: PeerStatistic<Tok> = unsafe { deviation.reshape() };
    let deviations: Peer<Tok, f32> = device
        .main
        .begin(x.view())
        .fetch::<m![Tok / 32, Ch / 384, Ch % 48 / 8], m![Ch % 8]>()
        .collect::<m![Tok / 32, Ch / 384, Ch % 48 / 8], m![Ch % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tok / 32, Ch / 384, Ch % 48 / 4], m![Ch % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &mean)
        .vector_fp_div(&deviation)
        .vector_widen_concat::<m![Tok / 32, Ch / 384, Ch % 48 / 8], m![Ch % 8]>()
        .vector_final()
        .commit_trim::<m![Ch % 8]>()
        .commit();
    let scaled = multiply_peers(device, &deviations, scale);
    add_peers_rounded(
        device,
        &scaled,
        shift,
        normalized.view_mut().tile::<m![Sample], 1, m![1 #{!} 5, Tok / 32, Ch / 384, Ch % 48]>(sample),
    );
}

fn multiply_peers<Tok: TokenBucket>(device: &mut Device, x: &Peer<Tok, f32>, y: &Peer<Tok, f32>) -> Peer<Tok, f32> {
    device
        .main
        .begin_interleaved::<Operands, _, _, _, _, _>(x.view(), y.view())
        .fetch::<m![Tok / 32, Ch / 384, Ch % 48 / 8, Operands], m![Ch % 8]>()
        .collect::<m![Tok / 32, Ch / 384, Ch % 48 / 8, Operands], m![Ch % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Operands, m![Tok / 32, Ch / 384, Ch % 48 / 8]>()
        .vector_narrow_split::<m![Tok / 32, Ch / 384, Ch % 48 / 4], m![Ch % 4]>()
        .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_widen_concat::<m![Tok / 32, Ch / 384, Ch % 48 / 8], m![Ch % 8]>()
        .vector_final()
        .commit_trim::<m![Ch % 8]>()
        .commit()
}

fn add_peers_rounded<Tok: TokenBucket>(
    device: &mut Device,
    x: &Peer<Tok, f32>,
    y: &Peer<Tok, f32>,
    output: DmTensorViewMut<'_, bf16, Chip, RingCluster, m![Tok % 32, Ch / 48 % 8], m![1 #{!} 5, Tok / 32, Ch / 384, Ch % 48]>,
) {
    device
        .main
        .begin_interleaved::<Operands, _, _, _, _, _>(x.view(), y.view())
        .fetch::<m![Tok / 32, Ch / 384, Ch % 48 / 8, Operands], m![Ch % 8]>()
        .collect::<m![Tok / 32, Ch / 384, Ch % 48 / 8, Operands], m![Ch % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Operands, m![Tok / 32, Ch / 384, Ch % 48 / 8]>()
        .vector_narrow_split::<m![Tok / 32, Ch / 384, Ch % 48 / 4], m![Ch % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![Tok / 32, Ch / 384, Ch % 48 / 8], m![Ch % 8]>()
        .vector_final()
        .cast::<bf16, m![Ch % 8 # 16]>()
        .commit_trim::<m![Ch % 8]>()
        .commit_view(output);
}

fn attend<Tok: TokenBucket, Key: AxisName>(
    device: &mut Device,
    cache: &RowCache<FiveSamples<Tok>, Ch>,
    bias: &BiasTile<Tok, Key, f32>,
    mask: &KeyMask<Key>,
    projections: [HbmTensorView<'_, bf16, Chip, impl M>; 4],
    query_bias: HbmTensorView<'_, bf16, Chip, impl M>,
    output: HbmTensorView<'_, bf16, Chip, impl M>,
) -> Samples<Tok, bf16> {
    let [query_weight, key_weight, value_weight, gate_weight] = projections;
    let queries = projection::contract_biased::<FiveSamples<Tok>>(device, cache, query_weight, query_bias);
    let queries = projection::to_shard::<FiveSamples<Tok>>(device, &queries);
    let queries = shard_to_heads::<FiveSamples<Tok>, bf16>(device, queries);
    let gates = projection::project::<FiveSamples<Tok>>(device, cache, gate_weight);
    let gates = shard_to_heads::<FiveSamples<Tok>, bf16>(device, gates);
    let keys = projection::project::<FiveSamples<Tok>>(device, cache, key_weight);
    let keys = shard_to_heads::<FiveSamples<Tok>, bf16>(device, keys);
    let values = projection::project::<FiveSamples<Tok>>(device, cache, value_weight);
    let values = shard_to_heads::<FiveSamples<Tok>, bf16>(device, values);
    let mask: KeyMask<Key> = mask.to_dm(&mut device.tdma);
    let mask: MaskDm<Tok, Key> = unsafe { mask.reshape() };
    let mut gated: Samples<Tok, bf16> = DmTensor::new();
    let heads = (&queries, &keys, &values, &gates);
    attend_sample(device, heads, bias, &mask, &mut gated, 0);
    attend_sample(device, heads, bias, &mask, &mut gated, 1);
    attend_sample(device, heads, bias, &mask, &mut gated, 2);
    attend_sample(device, heads, bias, &mask, &mut gated, 3);
    attend_sample(device, heads, bias, &mask, &mut gated, 4);
    let rows = projection::gather::<FiveSamples<Tok>>(device, &gated);
    let cache = projection::cache_gathered::<FiveSamples<Tok>, _>(device, rows);
    projection::project_gathered::<FiveSamples<Tok>>(device, &cache, output)
}

type SampleHeads<'h, Tok> = (
    &'h Heads<FiveSamples<Tok>, bf16>,
    &'h Heads<FiveSamples<Tok>, bf16>,
    &'h Heads<FiveSamples<Tok>, bf16>,
    &'h Heads<FiveSamples<Tok>, bf16>,
);

fn attend_sample<Tok: TokenBucket, Key: AxisName>(
    device: &mut Device,
    (queries, keys, values, gates): SampleHeads<'_, Tok>,
    bias: &BiasTile<Tok, Key, f32>,
    mask: &MaskDm<Tok, Key>,
    gated: &mut Samples<Tok, bf16>,
    sample: usize,
) {
    let queries = head_sample(device, queries, sample);
    let keys = head_sample(device, keys, sample);
    let keys = broadcast_keys::<Tok, Key>(device, keys);
    let values = head_sample(device, values, sample);
    let values = broadcast_keys::<Tok, Key>(device, values);
    let gates = head_sample(device, gates, sample);
    let context = attention::attend_head::<Tok, Key>(device, &queries, &keys, &values, &gates, bias, mask);
    let rows = heads_to_shard::<Tok, bf16>(device, context);
    device
        .main
        .begin(rows.view())
        .fetch::<m![Tok / 32, Ch % 48 / 16], m![Ch % 16]>()
        .collect::<m![Tok / 32, Ch % 48 / 16], m![Ch % 16]>()
        .commit_trim::<m![Ch % 16]>()
        .commit_view(gated.view_mut().tile::<m![Sample], 1, m![1 #{!} 5, Tok / 32, Ch % 48]>(sample));
}

fn head_sample<Tok: TokenBucket>(
    device: &mut Device,
    heads: &Heads<FiveSamples<Tok>, bf16>,
    sample: usize,
) -> Heads<super::OneSample<Tok>, bf16> {
    device
        .main
        .begin(heads.view().tile::<m![Sample], 1, m![1 # 5, Tok / 32, Dim]>(sample))
        .fetch::<m![Tok / 32, Dim / 16], m![Dim % 16]>()
        .collect::<m![Tok / 32, Dim / 16], m![Dim % 16]>()
        .commit_trim::<m![Dim % 16]>()
        .commit()
}

type HiddenRows<Tok> = DmTensor<
    bf16,
    Chip,
    RingCluster,
    RingSlice,
    m![{ SampleRows<Tok> }, Hid / 768, Hid % 96 / 16, Hid / 96 % 8, Hid % 16],
>;

type PairRows<Tok> = DmTensor<
    bf16,
    Chip,
    RingCluster,
    RingSlice,
    m![{ PairRowsOf<Tok> }, Hid / 768, Hid % 96 / 16, Hid / 96 % 8, Hid % 16],
>;

fn down_in_pairs<Tok: TokenBucket>(
    device: &mut Device,
    hidden: &super::Hidden<FiveSamples<Tok>, bf16>,
    weight: HbmTensorView<'_, bf16, Chip, DownShape>,
) -> Samples<Tok, bf16> {
    let rows: HiddenRows<Tok> = projection::gather_hidden::<FiveSamples<Tok>>(device, hidden);
    let weight: DownWeight = weight.to_dm(&mut device.tdma);
    let mut update: Samples<Tok, bf16> = DmTensor::new();
    let mut pair: PairRows<Tok> = DmTensor::new();
    fill_pair(device, &rows, &mut pair, 0, 0);
    fill_pair(device, &rows, &mut pair, 1, 1);
    let sums = down_pair(device, pair, &weight);
    store_pair(device, &sums, &mut update, 0, 0);
    store_pair(device, &sums, &mut update, 1, 1);
    let mut pair: PairRows<Tok> = DmTensor::new();
    fill_pair(device, &rows, &mut pair, 2, 0);
    fill_pair(device, &rows, &mut pair, 3, 1);
    let sums = down_pair(device, pair, &weight);
    store_pair(device, &sums, &mut update, 0, 2);
    store_pair(device, &sums, &mut update, 1, 3);
    let mut pair: PairRows<Tok> = DmTensor::new();
    pair.view_mut().memset(const { bf16::from_f32(0.) }, &mut device.sub);
    fill_pair(device, &rows, &mut pair, 4, 0);
    let sums = down_pair(device, pair, &weight);
    store_pair(device, &sums, &mut update, 0, 4);
    update
}

fn fill_pair<Tok: TokenBucket>(
    device: &mut Device,
    rows: &HiddenRows<Tok>,
    pair: &mut PairRows<Tok>,
    sample: usize,
    place: usize,
) {
    device
        .main
        .begin(rows.view().tile::<m![Sample], 1, m![1 # 5, Tok / 32, Hid / 768, Hid % 96 / 16, Hid / 96 % 8, Hid % 16]>(sample))
        .fetch::<m![Tok / 32, Hid / 768, Hid % 96 / 16, Hid / 96 % 8], m![Hid % 16]>()
        .collect::<m![Tok / 32, Hid / 768, Hid % 96 / 16, Hid / 96 % 8], m![Hid % 16]>()
        .commit_trim::<m![Hid % 16]>()
        .commit_view(pair.view_mut().tile::<m![SamplePair], 1, m![1 #{!} 2, Tok / 32, Hid / 768, Hid % 96 / 16, Hid / 96 % 8, Hid % 16]>(place));
}

fn down_pair<Tok: TokenBucket>(
    device: &mut Device,
    pair: PairRows<Tok>,
    weight: &DownWeight,
) -> DmTensor<bf16, Chip, RingCluster, RingSlice, m![{ PairRowsOf<Tok> }, Outputs]> {
    let cache = transition::cache_hidden::<SamplePairs<Tok>, _>(device, &pair);
    let sums = transition::contract_down::<SamplePairs<Tok>>(device, &cache, weight);
    projection::transpose::<SamplePairs<Tok>, Outputs>(device, &sums)
}

fn store_pair<Tok: TokenBucket>(
    device: &mut Device,
    sums: &DmTensor<bf16, Chip, RingCluster, RingSlice, m![{ PairRowsOf<Tok> }, Outputs]>,
    update: &mut Samples<Tok, bf16>,
    place: usize,
    sample: usize,
) {
    let rows: DmTensor<bf16, Chip, RingCluster, RingSlice, m![Tok / 32, Outputs]> = device
        .main
        .begin(sums.view().tile::<m![SamplePair], 1, m![1 # 2, Tok / 32, Outputs]>(place))
        .fetch::<m![Tok / 32, Outputs / 16], m![Outputs % 16]>()
        .collect::<m![Tok / 32, Outputs / 16], m![Outputs % 16]>()
        .commit_trim::<m![Outputs % 16]>()
        .commit();
    let rows: TokShard<Tok, bf16> = unsafe { rows.reshape() };
    device
        .main
        .begin(rows.view())
        .fetch::<m![Tok / 32, Ch % 48 / 16], m![Ch % 16]>()
        .collect::<m![Tok / 32, Ch % 48 / 16], m![Ch % 16]>()
        .commit_trim::<m![Ch % 16]>()
        .commit_view(update.view_mut().tile::<m![Sample], 1, m![1 #{!} 5, Tok / 32, Ch % 48]>(sample));
}

/// `x + f32(bf16(update ⊙ gate))` of five samples: the product is rounded to BF16 once, then the residual add is FP32.
fn gate_residual<Tok: TokenBucket>(
    device: &mut Device,
    state: &Samples<Tok, f32>,
    update: &Samples<Tok, bf16>,
    gate: &TokShard<Tok, bf16>,
) -> Samples<Tok, f32> {
    let product = Multiply::<SampleRows<Tok>, Block<m![Ch % 48], Registered>>::new().forward(device, (update, gate));
    let state: VrfTensor<f32, Chip, m![Ch / 384], m![Ch / 48 % 8, Tok % 32], m![Sample, Tok / 32, Ch % 48]> = device
        .sub
        .begin(state.view())
        .fetch::<m![Sample, Tok / 32, Ch % 48 / 8], m![Ch % 8]>()
        .collect::<m![Sample, Tok / 32, Ch % 48 / 8], m![Ch % 8]>()
        .to_vrf();
    device
        .main
        .begin(product.view())
        .fetch::<m![Sample, Tok / 32, Ch % 48 / 16], m![Ch % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Sample, Tok / 32, Ch % 48 / 8], m![Ch % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &state)
        .vector_final()
        .commit_trim::<m![Ch % 8]>()
        .commit()
}
