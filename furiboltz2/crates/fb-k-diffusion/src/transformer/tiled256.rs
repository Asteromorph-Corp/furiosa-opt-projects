//! 256-token tiled online-softmax `DiffusionTransformerLayer` kernels (`N = 256 * k`, `N > 512`): [`project_tile`],
//! [`attend_online_step`] (FlashAttention-2 FP32 online softmax over one 256-key tile) and [`finish_and_transition`].
//! Each has a faithful form (`--precision faithful`, [`super::faithful`]) that hands over FP32 queries and gates and
//! the two BF16 halves of the keys and values, and rounds nothing.
use super::attention::{self, broadcast_keys, heads_to_shard_rounded, ring_to_heads, section};
use super::faithful::{self, FaithfulLayer};
use super::n256::{Key, Tok};
use super::projection::{self, Outputs};
use super::{
    BiasPack, ConditioningWeights, Layer, Mask, OneSample, Operands, Terms, TokenPrecision, Track, layer_bias,
};
use crate::kernel::ops_diffusion_attention::token::{
    self, BiasDm, Cl as HeadCluster, Dim, KvOperandDm, MaskDm, ProjectedDm, Sl as HeadSlice,
};
use crate::kernel::ops_diffusion_step::{to_bf16, widen};
use crate::kernel::ops_diffusion_step_layout::{Ch, Chip, Head, KeyMask, TokShard};
use fb_prim::nn::precision::{Faithful, Fast, Halves, Precision};
use furiosa_opt_std::prelude::*;

pub type HeadTile = HbmTensor<bf16, Chip, m![Head / 8, Head % 8, Tok % 32, Tok / 32, Dim]>;
pub type AccTile = HbmTensor<f32, Chip, m![Head / 8, Head % 8, Tok % 32, Tok / 32, Dim]>;
axes![StatisticLanes = 8];

/// One value per query in the first of eight lanes, the `1 # 8` rows the vector engine reads; the lanes are an axis so
/// that a store writes whole 32-byte rows instead of partial HBM writes.
pub type StatTile = HbmTensor<f32, Chip, m![Head / 8, Head % 8, Tok % 32, Tok / 32, StatisticLanes]>;

#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn project_tile(
    device: &mut Device,
    a: &Track<Tok>,
    s: &Track<Tok>,
    weights: &Layer<Tok>,
    conditioning: &ConditioningWeights,
    q_out: &mut HeadTile,
    k_out: &mut HeadTile,
    v_out: &mut HeadTile,
    g_out: &mut HeadTile,
) {
    let a: TokShard<Tok, f32> = a.to_dm(&mut device.tdma);
    let terms = Terms::new(device, s, conditioning);
    let normalized = Fast::attention_input(device, &a, &terms);

    let projections = weights.pair_bias_attn.proj_qkvg.view();
    let query_bias = weights.pair_bias_attn.proj_q_bias.view();
    let rows_bf16 = to_bf16(device, &normalized);
    let cache = projection::cache_rows::<OneSample<Tok>, _>(device, rows_bf16);

    let queries =
        projection::contract_biased::<OneSample<Tok>>(device, &cache, section(&projections, 0), query_bias);
    let queries = ring_to_heads::<Tok>(device, &queries);
    queries
        .view()
        .to_hbm_view(&mut device.tdma, q_out.view_mut());

    let keys =
        projection::contract_rounded::<OneSample<Tok>, Outputs, Ch>(device, &cache, section(&projections, 1));
    let keys = ring_to_heads::<Tok>(device, &keys);
    keys.view()
        .to_hbm_view(&mut device.tdma, k_out.view_mut());

    let values =
        projection::contract_rounded::<OneSample<Tok>, Outputs, Ch>(device, &cache, section(&projections, 2));
    let values = ring_to_heads::<Tok>(device, &values);
    values
        .view()
        .to_hbm_view(&mut device.tdma, v_out.view_mut());

    let gates =
        projection::contract_rounded::<OneSample<Tok>, Outputs, Ch>(device, &cache, section(&projections, 3));
    let gates = ring_to_heads::<Tok>(device, &gates);
    gates
        .view()
        .to_hbm_view(&mut device.tdma, g_out.view_mut());
}

pub trait TiledPrecision: Precision {
    type ProjectedTile;
    type KeyTile;
    type Operand;

    fn queries(device: &mut Device, tile: &Self::ProjectedTile) -> ProjectedDm<Tok>;
    fn keys(device: &mut Device, tile: &Self::KeyTile) -> Self::Operand;
    fn scores(device: &mut Device, queries: &ProjectedDm<Tok>, keys: &Self::Operand) -> BiasDm<Tok, Key>;
    fn scaled(device: &mut Device, scores: &BiasDm<Tok, Key>) -> BiasDm<Tok, Key>;
    fn context_sums(device: &mut Device, probabilities: &BiasDm<Tok, Key>, values: &Self::Operand) -> ProjectedDm<Tok>;
}

impl TiledPrecision for Fast {
    type ProjectedTile = HeadTile;
    type KeyTile = HeadTile;
    type Operand = KvOperandDm<Tok, Key>;

    fn queries(device: &mut Device, tile: &HeadTile) -> ProjectedDm<Tok> {
        let q_bf16: attention::Heads<OneSample<Tok>, bf16> = tile.to_dm(&mut device.tdma);
        device
            .sub
            .begin(q_bf16.view())
            .fetch::<m![Tok / 32, Dim / 16], m![Dim % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Tok / 32, Dim / 8], m![Dim % 8]>()
            .commit_trim::<m![Dim % 8]>()
            .commit()
    }

    fn keys(device: &mut Device, tile: &HeadTile) -> Self::Operand {
        let k_bf16: attention::Heads<OneSample<Tok>, bf16> = tile.to_dm(&mut device.tdma);
        broadcast_keys::<Tok, Key>(device, k_bf16)
    }

    fn scores(device: &mut Device, queries: &ProjectedDm<Tok>, keys: &Self::Operand) -> BiasDm<Tok, Key> {
        token::scores::<Tok, Key>(device, queries, keys)
    }

    /// `f32(bf16(s / √48))`: [`token::scale_scores`] with its rounding to BF16 in the same vector pass.
    fn scaled(device: &mut Device, scores: &BiasDm<Tok, Key>) -> BiasDm<Tok, Key> {
        let scaled_bf16: DmTensor<bf16, Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, Key]> = device
            .main
            .begin(scores.view())
            .fetch::<m![Tok / 32, Key / 8], m![Key % 8]>()
            .collect::<m![Tok / 32, Key / 8], m![Key % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Tok / 32, Key / 4], m![Key % 4]>()
            .vector_fp_div(6.928_203_f32)
            .vector_widen_concat::<m![Tok / 32, Key / 8], m![Key % 8]>()
            .vector_final()
            .cast::<bf16, m![Key % 8 # 16]>()
            .commit_trim::<m![Key % 8]>()
            .commit();
        device
            .sub
            .begin(scaled_bf16.view())
            .fetch::<m![Tok / 32, Key / 16], m![Key % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Tok / 32, Key / 8], m![Key % 8]>()
            .commit_trim::<m![Key % 8]>()
            .commit()
    }

    fn context_sums(device: &mut Device, probabilities: &BiasDm<Tok, Key>, values: &Self::Operand) -> ProjectedDm<Tok> {
        token::context_sums::<Tok, Key>(device, probabilities, values)
    }
}

impl TiledPrecision for Faithful {
    type ProjectedTile = AccTile;
    type KeyTile = Halves<HeadTile>;
    type Operand = (KvOperandDm<Tok, Key>, KvOperandDm<Tok, Key>);

    fn queries(device: &mut Device, tile: &AccTile) -> ProjectedDm<Tok> {
        tile.to_dm(&mut device.tdma)
    }

    fn keys(device: &mut Device, tile: &Halves<HeadTile>) -> Self::Operand {
        (<Fast as TiledPrecision>::keys(device, &tile.high), <Fast as TiledPrecision>::keys(device, &tile.low))
    }

    fn scores(device: &mut Device, queries: &ProjectedDm<Tok>, keys: &Self::Operand) -> BiasDm<Tok, Key> {
        token::faithful_scores::<Tok, Key>(device, queries, keys)
    }

    fn scaled(device: &mut Device, scores: &BiasDm<Tok, Key>) -> BiasDm<Tok, Key> {
        token::scale_scores::<Tok, Key>(device, scores)
    }

    fn context_sums(device: &mut Device, probabilities: &BiasDm<Tok, Key>, values: &Self::Operand) -> ProjectedDm<Tok> {
        token::faithful_context::<Tok, Key>(device, probabilities, values)
    }
}

#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn attend_online_step(
    device: &mut Device,
    q_tile: &HeadTile,
    k_tile: &HeadTile,
    v_tile: &HeadTile,
    bias_pack: &BiasPack<Tok, Key>,
    layer_index: &HbmScalar<usize>,
    mask: &Mask<Key>,
    prev_acc: &AccTile,
    prev_max: &StatTile,
    prev_sum: &StatTile,
    next_acc: &mut AccTile,
    next_max: &mut StatTile,
    next_sum: &mut StatTile,
) {
    online_step::<Fast>(
        device, q_tile, k_tile, v_tile, bias_pack, layer_index, mask, prev_acc, prev_max, prev_sum, next_acc, next_max,
        next_sum,
    )
}

#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn faithful_attend_online_step(
    device: &mut Device,
    q_tile: &AccTile,
    k_tile: &Halves<HeadTile>,
    v_tile: &Halves<HeadTile>,
    bias_pack: &BiasPack<Tok, Key>,
    layer_index: &HbmScalar<usize>,
    mask: &Mask<Key>,
    prev_acc: &AccTile,
    prev_max: &StatTile,
    prev_sum: &StatTile,
    next_acc: &mut AccTile,
    next_max: &mut StatTile,
    next_sum: &mut StatTile,
) {
    online_step::<Faithful>(
        device, q_tile, k_tile, v_tile, bias_pack, layer_index, mask, prev_acc, prev_max, prev_sum, next_acc, next_max,
        next_sum,
    )
}

#[allow(clippy::too_many_arguments)]
fn online_step<P: TiledPrecision>(
    device: &mut Device,
    q_tile: &P::ProjectedTile,
    k_tile: &P::KeyTile,
    v_tile: &P::KeyTile,
    bias_pack: &BiasPack<Tok, Key>,
    layer_index: &HbmScalar<usize>,
    mask: &Mask<Key>,
    prev_acc: &AccTile,
    prev_max: &StatTile,
    prev_sum: &StatTile,
    next_acc: &mut AccTile,
    next_max: &mut StatTile,
    next_sum: &mut StatTile,
) {
    let index = layer_index.to_spm(&mut device.tdma);
    let bias = layer_bias::<Tok, Key>(device, bias_pack, index);
    let mask_dm: KeyMask<Key> = mask.to_dm(&mut device.tdma);
    let mask_dm: MaskDm<Tok, Key> = unsafe { mask_dm.reshape() };

    let q_f32 = P::queries(device, q_tile);
    let keys = P::keys(device, k_tile);
    let values = P::keys(device, v_tile);

    let scores = P::scores(device, &q_f32, &keys);

    let mask_bias: VrfTensor<f32, Chip, HeadCluster, HeadSlice<Tok>, m![Key]> = device
        .sub
        .begin(mask_dm.view())
        .fetch::<m![Key / 8], m![Key % 8]>()
        .collect::<m![Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Key / 4], m![Key % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, 1.0f32)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1e6f32)
        .vector_widen_concat::<m![Key / 8], m![Key % 8]>()
        .vector_final()
        .to_vrf();
    let scaled_f32 = P::scaled(device, &scores);
    let logits: BiasDm<Tok, Key> = device
        .main
        .begin_interleaved::<Operands, _, _, _, _, _>(scaled_f32.view(), bias.view())
        .fetch::<m![Tok / 32, Key / 8, Operands], m![Key % 8]>()
        .collect::<m![Tok / 32, Key / 8, Operands], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Operands, m![Tok / 32, Key / 8]>()
        .vector_narrow_split::<m![Tok / 32, Key / 4], m![Key % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![Tok / 32, Key / 8], m![Key % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, &mask_bias)
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit();

    let prev_acc_dm: ProjectedDm<Tok> = prev_acc.to_dm(&mut device.tdma);
    let prev_max_rows: DmTensor<f32, Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, StatisticLanes]> =
        prev_max.to_dm(&mut device.tdma);
    let prev_sum_rows: DmTensor<f32, Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, StatisticLanes]> =
        prev_sum.to_dm(&mut device.tdma);
    // SAFETY: the same 32-byte rows, the statistic in the first lane.
    let prev_max_dm: DmTensor<f32, Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, 1 # 8]> =
        unsafe { prev_max_rows.reshape() };
    let prev_sum_dm: DmTensor<f32, Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, 1 # 8]> =
        unsafe { prev_sum_rows.reshape() };

    let prev_max_vrf: VrfTensor<f32, Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, 1 # 8]> =
        device
            .sub
            .begin(prev_max_dm.view())
            .fetch::<m![Tok / 32], m![1 # 8]>()
            .collect::<m![Tok / 32], m![1 # 8]>()
            .to_vrf();
    let new_max_dm: DmTensor<f32, Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, 1 # 8]> = device
        .main
        .begin(logits.view())
        .fetch::<m![Tok / 32, Key / 8], m![Key % 8]>()
        .collect::<m![Tok / 32, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tok / 32, Key / 4], m![Key % 4]>()
        .vector_intra_slice_reduce::<Key, m![Tok / 32], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, &prev_max_vrf)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: the same 32-byte rows; storing all eight lanes writes whole rows.
    unsafe {
        new_max_dm
            .view()
            .reshape::<Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, StatisticLanes]>()
    }
    .to_hbm_view(&mut device.tdma, next_max.view_mut());
    let new_max_vrf: VrfTensor<f32, Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, 1 # 8]> =
        device
            .sub
            .begin(new_max_dm.view())
            .fetch::<m![Tok / 32], m![1 # 8]>()
            .collect::<m![Tok / 32], m![1 # 8]>()
            .to_vrf();

    let alpha_vrf: VrfTensor<f32, Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, 1 # 8]> = device
        .main
        .begin(prev_max_dm.view())
        .fetch::<m![Tok / 32], m![1 # 8]>()
        .collect::<m![Tok / 32], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);

    let unnorm_exp: BiasDm<Tok, Key> = device
        .main
        .begin(logits.view())
        .fetch::<m![Tok / 32, Key / 8], m![Key % 8]>()
        .collect::<m![Tok / 32, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tok / 32, Key / 4], m![Key % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Tok / 32, Key / 8], m![Key % 8]>()
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit();

    let tile_sum_vrf: VrfTensor<f32, Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, 1 # 8]> =
        device
            .main
            .begin(unnorm_exp.view())
            .fetch::<m![Tok / 32, Key / 8], m![Key % 8]>()
            .collect::<m![Tok / 32, Key / 8], m![Key % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Tok / 32, Key / 4], m![Key % 4]>()
            .vector_intra_slice_reduce::<Key, m![Tok / 32], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);

    let next_sum_dm: DmTensor<f32, Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, 1 # 8]> = device
        .main
        .begin(prev_sum_dm.view())
        .fetch::<m![Tok / 32], m![1 # 8]>()
        .collect::<m![Tok / 32], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, &tile_sum_vrf)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: the same 32-byte rows; storing all eight lanes writes whole rows.
    unsafe {
        next_sum_dm
            .view()
            .reshape::<Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, StatisticLanes]>()
    }
    .to_hbm_view(&mut device.tdma, next_sum.view_mut());

    let tile_out = P::context_sums(device, &unnorm_exp, &values);
    let scaled_prev: ProjectedDm<Tok> = device
        .main
        .begin(prev_acc_dm.view())
        .fetch::<m![Tok / 32, Dim / 8], m![Dim % 8]>()
        .collect::<m![Tok / 32, Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tok / 32, Dim / 4], m![Dim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
        .vector_widen_concat::<m![Tok / 32, Dim / 8], m![Dim % 8]>()
        .vector_final()
        .commit_trim::<m![Dim % 8]>()
        .commit();
    let next_acc_dm: ProjectedDm<Tok> = device
        .main
        .begin_interleaved::<Operands, _, _, _, _, _>(scaled_prev.view(), tile_out.view())
        .fetch::<m![Tok / 32, Dim / 8, Operands], m![Dim % 8]>()
        .collect::<m![Tok / 32, Dim / 8, Operands], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Operands, m![Tok / 32, Dim / 8]>()
        .vector_clip_zip(ClipBinaryOpF32::Add)
        .vector_final()
        .commit_trim::<m![Dim % 8]>()
        .commit();
    next_acc_dm
        .view()
        .to_hbm_view(&mut device.tdma, next_acc.view_mut());
}

#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn finish_and_transition(
    device: &mut Device,
    a: &Track<Tok>,
    s: &Track<Tok>,
    g_tile: &HeadTile,
    acc: &AccTile,
    row_sum: &StatTile,
    weights: &Layer<Tok>,
    conditioning: &ConditioningWeights,
    out: &mut Track<Tok>,
) {
    let a: TokShard<Tok, f32> = a.to_dm(&mut device.tdma);
    let terms = Terms::new(device, s, conditioning);

    let acc_dm: ProjectedDm<Tok> = acc.to_dm(&mut device.tdma);
    let sum_vrf = row_sums(device, row_sum);
    // `acc / row_sum` rounds to BF16 in the same vector pass; the faithful kernel runs the division without the cast.
    let context_bf16: attention::Heads<OneSample<Tok>, bf16> = device
        .main
        .begin(acc_dm.view())
        .fetch::<m![Tok / 32, Dim / 8], m![Dim % 8]>()
        .collect::<m![Tok / 32, Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tok / 32, Dim / 4], m![Dim % 4]>()
        .vector_fp_div(&sum_vrf)
        .vector_widen_concat::<m![Tok / 32, Dim / 8], m![Dim % 8]>()
        .vector_final()
        .cast::<bf16, m![Dim % 8 # 16]>()
        .commit_trim::<m![Dim % 8]>()
        .commit();
    let context_f32: ProjectedDm<Tok> = device
        .sub
        .begin(context_bf16.view())
        .fetch::<m![Tok / 32, Dim / 16], m![Dim % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tok / 32, Dim / 8], m![Dim % 8]>()
        .commit_trim::<m![Dim % 8]>()
        .commit();

    let g_bf16: attention::Heads<OneSample<Tok>, bf16> = g_tile.to_dm(&mut device.tdma);
    let g_f32: ProjectedDm<Tok> = device
        .sub
        .begin(g_bf16.view())
        .fetch::<m![Tok / 32, Dim / 16], m![Dim % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tok / 32, Dim / 8], m![Dim % 8]>()
        .commit_trim::<m![Dim % 8]>()
        .commit();

    let gated = token::gate::<Tok>(device, &context_f32, &g_f32);
    let gated_shard = heads_to_shard_rounded::<Tok>(device, &gated);
    let gathered = projection::gather::<OneSample<Tok>>(device, &gated_shard);
    let gathered = projection::in_gathered_order::<OneSample<Tok>>(gathered);
    let cache = projection::cache_gathered::<OneSample<Tok>, _>(device, gathered);
    let update = projection::project_gathered::<OneSample<Tok>>(
        device,
        &cache,
        weights.pair_bias_attn.proj_o.view(),
    );
    let update = widen(device, &update);

    let final_a = Fast::residual_and_transition(device, &a, &update, &terms, (weights, conditioning));
    final_a.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

fn row_sums(device: &mut Device, row_sum: &StatTile) -> VrfTensor<f32, Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, 1 # 8]> {
    let sum_rows: DmTensor<f32, Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, StatisticLanes]> =
        row_sum.to_dm(&mut device.tdma);
    // SAFETY: the same 32-byte rows, the sum in the first lane.
    let sum_dm: DmTensor<f32, Chip, HeadCluster, HeadSlice<Tok>, m![Tok / 32, 1 # 8]> =
        unsafe { sum_rows.reshape() };
    device
        .sub
        .begin(sum_dm.view())
        .fetch::<m![Tok / 32], m![1 # 8]>()
        .collect::<m![Tok / 32], m![1 # 8]>()
        .to_vrf()
}

fn store_halves(
    device: &mut Device,
    (high, low): (attention::Heads<OneSample<Tok>, bf16>, attention::Heads<OneSample<Tok>, bf16>),
    out: &mut Halves<HeadTile>,
) {
    high.view().to_hbm_view(&mut device.tdma, out.high.view_mut());
    low.view().to_hbm_view(&mut device.tdma, out.low.view_mut());
}

#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn faithful_project_tile(
    device: &mut Device,
    a: &Track<Tok>,
    s: &Track<Tok>,
    weights: &FaithfulLayer,
    q_out: &mut AccTile,
    k_out: &mut Halves<HeadTile>,
    v_out: &mut Halves<HeadTile>,
    g_out: &mut AccTile,
) {
    let a: TokShard<Tok, f32> = a.to_dm(&mut device.tdma);
    let terms = faithful::Terms::new(device, s, weights);
    let normalized = Faithful::attention_input(device, &a, &terms);
    let projected = faithful::project_heads(device, &normalized, weights);
    projected.queries.view().to_hbm_view(&mut device.tdma, q_out.view_mut());
    let keys = faithful::head_halves::<Tok>(device, projected.keys);
    store_halves(device, keys, k_out);
    let values = faithful::head_halves::<Tok>(device, projected.values);
    store_halves(device, values, v_out);
    projected.gates.view().to_hbm_view(&mut device.tdma, g_out.view_mut());
}

#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn faithful_finish_and_transition(
    device: &mut Device,
    a: &Track<Tok>,
    s: &Track<Tok>,
    g_tile: &AccTile,
    acc: &AccTile,
    row_sum: &StatTile,
    weights: &FaithfulLayer,
    out: &mut Track<Tok>,
) {
    let a: TokShard<Tok, f32> = a.to_dm(&mut device.tdma);
    let terms = faithful::Terms::new(device, s, weights);
    let acc: ProjectedDm<Tok> = acc.to_dm(&mut device.tdma);
    let sums = row_sums(device, row_sum);
    // `acc / row_sum` without the rounding to BF16 that [`finish_and_transition`] fuses into the same vector pass.
    let context: ProjectedDm<Tok> = device
        .main
        .begin(acc.view())
        .fetch::<m![Tok / 32, Dim / 8], m![Dim % 8]>()
        .collect::<m![Tok / 32, Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tok / 32, Dim / 4], m![Dim % 4]>()
        .vector_fp_div(&sums)
        .vector_widen_concat::<m![Tok / 32, Dim / 8], m![Dim % 8]>()
        .vector_final()
        .commit_trim::<m![Dim % 8]>()
        .commit();
    let gates: ProjectedDm<Tok> = g_tile.to_dm(&mut device.tdma);
    let gated = token::faithful_gate::<Tok>(device, &context, &gates);
    let update = faithful::output_projection::<Tok>(device, unsafe { gated.reshape() }, weights);
    let a = Faithful::residual_and_transition(device, &a, &update, &terms, weights);
    a.view().to_hbm_view(&mut device.tdma, out.view_mut());
}
