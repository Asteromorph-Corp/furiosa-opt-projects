//! The token side of one diffusion step: the single conditioning, `s_to_a`, `a_norm`, and the AdaLN, gate and
//! conditioned-transition passes of the transformer layer (`transformersv2.py`). BF16 operands meet in the contraction
//! engine with FP32 sums; all other operations and stored state stay FP32, rounding to BF16 where CPU autocast rounds.
use super::ops_diffusion_step_layout::{Ch, Chip, Grp, Hid, HidRep, HidShard, TokRep, TokShard};
use fb_prim::nn::precision::Halves;
use fb_prim::{
    ve_add_bias_bf16, ve_cast_bf16, ve_norm_affine, ve_normalize_rows, ve_row_mean,
    ve_row_square_sum, ve_row_std, ve_to_vrf, ve_unary_f32, ve_widen_f32, ve_zip_to_bf16,
};
use furiosa_opt_std::prelude::*;

axes![
    Chunks2 = 2,
    Chunks3 = 3,
    Chunks4 = 4,
    Lanes8 = 8,
    Lanes16 = 16,
    Lanes24 = 24,
    Two = 2,
    FourierChannels = 256,
    QuarterBlock = 32,
    SingleWidth = 384,
];
pub type RepClusters = m![Grp / 8];
pub type RepSlices<Tok> = m![Grp % 8, Tok % 32];
/// furiosa-opt 0.10.0 refuses a vector broadcast `to_dm` straight into `RepClusters`/`RepSlices`: load under
/// equal-size anonymous broadcasts (`m![N]`), then relabel.
pub type RepClusterBroadcast = m![2];
pub type RepSliceBroadcast = m![256];
pub type ShardClusters = m![Ch / 384];
pub type ShardSlices<Tok> = m![Ch / 48 % 8, Tok % 32];
pub type HiddenClusters = m![Hid / 768];
pub type HiddenSlices<Tok> = m![Hid / 96 % 8, Tok % 32];
pub type RowStat<Tok> = VrfTensor<f32, Chip, RepClusters, RepSlices<Tok>, m![Tok / 32, 1 # 8]>;
pub type ShardRowStat<Tok> = VrfTensor<f32, Chip, ShardClusters, ShardSlices<Tok>, m![Tok / 32, 1 # 8]>;

pub type W768 = HbmTensor<bf16, Chip, m![Grp, Chunks2, Lanes24, Ch]>;
pub type W1536 = HbmTensor<bf16, Chip, m![Grp, Chunks4, Lanes24, Ch]>;
pub type WDown = HbmTensor<bf16, Chip, m![Grp, Chunks3, Lanes16, Hid]>;
pub type Vec768 = HbmTensor<f32, Chip, m![Ch]>;
pub type Track<Tok> = HbmTensor<f32, Chip, m![Tok, Ch]>;
pub type AdaLnParams = (Vec768, W768, Vec768, W768);

pub fn gather<Tok: AxisName>(device: &mut Device, input: &TokShard<Tok, f32>) -> TokRep<Tok, f32> {
    let mut hbm_buf = HbmTensor::<f32, Chip, m![Tok, Ch]>::new();
    input.view().to_hbm_view(&mut device.tdma, hbm_buf.view_mut());
    hbm_buf.to_dm(&mut device.tdma)
}

pub fn gather_hid<Tok: AxisName>(device: &mut Device, input: &HidShard<Tok, f32>) -> HidRep<Tok, f32> {
    let mut hbm_buf = HbmTensor::<f32, Chip, m![Tok, Hid]>::new();
    input.view().to_hbm_view(&mut device.tdma, hbm_buf.view_mut());
    hbm_buf.to_dm(&mut device.tdma)
}

pub fn row_stats<Tok: AxisName>(device: &mut Device, rows: &TokRep<Tok, f32>) -> (RowStat<Tok>, RowStat<Tok>) {
    let mean_vrf: RowStat<Tok> = ve_row_mean!(device.main, rows.view(), f32, [Tok / 32], Ch, to_vrf &mut device.sub);
    let var: DmTensor<f32, Chip, RepClusters, RepSlices<Tok>, m![Tok / 32, 1 # 8]> =
        ve_row_square_sum!(device.main, rows.view(), &mean_vrf, f32, [Tok / 32], Ch);
    let std_vrf: RowStat<Tok> = ve_row_std!(device.main, var.view(), [Tok / 32], Ch, 1e-5f32, to_vrf &mut device.sub);
    (mean_vrf, std_vrf)
}

fn channel_registers<Tok: AxisName>(device: &mut Device, vector: &Vec768) -> VrfTensor<f32, Chip, RepClusters, RepSlices<Tok>, m![Ch]> {
    let vector_dm: DmTensor<f32, Chip, RepClusters, RepSlices<Tok>, m![Ch]> =
        unsafe { vector.to_dm::<RepClusterBroadcast, RepSliceBroadcast, m![Ch]>(&mut device.tdma).reshape() };
    ve_to_vrf!(device.sub, vector_dm.view(), [Ch / 8], [Ch % 8])
}

pub fn norm_scaled<Tok: AxisName>(device: &mut Device, single: &TokRep<Tok, f32>, gamma: &Vec768) -> TokRep<Tok, bf16> {
    let (mean_vrf, std_vrf) = row_stats(device, single);
    let gamma_vrf = channel_registers::<Tok>(device, gamma);
    ve_norm_affine!(device.main, single.view(), &mean_vrf, &std_vrf, gamma &gamma_vrf, f32 -> bf16, [Tok / 32], [Ch], Ch)
}

pub fn norm_scaled_unrounded<Tok: AxisName>(device: &mut Device, single: &TokRep<Tok, f32>, gamma: &Vec768) -> TokRep<Tok, f32> {
    let (mean_vrf, std_vrf) = row_stats(device, single);
    let gamma_vrf = channel_registers::<Tok>(device, gamma);
    ve_norm_affine!(device.main, single.view(), &mean_vrf, &std_vrf, gamma &gamma_vrf, f32 -> f32, [Tok / 32], [Ch], Ch)
}

pub fn to_bf16<Tok: AxisName>(device: &mut Device, input: &TokRep<Tok, f32>) -> TokRep<Tok, bf16> {
    ve_cast_bf16!(device.main, input.view(), [Tok / 32], Ch)
}

type WeightChunk<Tok, K, OutLanes> = TrfTensor<bf16, Chip, RepClusters, RepSlices<Tok>, m![OutLanes % 8], m![OutLanes / 8, K]>;

type GemmOutput<T, Tok, OutChunks, OutLanes> = DmTensor<T, Chip, RepClusters, RepSlices<Tok>, m![Tok / 32, OutChunks, OutLanes]>;

fn load_weight_chunk<Tok: AxisName, K: AxisName, OutChunks: AxisName, OutLanes: AxisName>(
    device: &mut Device,
    weights: &DmTensor<bf16, Chip, RepClusters, RepSlices<Tok>, m![OutChunks, OutLanes, K]>,
    chunk: usize,
) -> WeightChunk<Tok, K, OutLanes> {
    device
        .sub
        .begin(weights.view().tile::<m![OutChunks], 1, m![1 # OutChunks, OutLanes, K]>(chunk))
        .fetch::<m![OutLanes % 8, OutLanes / 8, K / 16], m![K % 16]>()
        .collect::<m![OutLanes % 8, OutLanes / 8, K / 16], m![K % 16]>()
        .to_trf()
}

pub(crate) fn gemm<Tok: AxisName, K: AxisName, OutChunks: AxisName, OutLanes: AxisName>(
    device: &mut Device,
    input: &DmTensor<bf16, Chip, RepClusters, RepSlices<Tok>, m![Tok / 32, K]>,
    weight: &HbmTensor<bf16, Chip, m![Grp, OutChunks, OutLanes, K]>,
) -> GemmOutput<f32, Tok, OutChunks, OutLanes> {
    let weights: DmTensor<bf16, Chip, RepClusters, RepSlices<Tok>, m![OutChunks, OutLanes, K]> = weight.to_dm(&mut device.tdma);
    let mut output: GemmOutput<f32, Tok, OutChunks, OutLanes> = DmTensor::new();
    #[unroll]
    for chunk in 0..OutChunks::SIZE {
        let weight_trf = load_weight_chunk::<Tok, K, OutChunks, OutLanes>(device, &weights, chunk);
        device
            .main
            .begin(input.view())
            .fetch::<m![Tok / 32, K / 16], m![K % 16]>()
            .collect::<m![Tok / 32, K / 16], m![K % 16]>()
            .contract_outer::<m![Tok / 32, K / 32, OutLanes / 8], m![K % 32], _, _, _>(&weight_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![Tok / 32, OutLanes / 8]>()
            .contract_lane::<m![Tok / 32, OutLanes / 8], m![OutLanes % 8]>(LaneMode::Interleaved)
            .commit_trim::<m![OutLanes % 8]>()
            .commit_view(output.view_mut().tile::<m![OutChunks], 1, m![Tok / 32, 1 #{!} OutChunks, OutLanes]>(chunk));
    }
    output
}

pub(crate) fn gemm_rounded<Tok: AxisName, K: AxisName, OutChunks: AxisName, OutLanes: AxisName>(
    device: &mut Device,
    input: &DmTensor<bf16, Chip, RepClusters, RepSlices<Tok>, m![Tok / 32, K]>,
    weight: &HbmTensor<bf16, Chip, m![Grp, OutChunks, OutLanes, K]>,
) -> GemmOutput<bf16, Tok, OutChunks, OutLanes> {
    let weights: DmTensor<bf16, Chip, RepClusters, RepSlices<Tok>, m![OutChunks, OutLanes, K]> = weight.to_dm(&mut device.tdma);
    let mut output: GemmOutput<bf16, Tok, OutChunks, OutLanes> = DmTensor::new();
    #[unroll]
    for chunk in 0..OutChunks::SIZE {
        let weight_trf = load_weight_chunk::<Tok, K, OutChunks, OutLanes>(device, &weights, chunk);
        device
            .main
            .begin(input.view())
            .fetch::<m![Tok / 32, K / 16], m![K % 16]>()
            .collect::<m![Tok / 32, K / 16], m![K % 16]>()
            .contract_outer::<m![Tok / 32, K / 32, OutLanes / 8], m![K % 32], _, _, _>(&weight_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![Tok / 32, OutLanes / 8]>()
            .contract_lane::<m![Tok / 32, OutLanes / 8], m![OutLanes % 8]>(LaneMode::Interleaved)
            .cast::<bf16, m![OutLanes % 8 # 16]>()
            .commit_trim::<m![OutLanes % 8]>()
            .commit_view(output.view_mut().tile::<m![OutChunks], 1, m![Tok / 32, 1 #{!} OutChunks, OutLanes]>(chunk));
    }
    output
}

pub fn linear768<Tok: AxisName>(device: &mut Device, input: &TokRep<Tok, bf16>, weights: &W768) -> TokShard<Tok, f32> {
    let output = gemm::<Tok, Ch, Chunks2, Lanes24>(device, input, weights);
    unsafe { output.reshape() }
}

pub fn linear1536<Tok: AxisName>(device: &mut Device, input: &TokRep<Tok, bf16>, weights: &W1536) -> HidShard<Tok, f32> {
    let output = gemm::<Tok, Ch, Chunks4, Lanes24>(device, input, weights);
    unsafe { output.reshape() }
}

pub fn linear_down<Tok: AxisName>(device: &mut Device, input: &HidRep<Tok, bf16>, weights: &WDown) -> TokShard<Tok, f32> {
    let output = gemm::<Tok, Hid, Chunks3, Lanes16>(device, input, weights);
    unsafe { output.reshape() }
}

pub fn bias_sigmoid<Tok: AxisName>(device: &mut Device, input: &TokShard<Tok, f32>, bias: &Vec768) -> TokShard<Tok, f32> {
    let bias_dm: DmTensor<f32, Chip, ShardClusters, ShardSlices<Tok>, m![Ch % 48]> = bias.to_dm(&mut device.tdma);
    let bias_vrf: VrfTensor<f32, Chip, ShardClusters, ShardSlices<Tok>, m![Ch % 48]> =
        ve_to_vrf!(device.sub, bias_dm.view(), [Ch % 48 / 8], [Ch % 8]);
    device
        .main
        .begin(input.view())
        .fetch::<m![Tok / 32, Ch % 48 / 8], m![Ch % 8]>()
        .collect::<m![Tok / 32, Ch % 48 / 8], m![Ch % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tok / 32, Ch % 48 / 4], m![Ch % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &bias_vrf)
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![Tok / 32, Ch % 48 / 8], m![Ch % 8]>()
        .vector_final()
        .commit_trim::<m![Ch % 8]>()
        .commit()
}

pub(crate) trait ShardAxis<Tok: AxisName>: AxisName {
    type Cluster: M;
    type Slice: M;
    type Block: M;
    type Quarters: M;
    type Eighths: M;
    type Sixteenths: M;
}

impl<Tok: AxisName> ShardAxis<Tok> for Ch {
    type Cluster = ShardClusters;
    type Slice = ShardSlices<Tok>;
    type Block = m![Ch % 48];
    type Quarters = m![Ch % 48 / 4];
    type Eighths = m![Ch % 48 / 8];
    type Sixteenths = m![Ch % 48 / 16];
}

impl<Tok: AxisName> ShardAxis<Tok> for Hid {
    type Cluster = HiddenClusters;
    type Slice = HiddenSlices<Tok>;
    type Block = m![Hid % 96];
    type Quarters = m![Hid % 96 / 4];
    type Eighths = m![Hid % 96 / 8];
    type Sixteenths = m![Hid % 96 / 16];
}

pub(crate) type Shard<Tok, Axis, T> = DmTensor<
    T,
    Chip,
    <Axis as ShardAxis<Tok>>::Cluster,
    <Axis as ShardAxis<Tok>>::Slice,
    m![Tok / 32, { <Axis as ShardAxis<Tok>>::Block }],
>;

pub(crate) fn zip_rows<Cluster: M, Slice: M, Element: M, Eighths: M, Quarters: M, Lane: AxisName>(
    device: &mut Device,
    lhs: &DmTensor<f32, Chip, Cluster, Slice, Element>,
    rhs: &DmTensor<f32, Chip, Cluster, Slice, Element>,
    op: FpBinaryOp,
) -> DmTensor<f32, Chip, Cluster, Slice, Element> {
    device
        .main
        .begin_interleaved::<Two, _, _, _, _, _>(lhs.view(), rhs.view())
        .fetch::<m![{ Eighths }, Two], m![Lane % 8]>()
        .collect::<m![{ Eighths }, Two], m![Lane % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Two, Eighths>()
        .vector_narrow_split::<Quarters, m![Lane % 4]>()
        .vector_fp_zip(op)
        .vector_widen_concat::<Eighths, m![Lane % 8]>()
        .vector_final()
        .commit_trim::<m![Lane % 8]>()
        .commit()
}

pub(crate) fn zip_shards<Tok: AxisName, Axis: ShardAxis<Tok>>(
    device: &mut Device,
    lhs: &Shard<Tok, Axis, f32>,
    rhs: &Shard<Tok, Axis, f32>,
    op: FpBinaryOp,
) -> Shard<Tok, Axis, f32> {
    zip_rows::<
        <Axis as ShardAxis<Tok>>::Cluster,
        <Axis as ShardAxis<Tok>>::Slice,
        m![Tok / 32, { <Axis as ShardAxis<Tok>>::Block }],
        m![Tok / 32, { <Axis as ShardAxis<Tok>>::Eighths }],
        m![Tok / 32, { <Axis as ShardAxis<Tok>>::Quarters }],
        Axis,
    >(device, lhs, rhs, op)
}

pub fn adaln_terms<Tok: AxisName>(
    device: &mut Device,
    single: &TokRep<Tok, f32>,
    params: &AdaLnParams,
) -> (TokShard<Tok, f32>, TokShard<Tok, f32>) {
    let s_norm = norm_scaled(device, single, &params.0);
    let scale = linear768(device, &s_norm, &params.1);
    let scale = bias_sigmoid(device, &scale, &params.2);
    let shift = linear768(device, &s_norm, &params.3);
    (scale, shift)
}

pub fn adaln_apply<Tok: AxisName>(
    device: &mut Device,
    a_rep: &TokRep<Tok, f32>,
    state: &TokShard<Tok, f32>,
    scale: &TokShard<Tok, f32>,
    shift: &TokShard<Tok, f32>,
) -> TokShard<Tok, f32> {
    let (mean_vrf, std_vrf) = row_stats(device, a_rep);
    let mean_vrf: ShardRowStat<Tok> = unsafe { mean_vrf.reshape() };
    let std_vrf: ShardRowStat<Tok> = unsafe { std_vrf.reshape() };
    let normed: TokShard<Tok, f32> =
        ve_normalize_rows!(device.main, state.view(), &mean_vrf, div &std_vrf, f32, [Tok / 32], [Ch % 48], Ch);
    let scaled: TokShard<Tok, f32> = zip_shards::<Tok, Ch>(device, &normed, scale, FpBinaryOp::MulF(FpMulAlu::Mul0));
    zip_shards::<Tok, Ch>(device, &scaled, shift, FpBinaryOp::AddF)
}

pub fn adaln<Tok: AxisName>(
    device: &mut Device,
    a_rep: &TokRep<Tok, f32>,
    state: &TokShard<Tok, f32>,
    single: &TokRep<Tok, f32>,
    params: &AdaLnParams,
) -> TokShard<Tok, f32> {
    let (scale, shift) = adaln_terms(device, single, params);
    adaln_apply(device, a_rep, state, &scale, &shift)
}

pub fn conditioned_transition<Tok: AxisName>(
    device: &mut Device,
    a_rep: &TokRep<Tok, f32>,
    state: &TokShard<Tok, f32>,
    single: &TokRep<Tok, f32>,
    params: &AdaLnParams,
    weights: &(W1536, W1536, W1536, WDown, W768, Vec768),
) -> TokShard<Tok, f32> {
    let a1 = adaln(device, a_rep, state, single, params);
    let a1 = gather(device, &a1);
    let a1 = to_bf16(device, &a1);
    let value = linear1536(device, &a1, &weights.0);
    let gate = linear1536(device, &a1, &weights.1);
    let ab = linear1536(device, &a1, &weights.2);
    let gate_sig: HidShard<Tok, f32> =
        ve_unary_f32!(device.main, gate.view(), FpUnaryOp::Sigmoid, f32, [Tok / 32], [Hid % 96], Hid);
    let silu: HidShard<Tok, f32> = zip_shards::<Tok, Hid>(device, &gate, &gate_sig, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let hidden: HidShard<Tok, f32> = zip_shards::<Tok, Hid>(device, &silu, &value, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let hidden: HidShard<Tok, f32> = zip_shards::<Tok, Hid>(device, &hidden, &ab, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let hidden = gather_hid(device, &hidden);
    let hidden: HidRep<Tok, bf16> = ve_cast_bf16!(device.main, hidden.view(), [Tok / 32], Hid);
    let projected = linear_down(device, &hidden, &weights.3);
    let s_bf16 = to_bf16(device, single);
    let out_gate = linear768(device, &s_bf16, &weights.4);
    let out_gate = bias_sigmoid(device, &out_gate, &weights.5);
    zip_shards::<Tok, Ch>(device, &out_gate, &projected, FpBinaryOp::MulF(FpMulAlu::Mul0))
}

// Virtual-AMP rounding (precision switch `Vamp`): round after every Linear output, sigmoid/SiLU output and product of
// two BF16 tensors, as upstream under CPU BF16 autocast; LayerNorm and BF16×FP32 products stay FP32.

pub(crate) fn sigmoid_rounded<Tok: AxisName>(device: &mut Device, input: &TokShard<Tok, bf16>) -> TokShard<Tok, bf16> {
    device
        .main
        .begin(input.view())
        .fetch::<m![Tok / 32, Ch % 48 / 16], m![Ch % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tok / 32, Ch % 48 / 8], m![Ch % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tok / 32, Ch % 48 / 4], m![Ch % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1f32)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_fp_binary(FpBinaryOp::AddF, 1f32)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1f32)
        .vector_widen_concat::<m![Tok / 32, Ch % 48 / 8], m![Ch % 8]>()
        .vector_final()
        .cast::<bf16, m![Ch % 8 # 16]>()
        .commit_trim::<m![Ch % 8]>()
        .commit()
}

pub(crate) fn zip_shards_rounded<Tok: AxisName, Axis: ShardAxis<Tok>>(
    device: &mut Device,
    lhs: &Shard<Tok, Axis, bf16>,
    rhs: &Shard<Tok, Axis, bf16>,
    op: FpBinaryOp,
) -> Shard<Tok, Axis, bf16> {
    device
        .main
        .begin_interleaved::<Two, _, _, _, _, _>(lhs.view(), rhs.view())
        .fetch::<m![Tok / 32, { <Axis as ShardAxis<Tok>>::Sixteenths }, Two], m![Axis % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tok / 32, { <Axis as ShardAxis<Tok>>::Sixteenths }, Two, Axis % 16 / 8], m![Axis % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Two, m![Tok / 32, { <Axis as ShardAxis<Tok>>::Sixteenths }, Axis % 16 / 8]>()
        .vector_narrow_split::<m![Tok / 32, { <Axis as ShardAxis<Tok>>::Sixteenths }, Axis % 16 / 4], m![Axis % 4]>()
        .vector_fp_zip(op)
        .vector_widen_concat::<m![Tok / 32, { <Axis as ShardAxis<Tok>>::Sixteenths }, Axis % 16 / 8], m![Axis % 8]>()
        .vector_final()
        .cast::<bf16, m![Axis % 8 # 16]>()
        .commit_trim::<m![Axis % 8]>()
        .commit()
}

pub fn bias_sigmoid_b<Tok: AxisName>(device: &mut Device, input: &TokShard<Tok, f32>, bias: &Vec768) -> TokShard<Tok, bf16> {
    let bias_dm: DmTensor<f32, Chip, ShardClusters, ShardSlices<Tok>, m![Ch % 48]> = bias.to_dm(&mut device.tdma);
    let bias_vrf: VrfTensor<f32, Chip, ShardClusters, ShardSlices<Tok>, m![Ch % 48]> =
        ve_to_vrf!(device.sub, bias_dm.view(), [Ch % 48 / 8], [Ch % 8]);
    let biased: TokShard<Tok, bf16> =
        ve_add_bias_bf16!(device.main, input.view(), &bias_vrf, [Tok / 32], [Ch % 48], Ch);
    sigmoid_rounded(device, &biased)
}

pub fn linear768_b<Tok: AxisName>(device: &mut Device, input: &TokRep<Tok, bf16>, weights: &W768) -> TokShard<Tok, bf16> {
    let output = gemm_rounded::<Tok, Ch, Chunks2, Lanes24>(device, input, weights);
    unsafe { output.reshape() }
}
pub fn linear1536_b<Tok: AxisName>(device: &mut Device, input: &TokRep<Tok, bf16>, weights: &W1536) -> HidShard<Tok, bf16> {
    let output = gemm_rounded::<Tok, Ch, Chunks4, Lanes24>(device, input, weights);
    unsafe { output.reshape() }
}
pub fn linear_down_b<Tok: AxisName>(device: &mut Device, input: &HidRep<Tok, bf16>, weights: &WDown) -> TokShard<Tok, bf16> {
    let output = gemm_rounded::<Tok, Hid, Chunks3, Lanes16>(device, input, weights);
    unsafe { output.reshape() }
}

pub fn widen<Tok: AxisName>(device: &mut Device, input: &TokShard<Tok, bf16>) -> TokShard<Tok, f32> {
    ve_widen_f32!(device.sub, input.view(), [Tok / 32], [Ch % 48], Ch)
}

/// AdaLN with autocast rounding of its s-terms: `bf16(sigmoid(bf16(W_s·sn + b_s))) ⊙ LN(a) + bf16(W_b·sn)`.
pub fn adaln_vamp<Tok: AxisName>(
    device: &mut Device,
    a_rep: &TokRep<Tok, f32>,
    state: &TokShard<Tok, f32>,
    single: &TokRep<Tok, f32>,
    params: &AdaLnParams,
) -> TokShard<Tok, f32> {
    let (scale, shift) = adaln_vamp_terms(device, single, params);
    let scale = widen(device, &scale);
    let shift = widen(device, &shift);
    adaln_apply(device, a_rep, state, &scale, &shift)
}

pub fn adaln_vamp_terms<Tok: AxisName>(
    device: &mut Device,
    single: &TokRep<Tok, f32>,
    params: &AdaLnParams,
) -> (TokShard<Tok, bf16>, TokShard<Tok, bf16>) {
    let s_norm = norm_scaled(device, single, &params.0);
    let scale = linear768(device, &s_norm, &params.1);
    let scale = bias_sigmoid_b(device, &scale, &params.2);
    let shift = linear768_b(device, &s_norm, &params.3);
    (scale, shift)
}

pub fn conditioned_transition_vamp<Tok: AxisName>(
    device: &mut Device,
    a_rep: &TokRep<Tok, f32>,
    state: &TokShard<Tok, f32>,
    single: &TokRep<Tok, f32>,
    params: &AdaLnParams,
    weights: &(W1536, W1536, W1536, WDown, W768, Vec768),
) -> TokShard<Tok, f32> {
    let a1 = adaln_vamp(device, a_rep, state, single, params);
    let a1 = gather(device, &a1);
    let a1 = to_bf16(device, &a1);
    let value = linear1536_b(device, &a1, &weights.0);
    let gate = linear1536_b(device, &a1, &weights.1);
    let ab = linear1536_b(device, &a1, &weights.2);
    // silu(g) is one op: FP32 g·sigmoid(g) rounded once.
    let gate_sig: HidShard<Tok, f32> =
        ve_unary_f32!(device.main, gate.view(), FpUnaryOp::Sigmoid, cast_f32, [Tok / 32], [Hid % 96], Hid);
    let gate_f32: HidShard<Tok, f32> = ve_widen_f32!(device.sub, gate.view(), [Tok / 32], [Hid % 96], Hid);
    let silu: HidShard<Tok, bf16> = ve_zip_to_bf16!(
        device.main,
        gate_f32.view(),
        gate_sig.view(),
        FpBinaryOp::MulF(FpMulAlu::Mul0),
        Two,
        [Tok / 32],
        [Hid % 96],
        Hid
    );
    let hidden: HidShard<Tok, bf16> = zip_shards_rounded::<Tok, Hid>(device, &silu, &value, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let hidden: HidShard<Tok, bf16> = zip_shards_rounded::<Tok, Hid>(device, &hidden, &ab, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let mut hbm_buf = HbmTensor::<bf16, Chip, m![Tok, Hid]>::new();
    hidden.view().to_hbm_view(&mut device.tdma, hbm_buf.view_mut());
    let hidden: HidRep<Tok, bf16> = hbm_buf.to_dm(&mut device.tdma);
    let projected = linear_down_b(device, &hidden, &weights.3);
    let s_bf16 = to_bf16(device, single);
    let out_gate = linear768(device, &s_bf16, &weights.4);
    let out_gate = bias_sigmoid_b(device, &out_gate, &weights.5);
    let out: TokShard<Tok, bf16> = zip_shards_rounded::<Tok, Ch>(device, &out_gate, &projected, FpBinaryOp::MulF(FpMulAlu::Mul0));
    widen(device, &out)
}

// SingleConditioning (Vamp): upstream's `SingleConditioning`, `FourierEmbedding` and `Transition` under autocast.
pub type FourierShard<Tok, T> = DmTensor<
    T,
    Chip,
    m![FourierChannels / 128],
    m![FourierChannels / 16 % 8, Tok % 32],
    m![Tok / 32, FourierChannels % 16],
>;
pub type FourierRep<Tok, T> = DmTensor<T, Chip, RepClusters, RepSlices<Tok>, m![Tok / 32, FourierChannels]>;
pub type TimeRows<Tok> = HbmTensor<bf16, Chip, m![Tok, QuarterBlock]>;
pub type WTime = HbmTensor<bf16, Chip, m![Grp, Chunks2, Lanes8, QuarterBlock]>;
pub type WFourier = HbmTensor<bf16, Chip, m![Grp, Chunks2, Lanes24, FourierChannels]>;
pub type FourierVec = HbmTensor<f32, Chip, m![FourierChannels]>;
pub type PlainTrans = (Vec768, Vec768, W1536, W1536, WDown);
pub type ScParams = ((Vec768, Vec768), W768, Vec768, WTime, (FourierVec, FourierVec), WFourier, PlainTrans, PlainTrans);

pub fn bias_b<Tok: AxisName>(device: &mut Device, input: &TokShard<Tok, f32>, bias: &Vec768) -> TokShard<Tok, bf16> {
    let bias_dm: DmTensor<f32, Chip, ShardClusters, ShardSlices<Tok>, m![Ch % 48]> = bias.to_dm(&mut device.tdma);
    let bias_vrf: VrfTensor<f32, Chip, ShardClusters, ShardSlices<Tok>, m![Ch % 48]> =
        ve_to_vrf!(device.sub, bias_dm.view(), [Ch % 48 / 8], [Ch % 8]);
    ve_add_bias_bf16!(device.main, input.view(), &bias_vrf, [Tok / 32], [Ch % 48], Ch)
}

pub fn norm_affine<Tok: AxisName>(device: &mut Device, input: &TokRep<Tok, f32>, gamma: &Vec768, beta: &Vec768) -> TokRep<Tok, bf16> {
    let (mean_vrf, std_vrf) = row_stats(device, input);
    let gamma_vrf = channel_registers::<Tok>(device, gamma);
    let beta_vrf = channel_registers::<Tok>(device, beta);
    ve_norm_affine!(
        device.main, input.view(), &mean_vrf, &std_vrf, gamma &gamma_vrf, beta &beta_vrf,
        f32 -> bf16, [Tok / 32], [Ch], Ch
    )
}

pub fn norm_affine_unrounded<Tok: AxisName>(
    device: &mut Device,
    input: &TokRep<Tok, f32>,
    gamma: &Vec768,
    beta: &Vec768,
) -> TokRep<Tok, f32> {
    let (mean_vrf, std_vrf) = row_stats(device, input);
    let gamma_vrf = channel_registers::<Tok>(device, gamma);
    let beta_vrf = channel_registers::<Tok>(device, beta);
    ve_norm_affine!(
        device.main, input.view(), &mean_vrf, &std_vrf, gamma &gamma_vrf, beta &beta_vrf,
        f32 -> f32, [Tok / 32], [Ch], Ch
    )
}

pub fn plain_transition_vamp<Tok: AxisName>(device: &mut Device, s_rep: &TokRep<Tok, f32>, weights: &PlainTrans) -> TokShard<Tok, bf16> {
    let normed = norm_affine(device, s_rep, &weights.0, &weights.1);
    let h1 = linear1536_b(device, &normed, &weights.2);
    let h2 = linear1536_b(device, &normed, &weights.3);
    let h1_f32: HidShard<Tok, f32> = ve_widen_f32!(device.sub, h1.view(), [Tok / 32], [Hid % 96], Hid);
    let gate_sig: HidShard<Tok, f32> =
        ve_unary_f32!(device.main, h1_f32.view(), FpUnaryOp::Sigmoid, f32, [Tok / 32], [Hid % 96], Hid);
    let silu: HidShard<Tok, bf16> = ve_zip_to_bf16!(
        device.main,
        h1_f32.view(),
        gate_sig.view(),
        FpBinaryOp::MulF(FpMulAlu::Mul0),
        Two,
        [Tok / 32],
        [Hid % 96],
        Hid
    );
    let hidden: HidShard<Tok, bf16> = zip_shards_rounded::<Tok, Hid>(device, &silu, &h2, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let mut hbm_buf = HbmTensor::<bf16, Chip, m![Tok, Hid]>::new();
    hidden.view().to_hbm_view(&mut device.tdma, hbm_buf.view_mut());
    let hidden: HidRep<Tok, bf16> = hbm_buf.to_dm(&mut device.tdma);
    linear_down_b(device, &hidden, &weights.4)
}

/// `bf16(cos(x))` of a BF16 Fourier shard. The VE `Cos` returns NaN outside about [−2π, 2π], so x is reduced first
/// in FP32 with the round-to-nearest trick `(y + 1.5·2²³) − 1.5·2²³`.
pub fn cos_reduced_b<Tok: AxisName>(device: &mut Device, input: &FourierShard<Tok, bf16>) -> FourierShard<Tok, bf16> {
    // Each VE ALU runs once per command, so the reduction takes two passes.
    let rounded_turns: FourierShard<Tok, f32> = device
        .main
        .begin(input.view())
        .fetch::<m![Tok / 32], m![FourierChannels % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tok / 32, FourierChannels % 16 / 8], m![FourierChannels % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tok / 32, FourierChannels % 16 / 4], m![FourierChannels % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.15915494309189535f32)
        .vector_fp_binary(FpBinaryOp::AddF, 12582912.0f32)
        .vector_widen_concat::<m![Tok / 32, FourierChannels % 16 / 8], m![FourierChannels % 8]>()
        .vector_final()
        .commit_trim::<m![FourierChannels % 8]>()
        .commit();
    let tau_multiple: FourierShard<Tok, f32> = device
        .main
        .begin(rounded_turns.view())
        .fetch::<m![Tok / 32, FourierChannels % 16 / 8], m![FourierChannels % 8]>()
        .collect::<m![Tok / 32, FourierChannels % 16 / 8], m![FourierChannels % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tok / 32, FourierChannels % 16 / 4], m![FourierChannels % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, 12582912.0f32)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), std::f32::consts::TAU)
        .vector_widen_concat::<m![Tok / 32, FourierChannels % 16 / 8], m![FourierChannels % 8]>()
        .vector_final()
        .commit_trim::<m![FourierChannels % 8]>()
        .commit();
    let input_f32: FourierShard<Tok, f32> = device
        .sub
        .begin(input.view())
        .fetch::<m![Tok / 32], m![FourierChannels % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tok / 32, FourierChannels % 16 / 8], m![FourierChannels % 8]>()
        .commit_trim::<m![FourierChannels % 8]>()
        .commit();
    device
        .main
        .begin_interleaved::<Two, _, _, _, _, _>(input_f32.view(), tau_multiple.view())
        .fetch::<m![Tok / 32, FourierChannels % 16 / 8, Two], m![FourierChannels % 8]>()
        .collect::<m![Tok / 32, FourierChannels % 16 / 8, Two], m![FourierChannels % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Two, m![Tok / 32, FourierChannels % 16 / 8]>()
        .vector_narrow_split::<m![Tok / 32, FourierChannels % 16 / 4], m![FourierChannels % 4]>()
        .vector_fp_zip(FpBinaryOp::SubF)
        .vector_fp_unary(FpUnaryOp::Cos)
        .vector_widen_concat::<m![Tok / 32, FourierChannels % 16 / 8], m![FourierChannels % 8]>()
        .vector_final()
        .cast::<bf16, m![FourierChannels % 8 # 16]>()
        .commit_trim::<m![FourierChannels % 8]>()
        .commit()
}

pub fn sc_s0_vamp<Tok: AxisName>(device: &mut Device, s_cat: &TokRep<Tok, f32>, params: &ScParams) -> TokShard<Tok, bf16> {
    let normed = norm_affine(device, s_cat, &(params.0).0, &(params.0).1);
    let s0 = linear768(device, &normed, &params.1);
    bias_b(device, &s0, &params.2)
}

pub fn single_conditioning_on_s0<Tok: AxisName>(
    device: &mut Device,
    s0: &TokShard<Tok, bf16>,
    time_rows: &TimeRows<Tok>,
    params: &ScParams,
) -> (TokShard<Tok, bf16>, FourierRep<Tok, bf16>) {
    let time_dm: DmTensor<bf16, Chip, RepClusters, RepSlices<Tok>, m![Tok / 32, QuarterBlock]> = time_rows.to_dm(&mut device.tdma);
    let rand = gemm_rounded::<Tok, QuarterBlock, Chunks2, Lanes8>(device, &time_dm, &params.3);
    let rand: FourierShard<Tok, bf16> = unsafe { rand.reshape() };
    let arg: FourierShard<Tok, bf16> = device
        .main
        .begin(rand.view())
        .fetch::<m![Tok / 32], m![FourierChannels % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tok / 32, FourierChannels % 16 / 8], m![FourierChannels % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tok / 32, FourierChannels % 16 / 4], m![FourierChannels % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), std::f32::consts::TAU)
        .vector_widen_concat::<m![Tok / 32, FourierChannels % 16 / 8], m![FourierChannels % 8]>()
        .vector_final()
        .cast::<bf16, m![FourierChannels % 8 # 16]>()
        .commit_trim::<m![FourierChannels % 8]>()
        .commit();
    let cos_shard = cos_reduced_b(device, &arg);
    // LN over the 256 Fourier channels needs full rows: gather through HBM.
    let mut hbm_buf = HbmTensor::<bf16, Chip, m![Tok, FourierChannels]>::new();
    cos_shard.view().to_hbm_view(&mut device.tdma, hbm_buf.view_mut());
    let cos_rep: FourierRep<Tok, bf16> = hbm_buf.to_dm(&mut device.tdma);
    let mean_vrf: RowStat<Tok> =
        ve_row_mean!(device.main, cos_rep.view(), cast_f32, [Tok / 32], FourierChannels, to_vrf &mut device.sub);
    let var: DmTensor<f32, Chip, RepClusters, RepSlices<Tok>, m![Tok / 32, 1 # 8]> =
        ve_row_square_sum!(device.main, cos_rep.view(), &mean_vrf, cast_f32, [Tok / 32], FourierChannels);
    let std_vrf: RowStat<Tok> =
        ve_row_std!(device.main, var.view(), [Tok / 32], FourierChannels, 1e-5f32, to_vrf &mut device.sub);
    let gamma_dm: DmTensor<f32, Chip, RepClusters, RepSlices<Tok>, m![FourierChannels]> =
        unsafe { (params.4).0.to_dm::<RepClusterBroadcast, RepSliceBroadcast, m![FourierChannels]>(&mut device.tdma).reshape() };
    let gamma_vrf: VrfTensor<f32, Chip, RepClusters, RepSlices<Tok>, m![FourierChannels]> =
        ve_to_vrf!(device.sub, gamma_dm.view(), [FourierChannels / 8], [FourierChannels % 8]);
    let beta_dm: DmTensor<f32, Chip, RepClusters, RepSlices<Tok>, m![FourierChannels]> =
        unsafe { (params.4).1.to_dm::<RepClusterBroadcast, RepSliceBroadcast, m![FourierChannels]>(&mut device.tdma).reshape() };
    let beta_vrf: VrfTensor<f32, Chip, RepClusters, RepSlices<Tok>, m![FourierChannels]> =
        ve_to_vrf!(device.sub, beta_dm.view(), [FourierChannels / 8], [FourierChannels % 8]);
    let norm_fourier: FourierRep<Tok, bf16> = ve_norm_affine!(
        device.main, cos_rep.view(), &mean_vrf, &std_vrf, gamma &gamma_vrf, beta &beta_vrf,
        cast_f32 -> bf16, [Tok / 32], [FourierChannels], FourierChannels
    );
    let fourier_proj = gemm_rounded::<Tok, FourierChannels, Chunks2, Lanes24>(device, &norm_fourier, &params.5);
    let fourier_proj: TokShard<Tok, bf16> = unsafe { fourier_proj.reshape() };
    let mut single: TokShard<Tok, bf16> = zip_shards_rounded::<Tok, Ch>(device, s0, &fourier_proj, FpBinaryOp::AddF);
    let s_f32 = widen(device, &single);
    let s_rep = gather(device, &s_f32);
    let update = plain_transition_vamp(device, &s_rep, &params.6);
    single = zip_shards_rounded::<Tok, Ch>(device, &update, &single, FpBinaryOp::AddF);
    let s_f32 = widen(device, &single);
    let s_rep = gather(device, &s_f32);
    let update = plain_transition_vamp(device, &s_rep, &params.7);
    single = zip_shards_rounded::<Tok, Ch>(device, &update, &single, FpBinaryOp::AddF);
    (single, norm_fourier)
}

pub fn ln_affine_shard<Tok: AxisName>(
    device: &mut Device,
    a_rep: &TokRep<Tok, f32>,
    state: &TokShard<Tok, f32>,
    gamma: &Vec768,
    beta: &Vec768,
) -> TokShard<Tok, f32> {
    let (mean_vrf, std_vrf) = row_stats(device, a_rep);
    let mean_vrf: ShardRowStat<Tok> = unsafe { mean_vrf.reshape() };
    let std_vrf: ShardRowStat<Tok> = unsafe { std_vrf.reshape() };
    let gamma_dm: DmTensor<f32, Chip, ShardClusters, ShardSlices<Tok>, m![Ch % 48]> = gamma.to_dm(&mut device.tdma);
    let gamma_vrf: VrfTensor<f32, Chip, ShardClusters, ShardSlices<Tok>, m![Ch % 48]> =
        ve_to_vrf!(device.sub, gamma_dm.view(), [Ch % 48 / 8], [Ch % 8]);
    let beta_dm: DmTensor<f32, Chip, ShardClusters, ShardSlices<Tok>, m![Ch % 48]> = beta.to_dm(&mut device.tdma);
    let beta_vrf: VrfTensor<f32, Chip, ShardClusters, ShardSlices<Tok>, m![Ch % 48]> =
        ve_to_vrf!(device.sub, beta_dm.view(), [Ch % 48 / 8], [Ch % 8]);
    ve_norm_affine!(
        device.main, state.view(), &mean_vrf, &std_vrf, gamma &gamma_vrf, beta &beta_vrf,
        f32 -> f32, [Tok / 32], [Ch % 48], Ch
    )
}

pub fn add_s_to_a<Tok: AxisName>(
    device: &mut Device,
    state: &Track<Tok>,
    single: &Track<Tok>,
    params: &(Vec768, Vec768, W768),
) -> Track<Tok> {
    let a_shard: TokShard<Tok, f32> = state.to_dm(&mut device.tdma);
    let s_rep: TokRep<Tok, f32> = single.to_dm(&mut device.tdma);
    let normed = norm_affine(device, &s_rep, &params.0, &params.1);
    let projected = linear768_b(device, &normed, &params.2);
    let projected = widen(device, &projected);
    let out: TokShard<Tok, f32> = zip_shards::<Tok, Ch>(device, &a_shard, &projected, FpBinaryOp::AddF);
    out.to_hbm(&mut device.tdma)
}

pub fn normalize_a<Tok: AxisName>(device: &mut Device, state: &Track<Tok>, params: &(Vec768, Vec768)) -> Track<Tok> {
    let a_rep: TokRep<Tok, f32> = state.to_dm(&mut device.tdma);
    let a_shard: TokShard<Tok, f32> = state.to_dm(&mut device.tdma);
    ln_affine_shard(device, &a_rep, &a_shard, &params.0, &params.1).to_hbm(&mut device.tdma)
}

pub type Single<Tok> = HbmTensor<f32, Chip, m![Tok, SingleWidth]>;
pub fn concat_single<Tok: AxisName>(device: &mut Device, s_trunk: &Single<Tok>, s_inputs: &Single<Tok>) -> Track<Tok> {
    let mut out = HbmTensor::<f32, Chip, m![Tok, Two, SingleWidth]>::new();
    let trunk_dm: DmTensor<f32, Chip, m![Tok / 32 % 2], m![Tok % 32 # 256], m![Tok / 64, SingleWidth]> = s_trunk.to_dm(&mut device.tdma);
    trunk_dm
        .view()
        .to_hbm_view(&mut device.tdma, out.view_mut().tile::<m![Two], 1, m![Tok, 1 #{!} 2, SingleWidth]>(0));
    let inputs_dm: DmTensor<f32, Chip, m![Tok / 32 % 2], m![Tok % 32 # 256], m![Tok / 64, SingleWidth]> = s_inputs.to_dm(&mut device.tdma);
    inputs_dm
        .view()
        .to_hbm_view(&mut device.tdma, out.view_mut().tile::<m![Two], 1, m![Tok, 1 #{!} 2, SingleWidth]>(1));
    unsafe { out.reshape::<Chip, m![Tok, Ch]>() }
}

// Faithful (`fb_prim::nn::precision::Faithful`): every contraction reads its FP32 operand as two BF16 halves and no
// result rounds. The Fourier term depends on the step alone, so the host computes it in FP32.

#[derive(DeviceSend)]
pub struct FaithfulTransition {
    pub norm: (Vec768, Vec768),
    pub fc1: Halves<W1536>,
    pub fc2: Halves<W1536>,
    pub fc3: Halves<WDown>,
}

#[derive(DeviceSend)]
pub struct FaithfulSingleConditioner {
    pub norm_single: (Vec768, Vec768),
    pub embed: Halves<W768>,
    pub embed_bias: Vec768,
    pub transitions: (FaithfulTransition, FaithfulTransition),
}

pub type FaithfulSToA = (Vec768, Vec768, Halves<W768>);

pub(crate) fn rows_halves<Tok: AxisName, Feature: AxisName>(
    device: &mut Device,
    rows: &DmTensor<f32, Chip, RepClusters, RepSlices<Tok>, m![Tok / 32, Feature]>,
) -> (
    DmTensor<bf16, Chip, RepClusters, RepSlices<Tok>, m![Tok / 32, Feature]>,
    DmTensor<bf16, Chip, RepClusters, RepSlices<Tok>, m![Tok / 32, Feature]>,
) {
    let high: DmTensor<bf16, Chip, RepClusters, RepSlices<Tok>, m![Tok / 32, Feature]> =
        ve_cast_bf16!(device.main, rows.view(), [Tok / 32], Feature);
    let wide: DmTensor<f32, Chip, RepClusters, RepSlices<Tok>, m![Tok / 32, Feature]> =
        ve_widen_f32!(device.sub, high.view(), [Tok / 32], [Feature], Feature);
    let low =
        ve_zip_to_bf16!(device.main, rows.view(), wide.view(), FpBinaryOp::SubF, Two, [Tok / 32], [Feature], Feature);
    (high, low)
}

fn add_sums<Tok: AxisName, OutChunks: AxisName, OutLanes: AxisName>(
    device: &mut Device,
    lhs: &GemmOutput<f32, Tok, OutChunks, OutLanes>,
    rhs: &GemmOutput<f32, Tok, OutChunks, OutLanes>,
) -> GemmOutput<f32, Tok, OutChunks, OutLanes> {
    zip_rows::<
        RepClusters,
        RepSlices<Tok>,
        m![Tok / 32, OutChunks, OutLanes],
        m![Tok / 32, OutChunks, OutLanes / 8],
        m![Tok / 32, OutChunks, OutLanes / 4],
        OutLanes,
    >(device, lhs, rhs, FpBinaryOp::AddF)
}

pub(crate) fn halves_product<Operand, Weight, Sums>(
    device: &mut Device,
    (operand_high, operand_low): (&Operand, &Operand),
    (weight_high, weight_low): (&Weight, &Weight),
    contract: impl Fn(&mut Device, &Operand, &Weight) -> Sums,
    add: impl Fn(&mut Device, &Sums, &Sums) -> Sums,
) -> Sums {
    let sums = contract(device, operand_high, weight_high);
    let low_sums = contract(device, operand_low, weight_high);
    let sums = add(device, &sums, &low_sums);
    let low_weight_sums = contract(device, operand_high, weight_low);
    add(device, &sums, &low_weight_sums)
}

pub(crate) fn gemm_halves<Tok: AxisName, Contracted: AxisName, OutChunks: AxisName, OutLanes: AxisName>(
    device: &mut Device,
    high: &DmTensor<bf16, Chip, RepClusters, RepSlices<Tok>, m![Tok / 32, Contracted]>,
    low: &DmTensor<bf16, Chip, RepClusters, RepSlices<Tok>, m![Tok / 32, Contracted]>,
    weight: &Halves<HbmTensor<bf16, Chip, m![Grp, OutChunks, OutLanes, Contracted]>>,
) -> GemmOutput<f32, Tok, OutChunks, OutLanes> {
    halves_product(
        device,
        (high, low),
        (&weight.high, &weight.low),
        |device, input, weight| gemm::<Tok, Contracted, OutChunks, OutLanes>(device, input, weight),
        |device, lhs, rhs| add_sums::<Tok, OutChunks, OutLanes>(device, lhs, rhs),
    )
}

fn linear768_halves<Tok: AxisName>(
    device: &mut Device,
    rows: &TokRep<Tok, f32>,
    weights: &Halves<W768>,
) -> TokShard<Tok, f32> {
    let (high, low) = rows_halves::<Tok, Ch>(device, rows);
    let output = gemm_halves::<Tok, Ch, Chunks2, Lanes24>(device, &high, &low, weights);
    unsafe { output.reshape() }
}

fn linear1536_halves<Tok: AxisName>(
    device: &mut Device,
    high: &TokRep<Tok, bf16>,
    low: &TokRep<Tok, bf16>,
    weights: &Halves<W1536>,
) -> HidShard<Tok, f32> {
    let output = gemm_halves::<Tok, Ch, Chunks4, Lanes24>(device, high, low, weights);
    unsafe { output.reshape() }
}

fn linear_down_halves<Tok: AxisName>(
    device: &mut Device,
    rows: &HidRep<Tok, f32>,
    weights: &Halves<WDown>,
) -> TokShard<Tok, f32> {
    let (high, low) = rows_halves::<Tok, Hid>(device, rows);
    let output = gemm_halves::<Tok, Hid, Chunks3, Lanes16>(device, &high, &low, weights);
    unsafe { output.reshape() }
}

pub(crate) fn add_channels<Tok: AxisName>(device: &mut Device, input: &TokShard<Tok, f32>, vector: &Vec768) -> TokShard<Tok, f32> {
    let vector_dm: DmTensor<f32, Chip, ShardClusters, ShardSlices<Tok>, m![Ch % 48]> = vector.to_dm(&mut device.tdma);
    let vector_vrf: VrfTensor<f32, Chip, ShardClusters, ShardSlices<Tok>, m![Ch % 48]> =
        ve_to_vrf!(device.sub, vector_dm.view(), [Ch % 48 / 8], [Ch % 8]);
    device
        .main
        .begin(input.view())
        .fetch::<m![Tok / 32, Ch % 48 / 8], m![Ch % 8]>()
        .collect::<m![Tok / 32, Ch % 48 / 8], m![Ch % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tok / 32, Ch % 48 / 4], m![Ch % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &vector_vrf)
        .vector_widen_concat::<m![Tok / 32, Ch % 48 / 8], m![Ch % 8]>()
        .vector_final()
        .commit_trim::<m![Ch % 8]>()
        .commit()
}

fn faithful_transition<Tok: AxisName>(
    device: &mut Device,
    s_rep: &TokRep<Tok, f32>,
    weights: &FaithfulTransition,
) -> TokShard<Tok, f32> {
    let normed = norm_affine_unrounded(device, s_rep, &weights.norm.0, &weights.norm.1);
    let (high, low) = rows_halves::<Tok, Ch>(device, &normed);
    let gated = linear1536_halves(device, &high, &low, &weights.fc1);
    let values = linear1536_halves(device, &high, &low, &weights.fc2);
    let sigmoid: HidShard<Tok, f32> =
        ve_unary_f32!(device.main, gated.view(), FpUnaryOp::Sigmoid, f32, [Tok / 32], [Hid % 96], Hid);
    let silu = zip_shards::<Tok, Hid>(device, &gated, &sigmoid, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let hidden = zip_shards::<Tok, Hid>(device, &silu, &values, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let hidden = gather_hid(device, &hidden);
    linear_down_halves(device, &hidden, &weights.fc3)
}

fn faithful_transition_residual<Tok: AxisName>(
    device: &mut Device,
    single: &TokShard<Tok, f32>,
    weights: &FaithfulTransition,
) -> TokShard<Tok, f32> {
    let rows = gather(device, single);
    let update = faithful_transition(device, &rows, weights);
    zip_shards::<Tok, Ch>(device, &update, single, FpBinaryOp::AddF)
}

pub fn faithful_embed_single<Tok: AxisName>(
    device: &mut Device,
    s_cat: &Track<Tok>,
    params: &FaithfulSingleConditioner,
) -> Track<Tok> {
    let input: TokRep<Tok, f32> = s_cat.to_dm(&mut device.tdma);
    let normed = norm_affine_unrounded(device, &input, &params.norm_single.0, &params.norm_single.1);
    let s0 = linear768_halves(device, &normed, &params.embed);
    add_channels(device, &s0, &params.embed_bias).to_hbm(&mut device.tdma)
}

/// One step's `s` in FP32: `s0` plus the host's Fourier term, then the two residual transitions.
pub fn faithful_single_conditioning<Tok: AxisName>(
    device: &mut Device,
    s0: &Track<Tok>,
    fourier: &Vec768,
    params: &FaithfulSingleConditioner,
) -> Track<Tok> {
    let s0: TokShard<Tok, f32> = s0.to_dm(&mut device.tdma);
    let single = add_channels(device, &s0, fourier);
    let single = faithful_transition_residual(device, &single, &params.transitions.0);
    faithful_transition_residual(device, &single, &params.transitions.1).to_hbm(&mut device.tdma)
}

pub fn faithful_add_s_to_a<Tok: AxisName>(
    device: &mut Device,
    state: &Track<Tok>,
    single: &Track<Tok>,
    params: &FaithfulSToA,
) -> Track<Tok> {
    let a_shard: TokShard<Tok, f32> = state.to_dm(&mut device.tdma);
    let s_rep: TokRep<Tok, f32> = single.to_dm(&mut device.tdma);
    let normed = norm_affine_unrounded(device, &s_rep, &params.0, &params.1);
    let projected = linear768_halves(device, &normed, &params.2);
    zip_shards::<Tok, Ch>(device, &a_shard, &projected, FpBinaryOp::AddF).to_hbm(&mut device.tdma)
}

pub type S0H<Tok> = HbmTensor<bf16, Chip, m![Tok, Ch]>;

pub fn embed_single<Tok: AxisName>(device: &mut Device, s_cat: &Track<Tok>, params: &ScParams) -> S0H<Tok> {
    let input: TokRep<Tok, f32> = s_cat.to_dm(&mut device.tdma);
    sc_s0_vamp(device, &input, params).to_hbm(&mut device.tdma)
}

pub fn single_conditioning<Tok: AxisName>(
    device: &mut Device,
    s0: &S0H<Tok>,
    time_rows: &TimeRows<Tok>,
    params: &ScParams,
) -> Track<Tok> {
    let s0: TokShard<Tok, bf16> = s0.to_dm(&mut device.tdma);
    let (single, _) = single_conditioning_on_s0(device, &s0, time_rows, params);
    widen(device, &single).to_hbm(&mut device.tdma)
}

macro_rules! entries {
    () => {
        pub type RepSlices = super::RepSlices<Tok>;
        pub type ShardSlices = super::ShardSlices<Tok>;
        pub type HiddenSlices = super::HiddenSlices<Tok>;
        pub type RowStat = super::RowStat<Tok>;
        pub type ShardRowStat = super::ShardRowStat<Tok>;
        pub type Track = super::Track<Tok>;
        pub type TimeRows = super::TimeRows<Tok>;
        pub type Single = super::Single<Tok>;
        pub type S0H = super::S0H<Tok>;
        pub type FourierShard<T> = super::FourierShard<Tok, T>;
        pub type FourierRep<T> = super::FourierRep<Tok, T>;

        #[device(chip = 1)]
        pub fn add_s_to_a(device: &mut Device, state: &Track, single: &Track, params: &(Vec768, Vec768, W768)) -> Track {
            super::add_s_to_a::<Tok>(device, state, single, params)
        }

        #[device(chip = 1)]
        pub fn normalize_a(device: &mut Device, state: &Track, params: &(Vec768, Vec768)) -> Track {
            super::normalize_a::<Tok>(device, state, params)
        }

        #[device(chip = 1)]
        pub fn concat_single(device: &mut Device, s_trunk: &Single, s_inputs: &Single) -> Track {
            super::concat_single::<Tok>(device, s_trunk, s_inputs)
        }

        #[device(chip = 1)]
        pub fn embed_single(device: &mut Device, s_cat: &Track, params: &ScParams) -> S0H {
            super::embed_single::<Tok>(device, s_cat, params)
        }

        #[device(chip = 1)]
        pub fn single_conditioning(device: &mut Device, s0: &S0H, time_rows: &TimeRows, params: &ScParams) -> Track {
            super::single_conditioning::<Tok>(device, s0, time_rows, params)
        }

        #[device(chip = 1)]
        pub fn faithful_add_s_to_a(device: &mut Device, state: &Track, single: &Track, params: &FaithfulSToA) -> Track {
            super::faithful_add_s_to_a::<Tok>(device, state, single, params)
        }

        #[device(chip = 1)]
        pub fn faithful_embed_single(device: &mut Device, s_cat: &Track, params: &FaithfulSingleConditioner) -> Track {
            super::faithful_embed_single::<Tok>(device, s_cat, params)
        }

        #[device(chip = 1)]
        pub fn faithful_single_conditioning(
            device: &mut Device,
            s0: &Track,
            fourier: &Vec768,
            params: &FaithfulSingleConditioner,
        ) -> Track {
            super::faithful_single_conditioning::<Tok>(device, s0, fourier, params)
        }
    };
}

pub mod n128 {
    pub use super::*;
    pub use super::super::ops_diffusion_step_layout::n128::{
        Ach, BiasTile, BridgeShard, Ch, Chip, Grp, Head, Hid, HidRep, HidShard, Key, KeyMask, Rg, Tok, TokRep, TokShard,
    };
    entries!();
}

pub mod n256 {
    pub use super::*;
    pub use super::super::ops_diffusion_step_layout::n256::{
        Ach, BiasTile, BridgeShard, Ch, Chip, Grp, Head, Hid, HidRep, HidShard, Key, KeyMask, Rg, Tok, TokRep, TokShard,
    };
    entries!();
}

pub mod n512 {
    pub use super::*;
    pub use super::super::ops_diffusion_step_layout::n512::{
        Ach, BiasTile, BridgeShard, Ch, Chip, Grp, Head, Hid, HidRep, HidShard, Key, KeyMask, Rg, Tok, TokRep, TokShard,
    };
    entries!();
}
