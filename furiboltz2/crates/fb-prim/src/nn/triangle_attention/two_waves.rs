//! N=256 start: two outer rows (waves W = I/64 % 2) per (row, head) slice. Phase 1 projects both waves, the bias plane
//! crosses HBM once and is shared by both waves, phase 2 attends in 64-query blocks.
use super::*;
axes![
    I = 256,
    J = 256,
    K = 256,
    C = 128,
    H = 4,
    D = 32,
    O = 128,
    P4 = 4,
    L8 = 8,
    G2 = 2,
    Xc = 2,
    Xs = 2,
    X32 = 32,
    X64 = 64,
    Hx = 4
];
pub use crate::nn::Chip;
type Cluster = m![I / 128];
type Slice = m![I % 64, H];
type QuarterSlice = m![I % 64, J / 64];
type Dm<E> = DmTensor<bf16, Chip, Cluster, Slice, E>;
/// q (scaled), k, bf16(sigmoid(g)) and vᵀ of one outer row, plus its bias row.
struct Row {
    q: Dm<m![J, D]>,
    k: Dm<m![K, D]>,
    gate: Dm<m![J, D]>,
    v_transposed: Dm<m![D, K]>,
    bias_row: Dm<m![K]>,
}

/// Phase 1 of one outer row for a BF16 or FP32 residual (LN statistics FP32 either way).

#[allow(clippy::too_many_arguments)]
fn row(
    device: &mut Device,
    z_quarter: &DmTensor<f32, Chip, Cluster, QuarterSlice, m![I / 64 % 2, J % 64, C]>,
    wave: usize,
    gamma: &VrfTensor<f32, Chip, Cluster, QuarterSlice, m![C]>,
    beta: &VrfTensor<f32, Chip, Cluster, QuarterSlice, m![C]>,
    qkgv_weight_trf: &TrfTensor<bf16, Chip, Cluster, Slice, m![D % 8], m![P4, D / 8, C]>,
    bias_weight_trf: &TrfTensor<bf16, Chip, Cluster, Slice, m![L8], m![C]>,
) -> Row {
    let mean: VrfTensor<f32, Chip, Cluster, QuarterSlice, m![J % 64, 1 # 8]> = device
        .main
        .begin(
            z_quarter
                .view()
                .tile::<m![I / 64 % 2], 1, m![1 # 2, J % 64, C]>(wave),
        )
        .fetch::<m![J % 64, C / 8], m![C % 8]>()
        .collect::<m![J % 64, C / 8], m![C % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![J % 64, C / 4], m![C % 4]>()
        .vector_fp_binary(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            const { 1.0f32 / C::SIZE as f32 },
        )
        .vector_intra_slice_reduce::<C, m![J % 64], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    let square_sum: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 64, 1 # 8]> = device
        .main
        .begin(
            z_quarter
                .view()
                .tile::<m![I / 64 % 2], 1, m![1 # 2, J % 64, C]>(wave),
        )
        .fetch::<m![J % 64, C / 8], m![C % 8]>()
        .collect::<m![J % 64, C / 8], m![C % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![J % 64, C / 4], m![C % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &mean)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode00,
            0.0f32,
        )
        .vector_intra_slice_reduce::<C, m![J % 64], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let rstd: VrfTensor<f32, Chip, Cluster, QuarterSlice, m![J % 64, 1 # 8]> = device
        .main
        .begin(square_sum.view())
        .fetch::<m![J % 64], m![1 # 8]>()
        .collect::<m![J % 64], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            const { 1.0f32 / C::SIZE as f32 },
        )
        .vector_fp_binary(FpBinaryOp::AddF, 1e-5f32)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    let normalized_quarter: DmTensor<bf16, Chip, Cluster, QuarterSlice, m![J % 64, C]> = device
        .main
        .begin(
            z_quarter
                .view()
                .tile::<m![I / 64 % 2], 1, m![1 # 2, J % 64, C]>(wave),
        )
        .fetch::<m![J % 64, C / 8], m![C % 8]>()
        .collect::<m![J % 64, C / 8], m![C % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![J % 64, C / 4], m![C % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &mean)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &rstd)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gamma)
        .vector_widen_concat::<m![J % 64, C / 8], m![C % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, beta)
        .vector_final()
        .cast::<bf16, m![C % 8 # 16]>()
        .commit_trim::<m![C % 8]>()
        .commit();
    let normalized: DmTensor<bf16, Chip, Cluster, m![I % 64, Hx], m![J, C]> = device
        .main
        .begin(normalized_quarter.view())
        .fetch::<m![J % 64], m![C]>()
        .switch::<m![I % 64, Hx], m![J % 64, J / 64]>(SwitchConfig::Broadcast1 {
            slice1: 4,
            slice0: 1,
        })
        .collect::<m![J % 64, J / 64, C / 16], m![C % 16]>()
        .commit_trim::<m![C % 16]>()
        .commit();
    let normalized: Dm<m![J, C]> = unsafe { normalized.reshape() };
    // q, k, g, v of head h in one CE command (one 32 KiB TRF slot), u streamed once per group.
    let projections: Dm<m![P4, J, D]> = device
        .main
        .begin(normalized.view())
        .fetch::<m![P4, J, C / 16], m![C % 16]>()
        .collect::<m![P4, J, C / 16], m![C % 16]>()
        .contract_outer::<m![P4, J, C / 32, D / 8], m![C % 32], _, _, _>(qkgv_weight_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![P4, J, D / 8]>()
        .contract_lane::<m![P4, J, D / 8], m![D % 8]>(LaneMode::Interleaved)
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit();
    let k: Dm<m![J, D]> = device
        .main
        .begin(projections.view().tile::<m![P4], 1, m![1 # 4, J, D]>(1))
        .fetch::<m![J], m![D]>()
        .collect::<m![J, D / 16], m![D % 16]>()
        .commit_trim::<m![D % 16]>()
        .commit();
    let k: Dm<m![K, D]> = unsafe { k.reshape() };
    let bias_lanes: Dm<m![K, L8]> = device
        .main
        .begin(unsafe {
            normalized
                .view()
                .reshape::<Chip, Cluster, Slice, m![K, C]>()
        })
        .fetch::<m![K, C / 16], m![C % 16]>()
        .collect::<m![K, C / 16], m![C % 16]>()
        .contract_outer::<m![K, C / 32], m![C % 32], _, _, _>(bias_weight_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![K]>()
        .contract_lane::<m![K], m![L8]>(LaneMode::Interleaved)
        .cast::<bf16, m![L8 # 16]>()
        .commit_trim::<m![L8]>()
        .commit();
    let bias_transposed: Dm<m![L8, K]> = device
        .sub
        .begin(bias_lanes.view())
        .fetch::<m![K / 4, K % 4], m![L8]>()
        .collect::<m![K / 4, K % 4], m![L8 # 16]>()
        .transpose::<m![K / 4, L8], m![K % 4 # 16]>()
        .commit_trim::<m![K % 4]>()
        .commit();
    let mut bias_row: Dm<m![K]> = DmTensor::new();
    bias_transposed
        .view()
        .tile::<m![L8], 1, m![1 # 8, K]>(0)
        .to_dm_view(&mut device.tdma, bias_row.view_mut());
    // A transpose-engine pass that fetches one tile of the packed projections fails in the compiler's lir stage.
    let v: Dm<m![J, D]> = device
        .main
        .begin(projections.view().tile::<m![P4], 1, m![1 # 4, J, D]>(3))
        .fetch::<m![J], m![D]>()
        .collect::<m![J, D / 16], m![D % 16]>()
        .commit_trim::<m![D % 16]>()
        .commit();
    let v_transposed: Dm<m![D, J]> = device
        .sub
        .begin(v.view())
        .fetch::<m![J / 4, D / 8, J % 4], m![D % 8]>()
        .collect::<m![J / 4, D / 8, J % 4], m![D % 8 # 16]>()
        .transpose::<m![J / 4, D / 8, D % 8], m![J % 4 # 16]>()
        .commit_trim::<m![J % 4]>()
        .commit();
    let v_transposed: Dm<m![D, K]> = unsafe { v_transposed.reshape() };
    let q: Dm<m![J, D]> = device
        .main
        .begin(projections.view().tile::<m![P4], 1, m![1 # 4, J, D]>(0))
        .fetch::<m![J, D / 16], m![D % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![J, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![J, D / 4], m![D % 4]>()
        .vector_fp_div(SQRT_D)
        .vector_widen_concat::<m![J, D / 8], m![D % 8]>()
        .vector_final()
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit();
    let gate: Dm<m![J, D]> = device
        .main
        .begin(projections.view().tile::<m![P4], 1, m![1 # 4, J, D]>(2))
        .fetch::<m![J, D / 16], m![D % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![J, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![J, D / 4], m![D % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![J, D / 8], m![D % 8]>()
        .vector_final()
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit();
    Row {
        q,
        k,
        gate,
        v_transposed,
        bias_row,
    }
}

/// One 64-query block: context = bf16(softmax(bf16(bf16(q·k + mask_bias) + bias)) · v), mask_bias = 1e9 (m - 1) added
/// on the QK command (upstream's mask rounding).
fn block(
    device: &mut Device,
    q: DmTensorView<'_, bf16, Chip, Cluster, Slice, m![1 # 4, J % 64, D]>,
    k_trf: &TrfTensor<bf16, Chip, Cluster, Slice, m![K % 8], m![K / 8, D]>,
    v_trf: &TrfTensor<bf16, Chip, Cluster, Slice, m![D % 8], m![D / 8, K]>,
    bias: &Dm<m![J % 64, K]>,
    mask_bias: &VrfTensor<f32, Chip, Cluster, Slice, m![K]>,
    context: DmTensorViewMut<'_, bf16, Chip, Cluster, Slice, m![1 #{!} 4, J % 64, D]>,
) {
    let a: Dm<m![J % 64, K]> = device
        .main
        .begin(q)
        .fetch::<m![J % 64, D / 16], m![D % 16]>()
        .collect::<m![J % 64, D / 16], m![D % 16]>()
        .contract_outer::<m![J % 64, D / 32, K / 8], m![D % 32], _, _, _>(k_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![J % 64, K / 8]>()
        .contract_lane::<m![J % 64, K / 8], m![K % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, mask_bias)
        .vector_final()
        .cast::<bf16, m![K % 8 # 16]>()
        .commit_trim::<m![K % 8]>()
        .commit();
    let logits: Dm<m![J % 64, K]> = device
        .main
        .begin_interleaved::<G2, _, _, _, _, _>(a.view(), bias.view())
        .fetch::<m![J % 64, K / 64, G2], m![K % 64]>()
        .fetch_cast::<f32>()
        .collect::<m![J % 64, K / 64, G2, K % 64 / 8], m![K % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<G2, m![J % 64, K / 64, K % 64 / 8]>()
        .vector_clip_zip(ClipBinaryOpF32::Add)
        .vector_final()
        .cast::<bf16, m![K % 8 # 16]>()
        .commit_trim::<m![K % 8]>()
        .commit();
    let row_max: VrfTensor<f32, Chip, Cluster, Slice, m![J % 64, 1 # 8]> = device
        .main
        .begin(logits.view())
        .fetch::<m![J % 64, K / 16], m![K % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![J % 64, K / 8], m![K % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![J % 64, K / 4], m![K % 4]>()
        .vector_intra_slice_reduce::<K, m![J % 64], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    let sum: VrfTensor<f32, Chip, Cluster, Slice, m![J % 64, 1 # 8]> = device
        .main
        .begin(logits.view())
        .fetch::<m![J % 64, K / 16], m![K % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![J % 64, K / 8], m![K % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![J % 64, K / 4], m![K % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &row_max)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_intra_slice_reduce::<K, m![J % 64], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    let probabilities: Dm<m![J % 64, K]> = device
        .main
        .begin(logits.view())
        .fetch::<m![J % 64, K / 16], m![K % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![J % 64, K / 8], m![K % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![J % 64, K / 4], m![K % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &row_max)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_fp_div(&sum)
        .vector_widen_concat::<m![J % 64, K / 8], m![K % 8]>()
        .vector_final()
        .cast::<bf16, m![K % 8 # 16]>()
        .commit_trim::<m![K % 8]>()
        .commit();
    device
        .main
        .begin(probabilities.view())
        .fetch::<m![J % 64, K / 16], m![K % 16]>()
        .collect::<m![J % 64, K / 16], m![K % 16]>()
        .contract_outer::<m![J % 64, K / 32, D / 8], m![K % 32], _, _, _>(v_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![J % 64, D / 8]>()
        .contract_lane::<m![J % 64, D / 8], m![D % 8]>(LaneMode::Interleaved)
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit_view(context);
}

/// Gated attention output `gated = bf16(context · gate)` of one row.
#[allow(clippy::too_many_arguments)]
fn attend(
    device: &mut Device,
    wave: &Row,
    bias: [&Dm<m![J % 64, K]>; 4],
    mask_row: &DmTensor<f32, Chip, Cluster, Slice, m![K]>,
) -> Dm<m![J, D]> {
    let mask_bias: VrfTensor<f32, Chip, Cluster, Slice, m![K]> = device
        .main
        .begin(mask_row.view())
        .fetch::<m![K / 8], m![K % 8]>()
        .collect::<m![K / 8], m![K % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![K / 4], m![K % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1e9f32)
        .vector_widen_concat::<m![K / 8], m![K % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, -1e9f32)
        .vector_final()
        .to_vrf(&mut device.sub);
    let k_trf: TrfTensor<bf16, Chip, Cluster, Slice, m![K % 8], m![K / 8, D]> = device
        .sub
        .begin(wave.k.view())
        .fetch::<m![K % 8, K / 8, D / 16], m![D % 16]>()
        .collect::<m![K % 8, K / 8, D / 16], m![D % 16]>()
        .to_trf();
    let v_trf: TrfTensor<bf16, Chip, Cluster, Slice, m![D % 8], m![D / 8, K]> = device
        .sub
        .begin(wave.v_transposed.view())
        .fetch::<m![D % 8, D / 8, K / 16], m![K % 16]>()
        .collect::<m![D % 8, D / 8, K / 16], m![K % 16]>()
        .to_trf();
    let mut context: Dm<m![J, D]> = DmTensor::new();
    let [bias0, bias1, bias2, bias3] = bias;
    block(
        device,
        wave.q.view().tile::<m![J / 64], 1, m![1 # 4, J % 64, D]>(0),
        &k_trf,
        &v_trf,
        bias0,
        &mask_bias,
        context
            .view_mut()
            .tile::<m![J / 64], 1, m![1 #{!} 4, J % 64, D]>(0),
    );
    block(
        device,
        wave.q.view().tile::<m![J / 64], 1, m![1 # 4, J % 64, D]>(1),
        &k_trf,
        &v_trf,
        bias1,
        &mask_bias,
        context
            .view_mut()
            .tile::<m![J / 64], 1, m![1 #{!} 4, J % 64, D]>(1),
    );
    block(
        device,
        wave.q.view().tile::<m![J / 64], 1, m![1 # 4, J % 64, D]>(2),
        &k_trf,
        &v_trf,
        bias2,
        &mask_bias,
        context
            .view_mut()
            .tile::<m![J / 64], 1, m![1 #{!} 4, J % 64, D]>(2),
    );
    block(
        device,
        wave.q.view().tile::<m![J / 64], 1, m![1 # 4, J % 64, D]>(3),
        &k_trf,
        &v_trf,
        bias3,
        &mask_bias,
        context
            .view_mut()
            .tile::<m![J / 64], 1, m![1 #{!} 4, J % 64, D]>(3),
    );
    device
        .main
        .begin_interleaved::<G2, _, _, _, _, _>(context.view(), wave.gate.view())
        .fetch::<m![J, G2], m![D]>()
        .fetch_cast::<f32>()
        .collect::<m![J, G2, D / 8], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<G2, m![J, D / 8]>()
        .vector_narrow_split::<m![J, D / 4], m![D % 4]>()
        .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_widen_concat::<m![J, D / 8], m![D % 8]>()
        .vector_final()
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit()
}

fn project_output(
    device: &mut Device,
    gated: &Dm<m![J, D]>,
    output_weight: &Dm<m![O, D]>,
) -> DmTensor<bf16, Chip, Cluster, QuarterSlice, m![J % 64, O]> {
    let output_weight_trf: TrfTensor<bf16, Chip, Cluster, Slice, m![O % 8], m![O / 8, D]> =
        device
            .sub
            .begin(output_weight.view())
            .fetch::<m![O % 8, O / 8, D / 16], m![D % 16]>()
            .collect::<m![O % 8, O / 8, D / 16], m![D % 16]>()
            .to_trf();
    device
        .main
        .begin(gated.view())
        .fetch::<m![J, D / 16], m![D % 16]>()
        .collect::<m![J, D / 16], m![D % 16]>()
        .contract_outer::<m![J, D / 32, O / 8], m![D % 32], _, _, _>(&output_weight_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![J, O / 8]>()
        .contract_lane::<m![J, O / 8], m![O % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<QuarterSlice, m![J % 64, O / 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .cast::<bf16, m![O % 8 # 16]>()
        .commit_trim::<m![O % 8]>()
        .commit()
}

/// Per-wave output: projection, then the plain update or the FP32 residual, written to HBM while the next wave
/// computes.

fn bias_block(
    device: &mut Device,
    plane: &HbmTensor<bf16, Chip, m![H, I, K]>,
    query_block: usize,
) -> Dm<m![J % 64, K]> {
    unsafe { plane.view().reshape::<Chip, m![H, J, K]>() }
        .tile::<m![J / 64], 1, m![H, 1 # 4, J % 64, K]>(query_block)
        .to_dm(&mut device.tdma)
}

/// Host packing: `wqkgv[h,p,d,c] = W_p[h*32+d, c]` for p = q,k,g,v; `wb8[h,l,c] = (l==0) Wb[h,c]`;
/// `wo[h,o,d] = Wo[o, h*32+d]`. `fused_start256` exchanges the bias plane through HBM,
/// `fused_start256_sw` on chip.
/// Shared N256 program from the per-wave z quarter rows `z_quarter` to this slice's output rows.

#[allow(clippy::too_many_arguments)]
pub fn forward<Pairs: M, Output: M, OutputTile: M>(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, Pairs>,
    mask: &HbmTensor<f32, Chip, m![I, K]>,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
    qkgv_weight: &HbmTensor<bf16, Chip, m![H, P4, D, C]>,
    bias_weight: &HbmTensor<bf16, Chip, m![H, L8, C]>,
    output_weight: &HbmTensor<bf16, Chip, m![H, O, D]>,
) -> HbmTensor<bf16, Chip, Output> {
    let z_quarter: DmTensor<f32, Chip, Cluster, QuarterSlice, m![I / 64 % 2, J % 64, C]> =
        z.to_dm(&mut device.tdma);
    let mut out = HbmTensor::<bf16, Chip, Output>::new();
    {
        let gamma: DmTensor<f32, Chip, Cluster, Slice, m![C]> = gamma.to_dm(&mut device.tdma);
        let beta: DmTensor<f32, Chip, Cluster, Slice, m![C]> = beta.to_dm(&mut device.tdma);
        let qkgv_weight_pieces: DmTensor<bf16, Chip, m![Xc], m![Xs, D, H], m![P4, C]> =
            qkgv_weight.to_dm(&mut device.tdma);
        let output_weight_pieces: DmTensor<
            bf16,
            Chip,
            m![Xc],
            m![Xs, O % 32, H],
            m![O / 32, D],
        > = output_weight.to_dm(&mut device.tdma);
        let bias_weight: Dm<m![L8, C]> = bias_weight.to_dm(&mut device.tdma);
        let mask_row0: DmTensor<f32, Chip, Cluster, Slice, m![K]> = mask
            .view()
            .tile::<m![I / 64 % 2], 1, m![I / 128, 1 # 2, I % 64, K]>(0)
            .to_dm(&mut device.tdma);
        let mask_row1: DmTensor<f32, Chip, Cluster, Slice, m![K]> = mask
            .view()
            .tile::<m![I / 64 % 2], 1, m![I / 128, 1 # 2, I % 64, K]>(1)
            .to_dm(&mut device.tdma);

        let qkgv_weight: DmTensor<bf16, Chip, m![Xc], m![Xs, X32, H], m![P4, D, C]> = device
            .sub
            .begin(qkgv_weight_pieces.view())
            .fetch::<m![P4], m![C]>()
            .switch::<m![Xs, X32, H], m![P4, D]>(SwitchConfig::Broadcast1 {
                slice1: 32,
                slice0: 4,
            })
            .collect::<m![P4, D, C / 16], m![C % 16]>()
            .commit_trim::<m![C % 16]>()
            .commit();
        let qkgv_weight: Dm<m![P4, D, C]> = unsafe { qkgv_weight.reshape() };
        let output_weight: DmTensor<bf16, Chip, m![Xc], m![Xs, X32, H], m![O, D]> = device
            .sub
            .begin(output_weight_pieces.view())
            .fetch::<m![O / 32], m![D]>()
            .switch::<m![Xs, X32, H], m![O / 32, O % 32]>(SwitchConfig::Broadcast1 {
                slice1: 32,
                slice0: 4,
            })
            .collect::<m![O / 32, O % 32, D / 16], m![D % 16]>()
            .commit_trim::<m![D % 16]>()
            .commit();
        let output_weight: Dm<m![O, D]> = unsafe { output_weight.reshape() };
        let qkgv_weight_trf: TrfTensor<
            bf16,
            Chip,
            Cluster,
            Slice,
            m![D % 8],
            m![P4, D / 8, C],
        > = device
            .sub
            .begin(qkgv_weight.view())
            .fetch::<m![D % 8, P4, D / 8, C / 16], m![C % 16]>()
            .collect::<m![D % 8, P4, D / 8, C / 16], m![C % 16]>()
            .to_trf();
        let bias_weight_trf: TrfTensor<bf16, Chip, Cluster, Slice, m![L8], m![C]> = device
            .sub
            .begin(bias_weight.view())
            .fetch::<m![L8, C / 16], m![C % 16]>()
            .collect::<m![L8, C / 16], m![C % 16]>()
            .to_trf();
        let gamma: VrfTensor<f32, Chip, Cluster, Slice, m![C]> = device
            .sub
            .begin(gamma.view())
            .fetch::<m![C / 8], m![C % 8]>()
            .collect::<m![C / 8], m![C % 8]>()
            .to_vrf();
        let beta: VrfTensor<f32, Chip, Cluster, Slice, m![C]> = device
            .sub
            .begin(beta.view())
            .fetch::<m![C / 8], m![C % 8]>()
            .collect::<m![C / 8], m![C % 8]>()
            .to_vrf();
        let gamma: VrfTensor<f32, Chip, Cluster, QuarterSlice, m![C]> =
            unsafe { gamma.reshape() };
        let beta: VrfTensor<f32, Chip, Cluster, QuarterSlice, m![C]> =
            unsafe { beta.reshape() };

        let wave0 = row(
            device,
            &z_quarter,
            0,
            &gamma,
            &beta,
            &qkgv_weight_trf,
            &bias_weight_trf,
        );
        let wave1 = row(
            device,
            &z_quarter,
            1,
            &gamma,
            &beta,
            &qkgv_weight_trf,
            &bias_weight_trf,
        );

        // SWITCH_BIAS exchanges the bias plane on chip; otherwise through HBM.
        let (bias0, bias1, bias2, bias3) = {
            let mut plane = HbmTensor::<bf16, Chip, m![H, I, K]>::new();
            wave0.bias_row.view().to_hbm_view(
                &mut device.tdma,
                plane
                    .view_mut()
                    .tile::<m![I / 64 % 2], 1, m![H, I / 128, 1 #{!} 2, I % 64, K]>(0),
            );
            wave1.bias_row.view().to_hbm_view(
                &mut device.tdma,
                plane
                    .view_mut()
                    .tile::<m![I / 64 % 2], 1, m![H, I / 128, 1 #{!} 2, I % 64, K]>(1),
            );
            (
                bias_block(device, &plane, 0),
                bias_block(device, &plane, 1),
                bias_block(device, &plane, 2),
                bias_block(device, &plane, 3),
            )
        };

        let gated0 = attend(device, &wave0, [&bias0, &bias1, &bias2, &bias3], &mask_row0);
        {
            let wave_output = project_output(device, &gated0, &output_weight);
            let wave_output = wave_output;
            wave_output.view().to_hbm_view(
                &mut device.tdma,
                out.view_mut().tile::<m![I / 64 % 2], 1, OutputTile>(0),
            );
        };
        let gated1 = attend(device, &wave1, [&bias0, &bias1, &bias2, &bias3], &mask_row1);
        {
            let wave_output = project_output(device, &gated1, &output_weight);
            let wave_output = wave_output;
            wave_output.view().to_hbm_view(
                &mut device.tdma,
                out.view_mut().tile::<m![I / 64 % 2], 1, OutputTile>(1),
            );
        };
    };
    out
}
