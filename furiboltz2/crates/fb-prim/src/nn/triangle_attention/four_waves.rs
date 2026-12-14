//! N=512: four outer rows (waves W = I/64 % 4) per (row, head) slice. K and Vᵀ of one row fill the 64 KiB TRF and four
//! rows' projections do not fit in DM, so a pre-phase writes all four heads' bias quarter-rows to an HBM plane and each
//! wave then re-normalizes, projects and attends in eight 64-query blocks.
use super::*;
axes![
    I = 512,
    J = 512,
    K = 512,
    C = 128,
    H = 4,
    D = 32,
    O = 128,
    P4 = 4,
    H2 = 2,
    L8 = 8,
    G2 = 2,
    Xc = 2,
    Xs = 2,
    X32 = 32,
    Hx = 4
];
pub use crate::nn::Chip;
type Cluster = m![I / 256];
type Slice = m![I % 64, H];
type QuarterSlice = m![I % 64, J / 128];
type Dm<E> = DmTensor<bf16, Chip, Cluster, Slice, E>;
type NormalizedQuarter = DmTensor<bf16, Chip, Cluster, QuarterSlice, m![J % 128, C]>;
type ChannelVector = VrfTensor<f32, Chip, Cluster, QuarterSlice, m![C]>;

/// q (scaled), k, bf16(sigmoid(g)) and vᵀ of one outer row.
struct Row {
    q: Dm<m![J, D]>,
    k: Dm<m![K, D]>,
    gate: Dm<m![J, D]>,
    v_transposed: Dm<m![D, K]>,
}

/// bf16(LN(x)) of this slice's 128-row quarter, FP32 statistics, two 64-row halves (VRF budget).

fn normalize_quarter(
    device: &mut Device,
    z_quarter: &DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, C]>,
    gamma: &ChannelVector,
    beta: &ChannelVector,
) -> NormalizedQuarter {
    let mut normalized_quarter: NormalizedQuarter = DmTensor::new();
    for half in 0..2 {
        let mean: VrfTensor<f32, Chip, Cluster, QuarterSlice, m![J % 64, 1 # 8]> = device
            .main
            .begin(
                z_quarter
                    .view()
                    .tile::<m![J % 128 / 64], 1, m![1 # 2, J % 64, C]>(half),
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
                    .tile::<m![J % 128 / 64], 1, m![1 # 2, J % 64, C]>(half),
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
        device
            .main
            .begin(
                z_quarter
                    .view()
                    .tile::<m![J % 128 / 64], 1, m![1 # 2, J % 64, C]>(half),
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
            .commit_view(
                normalized_quarter
                    .view_mut()
                    .tile::<m![J % 128 / 64], 1, m![1 #{!} 2, J % 64, C]>(half),
            );
    }
    normalized_quarter
}

/// Bias of all four heads for this slice's key quarter: [K%128, (H2,H)] on 8 lanes, transposed to [(H2,H), K%128].
fn bias_quarter(
    device: &mut Device,
    normalized_quarter: &NormalizedQuarter,
    bias_weight_trf: &TrfTensor<bf16, Chip, Cluster, m![I % 64, K / 128], m![L8], m![C]>,
) -> DmTensor<bf16, Chip, Cluster, m![I % 64, K / 128], m![H2, H, K % 128]> {
    let normalized_keys: DmTensorView<
        '_,
        bf16,
        Chip,
        Cluster,
        m![I % 64, K / 128],
        m![K % 128, C],
    > = unsafe { normalized_quarter.view().reshape() };
    let bias_lanes: DmTensor<bf16, Chip, Cluster, m![I % 64, K / 128], m![K % 128, L8]> =
        device
            .main
            .begin(normalized_keys)
            .fetch::<m![K % 128, C / 16], m![C % 16]>()
            .collect::<m![K % 128, C / 16], m![C % 16]>()
            .contract_outer::<m![K % 128, C / 32], m![C % 32], _, _, _>(bias_weight_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![K % 128]>()
            .contract_lane::<m![K % 128], m![L8]>(LaneMode::Interleaved)
            .cast::<bf16, m![L8 # 16]>()
            .commit_trim::<m![L8]>()
            .commit();
    let bias_transposed: DmTensor<bf16, Chip, Cluster, m![I % 64, K / 128], m![L8, K % 128]> =
        device
            .sub
            .begin(bias_lanes.view())
            .fetch::<m![K % 128 / 4, K % 4], m![L8]>()
            .collect::<m![K % 128 / 4, K % 4], m![L8 # 16]>()
            .transpose::<m![K % 128 / 4, L8], m![K % 4 # 16]>()
            .commit_trim::<m![K % 4]>()
            .commit();
    unsafe { bias_transposed.reshape() }
}

/// Phase 1 of one row from its normalized quarter: full row by ring-4 switch, q/k/g/v in one CE command.
fn row(
    device: &mut Device,
    normalized_quarter: &NormalizedQuarter,
    qkgv_weight_trf: &TrfTensor<bf16, Chip, Cluster, Slice, m![D % 8], m![P4, D / 8, C]>,
) -> Row {
    let normalized: DmTensor<bf16, Chip, Cluster, m![I % 64, Hx], m![J, C]> = device
        .main
        .begin(normalized_quarter.view())
        .fetch::<m![J % 128], m![C]>()
        .switch::<m![I % 64, Hx], m![J % 128, J / 128]>(SwitchConfig::Broadcast1 {
            slice1: 4,
            slice0: 1,
        })
        .collect::<m![J % 128, J / 128, C / 16], m![C % 16]>()
        .commit_trim::<m![C % 16]>()
        .commit();
    let normalized: Dm<m![J, C]> = unsafe { normalized.reshape() };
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
    }
}

/// One 64-query block: QK in [K/8, J] time order so each stationary K group serves every query row (N128/N256 keep
/// [J, K/8]); a = bf16(q·k + mask_bias) on the QK command, L = bf16(a + b) as a VRF-free pair stream, FP32 softmax, AV.
#[allow(clippy::too_many_arguments)]
fn block(
    device: &mut Device,
    q: &Dm<m![J, D]>,
    query_block: usize,
    k_trf: &TrfTensor<bf16, Chip, Cluster, Slice, m![K % 8], m![K / 8, D]>,
    v_trf: &TrfTensor<bf16, Chip, Cluster, Slice, m![D % 8], m![D / 8, K]>,
    bias: &Dm<m![J % 64, K]>,
    mask_bias: &VrfTensor<f32, Chip, Cluster, Slice, m![K]>,
    context: DmTensorViewMut<'_, bf16, Chip, Cluster, Slice, m![1 #{!} 8, J % 64, D]>,
) {
    let a: Dm<m![J % 64, K]> = device
        .main
        .begin(
            q.view()
                .tile::<m![J / 64], 1, m![1 # 8, J % 64, D]>(query_block),
        )
        .fetch::<m![K / 8, J % 64, D / 16], m![D % 16]>()
        .collect::<m![K / 8, J % 64, D / 16], m![D % 16]>()
        .contract_outer::<m![K / 8, J % 64, D / 32], m![D % 32], _, _, _>(k_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![K / 8, J % 64]>()
        .contract_lane::<m![K / 8, J % 64], m![K % 8]>(LaneMode::Interleaved)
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

fn bias_block(
    device: &mut Device,
    plane: &HbmTensor<bf16, Chip, m![H, I, K]>,
    query_block: usize,
) -> Dm<m![J % 64, K]> {
    unsafe { plane.view().reshape::<Chip, m![H, J, K]>() }
        .tile::<m![J / 64], 1, m![H, 1 # 8, J % 64, K]>(query_block)
        .to_dm(&mut device.tdma)
}

fn attend(
    device: &mut Device,
    wave: Row,
    plane: &HbmTensor<bf16, Chip, m![H, I, K]>,
    mask_row: &DmTensor<f32, Chip, Cluster, Slice, m![K]>,
    output_weight: &Dm<m![O, D]>,
) -> DmTensor<bf16, Chip, Cluster, QuarterSlice, m![J % 128, O]> {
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
    #[unroll]
    for query_block in 0..8 {
        let bias = bias_block(device, plane, query_block);
        block(
            device,
            &wave.q,
            query_block,
            &k_trf,
            &v_trf,
            &bias,
            &mask_bias,
            context
                .view_mut()
                .tile::<m![J / 64], 1, m![1 #{!} 8, J % 64, D]>(query_block),
        );
    }
    let gated: Dm<m![J, D]> = device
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
        .commit();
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
        .vector_inter_slice_reduce::<QuarterSlice, m![J % 128, O / 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .cast::<bf16, m![O % 8 # 16]>()
        .commit_trim::<m![O % 8]>()
        .commit()
}

/// Pre-phase of wave `$w`: LN of its key quarter, kept for the main phase, and the bias quarter-rows written to the HBM
/// plane.

/// Host packing: `wqkgv[h,p,d,c] = W_p[h*32+d, c]` (p = q,k,g,v); `wb8[h2,h,c] = (h2==0) Wb[h,c]`;
/// `wo[h,o,d] = Wo[o, h*32+d]`. Start reads z rows / writes output rows; end reads z columns /
/// writes output columns and takes the oriented mask (`mask_t`); same program otherwise.

#[allow(clippy::too_many_arguments)]
pub fn forward<Pairs: M, PairTile: M, Output: M, OutputTile: M>(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, Pairs>,
    mask: &HbmTensor<f32, Chip, m![I, K]>,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
    qkgv_weight: &HbmTensor<bf16, Chip, m![H, P4, D, C]>,
    bias_weight: &HbmTensor<bf16, Chip, m![H2, H, C]>,
    output_weight: &HbmTensor<bf16, Chip, m![H, O, D]>,
) -> HbmTensor<f32, Chip, Output> {
    let gamma: DmTensor<f32, Chip, Cluster, Slice, m![C]> = gamma.to_dm(&mut device.tdma);
    let beta: DmTensor<f32, Chip, Cluster, Slice, m![C]> = beta.to_dm(&mut device.tdma);
    let qkgv_weight_pieces: DmTensor<bf16, Chip, m![Xc], m![Xs, D, H], m![P4, C]> =
        qkgv_weight.to_dm(&mut device.tdma);
    let output_weight_pieces: DmTensor<bf16, Chip, m![Xc], m![Xs, O % 32, H], m![O / 32, D]> =
        output_weight.to_dm(&mut device.tdma);
    let bias_weight: DmTensor<bf16, Chip, Cluster, m![I % 64, K / 128], m![H2, H, C]> =
        bias_weight.to_dm(&mut device.tdma);
    let bias_weight: DmTensor<bf16, Chip, Cluster, m![I % 64, K / 128], m![L8, C]> =
        unsafe { bias_weight.reshape() };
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
    let gamma: ChannelVector = unsafe { gamma.reshape() };
    let beta: ChannelVector = unsafe { beta.reshape() };

    let bias_weight_trf: TrfTensor<bf16, Chip, Cluster, m![I % 64, K / 128], m![L8], m![C]> =
        device
            .sub
            .begin(bias_weight.view())
            .fetch::<m![L8, C / 16], m![C % 16]>()
            .collect::<m![L8, C / 16], m![C % 16]>()
            .to_trf();
    let mut plane = HbmTensor::<bf16, Chip, m![H, I, K]>::new();
    let normalized_quarter0 = {
        let z_quarter: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, C]> = z
            .view()
            .tile::<m![I / 64 % 4], 1, PairTile>(0)
            .to_dm(&mut device.tdma);
        let normalized_quarter = normalize_quarter(device, &z_quarter, &gamma, &beta);
        let bias_transposed = bias_quarter(device, &normalized_quarter, &bias_weight_trf);
        bias_transposed
            .view()
            .tile::<m![H2], 1, m![1 # 2, H, K % 128]>(0)
            .to_hbm_view(
                &mut device.tdma,
                plane
                    .view_mut()
                    .tile::<m![I / 64 % 4], 1, m![H, I / 256, 1 #{!} 4, I % 64, K]>(0),
            );
        normalized_quarter
    };
    let normalized_quarter1 = {
        let z_quarter: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, C]> = z
            .view()
            .tile::<m![I / 64 % 4], 1, PairTile>(1)
            .to_dm(&mut device.tdma);
        let normalized_quarter = normalize_quarter(device, &z_quarter, &gamma, &beta);
        let bias_transposed = bias_quarter(device, &normalized_quarter, &bias_weight_trf);
        bias_transposed
            .view()
            .tile::<m![H2], 1, m![1 # 2, H, K % 128]>(0)
            .to_hbm_view(
                &mut device.tdma,
                plane
                    .view_mut()
                    .tile::<m![I / 64 % 4], 1, m![H, I / 256, 1 #{!} 4, I % 64, K]>(1),
            );
        normalized_quarter
    };
    let normalized_quarter2 = {
        let z_quarter: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, C]> = z
            .view()
            .tile::<m![I / 64 % 4], 1, PairTile>(2)
            .to_dm(&mut device.tdma);
        let normalized_quarter = normalize_quarter(device, &z_quarter, &gamma, &beta);
        let bias_transposed = bias_quarter(device, &normalized_quarter, &bias_weight_trf);
        bias_transposed
            .view()
            .tile::<m![H2], 1, m![1 # 2, H, K % 128]>(0)
            .to_hbm_view(
                &mut device.tdma,
                plane
                    .view_mut()
                    .tile::<m![I / 64 % 4], 1, m![H, I / 256, 1 #{!} 4, I % 64, K]>(2),
            );
        normalized_quarter
    };
    let normalized_quarter3 = {
        let z_quarter: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, C]> = z
            .view()
            .tile::<m![I / 64 % 4], 1, PairTile>(3)
            .to_dm(&mut device.tdma);
        let normalized_quarter = normalize_quarter(device, &z_quarter, &gamma, &beta);
        let bias_transposed = bias_quarter(device, &normalized_quarter, &bias_weight_trf);
        bias_transposed
            .view()
            .tile::<m![H2], 1, m![1 # 2, H, K % 128]>(0)
            .to_hbm_view(
                &mut device.tdma,
                plane
                    .view_mut()
                    .tile::<m![I / 64 % 4], 1, m![H, I / 256, 1 #{!} 4, I % 64, K]>(3),
            );
        normalized_quarter
    };

    let mut out = HbmTensor::<f32, Chip, Output>::new();
    {
        let mask_row: DmTensor<f32, Chip, Cluster, Slice, m![K]> = mask
            .view()
            .tile::<m![I / 64 % 4], 1, m![I / 256, 1 # 4, I % 64, K]>(0)
            .to_dm(&mut device.tdma);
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
        let wave = row(device, &normalized_quarter0, &qkgv_weight_trf);
        let wave_output = attend(device, wave, &plane, &mask_row, &output_weight);
        // The residual re-reads its z tile: holding the FP32 tile through `attend` exceeds N512 SRAM.
        let wave_output = {
            let z_tile: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, C]> = z
                .view()
                .tile::<m![I / 64 % 4], 1, PairTile>(0)
                .to_dm(&mut device.tdma);
            let update: DmTensor<bf16, Chip, Cluster, QuarterSlice, m![J % 128, C]> =
                unsafe { wave_output.reshape() };
            let update_f32: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, C]> = device
                .sub
                .begin(update.view())
                .fetch::<m![J % 128, C / 16], m![C % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![J % 128, C / 8], m![C % 8]>()
                .commit_trim::<m![C % 8]>()
                .commit();
            let updated: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, C]> = device
                .main
                .begin_interleaved::<G2, _, _, _, _, _>(z_tile.view(), update_f32.view())
                .fetch::<m![J % 128, C / 32, G2], m![C % 32]>()
                .collect::<m![J % 128, C / 32, G2, C % 32 / 8], m![C % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<G2, m![J % 128, C / 32, C % 32 / 8]>()
                .vector_clip_zip(ClipBinaryOpF32::Add)
                .vector_final()
                .commit_trim::<m![C % 8]>()
                .commit();
            let updated: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, O]> =
                unsafe { updated.reshape() };
            updated
        };
        wave_output.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![I / 64 % 4], 1, OutputTile>(0),
        );
    };
    {
        let mask_row: DmTensor<f32, Chip, Cluster, Slice, m![K]> = mask
            .view()
            .tile::<m![I / 64 % 4], 1, m![I / 256, 1 # 4, I % 64, K]>(1)
            .to_dm(&mut device.tdma);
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
        let wave = row(device, &normalized_quarter1, &qkgv_weight_trf);
        let wave_output = attend(device, wave, &plane, &mask_row, &output_weight);
        // The residual re-reads its z tile: holding the FP32 tile through `attend` exceeds N512 SRAM.
        let wave_output = {
            let z_tile: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, C]> = z
                .view()
                .tile::<m![I / 64 % 4], 1, PairTile>(1)
                .to_dm(&mut device.tdma);
            let update: DmTensor<bf16, Chip, Cluster, QuarterSlice, m![J % 128, C]> =
                unsafe { wave_output.reshape() };
            let update_f32: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, C]> = device
                .sub
                .begin(update.view())
                .fetch::<m![J % 128, C / 16], m![C % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![J % 128, C / 8], m![C % 8]>()
                .commit_trim::<m![C % 8]>()
                .commit();
            let updated: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, C]> = device
                .main
                .begin_interleaved::<G2, _, _, _, _, _>(z_tile.view(), update_f32.view())
                .fetch::<m![J % 128, C / 32, G2], m![C % 32]>()
                .collect::<m![J % 128, C / 32, G2, C % 32 / 8], m![C % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<G2, m![J % 128, C / 32, C % 32 / 8]>()
                .vector_clip_zip(ClipBinaryOpF32::Add)
                .vector_final()
                .commit_trim::<m![C % 8]>()
                .commit();
            let updated: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, O]> =
                unsafe { updated.reshape() };
            updated
        };
        wave_output.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![I / 64 % 4], 1, OutputTile>(1),
        );
    };
    {
        let mask_row: DmTensor<f32, Chip, Cluster, Slice, m![K]> = mask
            .view()
            .tile::<m![I / 64 % 4], 1, m![I / 256, 1 # 4, I % 64, K]>(2)
            .to_dm(&mut device.tdma);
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
        let wave = row(device, &normalized_quarter2, &qkgv_weight_trf);
        let wave_output = attend(device, wave, &plane, &mask_row, &output_weight);
        // The residual re-reads its z tile: holding the FP32 tile through `attend` exceeds N512 SRAM.
        let wave_output = {
            let z_tile: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, C]> = z
                .view()
                .tile::<m![I / 64 % 4], 1, PairTile>(2)
                .to_dm(&mut device.tdma);
            let update: DmTensor<bf16, Chip, Cluster, QuarterSlice, m![J % 128, C]> =
                unsafe { wave_output.reshape() };
            let update_f32: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, C]> = device
                .sub
                .begin(update.view())
                .fetch::<m![J % 128, C / 16], m![C % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![J % 128, C / 8], m![C % 8]>()
                .commit_trim::<m![C % 8]>()
                .commit();
            let updated: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, C]> = device
                .main
                .begin_interleaved::<G2, _, _, _, _, _>(z_tile.view(), update_f32.view())
                .fetch::<m![J % 128, C / 32, G2], m![C % 32]>()
                .collect::<m![J % 128, C / 32, G2, C % 32 / 8], m![C % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<G2, m![J % 128, C / 32, C % 32 / 8]>()
                .vector_clip_zip(ClipBinaryOpF32::Add)
                .vector_final()
                .commit_trim::<m![C % 8]>()
                .commit();
            let updated: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, O]> =
                unsafe { updated.reshape() };
            updated
        };
        wave_output.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![I / 64 % 4], 1, OutputTile>(2),
        );
    };
    {
        let mask_row: DmTensor<f32, Chip, Cluster, Slice, m![K]> = mask
            .view()
            .tile::<m![I / 64 % 4], 1, m![I / 256, 1 # 4, I % 64, K]>(3)
            .to_dm(&mut device.tdma);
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
        let wave = row(device, &normalized_quarter3, &qkgv_weight_trf);
        let wave_output = attend(device, wave, &plane, &mask_row, &output_weight);
        // The residual re-reads its z tile: holding the FP32 tile through `attend` exceeds N512 SRAM.
        let wave_output = {
            let z_tile: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, C]> = z
                .view()
                .tile::<m![I / 64 % 4], 1, PairTile>(3)
                .to_dm(&mut device.tdma);
            let update: DmTensor<bf16, Chip, Cluster, QuarterSlice, m![J % 128, C]> =
                unsafe { wave_output.reshape() };
            let update_f32: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, C]> = device
                .sub
                .begin(update.view())
                .fetch::<m![J % 128, C / 16], m![C % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![J % 128, C / 8], m![C % 8]>()
                .commit_trim::<m![C % 8]>()
                .commit();
            let updated: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, C]> = device
                .main
                .begin_interleaved::<G2, _, _, _, _, _>(z_tile.view(), update_f32.view())
                .fetch::<m![J % 128, C / 32, G2], m![C % 32]>()
                .collect::<m![J % 128, C / 32, G2, C % 32 / 8], m![C % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<G2, m![J % 128, C / 32, C % 32 / 8]>()
                .vector_clip_zip(ClipBinaryOpF32::Add)
                .vector_final()
                .commit_trim::<m![C % 8]>()
                .commit();
            let updated: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 128, O]> =
                unsafe { updated.reshape() };
            updated
        };
        wave_output.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![I / 64 % 4], 1, OutputTile>(3),
        );
    };
    out
}
