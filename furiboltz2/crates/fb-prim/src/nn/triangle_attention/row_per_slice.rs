use super::*;
axes![
    I = 128,
    J = 128,
    K = 128,
    C = 128,
    H = 4,
    D = 32,
    O = 128,
    P3 = 3,
    L8 = 8,
    G2 = 2,
    Xc = 2,
    Xs = 2,
    X32 = 32,
    X64 = 64,
    Hx = 4,
    X16 = 16,
    Y16 = 16
];
pub use crate::nn::Chip;
type Cluster = m![I / 64];
type Slice = m![I % 64, H];

/// The 128-token schedule: z quarter rows rebuilt by a ring-4 switch, per-head weights by a ring-128 switch, bias rows
/// of both clusters by one DM→DM DMA and a ring-256 switch. `$zt` is the residual dtype. The ending node reads z
/// columns, so the mask argument is always the oriented `M[i,k]`: a 4-byte strided mask column is not a legal HBM→DM
/// DMA.
/// Softmax + AV: `exact` has upstream's rounding points; `deferred` (default) is flash-attention order.

/// All-gathers a 128-float vector held as 16 one-flit pieces per 16-slice ring onto every slice.
fn gather_channels(
    device: &mut Device,
    pieces: &DmTensor<f32, Chip, m![Xc], m![X16, C / 8], m![C % 8]>,
) -> DmTensor<f32, Chip, Cluster, Slice, m![C]> {
    let gathered: DmTensor<f32, Chip, m![Xc], m![X16, Y16], m![C / 8, C % 8]> = device
        .sub
        .begin(pieces.view())
        .fetch::<m![1], m![C % 8]>()
        .switch::<m![X16, Y16], m![C / 8]>(SwitchConfig::Broadcast1 {
            slice1: 16,
            slice0: 1,
        })
        .collect::<m![C / 8], m![C % 8]>()
        .commit_trim::<m![C % 8]>()
        .commit();
    unsafe { gathered.reshape() }
}

pub fn forward<Pairs: M, Output: M>(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, Pairs>,
    mask: &HbmTensor<f32, Chip, m![I, K]>,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
    qkg_weight: &HbmTensor<bf16, Chip, m![H, P3, D, C]>,
    value_weight: &HbmTensor<bf16, Chip, m![H, D, C]>,
    bias_weight: &HbmTensor<bf16, Chip, m![H, C]>,
    output_weight: &HbmTensor<bf16, Chip, m![H, O, D]>,
) -> HbmTensor<bf16, Chip, Output> {
    // All HBM reads first so the DMA queue runs ahead of compute; γ/β go before z as only the normalize pass needs
    // them.
    let gamma_pieces: DmTensor<f32, Chip, m![Xc], m![X16, C / 8], m![C % 8]> =
        gamma.to_dm(&mut device.tdma);
    let beta_pieces: DmTensor<f32, Chip, m![Xc], m![X16, C / 8], m![C % 8]> =
        beta.to_dm(&mut device.tdma);
    // Each byte of z is read once, in one DMA.
    let z_quarter: DmTensor<f32, Chip, Cluster, m![I % 64, J / 32], m![J % 32, C]> =
        z.to_dm(&mut device.tdma);
    let qkg_weight_pieces: DmTensor<bf16, Chip, m![Xc], m![Xs, D, H], m![P3, C]> =
        qkg_weight.to_dm(&mut device.tdma);
    let value_weight_pieces: DmTensor<bf16, Chip, m![Xc], m![Xs, D, H], m![C]> =
        value_weight.to_dm(&mut device.tdma);
    let output_weight_pieces: DmTensor<bf16, Chip, m![Xc], m![Xs, O % 32, H], m![O / 32, D]> =
        output_weight.to_dm(&mut device.tdma);
    let bias_weight: DmTensor<bf16, Chip, Cluster, Slice, m![C]> =
        bias_weight.to_dm(&mut device.tdma);
    let mask_row: DmTensor<f32, Chip, Cluster, Slice, m![K]> = mask.to_dm(&mut device.tdma);

    let gamma = gather_channels(device, &gamma_pieces);
    let beta = gather_channels(device, &beta_pieces);

    let qkg_weight: DmTensor<bf16, Chip, m![Xc], m![Xs, X32, H], m![P3, D, C]> = device
        .sub
        .begin(qkg_weight_pieces.view())
        .fetch::<m![P3], m![C]>()
        .switch::<m![Xs, X32, H], m![P3, D]>(SwitchConfig::Broadcast1 {
            slice1: 32,
            slice0: 4,
        })
        .collect::<m![P3, D, C / 16], m![C % 16]>()
        .commit_trim::<m![C % 16]>()
        .commit();
    let qkg_weight: DmTensor<bf16, Chip, Cluster, Slice, m![P3, D, C]> =
        unsafe { qkg_weight.reshape() };
    let value_weight: DmTensor<bf16, Chip, m![Xc], m![Xs, X32, H], m![D, C]> = device
        .sub
        .begin(value_weight_pieces.view())
        .fetch::<m![1], m![C]>()
        .switch::<m![Xs, X32, H], m![D]>(SwitchConfig::Broadcast1 {
            slice1: 32,
            slice0: 4,
        })
        .collect::<m![D, C / 16], m![C % 16]>()
        .commit_trim::<m![C % 16]>()
        .commit();
    let value_weight: DmTensor<bf16, Chip, Cluster, Slice, m![D, C]> =
        unsafe { value_weight.reshape() };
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
    let output_weight: DmTensor<bf16, Chip, Cluster, Slice, m![O, D]> =
        unsafe { output_weight.reshape() };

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
    let gamma: VrfTensor<f32, Chip, Cluster, m![I % 64, J / 32], m![C]> =
        unsafe { gamma.reshape() };
    let beta: VrfTensor<f32, Chip, Cluster, m![I % 64, J / 32], m![C]> =
        unsafe { beta.reshape() };
    let mean: VrfTensor<f32, Chip, Cluster, m![I % 64, J / 32], m![J % 32, 1 # 8]> = device
        .main
        .begin(z_quarter.view())
        .fetch::<m![J % 32, C / 8], m![C % 8]>()
        .collect::<m![J % 32, C / 8], m![C % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![J % 32, C / 4], m![C % 4]>()
        .vector_fp_binary(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            const { 1.0f32 / C::SIZE as f32 },
        )
        .vector_intra_slice_reduce::<C, m![J % 32], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    let square_sum: DmTensor<f32, Chip, Cluster, m![I % 64, J / 32], m![J % 32, 1 # 8]> =
        device
            .main
            .begin(z_quarter.view())
            .fetch::<m![J % 32, C / 8], m![C % 8]>()
            .collect::<m![J % 32, C / 8], m![C % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![J % 32, C / 4], m![C % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &mean)
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                BinaryArgMode::Mode00,
                0.0f32,
            )
            .vector_intra_slice_reduce::<C, m![J % 32], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
    let rstd: VrfTensor<f32, Chip, Cluster, m![I % 64, J / 32], m![J % 32, 1 # 8]> = device
        .main
        .begin(square_sum.view())
        .fetch::<m![J % 32], m![1 # 8]>()
        .collect::<m![J % 32], m![1 # 8]>()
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
    let normalized_quarter: DmTensor<bf16, Chip, Cluster, m![I % 64, J / 32], m![J % 32, C]> =
        device
            .main
            .begin(z_quarter.view())
            .fetch::<m![J % 32, C / 8], m![C % 8]>()
            .collect::<m![J % 32, C / 8], m![C % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![J % 32, C / 4], m![C % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &mean)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &rstd)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &gamma)
            .vector_widen_concat::<m![J % 32, C / 8], m![C % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &beta)
            .vector_final()
            .cast::<bf16, m![C % 8 # 16]>()
            .commit_trim::<m![C % 8]>()
            .commit();
    let normalized: DmTensor<bf16, Chip, Cluster, m![I % 64, Hx], m![J, C]> = device
        .main
        .begin(normalized_quarter.view())
        .fetch::<m![J % 32], m![C]>()
        .switch::<m![I % 64, Hx], m![J % 32, J / 32]>(SwitchConfig::Broadcast1 {
            slice1: 4,
            slice0: 1,
        })
        .collect::<m![J % 32, J / 32, C / 16], m![C % 16]>()
        .commit_trim::<m![C % 16]>()
        .commit();
    let normalized: DmTensor<bf16, Chip, Cluster, Slice, m![J, C]> =
        unsafe { normalized.reshape() };

    let qkg_weight: TrfTensor<bf16, Chip, Cluster, Slice, m![D % 8], m![P3, D / 8, C]> = device
        .sub
        .begin(qkg_weight.view())
        .fetch::<m![D % 8, P3, D / 8, C / 16], m![C % 16]>()
        .collect::<m![D % 8, P3, D / 8, C / 16], m![C % 16]>()
        .to_trf();
    let qkg: DmTensor<bf16, Chip, Cluster, Slice, m![P3, J, D]> = device
        .main
        .begin(normalized.view())
        .fetch::<m![P3, J, C / 16], m![C % 16]>()
        .collect::<m![P3, J, C / 16], m![C % 16]>()
        .contract_outer::<m![P3, J, C / 32, D / 8], m![C % 32], _, _, _>(&qkg_weight)
        .contract_packet::<m![1]>()
        .contract_time::<m![P3, J, D / 8]>()
        .contract_lane::<m![P3, J, D / 8], m![D % 8]>(LaneMode::Interleaved)
        .cast::<bf16, m![D % 8 # 16]>()
        .commit_trim::<m![D % 8]>()
        .commit();
    let normalized_keys = unsafe {
        normalized
            .view()
            .reshape::<Chip, Cluster, Slice, m![K, C]>()
    };
    let normalized_keys_trf: TrfTensor<bf16, Chip, Cluster, Slice, m![K % 8], m![K / 8, C]> =
        device
            .sub
            .begin(normalized_keys)
            .fetch::<m![K % 8, K / 8, C / 16], m![C % 16]>()
            .collect::<m![K % 8, K / 8, C / 16], m![C % 16]>()
            .to_trf();
    let bias_row: DmTensor<bf16, Chip, Cluster, Slice, m![K]> = device
        .main
        .begin(bias_weight.view())
        .fetch::<m![C / 16], m![C % 16]>()
        .collect::<m![C / 16], m![C % 16]>()
        .contract_outer::<m![C / 32, K / 8], m![C % 32], _, _, _>(&normalized_keys_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![K / 8]>()
        .contract_lane::<m![K / 8], m![K % 8]>(LaneMode::Interleaved)
        .cast::<bf16, m![K % 8 # 16]>()
        .commit_trim::<m![K % 8]>()
        .commit();
    // Both clusters' rows onto every slice (one DMA), then the head plane over each head's 64-slice ring.
    let mut bias_rows: DmTensor<bf16, Chip, m![Xc], Slice, m![I / 64, K]> = DmTensor::new();
    bias_row
        .view()
        .to_dm_view(&mut device.tdma, bias_rows.view_mut());
    let bias: DmTensor<bf16, Chip, m![Xc], m![X64, H], m![I / 64, I % 64, K]> = device
        .sub
        .begin(bias_rows.view())
        .fetch::<m![I / 64], m![K]>()
        .switch::<m![X64, H], m![I / 64, I % 64]>(SwitchConfig::Broadcast1 {
            slice1: 64,
            slice0: 4,
        })
        .collect::<m![I / 64, I % 64, K / 16], m![K % 16]>()
        .commit_trim::<m![K % 16]>()
        .commit();
    let bias: DmTensor<bf16, Chip, Cluster, Slice, m![J, K]> = unsafe { bias.reshape() };
    let v_transposed: DmTensor<bf16, Chip, Cluster, Slice, m![D, K]> = device
        .main
        .begin(value_weight.view())
        .fetch::<m![D, C / 16], m![C % 16]>()
        .collect::<m![D, C / 16], m![C % 16]>()
        .contract_outer::<m![D, C / 32, K / 8], m![C % 32], _, _, _>(&normalized_keys_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![D, K / 8]>()
        .contract_lane::<m![D, K / 8], m![K % 8]>(LaneMode::Interleaved)
        .cast::<bf16, m![K % 8 # 16]>()
        .commit_trim::<m![K % 8]>()
        .commit();
    let q: DmTensor<bf16, Chip, Cluster, Slice, m![J, D]> = device
        .main
        .begin(qkg.view().tile::<m![P3], 1, m![1 # 3, J, D]>(0))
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
    let k = unsafe { qkg.view().reshape::<Chip, Cluster, Slice, m![P3, K, D]>() }
        .tile::<m![P3], 1, m![1 # 3, K, D]>(1);
    let k_trf: TrfTensor<bf16, Chip, Cluster, Slice, m![K % 8], m![K / 8, D]> = device
        .sub
        .begin(k)
        .fetch::<m![K % 8, K / 8, D / 16], m![D % 16]>()
        .collect::<m![K % 8, K / 8, D / 16], m![D % 16]>()
        .to_trf();
    // a = bf16(q·k + 1e9 (m - 1)) is upstream's bf16(bf16(q·k) + mask_bias); the mask rides on the QK command's VE
    // chain so the logits pair pass needs no VRF operand.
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
    let a: DmTensor<bf16, Chip, Cluster, Slice, m![J, K]> = device
        .main
        .begin(q.view())
        .fetch::<m![J, D / 16], m![D % 16]>()
        .collect::<m![J, D / 16], m![D % 16]>()
        .contract_outer::<m![J, D / 32, K / 8], m![D % 32], _, _, _>(&k_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![J, K / 8]>()
        .contract_lane::<m![J, K / 8], m![K % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &mask_bias)
        .vector_final()
        .cast::<bf16, m![K % 8 # 16]>()
        .commit_trim::<m![K % 8]>()
        .commit();

    let logits: DmTensor<bf16, Chip, Cluster, Slice, m![J, K]> = device
        .main
        .begin_interleaved::<G2, _, _, _, _, _>(a.view(), bias.view())
        .fetch::<m![J, K / 64, G2], m![K % 64]>()
        .fetch_cast::<f32>()
        .collect::<m![J, K / 64, G2, K % 64 / 8], m![K % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<G2, m![J, K / 64, K % 64 / 8]>()
        .vector_clip_zip(ClipBinaryOpF32::Add)
        .vector_final()
        .cast::<bf16, m![K % 8 # 16]>()
        .commit_trim::<m![K % 8]>()
        .commit();

    let context: DmTensor<bf16, Chip, Cluster, Slice, m![J, D]> = {
        let mut probabilities: DmTensor<bf16, Chip, Cluster, Slice, m![J, K]> = DmTensor::new();
        for half in 0..2 {
            let row_max: VrfTensor<f32, Chip, Cluster, Slice, m![J % 64, 1 # 8]> = device
                .main
                .begin(
                    logits
                        .view()
                        .tile::<m![J / 64], 1, m![1 # 2, J % 64, K]>(half),
                )
                .fetch::<m![J % 64, K / 16], m![K % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![J % 64, K / 8], m![K % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![J % 64, K / 4], m![K % 4]>()
                .vector_intra_slice_reduce::<K, m![J % 64], m![1 # 4]>(
                    IntraSliceReduceOpF32::Max,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .to_vrf(&mut device.sub);
            let sum: VrfTensor<f32, Chip, Cluster, Slice, m![J % 64, 1 # 8]> = device
                .main
                .begin(
                    logits
                        .view()
                        .tile::<m![J / 64], 1, m![1 # 2, J % 64, K]>(half),
                )
                .fetch::<m![J % 64, K / 16], m![K % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![J % 64, K / 8], m![K % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![J % 64, K / 4], m![K % 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, &row_max)
                .vector_fp_unary(FpUnaryOp::Exp)
                .vector_intra_slice_reduce::<K, m![J % 64], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .to_vrf(&mut device.sub);
            device
                .main
                .begin(
                    logits
                        .view()
                        .tile::<m![J / 64], 1, m![1 # 2, J % 64, K]>(half),
                )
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
                .commit_view(
                    probabilities
                        .view_mut()
                        .tile::<m![J / 64], 1, m![1 #{!} 2, J % 64, K]>(half),
                );
        }

        let v_trf: TrfTensor<bf16, Chip, Cluster, Slice, m![D % 8], m![D / 8, K]> = device
            .sub
            .begin(v_transposed.view())
            .fetch::<m![D % 8, D / 8, K / 16], m![K % 16]>()
            .collect::<m![D % 8, D / 8, K / 16], m![K % 16]>()
            .to_trf();
        let context: DmTensor<bf16, Chip, Cluster, Slice, m![J, D]> = device
            .main
            .begin(probabilities.view())
            .fetch::<m![J, K / 16], m![K % 16]>()
            .collect::<m![J, K / 16], m![K % 16]>()
            .contract_outer::<m![J, K / 32, D / 8], m![K % 32], _, _, _>(&v_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![J, D / 8]>()
            .contract_lane::<m![J, D / 8], m![D % 8]>(LaneMode::Interleaved)
            .cast::<bf16, m![D % 8 # 16]>()
            .commit_trim::<m![D % 8]>()
            .commit();
        context
    };
    let gate: DmTensor<bf16, Chip, Cluster, Slice, m![J, D]> = device
        .main
        .begin(qkg.view().tile::<m![P3], 1, m![1 # 3, J, D]>(2))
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
    let gated: DmTensor<bf16, Chip, Cluster, Slice, m![J, D]> = device
        .main
        .begin_interleaved::<G2, _, _, _, _, _>(context.view(), gate.view())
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
    let out: DmTensor<bf16, Chip, Cluster, m![I % 64, J / 32], m![J % 32, O]> = device
        .main
        .begin(gated.view())
        .fetch::<m![J, D / 16], m![D % 16]>()
        .collect::<m![J, D / 16], m![D % 16]>()
        .contract_outer::<m![J, D / 32, O / 8], m![D % 32], _, _, _>(&output_weight_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![J, O / 8]>()
        .contract_lane::<m![J, O / 8], m![O % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<m![I % 64, J / 32], m![J % 32, O / 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .cast::<bf16, m![O % 8 # 16]>()
        .commit_trim::<m![O % 8]>()
        .commit();
    let out = out;
    out.to_hbm(&mut device.tdma)
}
