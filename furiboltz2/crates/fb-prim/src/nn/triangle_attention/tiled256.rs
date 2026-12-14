//! 256-token tiled online-softmax `TriangleAttention` primitives (`N = 256 * k`, `N > 512`): [`project_bias_tile`],
//! [`project_qkvg_tile`], [`attend_online_step`] (FlashAttention-2 FP32 online softmax over one 256-key tile) and
//! [`finish_tile`] (`bf16(acc / row_sum) · gate`, `W_o` projection, FP32 residual add).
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
    Hx = 4
];

pub use crate::nn::Chip;

type Cluster = m![I / 128];
type Slice = m![I % 64, H];
type QuarterSlice = m![I % 64, J / 64];
type Dm<E> = DmTensor<bf16, Chip, Cluster, Slice, E>;
type DmF32<E> = DmTensor<f32, Chip, Cluster, Slice, E>;

pub type QTile = HbmTensor<bf16, Chip, m![I / 64 % 2, I / 128, I % 64, H, J, D]>;
pub type KTile = HbmTensor<bf16, Chip, m![I / 64 % 2, I / 128, I % 64, H, K, D]>;
pub type VTile = HbmTensor<bf16, Chip, m![I / 64 % 2, I / 128, I % 64, H, D, K]>;
pub type GateTile = HbmTensor<bf16, Chip, m![I / 64 % 2, I / 128, I % 64, H, J, D]>;
pub type BiasTile = HbmTensor<bf16, Chip, m![H, I, K]>;
pub type AccTile = HbmTensor<f32, Chip, m![I / 64 % 2, I / 128, I % 64, H, J, D]>;
pub type StatTile = HbmTensor<f32, Chip, m![I / 64 % 2, I / 128, I % 64, H, J, L8]>;

/// LayerNorm on one outer wave (`wave = 0` or `1`), rebuilt across all 4 head slices.
fn normalize_wave(
    device: &mut Device,
    z_quarter: &DmTensor<f32, Chip, Cluster, QuarterSlice, m![I / 64 % 2, J % 64, C]>,
    wave: usize,
    gamma: &VrfTensor<f32, Chip, Cluster, QuarterSlice, m![C]>,
    beta: &VrfTensor<f32, Chip, Cluster, QuarterSlice, m![C]>,
) -> Dm<m![J, C]> {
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
    unsafe { normalized.reshape() }
}

/// Projects one `[256, 256, 128]` pair tile into its `[H, I, K]` BF16 attention bias tile.
pub fn project_bias_tile<Pairs: M>(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, Pairs>,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
    bias_weight: &HbmTensor<bf16, Chip, m![H, L8, C]>,
    bias_out: &mut BiasTile,
) {
    let z_quarter: DmTensor<f32, Chip, Cluster, QuarterSlice, m![I / 64 % 2, J % 64, C]> =
        z.to_dm(&mut device.tdma);
    let gamma_dm: DmTensor<f32, Chip, Cluster, Slice, m![C]> = gamma.to_dm(&mut device.tdma);
    let beta_dm: DmTensor<f32, Chip, Cluster, Slice, m![C]> = beta.to_dm(&mut device.tdma);
    let bias_weight_dm: Dm<m![L8, C]> = bias_weight.to_dm(&mut device.tdma);

    let bias_weight_trf: TrfTensor<bf16, Chip, Cluster, Slice, m![L8], m![C]> = device
        .sub
        .begin(bias_weight_dm.view())
        .fetch::<m![L8, C / 16], m![C % 16]>()
        .collect::<m![L8, C / 16], m![C % 16]>()
        .to_trf();
    let gamma_vrf: VrfTensor<f32, Chip, Cluster, Slice, m![C]> = device
        .sub
        .begin(gamma_dm.view())
        .fetch::<m![C / 8], m![C % 8]>()
        .collect::<m![C / 8], m![C % 8]>()
        .to_vrf();
    let beta_vrf: VrfTensor<f32, Chip, Cluster, Slice, m![C]> = device
        .sub
        .begin(beta_dm.view())
        .fetch::<m![C / 8], m![C % 8]>()
        .collect::<m![C / 8], m![C % 8]>()
        .to_vrf();
    let gamma_vrf: VrfTensor<f32, Chip, Cluster, QuarterSlice, m![C]> =
        unsafe { gamma_vrf.reshape() };
    let beta_vrf: VrfTensor<f32, Chip, Cluster, QuarterSlice, m![C]> =
        unsafe { beta_vrf.reshape() };

    #[unroll]
    for wave in 0..2 {
        let normalized = normalize_wave(device, &z_quarter, wave, &gamma_vrf, &beta_vrf);
        let bias_lanes: Dm<m![K, L8]> = device
            .main
            .begin(unsafe {
                normalized
                    .view()
                    .reshape::<Chip, Cluster, Slice, m![K, C]>()
            })
            .fetch::<m![K, C / 16], m![C % 16]>()
            .collect::<m![K, C / 16], m![C % 16]>()
            .contract_outer::<m![K, C / 32], m![C % 32], _, _, _>(&bias_weight_trf)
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
        bias_row.view().to_hbm_view(
            &mut device.tdma,
            bias_out
                .view_mut()
                .tile::<m![I / 64 % 2], 1, m![H, I / 128, 1 #{!} 2, I % 64, K]>(wave),
        );
    }
}

/// Projects one `[256, 256, 128]` pair tile into scaled `q`, `k`, `vᵀ`, and `sigmoid(gate)` tiles.
#[allow(clippy::too_many_arguments)]
pub fn project_qkvg_tile<Pairs: M>(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, Pairs>,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
    qkgv_weight: &HbmTensor<bf16, Chip, m![H, P4, D, C]>,
    q_out: &mut QTile,
    k_out: &mut KTile,
    v_out: &mut VTile,
    gate_out: &mut GateTile,
) {
    let z_quarter: DmTensor<f32, Chip, Cluster, QuarterSlice, m![I / 64 % 2, J % 64, C]> =
        z.to_dm(&mut device.tdma);
    let gamma_dm: DmTensor<f32, Chip, Cluster, Slice, m![C]> = gamma.to_dm(&mut device.tdma);
    let beta_dm: DmTensor<f32, Chip, Cluster, Slice, m![C]> = beta.to_dm(&mut device.tdma);
    let qkgv_weight_pieces: DmTensor<bf16, Chip, m![Xc], m![Xs, D, H], m![P4, C]> =
        qkgv_weight.to_dm(&mut device.tdma);

    let qkgv_weight_dm: DmTensor<bf16, Chip, m![Xc], m![Xs, X32, H], m![P4, D, C]> = device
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
    let qkgv_weight_dm: Dm<m![P4, D, C]> = unsafe { qkgv_weight_dm.reshape() };
    let qkgv_weight_trf: TrfTensor<bf16, Chip, Cluster, Slice, m![D % 8], m![P4, D / 8, C]> =
        device
            .sub
            .begin(qkgv_weight_dm.view())
            .fetch::<m![D % 8, P4, D / 8, C / 16], m![C % 16]>()
            .collect::<m![D % 8, P4, D / 8, C / 16], m![C % 16]>()
            .to_trf();

    let gamma_vrf: VrfTensor<f32, Chip, Cluster, Slice, m![C]> = device
        .sub
        .begin(gamma_dm.view())
        .fetch::<m![C / 8], m![C % 8]>()
        .collect::<m![C / 8], m![C % 8]>()
        .to_vrf();
    let beta_vrf: VrfTensor<f32, Chip, Cluster, Slice, m![C]> = device
        .sub
        .begin(beta_dm.view())
        .fetch::<m![C / 8], m![C % 8]>()
        .collect::<m![C / 8], m![C % 8]>()
        .to_vrf();
    let gamma_vrf: VrfTensor<f32, Chip, Cluster, QuarterSlice, m![C]> =
        unsafe { gamma_vrf.reshape() };
    let beta_vrf: VrfTensor<f32, Chip, Cluster, QuarterSlice, m![C]> =
        unsafe { beta_vrf.reshape() };

    #[unroll]
    for wave in 0..2 {
        let normalized = normalize_wave(device, &z_quarter, wave, &gamma_vrf, &beta_vrf);
        let projections: Dm<m![P4, J, D]> = device
            .main
            .begin(normalized.view())
            .fetch::<m![P4, J, C / 16], m![C % 16]>()
            .collect::<m![P4, J, C / 16], m![C % 16]>()
            .contract_outer::<m![P4, J, C / 32, D / 8], m![C % 32], _, _, _>(&qkgv_weight_trf)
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
        k.view().to_hbm_view(
            &mut device.tdma,
            k_out
                .view_mut()
                .tile::<m![I / 64 % 2], 1, m![1 #{!} 2, I / 128, I % 64, H, K, D]>(wave),
        );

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
        v_transposed.view().to_hbm_view(
            &mut device.tdma,
            v_out
                .view_mut()
                .tile::<m![I / 64 % 2], 1, m![1 #{!} 2, I / 128, I % 64, H, D, K]>(wave),
        );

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
        q.view().to_hbm_view(
            &mut device.tdma,
            q_out
                .view_mut()
                .tile::<m![I / 64 % 2], 1, m![1 #{!} 2, I / 128, I % 64, H, J, D]>(wave),
        );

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
        gate.view().to_hbm_view(
            &mut device.tdma,
            gate_out
                .view_mut()
                .tile::<m![I / 64 % 2], 1, m![1 #{!} 2, I / 128, I % 64, H, J, D]>(wave),
        );
    }
}

/// One 32-query online-softmax update step against one 256-key tile.
#[allow(clippy::too_many_arguments)]
fn online_block(
    device: &mut Device,
    q: DmTensorView<'_, bf16, Chip, Cluster, Slice, m![1 # 8, J % 32, D]>,
    k_trf: &TrfTensor<bf16, Chip, Cluster, Slice, m![K % 8], m![K / 8, D]>,
    v_trf: &TrfTensor<bf16, Chip, Cluster, Slice, m![D % 8], m![D / 8, K]>,
    bias: &Dm<m![J % 32, K]>,
    mask_bias: &VrfTensor<f32, Chip, Cluster, Slice, m![K]>,
    prev_acc: &DmF32<m![J % 32, D]>,
    prev_max: &DmF32<m![J % 32, 1 # 8]>,
    prev_sum: &DmF32<m![J % 32, 1 # 8]>,
) -> (
    DmF32<m![J % 32, D]>,
    DmF32<m![J % 32, 1 # 8]>,
    DmF32<m![J % 32, 1 # 8]>,
) {
    let a: Dm<m![J % 32, K]> = device
        .main
        .begin(q)
        .fetch::<m![J % 32, D / 16], m![D % 16]>()
        .collect::<m![J % 32, D / 16], m![D % 16]>()
        .contract_outer::<m![J % 32, D / 32, K / 8], m![D % 32], _, _, _>(k_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![J % 32, K / 8]>()
        .contract_lane::<m![J % 32, K / 8], m![K % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, mask_bias)
        .vector_final()
        .cast::<bf16, m![K % 8 # 16]>()
        .commit_trim::<m![K % 8]>()
        .commit();
    let logits: Dm<m![J % 32, K]> = device
        .main
        .begin_interleaved::<G2, _, _, _, _, _>(a.view(), bias.view())
        .fetch::<m![J % 32, K / 64, G2], m![K % 64]>()
        .fetch_cast::<f32>()
        .collect::<m![J % 32, K / 64, G2, K % 64 / 8], m![K % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<G2, m![J % 32, K / 64, K % 64 / 8]>()
        .vector_clip_zip(ClipBinaryOpF32::Add)
        .vector_final()
        .cast::<bf16, m![K % 8 # 16]>()
        .commit_trim::<m![K % 8]>()
        .commit();

    let tile_max_dm: DmF32<m![J % 32, 1 # 8]> = device
        .main
        .begin(logits.view())
        .fetch::<m![J % 32, K / 16], m![K % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![J % 32, K / 8], m![K % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![J % 32, K / 4], m![K % 4]>()
        .vector_intra_slice_reduce::<K, m![J % 32], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let new_max_dm: DmF32<m![J % 32, 1 # 8]> = device
        .main
        .begin_interleaved::<G2, _, _, _, _, _>(tile_max_dm.view(), prev_max.view())
        .fetch::<m![J % 32, G2], m![1 # 8]>()
        .collect::<m![J % 32, G2], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<G2, m![J % 32]>()
        .vector_clip_zip(ClipBinaryOpF32::Max)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let (alpha_dm, tile_sum_dm, unnorm_probs) = {
        let new_max_vrf: VrfTensor<f32, Chip, Cluster, Slice, m![J % 32, 1 # 8]> = device
            .main
            .begin(new_max_dm.view())
            .fetch::<m![J % 32], m![1 # 8]>()
            .collect::<m![J % 32], m![1 # 8]>()
            .to_vrf(&mut device.sub);
        let alpha_dm: DmF32<m![J % 32, 1 # 8]> = device
            .main
            .begin(prev_max.view())
            .fetch::<m![J % 32], m![1 # 8]>()
            .collect::<m![J % 32], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let tile_sum_dm: DmF32<m![J % 32, 1 # 8]> = device
            .main
            .begin(logits.view())
            .fetch::<m![J % 32, K / 16], m![K % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![J % 32, K / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![J % 32, K / 4], m![K % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_intra_slice_reduce::<K, m![J % 32], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let unnorm_probs: Dm<m![J % 32, K]> = device
            .main
            .begin(logits.view())
            .fetch::<m![J % 32, K / 16], m![K % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![J % 32, K / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![J % 32, K / 4], m![K % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![J % 32, K / 8], m![K % 8]>()
            .vector_final()
            .cast::<bf16, m![K % 8 # 16]>()
            .commit_trim::<m![K % 8]>()
            .commit();
        (alpha_dm, tile_sum_dm, unnorm_probs)
    };

    let (scaled_sum, scaled_prev) = {
        let alpha_vrf: VrfTensor<f32, Chip, Cluster, Slice, m![J % 32, 1 # 8]> = device
            .main
            .begin(alpha_dm.view())
            .fetch::<m![J % 32], m![1 # 8]>()
            .collect::<m![J % 32], m![1 # 8]>()
            .to_vrf(&mut device.sub);
        let scaled_sum: DmF32<m![J % 32, 1 # 8]> = device
            .main
            .begin(prev_sum.view())
            .fetch::<m![J % 32], m![1 # 8]>()
            .collect::<m![J % 32], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let scaled_prev: DmF32<m![J % 32, D]> = device
            .main
            .begin(prev_acc.view())
            .fetch::<m![J % 32, D / 8], m![D % 8]>()
            .collect::<m![J % 32, D / 8], m![D % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![J % 32, D / 4], m![D % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
            .vector_widen_concat::<m![J % 32, D / 8], m![D % 8]>()
            .vector_final()
            .commit_trim::<m![D % 8]>()
            .commit();
        (scaled_sum, scaled_prev)
    };

    let next_sum_dm: DmF32<m![J % 32, 1 # 8]> = device
        .main
        .begin_interleaved::<G2, _, _, _, _, _>(scaled_sum.view(), tile_sum_dm.view())
        .fetch::<m![J % 32, G2], m![1 # 8]>()
        .collect::<m![J % 32, G2], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<G2, m![J % 32]>()
        .vector_clip_zip(ClipBinaryOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let tile_out: DmF32<m![J % 32, D]> = device
        .main
        .begin(unnorm_probs.view())
        .fetch::<m![J % 32, K / 16], m![K % 16]>()
        .collect::<m![J % 32, K / 16], m![K % 16]>()
        .contract_outer::<m![J % 32, K / 32, D / 8], m![K % 32], _, _, _>(v_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![J % 32, D / 8]>()
        .contract_lane::<m![J % 32, D / 8], m![D % 8]>(LaneMode::Interleaved)
        .commit_trim::<m![D % 8]>()
        .commit();

    let next_acc_dm: DmF32<m![J % 32, D]> = device
        .main
        .begin_interleaved::<G2, _, _, _, _, _>(scaled_prev.view(), tile_out.view())
        .fetch::<m![J % 32, D / 8, G2], m![D % 8]>()
        .collect::<m![J % 32, D / 8, G2], m![D % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<G2, m![J % 32, D / 8]>()
        .vector_clip_zip(ClipBinaryOpF32::Add)
        .vector_final()
        .commit_trim::<m![D % 8]>()
        .commit();

    (next_acc_dm, new_max_dm, next_sum_dm)
}

fn bias_block32(
    device: &mut Device,
    plane: &BiasTile,
    query_block: usize,
) -> Dm<m![J % 32, K]> {
    unsafe { plane.view().reshape::<Chip, m![H, J, K]>() }
        .tile::<m![J / 32], 1, m![H, 1 # 8, J % 32, K]>(query_block)
        .to_dm(&mut device.tdma)
}

/// Runs one FlashAttention-2 online-softmax step over a `256`-key tile for one outer wave (`WAVE = 0` or `1`)
/// and one half of the 256 queries (`HALF = 0` for blocks 0..4, `HALF = 1` for blocks 4..8).
#[allow(clippy::too_many_arguments)]
pub fn attend_online_step_slice<const WAVE: usize, const HALF: usize>(
    device: &mut Device,
    q_tile: &QTile,
    k_tile: &KTile,
    v_tile: &VTile,
    bias_tile: &BiasTile,
    mask_tile: &HbmTensor<f32, Chip, m![I, K]>,
    prev_acc: &AccTile,
    prev_max: &StatTile,
    prev_sum: &StatTile,
    next_acc: &mut AccTile,
    next_max: &mut StatTile,
    next_sum: &mut StatTile,
) {
    let mask_row: DmF32<m![K]> = mask_tile
        .view()
        .tile::<m![I / 64 % 2], 1, m![I / 128, 1 # 2, I % 64, K]>(WAVE)
        .to_dm(&mut device.tdma);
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

    let q_dm: Dm<m![J, D]> = q_tile
        .view()
        .tile::<m![I / 64 % 2], 1, m![1 # 2, I / 128, I % 64, H, J, D]>(WAVE)
        .to_dm(&mut device.tdma);
    let k_dm: Dm<m![K, D]> = k_tile
        .view()
        .tile::<m![I / 64 % 2], 1, m![1 # 2, I / 128, I % 64, H, K, D]>(WAVE)
        .to_dm(&mut device.tdma);
    let v_dm: Dm<m![D, K]> = v_tile
        .view()
        .tile::<m![I / 64 % 2], 1, m![1 # 2, I / 128, I % 64, H, D, K]>(WAVE)
        .to_dm(&mut device.tdma);
    let k_trf: TrfTensor<bf16, Chip, Cluster, Slice, m![K % 8], m![K / 8, D]> = device
        .sub
        .begin(k_dm.view())
        .fetch::<m![K % 8, K / 8, D / 16], m![D % 16]>()
        .collect::<m![K % 8, K / 8, D / 16], m![D % 16]>()
        .to_trf();
    let v_trf: TrfTensor<bf16, Chip, Cluster, Slice, m![D % 8], m![D / 8, K]> = device
        .sub
        .begin(v_dm.view())
        .fetch::<m![D % 8, D / 8, K / 16], m![K % 16]>()
        .collect::<m![D % 8, D / 8, K / 16], m![K % 16]>()
        .to_trf();

    #[unroll]
    for offset in 0..4 {
        let query_block = HALF * 4 + offset;
        let bias_b = bias_block32(device, bias_tile, query_block);
        let prev_acc_b: DmF32<m![J % 32, D]> = prev_acc
            .view()
            .tile::<m![I / 64 % 2], 1, m![1 # 2, I / 128, I % 64, H, J, D]>(WAVE)
            .tile::<m![J / 32], 1, m![1 # 2, I / 128, I % 64, H, 1 # 8, J % 32, D]>(query_block)
            .to_dm(&mut device.tdma);
        let prev_max_rows: DmF32<m![J % 32, L8]> = prev_max
            .view()
            .tile::<m![I / 64 % 2], 1, m![1 # 2, I / 128, I % 64, H, J, L8]>(WAVE)
            .tile::<m![J / 32], 1, m![1 # 2, I / 128, I % 64, H, 1 # 8, J % 32, L8]>(query_block)
            .to_dm(&mut device.tdma);
        // SAFETY: the same 32-byte rows, the statistic in the first lane.
        let prev_max_b: DmF32<m![J % 32, 1 # 8]> = unsafe { prev_max_rows.reshape() };
        let prev_sum_rows: DmF32<m![J % 32, L8]> = prev_sum
            .view()
            .tile::<m![I / 64 % 2], 1, m![1 # 2, I / 128, I % 64, H, J, L8]>(WAVE)
            .tile::<m![J / 32], 1, m![1 # 2, I / 128, I % 64, H, 1 # 8, J % 32, L8]>(query_block)
            .to_dm(&mut device.tdma);
        // SAFETY: the same 32-byte rows, the statistic in the first lane.
        let prev_sum_b: DmF32<m![J % 32, 1 # 8]> = unsafe { prev_sum_rows.reshape() };

        let (next_acc_b, next_max_b, next_sum_b) = online_block(
            device,
            q_dm.view()
                .tile::<m![J / 32], 1, m![1 # 8, J % 32, D]>(query_block),
            &k_trf,
            &v_trf,
            &bias_b,
            &mask_bias,
            &prev_acc_b,
            &prev_max_b,
            &prev_sum_b,
        );

        next_acc_b.view().to_hbm_view(
            &mut device.tdma,
            next_acc
                .view_mut()
                .tile::<m![I / 64 % 2], 1, m![1 #{!} 2, I / 128, I % 64, H, J, D]>(WAVE)
                .tile::<m![J / 32], 1, m![1 #{!} 2, I / 128, I % 64, H, 1 #{!} 8, J % 32, D]>(
                    query_block,
                ),
        );
        // SAFETY: the same 32-byte rows; storing all eight lanes writes whole rows.
        let next_max_rows: DmF32<m![J % 32, L8]> = unsafe { next_max_b.reshape() };
        next_max_rows.view().to_hbm_view(
            &mut device.tdma,
            next_max
                .view_mut()
                .tile::<m![I / 64 % 2], 1, m![1 #{!} 2, I / 128, I % 64, H, J, L8]>(WAVE)
                .tile::<m![J / 32], 1, m![1 #{!} 2, I / 128, I % 64, H, 1 #{!} 8, J % 32, L8]>(
                    query_block,
                ),
        );
        // SAFETY: the same 32-byte rows; storing all eight lanes writes whole rows.
        let next_sum_rows: DmF32<m![J % 32, L8]> = unsafe { next_sum_b.reshape() };
        next_sum_rows.view().to_hbm_view(
            &mut device.tdma,
            next_sum
                .view_mut()
                .tile::<m![I / 64 % 2], 1, m![1 #{!} 2, I / 128, I % 64, H, J, L8]>(WAVE)
                .tile::<m![J / 32], 1, m![1 #{!} 2, I / 128, I % 64, H, 1 #{!} 8, J % 32, L8]>(
                    query_block,
                ),
        );
    }
}

/// Runs one FlashAttention-2 online-softmax step over a `256`-key tile for both outer waves.
#[allow(clippy::too_many_arguments)]
pub fn attend_online_step(
    device: &mut Device,
    q_tile: &QTile,
    k_tile: &KTile,
    v_tile: &VTile,
    bias_tile: &BiasTile,
    mask_tile: &HbmTensor<f32, Chip, m![I, K]>,
    prev_acc: &AccTile,
    prev_max: &StatTile,
    prev_sum: &StatTile,
    next_acc: &mut AccTile,
    next_max: &mut StatTile,
    next_sum: &mut StatTile,
) {
    attend_online_step_slice::<0, 0>(
        device, q_tile, k_tile, v_tile, bias_tile, mask_tile, prev_acc, prev_max, prev_sum,
        next_acc, next_max, next_sum,
    );
}

fn project_output(
    device: &mut Device,
    gated: &Dm<m![J, D]>,
    output_weight_trf: &TrfTensor<bf16, Chip, Cluster, Slice, m![O % 8], m![O / 8, D]>,
) -> DmTensor<bf16, Chip, Cluster, QuarterSlice, m![J % 64, O]> {
    device
        .main
        .begin(gated.view())
        .fetch::<m![J, D / 16], m![D % 16]>()
        .collect::<m![J, D / 16], m![D % 16]>()
        .contract_outer::<m![J, D / 32, O / 8], m![D % 32], _, _, _>(output_weight_trf)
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

/// Normalizes `acc / row_sum`, applies the sigmoid gate, projects `W_o`, and adds the FP32 residual `z`.
#[allow(clippy::too_many_arguments)]
pub fn finish_tile<Pairs: M, PairTile: M, Output: M, OutputTile: M>(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, Pairs>,
    acc: &AccTile,
    row_sum: &StatTile,
    gate: &GateTile,
    output_weight: &HbmTensor<bf16, Chip, m![H, O, D]>,
    out: &mut HbmTensor<f32, Chip, Output>,
) {
    let output_weight_pieces: DmTensor<bf16, Chip, m![Xc], m![Xs, O % 32, H], m![O / 32, D]> =
        output_weight.to_dm(&mut device.tdma);
    let output_weight_dm: DmTensor<bf16, Chip, m![Xc], m![Xs, X32, H], m![O, D]> = device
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
    let output_weight_dm: Dm<m![O, D]> = unsafe { output_weight_dm.reshape() };
    let output_weight_trf: TrfTensor<bf16, Chip, Cluster, Slice, m![O % 8], m![O / 8, D]> =
        device
            .sub
            .begin(output_weight_dm.view())
            .fetch::<m![O % 8, O / 8, D / 16], m![D % 16]>()
            .collect::<m![O % 8, O / 8, D / 16], m![D % 16]>()
            .to_trf();

    #[unroll]
    for wave in 0..2 {
        let acc_dm: DmF32<m![J, D]> = acc
            .view()
            .tile::<m![I / 64 % 2], 1, m![1 # 2, I / 128, I % 64, H, J, D]>(wave)
            .to_dm(&mut device.tdma);
        let sum_rows: DmF32<m![J, L8]> = row_sum
            .view()
            .tile::<m![I / 64 % 2], 1, m![1 # 2, I / 128, I % 64, H, J, L8]>(wave)
            .to_dm(&mut device.tdma);
        // SAFETY: the same 32-byte rows, the sum in the first lane.
        let sum_dm: DmF32<m![J, 1 # 8]> = unsafe { sum_rows.reshape() };
        let gate_dm: Dm<m![J, D]> = gate
            .view()
            .tile::<m![I / 64 % 2], 1, m![1 # 2, I / 128, I % 64, H, J, D]>(wave)
            .to_dm(&mut device.tdma);

        let mut context: Dm<m![J, D]> = DmTensor::new();
        #[unroll]
        for query_block in 0..4 {
            let sum_vrf: VrfTensor<f32, Chip, Cluster, Slice, m![J % 64, 1 # 8]> = device
                .sub
                .begin(
                    sum_dm
                        .view()
                        .tile::<m![J / 64], 1, m![1 # 4, J % 64, 1 # 8]>(query_block),
                )
                .fetch::<m![J % 64], m![1 # 8]>()
                .collect::<m![J % 64], m![1 # 8]>()
                .to_vrf();
            device
                .main
                .begin(
                    acc_dm
                        .view()
                        .tile::<m![J / 64], 1, m![1 # 4, J % 64, D]>(query_block),
                )
                .fetch::<m![J % 64, D / 8], m![D % 8]>()
                .collect::<m![J % 64, D / 8], m![D % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![J % 64, D / 4], m![D % 4]>()
                .vector_fp_div(&sum_vrf)
                .vector_widen_concat::<m![J % 64, D / 8], m![D % 8]>()
                .vector_final()
                .cast::<bf16, m![D % 8 # 16]>()
                .commit_trim::<m![D % 8]>()
                .commit_view(
                    context
                        .view_mut()
                        .tile::<m![J / 64], 1, m![1 #{!} 4, J % 64, D]>(query_block),
                );
        }

        let gated: Dm<m![J, D]> = device
            .main
            .begin_interleaved::<G2, _, _, _, _, _>(context.view(), gate_dm.view())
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

        let update_bf16 = project_output(device, &gated, &output_weight_trf);
        let update_bf16: DmTensor<bf16, Chip, Cluster, QuarterSlice, m![J % 64, C]> =
            unsafe { update_bf16.reshape() };
        let update_f32: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 64, C]> = device
            .sub
            .begin(update_bf16.view())
            .fetch::<m![J % 64, C / 16], m![C % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![J % 64, C / 8], m![C % 8]>()
            .commit_trim::<m![C % 8]>()
            .commit();

        let z_tile: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 64, C]> = z
            .view()
            .tile::<m![I / 64 % 2], 1, PairTile>(wave)
            .to_dm(&mut device.tdma);
        let updated: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 64, C]> = device
            .main
            .begin_interleaved::<G2, _, _, _, _, _>(z_tile.view(), update_f32.view())
            .fetch::<m![J % 64, C / 32, G2], m![C % 32]>()
            .collect::<m![J % 64, C / 32, G2, C % 32 / 8], m![C % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<G2, m![J % 64, C / 32, C % 32 / 8]>()
            .vector_clip_zip(ClipBinaryOpF32::Add)
            .vector_final()
            .commit_trim::<m![C % 8]>()
            .commit();
        let updated: DmTensor<f32, Chip, Cluster, QuarterSlice, m![J % 64, O]> =
            unsafe { updated.reshape() };
        updated.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![I / 64 % 2], 1, OutputTile>(wave),
        );
    }
}
