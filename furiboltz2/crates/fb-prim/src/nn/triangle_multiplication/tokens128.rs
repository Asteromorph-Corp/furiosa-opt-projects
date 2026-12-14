use crate::{
    ve_affine_bf16, ve_normalize_rows, ve_row_mean, ve_row_reciprocal, ve_row_square_sum,
    ve_row_std, ve_stat_to_vrf,
};
use furiosa_opt_std::prelude::*;
axes![
    I = 128,
    J = 128,
    K = 128,
    C = 128,
    F = 128,
    T = 4,
    NormRows = 16,
    ShardRows = 64,
    Interleave = 2,
    P = 16384,
    Clusters = 2,
    Slices = 256,
    ShardSlices = 128
];
use crate::nn::Chip;
type NormCluster = m![Clusters];
type NormSlice = m![Slices];
type Norm = DmTensor<bf16, Chip, NormCluster, NormSlice, m![NormRows, F]>;
type InputNorm = DmTensor<f32, Chip, NormCluster, NormSlice, m![NormRows, F]>;
type FrontWeight = DmTensor<bf16, Chip, m![C / 64], m![ShardSlices, C / 32 % 2], m![T, C % 32, F]>;
type GateWeight = DmTensor<bf16, Chip, NormCluster, m![Slices / 4, C / 32], m![C % 32, F]>;
type OutputWeight = DmTensor<bf16, Chip, NormCluster, NormSlice, m![C, F]>;
type Projections = DmTensor<bf16, Chip, m![C / 64], m![ShardSlices, C / 32 % 2], m![T, ShardRows, C % 32]>;
type Shard = DmTensor<bf16, Chip, m![C / 64], m![ShardSlices, C / 32 % 2], m![ShardRows, C % 32]>;
type Mask = DmTensor<f32, Chip, m![C / 64], m![ShardSlices, C / 32 % 2], m![ShardRows,1 #8]>;
type RoleView<'l> =
    DmTensorView<'l, bf16, Chip, m![C / 64], m![ShardSlices, C / 32 % 2], m![1 #4,ShardRows,C%32]>;
type GateWeightTrf =
    TrfTensor<bf16, Chip, NormCluster, NormSlice, m![C % 8], m![C / 8 % 4, C / 32, F]>;

/// Normalizes BF16 rows `[NormRows, F]` with VRF `gamma` and `beta` into BF16.
fn norm_affine(
    device: &mut Device,
    input: &Norm,
    gamma: &VrfTensor<f32, Chip, NormCluster, NormSlice, m![F]>,
    beta: &VrfTensor<f32, Chip, NormCluster, NormSlice, m![F]>,
) -> Norm {
    let mut out: DmTensor<bf16, Chip, NormCluster, NormSlice, m![NormRows, F]> = DmTensor::new();
    let mean: DmTensor<f32, Chip, NormCluster, NormSlice, m![NormRows,1 # 8]> =
        ve_row_mean!(device.sub, input.view(), cast_f32, [NormRows], F);
    let mean_vrf: VrfTensor<f32, Chip, NormCluster, NormSlice, m![NormRows,1 # 8]> =
        ve_stat_to_vrf!(device.sub, mean.view(), [NormRows]);
    let square_sum: DmTensor<f32, Chip, NormCluster, NormSlice, m![NormRows,1 # 8]> =
        ve_row_square_sum!(device.sub, input.view(), &mean_vrf, cast_f32, [NormRows], F);
    let deviation: DmTensor<f32, Chip, NormCluster, NormSlice, m![NormRows,1 # 8]> =
        ve_row_std!(device.sub, square_sum.view(), [NormRows], F, 1e-5f32);
    {
        let reciprocal: DmTensor<f32, Chip, NormCluster, NormSlice, m![NormRows,1 #8]> =
            ve_row_reciprocal!(device.sub, deviation.view(), [NormRows]);
        let reciprocal_vrf: VrfTensor<f32, Chip, NormCluster, NormSlice, m![NormRows,1 #8]> =
            ve_stat_to_vrf!(device.sub, reciprocal.view(), [NormRows]);
        let normalized: InputNorm = ve_normalize_rows!(
            device.sub,
            input.view(),
            &mean_vrf,
            mul &reciprocal_vrf,
            cast_f32,
            [NormRows],
            F
        );
        ve_affine_bf16!(
            device.sub,
            normalized.view(),
            gamma,
            beta,
            [NormRows],
            F,
            out.view_mut()
        );
    };
    out
}
/// Normalizes FP32 rows `[NormRows, F]` with VRF `gamma` and `beta` into BF16.
fn norm_f32(
    device: &mut Device,
    input: &InputNorm,
    gamma: &VrfTensor<f32, Chip, NormCluster, NormSlice, m![F]>,
    beta: &VrfTensor<f32, Chip, NormCluster, NormSlice, m![F]>,
) -> Norm {
    let mut out: DmTensor<bf16, Chip, NormCluster, NormSlice, m![NormRows, F]> = DmTensor::new();
    let mean: DmTensor<f32, Chip, NormCluster, NormSlice, m![NormRows,1 # 8]> =
        ve_row_mean!(device.sub, input.view(), cast_f32, [NormRows], F);
    let mean_vrf: VrfTensor<f32, Chip, NormCluster, NormSlice, m![NormRows,1 # 8]> =
        ve_stat_to_vrf!(device.sub, mean.view(), [NormRows]);
    let square_sum: DmTensor<f32, Chip, NormCluster, NormSlice, m![NormRows,1 # 8]> =
        ve_row_square_sum!(device.sub, input.view(), &mean_vrf, cast_f32, [NormRows], F);
    let deviation: DmTensor<f32, Chip, NormCluster, NormSlice, m![NormRows,1 # 8]> =
        ve_row_std!(device.sub, square_sum.view(), [NormRows], F, 1e-5f32);
    {
        let reciprocal: DmTensor<f32, Chip, NormCluster, NormSlice, m![NormRows,1 #8]> =
            ve_row_reciprocal!(device.sub, deviation.view(), [NormRows]);
        let reciprocal_vrf: VrfTensor<f32, Chip, NormCluster, NormSlice, m![NormRows,1 #8]> =
            ve_stat_to_vrf!(device.sub, reciprocal.view(), [NormRows]);
        let normalized: InputNorm = ve_normalize_rows!(
            device.sub,
            input.view(),
            &mean_vrf,
            mul &reciprocal_vrf,
            cast_f32,
            [NormRows],
            F
        );
        ve_affine_bf16!(
            device.sub,
            normalized.view(),
            gamma,
            beta,
            [NormRows],
            F,
            out.view_mut()
        );
    };
    out
}

/// Applies `projection * sigmoid(gate) * mask` in FP32 with BF16 rounding.
fn masked_gate(
    device: &mut Device,
    projection: RoleView<'_>,
    gate: RoleView<'_>,
    mask: &Mask,
) -> Shard {
    let mask_vrf: VrfTensor<f32, Chip, m![C / 64], m![ShardSlices, C / 32 % 2], m![ShardRows,1 #8]> = device
        .sub
        .begin(mask.view())
        .fetch::<m![ShardRows], m![1 #8]>()
        .collect::<m![ShardRows], m![1 #8]>()
        .to_vrf();
    // Binary mask is folded before the explicit BF16 sigmoid boundary: the zero/one cases are exact.
    let sigmoid_gate: DmTensor<bf16, Chip, m![C / 64], m![ShardSlices, C / 32 % 2], m![1 #4,ShardRows,C%32]> =
        device
            .main
            .begin(gate)
            .fetch::<m![ShardRows, C % 32 / 16], m![C % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![ShardRows, C % 32 / 8], m![C % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![ShardRows, C % 32 / 4], m![C % 4]>()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &mask_vrf)
            .vector_widen_concat::<m![ShardRows, C % 32 / 8], m![C % 8]>()
            .vector_final()
            .cast::<bf16, m![C%8 #16]>()
            .commit_trim::<m![C % 8]>()
            .commit();
    device
        .main
        .begin_interleaved::<Interleave, _, _, _, _, _>(sigmoid_gate.view(), projection)
        .fetch::<m![ShardRows / 2, Interleave], m![ShardRows % 2, C % 32]>()
        .fetch_cast::<f32>()
        .collect::<m![ShardRows / 2, Interleave, ShardRows % 2, C % 32 / 8], m![C % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Interleave, m![ShardRows / 2, ShardRows % 2, C % 32 / 8]>()
        .vector_narrow_split::<m![ShardRows, C % 32 / 4], m![C % 4]>()
        .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_widen_concat::<m![ShardRows, C % 32 / 8], m![C % 8]>()
        .vector_final()
        .cast::<bf16, m![C%8 #16]>()
        .commit_trim::<m![C % 8]>()
        .commit()
}

/// Projects normalized rows `[NormRows, F]` through `gate_weight_trf` and applies sigmoid.
fn project_gate(
    device: &mut Device,
    normalized: &Norm,
    gate_weight_trf: &GateWeightTrf,
) -> Norm {
    let projected: DmTensor<bf16, Chip, NormCluster, NormSlice, m![NormRows, C]> = device
        .main
        .begin(normalized.view())
        .fetch::<m![NormRows], m![F]>()
        .collect::<m![NormRows, F / 16], m![F % 16]>()
        .contract_outer::<m![NormRows, F / 32, C / 8 % 4, C / 32], m![F % 32], _, _, _>(
            gate_weight_trf,
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![NormRows, C / 8 % 4, C / 32]>()
        .contract_lane::<m![NormRows, C / 8 % 4, C / 32], m![C % 8]>(LaneMode::Interleaved)
        .commit_trim::<m![C % 8]>()
        .commit_cast::<bf16>()
        .commit();
    let projected: Norm = unsafe { projected.reshape() };
    device
        .sub
        .begin(projected.view())
        .fetch::<m![NormRows, F / 16], m![F % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![NormRows, F / 8], m![F % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![NormRows, F / 4], m![F % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![NormRows, F / 8], m![F % 8]>()
        .vector_final()
        .cast::<bf16, m![F%8 #16]>()
        .commit_trim::<m![F % 8]>()
        .commit()
}

/// Emits one `128`-token outgoing/incoming front tile block.
macro_rules! front_tile_128 {
    (
        out: $device:expr, $z_tile:expr, $mask_tile:expr, $tile:expr,
        $gamma:expr, $beta:expr, $front_weight_trf:expr, $gate_weight_trf:expr,
        $gate:expr, $out_a:expr, $out_b:expr
    ) => {{
        let z_tile = $z_tile;
        let z_tile: InputNorm = unsafe { z_tile.reshape() };
        let normalized = norm_f32($device, &z_tile, &$gamma, &$beta);
        let output_gate = project_gate($device, &normalized, &$gate_weight_trf);
        unsafe {
            output_gate
                .view()
                .reshape::<Chip, m![K / 32 % 2], m![I % 64, K / 64, K / 16 % 2], m![K % 16, C]>()
        }
        .to_hbm_view(
            &mut $device.tdma,
            $gate
                .view_mut()
                .tile::<m![I / 64], 1, m![1 #{!}2,I%64,K,C]>($tile),
        );
        let normalized = unsafe {
            normalized
                .reshape::<Chip, m![K / 32 % 2], m![I % 64, K / 64, K / 16 % 2], m![K % 16, F]>()
        };
        let normalized: DmTensor<
            bf16,
            Chip,
            m![C / 64],
            m![I % 64, K / 64, K / 16 % 2],
            m![K / 32 % 2, K % 16, F],
        > = normalized.to_dm(&mut $device.tdma);
        let normalized: DmTensor<
            bf16,
            Chip,
            m![C / 64],
            m![I % 64, K / 64, C / 32 % 2],
            m![K % 64, F],
        > = $device
            .main
            .begin(normalized.view())
            .fetch::<m![K / 32 % 2, K % 16], m![F]>()
            .switch::<m![I % 64, K / 64, C / 32 % 2], m![K / 32 % 2, K % 16, K / 16 % 2]>(
                SwitchConfig::Broadcast1 {
                    slice1: 2,
                    slice0: 1,
                },
            )
            .collect::<m![K / 32 % 2, K % 16, K / 16 % 2, F / 16], m![F % 16]>()
            .commit_trim::<m![F % 16]>()
            .commit();
        let normalized: DmTensor<bf16, Chip, m![C / 64], m![ShardSlices, C / 32 % 2], m![ShardRows, F]> =
            unsafe { normalized.reshape() };
        let projections: Projections = $device
            .main
            .begin(normalized.view())
            .fetch::<m![ShardRows], m![F]>()
            .collect::<m![ShardRows, F / 16], m![F % 16]>()
            .contract_outer::<m![ShardRows, F / 32, T, C / 8 % 4], m![F % 32], _, _, _>(
                &$front_weight_trf,
            )
            .contract_packet::<m![1]>()
            .contract_time::<m![ShardRows, T, C / 8 % 4]>()
            .contract_lane::<m![ShardRows, T, C / 8 % 4], m![C % 8]>(LaneMode::Interleaved)
            .commit_trim::<m![C % 8]>()
            .commit_cast::<bf16>()
            .commit();
        let tile_mask: Mask = unsafe { $mask_tile.reshape() };
        let a_projection = projections.view().tile::<m![T], 1, m![1 #4,ShardRows,C%32]>(0);
        let b_projection = projections.view().tile::<m![T], 1, m![1 #4,ShardRows,C%32]>(1);
        let a_gate = projections.view().tile::<m![T], 1, m![1 #4,ShardRows,C%32]>(2);
        let b_gate = projections.view().tile::<m![T], 1, m![1 #4,ShardRows,C%32]>(3);
        macro_rules! store_shard {
            ($proj:expr, $proj_gate:expr, $out_hbm:expr) => {{
                let shard = masked_gate($device, $proj, $proj_gate, &tile_mask);
                let shard = unsafe {
                    shard.reshape::<Chip, m![C / 64], m![I % 64, K / 64, C / 32 % 2], m![K % 64, C % 32]>()
                };
                let shard: DmTensor<
                    bf16,
                    Chip,
                    m![C / 64],
                    m![I % 64, K / 64, C / 32 % 2],
                    m![C % 32, K % 64],
                > = $device
                    .main
                    .begin(shard.view())
                    .fetch::<m![K % 64 / 4, C % 32 / 16, K % 4], m![C % 16]>()
                    .collect::<m![K % 64 / 4, C % 32 / 16, K % 4], m![C % 16]>()
                    .transpose::<m![K % 64 / 4, C % 32], m![K%4 #16]>()
                    .commit_trim::<m![K % 4]>()
                    .commit();
                let shard: DmTensor<
                    bf16,
                    Chip,
                    m![C / 64],
                    m![I % 64, C / 16 % 2, C / 32 % 2],
                    m![C % 16, K],
                > = $device
                    .main
                    .begin(shard.view())
                    .fetch::<m![C / 16 % 2, C % 16], m![K % 64]>()
                    .switch::<m![I % 64, C / 16 % 2, C / 32 % 2], m![C % 16, K / 64]>(
                        SwitchConfig::InterTranspose {
                            slice1: 2,
                            slice0: 2,
                            time0: 16,
                        },
                    )
                    .collect::<m![C % 16, K / 64, K % 64 / 16], m![K % 16]>()
                    .commit_trim::<m![K % 16]>()
                    .commit();
                shard.view().to_hbm_view(
                    &mut $device.tdma,
                    $out_hbm
                        .view_mut()
                        .tile::<m![I / 64], 1, m![C,1 #{!}2,I%64,K]>($tile),
                );
            }};
        }
        store_shard!(a_projection, a_gate, $out_a);
        store_shard!(b_projection, b_gate, $out_b);
    }};
    (
        in: $device:expr, $z_tile:expr, $mask_tile:expr, $tile:expr,
        $gamma:expr, $beta:expr, $front_weight_trf:expr, $gate_weight_trf:expr,
        $gate:expr, $out_a:expr, $out_b:expr
    ) => {{
        let z_tile = $z_tile;
        let z_tile: InputNorm = unsafe { z_tile.reshape() };
        let normalized = norm_f32($device, &z_tile, &$gamma, &$beta);
        let output_gate = project_gate($device, &normalized, &$gate_weight_trf);
        unsafe {
            output_gate
                .view()
                .reshape::<Chip, m![I / 32 % 2], m![K % 64, I / 64, I / 16 % 2], m![I % 16, C]>()
        }
        .to_hbm_view(
            &mut $device.tdma,
            $gate
                .view_mut()
                .tile::<m![K / 64], 1, m![I,1 #{!}2,K%64,C]>($tile),
        );
        let normalized = unsafe {
            normalized
                .reshape::<Chip, m![I / 32 % 2], m![K % 64, I / 64, I / 16 % 2], m![I % 16, F]>()
        };
        let normalized: DmTensor<
            bf16,
            Chip,
            m![C / 64],
            m![K % 64, I / 64, I / 16 % 2],
            m![I / 32 % 2, I % 16, F],
        > = normalized.to_dm(&mut $device.tdma);
        let normalized: DmTensor<
            bf16,
            Chip,
            m![C / 64],
            m![K % 64, I / 64, C / 32 % 2],
            m![I % 64, F],
        > = $device
            .main
            .begin(normalized.view())
            .fetch::<m![I / 32 % 2, I % 16], m![F]>()
            .switch::<m![K % 64, I / 64, C / 32 % 2], m![I / 32 % 2, I % 16, I / 16 % 2]>(
                SwitchConfig::Broadcast1 {
                    slice1: 2,
                    slice0: 1,
                },
            )
            .collect::<m![I / 32 % 2, I % 16, I / 16 % 2, F / 16], m![F % 16]>()
            .commit_trim::<m![F % 16]>()
            .commit();
        let normalized: DmTensor<bf16, Chip, m![C / 64], m![ShardSlices, C / 32 % 2], m![ShardRows, F]> =
            unsafe { normalized.reshape() };
        let projections: Projections = $device
            .main
            .begin(normalized.view())
            .fetch::<m![ShardRows], m![F]>()
            .collect::<m![ShardRows, F / 16], m![F % 16]>()
            .contract_outer::<m![ShardRows, F / 32, T, C / 8 % 4], m![F % 32], _, _, _>(
                &$front_weight_trf,
            )
            .contract_packet::<m![1]>()
            .contract_time::<m![ShardRows, T, C / 8 % 4]>()
            .contract_lane::<m![ShardRows, T, C / 8 % 4], m![C % 8]>(LaneMode::Interleaved)
            .commit_trim::<m![C % 8]>()
            .commit_cast::<bf16>()
            .commit();
        let tile_mask: Mask = unsafe { $mask_tile.reshape() };
        let a_projection = projections.view().tile::<m![T], 1, m![1 #4,ShardRows,C%32]>(0);
        let b_projection = projections.view().tile::<m![T], 1, m![1 #4,ShardRows,C%32]>(1);
        let a_gate = projections.view().tile::<m![T], 1, m![1 #4,ShardRows,C%32]>(2);
        let b_gate = projections.view().tile::<m![T], 1, m![1 #4,ShardRows,C%32]>(3);
        macro_rules! store_shard {
            ($proj:expr, $proj_gate:expr, $out_hbm:expr) => {{
                let shard = masked_gate($device, $proj, $proj_gate, &tile_mask);
                let shard = unsafe {
                    shard.reshape::<Chip, m![C / 64], m![K % 64, I / 64, C / 32 % 2], m![I % 64, C % 32]>()
                };
                let shard: DmTensor<
                    bf16,
                    Chip,
                    m![C / 64],
                    m![K % 64, I / 64, C / 32 % 2],
                    m![C % 32, I % 64],
                > = $device
                    .main
                    .begin(shard.view())
                    .fetch::<m![I % 64 / 4, C % 32 / 16, I % 4], m![C % 16]>()
                    .collect::<m![I % 64 / 4, C % 32 / 16, I % 4], m![C % 16]>()
                    .transpose::<m![I % 64 / 4, C % 32], m![I%4 #16]>()
                    .commit_trim::<m![I % 4]>()
                    .commit();
                let shard: DmTensor<
                    bf16,
                    Chip,
                    m![C / 64],
                    m![K % 64, C / 16 % 2, C / 32 % 2],
                    m![C % 16, I],
                > = $device
                    .main
                    .begin(shard.view())
                    .fetch::<m![C / 16 % 2, C % 16], m![I % 64]>()
                    .switch::<m![K % 64, C / 16 % 2, C / 32 % 2], m![C % 16, I / 64]>(
                        SwitchConfig::InterTranspose {
                            slice1: 2,
                            slice0: 2,
                            time0: 16,
                        },
                    )
                    .collect::<m![C % 16, I / 64, I % 64 / 16], m![I % 16]>()
                    .commit_trim::<m![I % 16]>()
                    .commit();
                shard.view().to_hbm_view(
                    &mut $device.tdma,
                    $out_hbm
                        .view_mut()
                        .tile::<m![K / 64], 1, m![C,1 #{!}2,K%64,I]>($tile),
                );
            }};
        }
        store_shard!(a_projection, a_gate, $out_a);
        store_shard!(b_projection, b_gate, $out_b);
    }};
}

/// Computes outgoing `LN_in(z)`, output gate, and masked `a`/`b` projections into HBM.
#[allow(clippy::too_many_arguments)]
fn front_out(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, m![I, K, F]>,
    gamma: &HbmTensor<f32, Chip, m![F]>,
    beta: &HbmTensor<f32, Chip, m![F]>,
    front_weight: &FrontWeight,
    gate_weight: &GateWeight,
    mask: &HbmTensor<f32, Chip, m![I,K,1 #8]>,
    out_a: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
    out_b: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
    gate: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
) {
    let gamma: DmTensor<f32, Chip, NormCluster, NormSlice, m![F]> =
        gamma.to_dm(&mut device.tdma);
    let beta: DmTensor<f32, Chip, NormCluster, NormSlice, m![F]> = beta.to_dm(&mut device.tdma);
    let gamma: VrfTensor<f32, Chip, NormCluster, NormSlice, m![F]> = device
        .sub
        .begin(gamma.view())
        .fetch::<m![F / 8], m![F % 8]>()
        .collect::<m![F / 8], m![F % 8]>()
        .to_vrf();
    let beta: VrfTensor<f32, Chip, NormCluster, NormSlice, m![F]> = device
        .sub
        .begin(beta.view())
        .fetch::<m![F / 8], m![F % 8]>()
        .collect::<m![F / 8], m![F % 8]>()
        .to_vrf();
    type ZTileOut = DmTensor<f32, Chip, m![K / 32 % 2], m![I % 64, K / 64, K / 16 % 2], m![K % 16, F]>;
    type MaskTileOut = DmTensor<f32, Chip, m![C / 64], m![I % 64, K / 64, C / 32 % 2], m![K%64,1 #8]>;
    let z_tile0: ZTileOut = z.view().tile::<m![I / 64], 1, m![1 #2,I%64,K,F]>(0).to_dm(&mut device.tdma);
    let z_tile1: ZTileOut = z.view().tile::<m![I / 64], 1, m![1 #2,I%64,K,F]>(1).to_dm(&mut device.tdma);
    let mask_tile0: MaskTileOut = mask.view().tile::<m![I / 64], 1, m![1 #2,I%64,K,1 #8]>(0).to_dm(&mut device.tdma);
    let mask_tile1: MaskTileOut = mask.view().tile::<m![I / 64], 1, m![1 #2,I%64,K,1 #8]>(1).to_dm(&mut device.tdma);
    let front_weight_trf: TrfTensor<
        bf16,
        Chip,
        m![C / 64],
        m![ShardSlices, C / 32 % 2],
        m![C % 8],
        m![T, C / 8 % 4, F],
    > = device
        .sub
        .begin(front_weight.view())
        .fetch::<m![C % 8, T, C / 8 % 4], m![F]>()
        .collect::<m![C % 8, T, C / 8 % 4, F / 16], m![F % 16]>()
        .to_trf();
    let gate_weight_trf: GateWeightTrf = device
        .sub
        .begin(gate_weight.view())
        .fetch::<m![C % 8, C / 8 % 4], m![F]>()
        .switch::<NormSlice, m![C % 8, C / 8 % 4, C / 32]>(SwitchConfig::Broadcast1 {
            slice1: 4,
            slice0: 1,
        })
        .collect::<m![C % 8, C / 8 % 4, C / 32, F / 16], m![F % 16]>()
        .to_trf();

    front_tile_128!(out: device, z_tile0, mask_tile0, 0, gamma, beta, front_weight_trf, gate_weight_trf, gate, out_a, out_b);
    front_tile_128!(out: device, z_tile1, mask_tile1, 1, gamma, beta, front_weight_trf, gate_weight_trf, gate, out_a, out_b);
}

/// Computes incoming `LN_in(z)`, output gate, and masked `a`/`b` projections into HBM.
#[allow(clippy::too_many_arguments)]
fn front_in(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, m![I, K, F]>,
    gamma: &HbmTensor<f32, Chip, m![F]>,
    beta: &HbmTensor<f32, Chip, m![F]>,
    front_weight: &FrontWeight,
    gate_weight: &GateWeight,
    mask: &HbmTensor<f32, Chip, m![K,I,1 #8]>,
    out_a: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
    out_b: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
    gate: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
) {
    let gamma: DmTensor<f32, Chip, NormCluster, NormSlice, m![F]> =
        gamma.to_dm(&mut device.tdma);
    let beta: DmTensor<f32, Chip, NormCluster, NormSlice, m![F]> = beta.to_dm(&mut device.tdma);
    let gamma: VrfTensor<f32, Chip, NormCluster, NormSlice, m![F]> = device
        .sub
        .begin(gamma.view())
        .fetch::<m![F / 8], m![F % 8]>()
        .collect::<m![F / 8], m![F % 8]>()
        .to_vrf();
    let beta: VrfTensor<f32, Chip, NormCluster, NormSlice, m![F]> = device
        .sub
        .begin(beta.view())
        .fetch::<m![F / 8], m![F % 8]>()
        .collect::<m![F / 8], m![F % 8]>()
        .to_vrf();
    type ZTileIn = DmTensor<f32, Chip, m![I / 32 % 2], m![K % 64, I / 64, I / 16 % 2], m![I % 16, F]>;
    type MaskTileIn = DmTensor<f32, Chip, m![C / 64], m![K % 64, I / 64, C / 32 % 2], m![I%64,1 #8]>;
    let z_tile0: ZTileIn = z.view().tile::<m![K / 64], 1, m![I,1 #2,K%64,F]>(0).to_dm(&mut device.tdma);
    let z_tile1: ZTileIn = z.view().tile::<m![K / 64], 1, m![I,1 #2,K%64,F]>(1).to_dm(&mut device.tdma);
    let mask_tile0: MaskTileIn = mask.view().tile::<m![K / 64], 1, m![1 #2,K%64,I,1 #8]>(0).to_dm(&mut device.tdma);
    let mask_tile1: MaskTileIn = mask.view().tile::<m![K / 64], 1, m![1 #2,K%64,I,1 #8]>(1).to_dm(&mut device.tdma);
    let front_weight_trf: TrfTensor<
        bf16,
        Chip,
        m![C / 64],
        m![ShardSlices, C / 32 % 2],
        m![C % 8],
        m![T, C / 8 % 4, F],
    > = device
        .sub
        .begin(front_weight.view())
        .fetch::<m![C % 8, T, C / 8 % 4], m![F]>()
        .collect::<m![C % 8, T, C / 8 % 4, F / 16], m![F % 16]>()
        .to_trf();
    let gate_weight_trf: GateWeightTrf = device
        .sub
        .begin(gate_weight.view())
        .fetch::<m![C % 8, C / 8 % 4], m![F]>()
        .switch::<NormSlice, m![C % 8, C / 8 % 4, C / 32]>(SwitchConfig::Broadcast1 {
            slice1: 4,
            slice0: 1,
        })
        .collect::<m![C % 8, C / 8 % 4, C / 32, F / 16], m![F % 16]>()
        .to_trf();

    front_tile_128!(in: device, z_tile0, mask_tile0, 0, gamma, beta, front_weight_trf, gate_weight_trf, gate, out_a, out_b);
    front_tile_128!(in: device, z_tile1, mask_tile1, 1, gamma, beta, front_weight_trf, gate_weight_trf, gate, out_a, out_b);
}

/// Shared contraction body for `core_out` and `core_in` (2 `J`-tiles).
macro_rules! core_contract_128 {
    ($device:expr, $z:expr, $left_load:expr, $b:expr, $gate:expr, $gamma:expr, $beta:expr, $output_weight:expr, $output:expr) => {{
        type ContractCluster = m![C / 64];
        type ContractSlice = m![C % 64, I % 4];
        macro_rules! load_right_trf {
            ($tile:expr) => {{
                let b_view = unsafe { $b.view().reshape::<Chip, m![C, J, K]>() }
                    .tile::<m![J / 64], 1, m![C,1 # {J::SIZE/64},J%64,K]>($tile);
                let part: DmTensor<
                    bf16,
                    Chip,
                    ContractCluster,
                    m![C % 64, J % 2, K / { K::SIZE / 2 }],
                    m![J / 2 % 32, K % { K::SIZE / 2 }],
                > = b_view.to_dm(&mut $device.tdma);
                let trf: TrfTensor<
                    bf16,
                    Chip,
                    ContractCluster,
                    ContractSlice,
                    m![J / 4 % 8],
                    m![J / 32 % 2, J % 4, K],
                > = $device
                    .sub
                    .begin(part.view())
                    .fetch::<m![J / 4 % 8, J / 32 % 2, J / 2 % 2], m![K % { K::SIZE / 2 }]>()
                    .switch::<ContractSlice, m![J / 4 % 8, J / 32 % 2, J / 2 % 2, J % 2, K / { K::SIZE / 2 }]>(
                        SwitchConfig::Broadcast1 {
                            slice1: 4,
                            slice0: 1,
                        },
                    )
                    .collect::<m![J / 4 % 8, J / 32 % 2, J / 2 % 2, J % 2, K / 16], m![K % 16]>()
                    .to_trf();
                trf
            }};
        }
        macro_rules! contract_tile {
            ($left:expr, $trf:expr, $product:expr, $tile:expr) => {
                $device
                    .main
                    .begin($left.view())
                    .fetch::<m![I / 4], m![K]>()
                    .collect::<m![I / 4, K / 16], m![K % 16]>()
                    .contract_outer::<m![I / 4, K / 32, J / 32 % 2, J % 4], m![K % 32], _, _, _>(&$trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![I / 4, J / 32 % 2, J % 4]>()
                    .contract_lane::<m![I / 4, J / 32 % 2, J % 4], m![J / 4 % 8]>(LaneMode::Interleaved)
                    .cast::<bf16, m![J/4%8 #16]>()
                    .transpose::<m![I / 4, J / 32 % 2, J / 4 % 8], m![J%4 #16]>()
                    .commit_trim::<m![J % 4]>()
                    .commit_view(
                        $product
                            .view_mut()
                            .tile::<m![J / 64], 1, m![I/4,1 #{!} {J::SIZE/64},J%64]>($tile),
                    );
            };
        }
        let first_trf = load_right_trf!(0);
        let left: DmTensor<bf16, Chip, ContractCluster, ContractSlice, m![I / 4, K]> = $left_load;
        let mut product: DmTensor<bf16, Chip, ContractCluster, ContractSlice, m![I / 4, J]> =
            DmTensor::new();
        contract_tile!(left, first_trf, product, 0);
        let right_trf = load_right_trf!(1);
        contract_tile!(left, right_trf, product, 1);
        epilogue_residual(
            $device,
            $z,
            &product,
            $gate,
            $gamma,
            $beta,
            $output_weight,
            $output,
        );
    }};
}

/// Contracts outgoing `[C, I, K]` projections over `K` and runs the fused residual epilogue.
#[allow(clippy::too_many_arguments)]
fn core_out(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, m![I, K, F]>,
    a: &HbmTensor<bf16, Chip, m![C, I, K]>,
    b: &HbmTensor<bf16, Chip, m![C, I, K]>,
    gate: &HbmTensor<bf16, Chip, m![I, K, C]>,
    gamma: &HbmTensor<f32, Chip, m![F]>,
    beta: &HbmTensor<f32, Chip, m![F]>,
    output_weight: &OutputWeight,
    output: &mut HbmTensor<f32, Chip, m![I, J, C]>,
) {
    core_contract_128!(
        device,
        z,
        a.to_dm(&mut device.tdma),
        b,
        gate,
        gamma,
        beta,
        output_weight,
        output
    );
}

/// Contracts incoming `[C, K, I]` projections over `K` and runs the fused residual epilogue.
#[allow(clippy::too_many_arguments)]
fn core_in(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, m![I, K, F]>,
    a: &HbmTensor<bf16, Chip, m![C, K, I]>,
    b: &HbmTensor<bf16, Chip, m![C, K, I]>,
    gate: &HbmTensor<bf16, Chip, m![I, K, C]>,
    gamma: &HbmTensor<f32, Chip, m![F]>,
    beta: &HbmTensor<f32, Chip, m![F]>,
    output_weight: &OutputWeight,
    output: &mut HbmTensor<f32, Chip, m![I, J, C]>,
) {
    core_contract_128!(
        device,
        z,
        unsafe { a.view().reshape::<Chip, m![C, I, K]>() }.to_dm(&mut device.tdma),
        b,
        gate,
        gamma,
        beta,
        output_weight,
        output
    );
}
/// Transposes contracted `[C, I, J]` tiles, applies `LN_out`, output projection, gating, and FP32 residual add.
fn epilogue_residual(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, m![I, K, F]>,
    product: &DmTensor<bf16, Chip, m![C / 64], m![C % 64, I % 4], m![I / 4, J]>,
    gate: &HbmTensor<bf16, Chip, m![I, K, C]>,
    gamma: &HbmTensor<f32, Chip, m![F]>,
    beta: &HbmTensor<f32, Chip, m![F]>,
    output_weight: &OutputWeight,
    output: &mut HbmTensor<f32, Chip, m![I, J, C]>,
) {
    let gamma: DmTensor<f32, Chip, NormCluster, NormSlice, m![F]> =
        gamma.to_dm(&mut device.tdma);
    let beta: DmTensor<f32, Chip, NormCluster, NormSlice, m![F]> = beta.to_dm(&mut device.tdma);
    let gamma: VrfTensor<f32, Chip, NormCluster, NormSlice, m![F]> = device
        .sub
        .begin(gamma.view())
        .fetch::<m![F / 8], m![F % 8]>()
        .collect::<m![F / 8], m![F % 8]>()
        .to_vrf();
    let beta: VrfTensor<f32, Chip, NormCluster, NormSlice, m![F]> = device
        .sub
        .begin(beta.view())
        .fetch::<m![F / 8], m![F % 8]>()
        .collect::<m![F / 8], m![F % 8]>()
        .to_vrf();
    let output_weight_trf: TrfTensor<
        bf16,
        Chip,
        NormCluster,
        NormSlice,
        m![C % 8],
        m![C / 8, F],
    > = device
        .sub
        .begin(output_weight.view())
        .fetch::<m![C % 8, C / 8], m![F]>()
        .collect::<m![C % 8, C / 8, F / 16], m![F % 16]>()
        .to_trf();
    #[unroll]
    for tile in 0..2 {
        type TileCluster = m![I % 64 / 32];
        type ChannelSlice = m![I % 32, C / 16];
        type RowSlice = m![I % 32, J / 16];
        let mut product_tile: DmTensor<bf16, Chip, TileCluster, ChannelSlice, m![C % 16, J]> =
            DmTensor::new();
        product
            .view()
            .tile::<m![I / 64], 1, m![1 #2,I/4%16,J]>(tile)
            .to_dm_view(&mut device.tdma, product_tile.view_mut());
        let product_tile: DmTensor<bf16, Chip, TileCluster, ChannelSlice, m![J, C % 16]> =
            device
                .main
                .begin(product_tile.view())
                .fetch::<m![C % 16 / 4, J / 16, C % 4], m![J % 16]>()
                .collect::<m![C % 16 / 4, J / 16, C % 4], m![J % 16]>()
                .transpose::<m![C % 16 / 4, J], m![C%4 #16]>()
                .commit_trim::<m![C % 4]>()
                .commit();
        let product_tile: DmTensor<bf16, Chip, TileCluster, RowSlice, m![J % 16, C]> = device
            .main
            .begin(product_tile.view())
            .fetch::<m![J / 16, J % 16], m![C % 16]>()
            .switch::<RowSlice, m![J % 16, C / 16]>(SwitchConfig::InterTranspose {
                slice1: 8,
                slice0: 1,
                time0: 16,
            })
            .collect::<m![J % 16, C / 16], m![C % 16]>()
            .commit_trim::<m![C % 16]>()
            .commit();
        let product_tile: Norm = unsafe { product_tile.reshape() };
        let normalized = norm_affine(device, &product_tile, &gamma, &beta);
        let projected: DmTensor<bf16, Chip, NormCluster, NormSlice, m![NormRows, C]> = device
            .main
            .begin(normalized.view())
            .fetch::<m![NormRows], m![F]>()
            .collect::<m![NormRows, F / 16], m![F % 16]>()
            .contract_outer::<m![NormRows, F / 32, C / 8], m![F % 32], _, _, _>(&output_weight_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![NormRows, C / 8]>()
            .contract_lane::<m![NormRows, C / 8], m![C % 8]>(LaneMode::Interleaved)
            .commit_trim::<m![C % 8]>()
            .commit_cast::<bf16>()
            .commit();
        let projected: Norm = unsafe { projected.reshape() };
        let gate_tile: DmTensor<bf16, Chip, TileCluster, RowSlice, m![J % 16, C]> =
            unsafe { gate.view().reshape::<Chip, m![I, J, C]>() }
                .tile::<m![I / 64], 1, m![1 #2,I%64,J,C]>(tile)
                .to_dm(&mut device.tdma);
        let gate_tile: Norm = unsafe { gate_tile.reshape() };
        let gated: Norm = device
            .sub
            .begin_interleaved::<Interleave, _, _, _, _, _>(projected.view(), gate_tile.view())
            .fetch::<m![NormRows, F / 64, Interleave], m![F % 64]>()
            .fetch_cast::<f32>()
            .collect::<m![NormRows, F / 64, Interleave, F % 64 / 8], m![F % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Interleave, m![NormRows, F / 64, F % 64 / 8]>()
            .vector_narrow_split::<m![NormRows, F / 4], m![F % 4]>()
            .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_widen_concat::<m![NormRows, F / 8], m![F % 8]>()
            .vector_final()
            .cast::<bf16, m![F%8 #16]>()
            .commit_trim::<m![F % 8]>()
            .commit();
        let residual: DmTensor<f32, Chip, TileCluster, RowSlice, m![J % 16, C]> =
            unsafe { z.view().reshape::<Chip, m![I, J, C]>() }
                .tile::<m![I / 64], 1, m![1 #2,I%64,J,C]>(tile)
                .to_dm(&mut device.tdma);
        let residual: InputNorm = unsafe { residual.reshape() };
        let sum = add_residual(device, &gated, &residual);
        unsafe {
            sum.view()
                .reshape::<Chip, TileCluster, RowSlice, m![J % 16, C]>()
        }
        .to_hbm_view(
            &mut device.tdma,
            output
                .view_mut()
                .tile::<m![I / 64], 1, m![1 #{!}2,I%64,J,C]>(tile),
        );
    }
}

/// Adds a BF16 update tile to the FP32 residual stream in FP32.
pub(crate) fn add_residual(
    device: &mut Device,
    update: &Norm,
    residual: &InputNorm,
) -> InputNorm {
    let update_f32: InputNorm = device
        .sub
        .begin(update.view())
        .fetch::<m![NormRows, F / 16], m![F % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![NormRows, F / 8], m![F % 8]>()
        .commit_trim::<m![F % 8]>()
        .commit();
    device
        .sub
        .begin_interleaved::<Interleave, _, _, _, _, _>(update_f32.view(), residual.view())
        .fetch::<m![NormRows, F / 32, Interleave], m![F % 32]>()
        .collect::<m![NormRows, F / 32, Interleave, F % 32 / 8], m![F % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Interleave, m![NormRows, F / 32, F % 32 / 8]>()
        .vector_narrow_split::<m![NormRows, F / 4], m![F % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![NormRows, F / 8], m![F % 8]>()
        .vector_final()
        .commit_trim::<m![F % 8]>()
        .commit()
}

/// The output projection's weights `[C, F]` broadcast to every slice of the norm's cluster.
pub(crate) fn load_output_broadcast(
    device: &mut Device,
    output_weight: &HbmTensor<bf16, Chip, m![C, F]>,
) -> OutputWeight {
    let shard: DmTensor<bf16, Chip, NormCluster, m![Slices / 128, C], m![F]> =
        output_weight.to_dm(&mut device.tdma);
    device
        .sub
        .begin(shard.view())
        .fetch::<m![1], m![F]>()
        .switch::<NormSlice, m![C]>(SwitchConfig::Broadcast1 {
            slice1: 128,
            slice0: 1,
        })
        .collect::<m![C, F / 16], m![F % 16]>()
        .commit_trim::<m![F % 16]>()
        .commit()
}

pub fn outgoing(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, m![I, K, F]>,
    input_gamma: &HbmTensor<f32, Chip, m![F]>,
    input_beta: &HbmTensor<f32, Chip, m![F]>,
    front_weight: &HbmTensor<bf16, Chip, m![T, C, F]>,
    gate_weight: &HbmTensor<bf16, Chip, m![C, F]>,
    mask: &HbmTensor<f32, Chip, m![I,K,1 #8]>,
    a: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
    b: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
    gate: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
    output_gamma: &HbmTensor<f32, Chip, m![F]>,
    output_beta: &HbmTensor<f32, Chip, m![F]>,
    output_weight: &HbmTensor<bf16, Chip, m![C, F]>,
    output: &mut HbmTensor<f32, Chip, m![I, J, C]>,
) {
    let mut front_weight_dm = FrontWeight::new();
    front_weight
        .view()
        .to_dm_view(&mut device.tdma, front_weight_dm.view_mut());
    let mut gate_weight_dm = GateWeight::new();
    gate_weight
        .view()
        .to_dm_view(&mut device.tdma, gate_weight_dm.view_mut());
    front_out(
        device,
        z,
        input_gamma,
        input_beta,
        &front_weight_dm,
        &gate_weight_dm,
        mask,
        a,
        b,
        gate,
    );
    let output_weight_broadcast = load_output_broadcast(device, output_weight);
    core_out(
        device,
        z,
        a,
        b,
        gate,
        output_gamma,
        output_beta,
        &output_weight_broadcast,
        output,
    );
}

pub fn incoming(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, m![I, K, F]>,
    input_gamma: &HbmTensor<f32, Chip, m![F]>,
    input_beta: &HbmTensor<f32, Chip, m![F]>,
    front_weight: &HbmTensor<bf16, Chip, m![T, C, F]>,
    gate_weight: &HbmTensor<bf16, Chip, m![C, F]>,
    mask: &HbmTensor<f32, Chip, m![K,I,1 #8]>,
    a: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
    b: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
    gate: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
    output_gamma: &HbmTensor<f32, Chip, m![F]>,
    output_beta: &HbmTensor<f32, Chip, m![F]>,
    output_weight: &HbmTensor<bf16, Chip, m![C, F]>,
    output: &mut HbmTensor<f32, Chip, m![I, J, C]>,
) {
    let mut front_weight_dm = FrontWeight::new();
    front_weight
        .view()
        .to_dm_view(&mut device.tdma, front_weight_dm.view_mut());
    let mut gate_weight_dm = GateWeight::new();
    gate_weight
        .view()
        .to_dm_view(&mut device.tdma, gate_weight_dm.view_mut());
    front_in(
        device,
        z,
        input_gamma,
        input_beta,
        &front_weight_dm,
        &gate_weight_dm,
        mask,
        a,
        b,
        gate,
    );
    let output_weight_broadcast = load_output_broadcast(device, output_weight);
    core_in(
        device,
        z,
        a,
        b,
        gate,
        output_gamma,
        output_beta,
        &output_weight_broadcast,
        output,
    );
}
