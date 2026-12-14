axes![
    I = 512,
    J = 512,
    K = 512,
    C = 128,
    F = 128,
    T = 4,
    NormRows = 32,
    ShardRows = 128,
    Interleave = 2,
    P = 262144,
    Clusters = 2,
    Slices = 256,
    ShardSlices = 128,
    EpilogueRows = 64
];

use crate::{
    ve_affine_bf16, ve_normalize_rows, ve_row_mean, ve_row_reciprocal, ve_row_square_sum,
    ve_row_std, ve_stat_to_vrf,
};
use furiosa_opt_std::prelude::*;
use crate::nn::Chip;
type NormCluster = m![Clusters];
type NormSlice = m![Slices];
type Norm = DmTensor<bf16, Chip, NormCluster, NormSlice, m![NormRows, F]>;
type InputNorm = DmTensor<f32, Chip, NormCluster, NormSlice, m![NormRows, F]>;
pub type FrontWeight = DmTensor<bf16, Chip, m![C / 64], m![ShardSlices, C / 32 % 2], m![T, C % 32, F]>;
pub type GateWeight = DmTensor<bf16, Chip, NormCluster, m![Slices / 4, C / 32], m![C % 32, F]>;
pub type OutputWeight = DmTensor<bf16, Chip, NormCluster, NormSlice, m![C, F]>;
pub type GateDm = DmTensor<
    bf16,
    Chip,
    m![C / 64],
    m![C / 32 % 2, I % 64, K / 128],
    m![I / 64, K % 128, C % 32],
>;
/// Normalizes FP32 input rows `[NormRows, F]` into BF16 using HBM `gamma` and `beta`.
pub(crate) fn norm_dm(
    device: &mut Device,
    input: &InputNorm,
    gamma: &HbmTensor<f32, Chip, m![F]>,
    beta: &HbmTensor<f32, Chip, m![F]>,
) -> Norm {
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
    normalize_input_amp_impl::call(device, input, &gamma, &beta)
}

type Projections = DmTensor<bf16, Chip, m![C / 64], m![ShardSlices, C / 32 % 2], m![T, ShardRows, C % 32]>;
type Shard = DmTensor<bf16, Chip, m![C / 64], m![ShardSlices, C / 32 % 2], m![ShardRows, C % 32]>;
type Mask = DmTensor<f32, Chip, m![C / 64], m![ShardSlices, C / 32 % 2], m![ShardRows,1 #8]>;
type RoleView<'l> =
    DmTensorView<'l, bf16, Chip, m![C / 64], m![ShardSlices, C / 32 % 2], m![1 #4,ShardRows,C%32]>;
/// Applies `projection * sigmoid(gate) * mask` in FP32 with BF16 rounding.
pub(crate) fn masked_gate(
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

type GateWeightTrf =
    TrfTensor<bf16, Chip, NormCluster, NormSlice, m![C % 8], m![C / 8 % 4, C / 32, F]>;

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

type EpilogueNorm = DmTensor<bf16, Chip, NormCluster, NormSlice, m![EpilogueRows, F]>;
/// Normalizes BF16 epilogue rows `[EpilogueRows, F]` using HBM `gamma` and `beta`.
pub(crate) fn epi_norm(
    device: &mut Device,
    input: &EpilogueNorm,
    gamma: &HbmTensor<f32, Chip, m![F]>,
    beta: &HbmTensor<f32, Chip, m![F]>,
) -> EpilogueNorm {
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
    normalize_output_amp_impl::call(device, input, &gamma, &beta)
}

mod normalize_input_amp_impl {
    use super::*;
    // Normalize-first order: ((x - mean) * rstd) * gamma + beta, each step in FP32.

    pub(super) fn normalize_input_amp(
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
            let normalized: DmTensor<f32, Chip, NormCluster, NormSlice, m![NormRows, F]> =
                ve_normalize_rows!(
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
    pub(super) use normalize_input_amp as call;
}

mod normalize_output_amp_impl {
    use super::*;
    // Normalize-first order: ((x - mean) * rstd) * gamma + beta, each step in FP32.

    pub(super) fn normalize_output_amp(
        device: &mut Device,
        input: &EpilogueNorm,
        gamma: &VrfTensor<f32, Chip, NormCluster, NormSlice, m![F]>,
        beta: &VrfTensor<f32, Chip, NormCluster, NormSlice, m![F]>,
    ) -> EpilogueNorm {
        let mut out: DmTensor<bf16, Chip, NormCluster, NormSlice, m![EpilogueRows, F]> = DmTensor::new();
        let mean: DmTensor<f32, Chip, NormCluster, NormSlice, m![EpilogueRows,1 # 8]> =
            ve_row_mean!(device.sub, input.view(), cast_f32, [EpilogueRows], F);
        let mean_vrf: VrfTensor<f32, Chip, NormCluster, NormSlice, m![EpilogueRows,1 # 8]> =
            ve_stat_to_vrf!(device.sub, mean.view(), [EpilogueRows]);
        let square_sum: DmTensor<f32, Chip, NormCluster, NormSlice, m![EpilogueRows,1 # 8]> =
            ve_row_square_sum!(device.sub, input.view(), &mean_vrf, cast_f32, [EpilogueRows], F);
        let deviation: DmTensor<f32, Chip, NormCluster, NormSlice, m![EpilogueRows,1 # 8]> =
            ve_row_std!(device.sub, square_sum.view(), [EpilogueRows], F, 1e-5f32);
        {
            let reciprocal: DmTensor<f32, Chip, NormCluster, NormSlice, m![EpilogueRows,1 #8]> =
                ve_row_reciprocal!(device.sub, deviation.view(), [EpilogueRows]);
            let reciprocal_vrf: VrfTensor<f32, Chip, NormCluster, NormSlice, m![EpilogueRows,1 #8]> =
                ve_stat_to_vrf!(device.sub, reciprocal.view(), [EpilogueRows]);
            let normalized: DmTensor<f32, Chip, NormCluster, NormSlice, m![EpilogueRows, F]> =
                ve_normalize_rows!(
                    device.sub,
                    input.view(),
                    &mean_vrf,
                    mul &reciprocal_vrf,
                    cast_f32,
                    [EpilogueRows],
                    F
                );
            ve_affine_bf16!(
                device.sub,
                normalized.view(),
                gamma,
                beta,
                [EpilogueRows],
                F,
                out.view_mut()
            );
        };
        out
    }
    pub(super) use normalize_output_amp as call;
}

/// Streams 32-row outgoing tiles: `LN_in(z)`, output gate, and masked `a`/`b` projections to HBM.
fn front_out_body(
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
    for tile in 0..I::SIZE / 32 {
        let z_tile: DmTensor<
            f32,
            Chip,
            m![K / 64 % 2],
            m![I % 32, K / 128, K / 32 % 2],
            m![K % 32, F],
        > = z
            .view()
            .tile::<m![I / 32], 1, m![1 #16,I%32,K,F]>(tile)
            .to_dm(&mut device.tdma);
        let z_tile: InputNorm = unsafe { z_tile.reshape() };
        let normalized = norm_dm(device, &z_tile, gamma, beta);
        let output_gate = project_gate(device, &normalized, &gate_weight_trf);
        unsafe {
            output_gate.view().reshape::<Chip,m![K/64%2],m![I%32,K/128,K/32%2],m![K%32,C]>()
        }
        .to_hbm_view(
            &mut device.tdma,
            gate.view_mut()
                .tile::<m![I / 32], 1, m![1 #{!}16,I%32,K,C]>(tile),
        );
        let normalized = unsafe {
            normalized.reshape::<Chip, m![K / 64 % 2], m![I % 32, K / 128, K / 32 % 2], m![K % 32, F]>()
        };
        let normalized: DmTensor<
            bf16,
            Chip,
            m![C / 64],
            m![I % 32, K / 128, K / 32 % 2],
            m![K / 64 % 2, K % 32, F],
        > = normalized.to_dm(&mut device.tdma);
        let normalized: DmTensor<
            bf16,
            Chip,
            m![C / 64],
            m![I % 32, K / 128, C / 32 % 2],
            m![K % 128, F],
        > = device
            .main
            .begin(normalized.view())
            .fetch::<m![K / 64 % 2, K % 32], m![F]>()
            .switch::<m![I % 32, K / 128, C / 32 % 2], m![K / 64 % 2, K % 32, K / 32 % 2]>(
                SwitchConfig::Broadcast1 {
                    slice1: 2,
                    slice0: 1,
                },
            )
            .collect::<m![K / 64 % 2, K % 32, K / 32 % 2, F / 16], m![F % 16]>()
            .commit_trim::<m![F % 16]>()
            .commit();
        let normalized: DmTensor<bf16, Chip, m![C / 64], m![ShardSlices, C / 32 % 2], m![ShardRows, F]> =
            unsafe { normalized.reshape() };
        let projections: Projections = device
            .main
            .begin(normalized.view())
            .fetch::<m![ShardRows], m![F]>()
            .collect::<m![ShardRows, F / 16], m![F % 16]>()
            .contract_outer::<m![ShardRows, F / 32, T, C / 8 % 4], m![F % 32], _, _, _>(
                &front_weight_trf,
            )
            .contract_packet::<m![1]>()
            .contract_time::<m![ShardRows, T, C / 8 % 4]>()
            .contract_lane::<m![ShardRows, T, C / 8 % 4], m![C % 8]>(LaneMode::Interleaved)
            .commit_trim::<m![C % 8]>()
            .commit_cast::<bf16>()
            .commit();
        let tile_mask: DmTensor<
            f32,
            Chip,
            m![C / 64],
            m![I % 32, K / 128, C / 32 % 2],
            m![K%128,1 #8],
        > = mask
            .view()
            .tile::<m![I / 32], 1, m![1 #16,I%32,K,1 #8]>(tile)
            .to_dm(&mut device.tdma);
        let tile_mask: Mask = unsafe { tile_mask.reshape() };
        let a_projection = projections.view().tile::<m![T], 1, m![1 #4,ShardRows,C%32]>(0);
        let b_projection = projections.view().tile::<m![T], 1, m![1 #4,ShardRows,C%32]>(1);
        let a_gate = projections.view().tile::<m![T], 1, m![1 #4,ShardRows,C%32]>(2);
        let b_gate = projections.view().tile::<m![T], 1, m![1 #4,ShardRows,C%32]>(3);
        let shard = masked_gate(device, a_projection, a_gate, &tile_mask);
        let shard = unsafe {
            shard.reshape::<Chip, m![C / 64], m![I % 32, K / 128, C / 32 % 2], m![K % 128, C % 32]>(
            )
        };
        let shard: DmTensor<
            bf16,
            Chip,
            m![C / 64],
            m![I % 32, K / 128, C / 32 % 2],
            m![C % 32, K % 128],
        > = device
            .main
            .begin(shard.view())
            .fetch::<m![K % 128 / 4, C % 32 / 16, K % 4], m![C % 16]>()
            .collect::<m![K % 128 / 4, C % 32 / 16, K % 4], m![C % 16]>()
            .transpose::<m![K % 128 / 4, C % 32], m![K%4 #16]>()
            .commit_trim::<m![K % 4]>()
            .commit();
        shard.view().to_hbm_view(
            &mut device.tdma,
            out_a
                .view_mut()
                .tile::<m![I / 32], 1, m![C,1 #{!}16,I%32,K]>(tile),
        );
        let shard = masked_gate(device, b_projection, b_gate, &tile_mask);
        let shard = unsafe {
            shard.reshape::<Chip, m![C / 64], m![I % 32, K / 128, C / 32 % 2], m![K % 128, C % 32]>(
            )
        };
        let shard: DmTensor<
            bf16,
            Chip,
            m![C / 64],
            m![I % 32, K / 128, C / 32 % 2],
            m![C % 32, K % 128],
        > = device
            .main
            .begin(shard.view())
            .fetch::<m![K % 128 / 4, C % 32 / 16, K % 4], m![C % 16]>()
            .collect::<m![K % 128 / 4, C % 32 / 16, K % 4], m![C % 16]>()
            .transpose::<m![K % 128 / 4, C % 32], m![K%4 #16]>()
            .commit_trim::<m![K % 4]>()
            .commit();
        shard.view().to_hbm_view(
            &mut device.tdma,
            out_b
                .view_mut()
                .tile::<m![I / 32], 1, m![C,1 #{!}16,I%32,K]>(tile),
        );
    }
}
pub fn outgoing_front(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, m![I, K, F]>,
    gamma: &HbmTensor<f32, Chip, m![F]>,
    beta: &HbmTensor<f32, Chip, m![F]>,
    front_weight: &HbmTensor<bf16, Chip, m![T, C, F]>,
    gate_weight: &HbmTensor<bf16, Chip, m![C, F]>,
    mask: &HbmTensor<f32, Chip, m![I,K,1 #8]>,
    out_a: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
    out_b: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
    gate: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
) {
    let front_weight: FrontWeight = front_weight.to_dm(&mut device.tdma);
    let gate_weight: GateWeight = gate_weight.to_dm(&mut device.tdma);
    front_out_body(
        device,
        z,
        gamma,
        beta,
        &front_weight,
        &gate_weight,
        mask,
        out_a,
        out_b,
        gate,
    );
}

/// Streams 32-row incoming tiles: `LN_in(z)`, output gate, and masked `a`/`b` projections to HBM.
fn front_in_body(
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
    for tile in 0..K::SIZE / 32 {
        let z_tile: DmTensor<
            f32,
            Chip,
            m![I / 64 % 2],
            m![K % 32, I / 128, I / 32 % 2],
            m![I % 32, F],
        > = z
            .view()
            .tile::<m![K / 32], 1, m![I,1 #16,K%32,F]>(tile)
            .to_dm(&mut device.tdma);
        let z_tile: InputNorm = unsafe { z_tile.reshape() };
        let normalized = norm_dm(device, &z_tile, gamma, beta);
        let output_gate = project_gate(device, &normalized, &gate_weight_trf);
        unsafe {
            output_gate.view().reshape::<Chip,m![I/64%2],m![K%32,I/128,I/32%2],m![I%32,C]>()
        }
        .to_hbm_view(
            &mut device.tdma,
            gate.view_mut()
                .tile::<m![K / 32], 1, m![I,1 #{!}16,K%32,C]>(tile),
        );
        let normalized = unsafe {
            normalized.reshape::<Chip, m![I / 64 % 2], m![K % 32, I / 128, I / 32 % 2], m![I % 32, F]>()
        };
        let normalized: DmTensor<
            bf16,
            Chip,
            m![C / 64],
            m![K % 32, I / 128, I / 32 % 2],
            m![I / 64 % 2, I % 32, F],
        > = normalized.to_dm(&mut device.tdma);
        let normalized: DmTensor<
            bf16,
            Chip,
            m![C / 64],
            m![K % 32, I / 128, C / 32 % 2],
            m![I % 128, F],
        > = device
            .main
            .begin(normalized.view())
            .fetch::<m![I / 64 % 2, I % 32], m![F]>()
            .switch::<m![K % 32, I / 128, C / 32 % 2], m![I / 64 % 2, I % 32, I / 32 % 2]>(
                SwitchConfig::Broadcast1 {
                    slice1: 2,
                    slice0: 1,
                },
            )
            .collect::<m![I / 64 % 2, I % 32, I / 32 % 2, F / 16], m![F % 16]>()
            .commit_trim::<m![F % 16]>()
            .commit();
        let normalized: DmTensor<bf16, Chip, m![C / 64], m![ShardSlices, C / 32 % 2], m![ShardRows, F]> =
            unsafe { normalized.reshape() };
        let projections: Projections = device
            .main
            .begin(normalized.view())
            .fetch::<m![ShardRows], m![F]>()
            .collect::<m![ShardRows, F / 16], m![F % 16]>()
            .contract_outer::<m![ShardRows, F / 32, T, C / 8 % 4], m![F % 32], _, _, _>(
                &front_weight_trf,
            )
            .contract_packet::<m![1]>()
            .contract_time::<m![ShardRows, T, C / 8 % 4]>()
            .contract_lane::<m![ShardRows, T, C / 8 % 4], m![C % 8]>(LaneMode::Interleaved)
            .commit_trim::<m![C % 8]>()
            .commit_cast::<bf16>()
            .commit();
        let tile_mask: DmTensor<
            f32,
            Chip,
            m![C / 64],
            m![K % 32, I / 128, C / 32 % 2],
            m![I%128,1 #8],
        > = mask
            .view()
            .tile::<m![K / 32], 1, m![1 #16,K%32,I,1 #8]>(tile)
            .to_dm(&mut device.tdma);
        let tile_mask: Mask = unsafe { tile_mask.reshape() };
        let a_projection = projections.view().tile::<m![T], 1, m![1 #4,ShardRows,C%32]>(0);
        let b_projection = projections.view().tile::<m![T], 1, m![1 #4,ShardRows,C%32]>(1);
        let a_gate = projections.view().tile::<m![T], 1, m![1 #4,ShardRows,C%32]>(2);
        let b_gate = projections.view().tile::<m![T], 1, m![1 #4,ShardRows,C%32]>(3);
        let shard = masked_gate(device, a_projection, a_gate, &tile_mask);
        let shard = unsafe {
            shard.reshape::<Chip, m![C / 64], m![K % 32, I / 128, C / 32 % 2], m![I % 128, C % 32]>(
            )
        };
        let shard: DmTensor<
            bf16,
            Chip,
            m![C / 64],
            m![K % 32, I / 128, C / 32 % 2],
            m![C % 32, I % 128],
        > = device
            .main
            .begin(shard.view())
            .fetch::<m![I % 128 / 4, C % 32 / 16, I % 4], m![C % 16]>()
            .collect::<m![I % 128 / 4, C % 32 / 16, I % 4], m![C % 16]>()
            .transpose::<m![I % 128 / 4, C % 32], m![I%4 #16]>()
            .commit_trim::<m![I % 4]>()
            .commit();
        shard.view().to_hbm_view(
            &mut device.tdma,
            out_a
                .view_mut()
                .tile::<m![K / 32], 1, m![C,1 #{!}16,K%32,I]>(tile),
        );
        let shard = masked_gate(device, b_projection, b_gate, &tile_mask);
        let shard = unsafe {
            shard.reshape::<Chip, m![C / 64], m![K % 32, I / 128, C / 32 % 2], m![I % 128, C % 32]>(
            )
        };
        let shard: DmTensor<
            bf16,
            Chip,
            m![C / 64],
            m![K % 32, I / 128, C / 32 % 2],
            m![C % 32, I % 128],
        > = device
            .main
            .begin(shard.view())
            .fetch::<m![I % 128 / 4, C % 32 / 16, I % 4], m![C % 16]>()
            .collect::<m![I % 128 / 4, C % 32 / 16, I % 4], m![C % 16]>()
            .transpose::<m![I % 128 / 4, C % 32], m![I%4 #16]>()
            .commit_trim::<m![I % 4]>()
            .commit();
        shard.view().to_hbm_view(
            &mut device.tdma,
            out_b
                .view_mut()
                .tile::<m![K / 32], 1, m![C,1 #{!}16,K%32,I]>(tile),
        );
    }
}
pub fn incoming_front(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, m![I, K, F]>,
    gamma: &HbmTensor<f32, Chip, m![F]>,
    beta: &HbmTensor<f32, Chip, m![F]>,
    front_weight: &HbmTensor<bf16, Chip, m![T, C, F]>,
    gate_weight: &HbmTensor<bf16, Chip, m![C, F]>,
    mask: &HbmTensor<f32, Chip, m![K,I,1 #8]>,
    out_a: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
    out_b: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
    gate: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
) {
    let front_weight: FrontWeight = front_weight.to_dm(&mut device.tdma);
    let gate_weight: GateWeight = gate_weight.to_dm(&mut device.tdma);
    front_in_body(
        device,
        z,
        gamma,
        beta,
        &front_weight,
        &gate_weight,
        mask,
        out_a,
        out_b,
        gate,
    );
}

/// Streams 64-row epilogue tiles: transpose `[C, J / 128, I, J % 128]`, `LN_out`, output projection, and gating.
fn epilogue_body(
    device: &mut Device,
    product: &HbmTensor<bf16, Chip, m![C, J / 128, I, J % 128]>,
    gate: &HbmTensor<bf16, Chip, m![I, K, C]>,
    gamma: &HbmTensor<f32, Chip, m![F]>,
    beta: &HbmTensor<f32, Chip, m![F]>,
    output_weight: &OutputWeight,
    output: &mut HbmTensor<bf16, Chip, m![I, J, C]>,
) {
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
    for tile in 0..I::SIZE / 64 {
        type TileCluster = m![I % 64 / 32];
        type ChannelSlice = m![I % 32, C / 16];
        type RowSlice = m![I % 32, J / 64];
        let product_tile = product
            .view()
            .tile::<m![I / 64], 1, m![C,J/128,1 #8,I%64,J%128]>(tile);
        let product_tile: DmTensor<bf16, Chip, TileCluster, ChannelSlice, m![C % 16, J]> =
            product_tile.to_dm(&mut device.tdma);
        let product_tile: DmTensor<bf16, Chip, TileCluster, ChannelSlice, m![J, C % 16]> =
            device
                .main
                .begin(product_tile.view())
                .fetch::<m![C % 16 / 4, J / 16, C % 4], m![J % 16]>()
                .collect::<m![C % 16 / 4, J / 16, C % 4], m![J % 16]>()
                .transpose::<m![C % 16 / 4, J], m![C%4 #16]>()
                .commit_trim::<m![C % 4]>()
                .commit();
        let product_tile: DmTensor<bf16, Chip, TileCluster, RowSlice, m![J % 64, C]> = device
            .main
            .begin(product_tile.view())
            .fetch::<m![J / 64, J % 64], m![C % 16]>()
            .switch::<RowSlice, m![J % 64, C / 16]>(SwitchConfig::InterTranspose {
                slice1: 8,
                slice0: 1,
                time0: 64,
            })
            .collect::<m![J % 64, C / 16], m![C % 16]>()
            .commit_trim::<m![C % 16]>()
            .commit();
        let product_tile: EpilogueNorm = unsafe { product_tile.reshape() };
        let normalized = epi_norm(device, &product_tile, gamma, beta);
        let projected: DmTensor<bf16, Chip, NormCluster, NormSlice, m![EpilogueRows, C]> = device
            .main
            .begin(normalized.view())
            .fetch::<m![EpilogueRows], m![F]>()
            .collect::<m![EpilogueRows, F / 16], m![F % 16]>()
            .contract_outer::<m![EpilogueRows, F / 32, C / 8], m![F % 32], _, _, _>(&output_weight_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![EpilogueRows, C / 8]>()
            .contract_lane::<m![EpilogueRows, C / 8], m![C % 8]>(LaneMode::Interleaved)
            .commit_trim::<m![C % 8]>()
            .commit_cast::<bf16>()
            .commit();
        let projected: EpilogueNorm = unsafe { projected.reshape() };
        let gate_tile: DmTensor<bf16, Chip, TileCluster, RowSlice, m![J % 64, C]> =
            unsafe { gate.view().reshape::<Chip, m![I, J, C]>() }
                .tile::<m![I / 64], 1, m![1 #8,I%64,J,C]>(tile)
                .to_dm(&mut device.tdma);
        let gate_tile: EpilogueNorm = unsafe { gate_tile.reshape() };
        let gated: EpilogueNorm = device
            .main
            .begin_interleaved::<Interleave, _, _, _, _, _>(projected.view(), gate_tile.view())
            .fetch::<m![EpilogueRows, F / 64, Interleave], m![F % 64]>()
            .fetch_cast::<f32>()
            .collect::<m![EpilogueRows, F / 64, Interleave, F % 64 / 8], m![F % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Interleave, m![EpilogueRows, F / 64, F % 64 / 8]>()
            .vector_narrow_split::<m![EpilogueRows, F / 4], m![F % 4]>()
            .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_widen_concat::<m![EpilogueRows, F / 8], m![F % 8]>()
            .vector_final()
            .cast::<bf16, m![F%8 #16]>()
            .commit_trim::<m![F % 8]>()
            .commit();
        unsafe {
            gated
                .view()
                .reshape::<Chip, TileCluster, RowSlice, m![J % 64, C]>()
        }
        .to_hbm_view(
            &mut device.tdma,
            output
                .view_mut()
                .tile::<m![I / 64], 1, m![1 #{!}8,I%64,J,C]>(tile),
        );
    }
}
pub fn epilogue(
    device: &mut Device,
    product: &HbmTensor<bf16, Chip, m![C, J / 128, I, J % 128]>,
    gate: &HbmTensor<bf16, Chip, m![I, K, C]>,
    gamma: &HbmTensor<f32, Chip, m![F]>,
    beta: &HbmTensor<f32, Chip, m![F]>,
    output_weight: &HbmTensor<bf16, Chip, m![C, F]>,
    output: &mut HbmTensor<bf16, Chip, m![I, J, C]>,
) {
    let output_weight: OutputWeight = output_weight.to_dm(&mut device.tdma);
    epilogue_body(device, product, gate, gamma, beta, &output_weight, output);
}
