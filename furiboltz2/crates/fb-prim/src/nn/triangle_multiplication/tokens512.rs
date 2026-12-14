use crate::{
    ve_affine_bf16, ve_normalize_rows, ve_row_mean, ve_row_square_sum, ve_row_std, ve_stat_to_vrf,
};
use furiosa_opt_std::prelude::*;
axes![
    R = 32768,
    P = 262144,
    C = 128,
    D = 256,
    E = 128,
    I = 512,
    J = 512,
    K = 512,
    Half = 2
];
use crate::nn::Chip;
type Cluster = m![R / 256 % 2];
type Slice = m![R % 256];
pub type WeightIn = DmTensor<bf16, Chip, Cluster, m![D / 8, R % 8], m![D % 8, C]>;
pub type WeightOut = DmTensor<bf16, Chip, Cluster, m![E / 8, R % 16], m![E % 8, C]>;
type InputNormalized = DmTensor<f32, Chip, Cluster, Slice, m![R / 512, C]>;
type Normalized = DmTensor<bf16, Chip, Cluster, Slice, m![R / 512, C]>;
type TileMask = DmTensor<f32, Chip, Cluster, Slice, m![R/512,1 #8]>;
/// Projects normalized tile rows `[R / 512, C]` through `weight` into `[R / 512, D]`.
fn project_in(
    device: &mut Device,
    normalized: &Normalized,
    weight: &WeightIn,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![R / 512, D]> {
    let weight_trf: TrfTensor<bf16, Chip, Cluster, Slice, m![D % 8], m![D / 8, C]> = device
        .sub
        .begin(weight.view())
        .fetch::<m![D % 8], m![C]>()
        .switch::<Slice, m![D % 8, D / 8]>(SwitchConfig::Broadcast1 {
            slice1: 32,
            slice0: 8,
        })
        .collect::<m![D % 8, D / 8, C / 16], m![C % 16]>()
        .to_trf();
    device
        .main
        .begin(normalized.view())
        .fetch::<m![R / 512], m![C]>()
        .collect::<m![R / 512, C / 16], m![C % 16]>()
        .contract_outer::<m![R / 512, C / 32, D / 8], m![C % 32], _, _, _>(&weight_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![R / 512, D / 8]>()
        .contract_lane::<m![R / 512, D / 8], m![D % 8]>(LaneMode::Interleaved)
        .cast::<bf16, m![D%8 #16]>()
        .commit_trim::<m![D % 8]>()
        .commit()
}

/// Projects normalized tile rows `[R / 512, C]` through `weight` into `[R / 512, E]`.
fn project_out(
    device: &mut Device,
    normalized: &Normalized,
    weight: &WeightOut,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![R / 512, E]> {
    let weight_trf: TrfTensor<bf16, Chip, Cluster, Slice, m![E % 8], m![E / 8, C]> = device
        .sub
        .begin(weight.view())
        .fetch::<m![E % 8], m![C]>()
        .switch::<Slice, m![E % 8, E / 8]>(SwitchConfig::Broadcast1 {
            slice1: 16,
            slice0: 16,
        })
        .collect::<m![E % 8, E / 8, C / 16], m![C % 16]>()
        .to_trf();
    device
        .main
        .begin(normalized.view())
        .fetch::<m![R / 512], m![C]>()
        .collect::<m![R / 512, C / 16], m![C % 16]>()
        .contract_outer::<m![R / 512, C / 32, E / 8], m![C % 32], _, _, _>(&weight_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![R / 512, E / 8]>()
        .contract_lane::<m![R / 512, E / 8], m![E % 8]>(LaneMode::Interleaved)
        .cast::<bf16, m![E%8 #16]>()
        .commit_trim::<m![E % 8]>()
        .commit()
}

/// Applies `projection * sigmoid(gate) * mask` over 4-row sub-tiles with BF16 rounding.
fn gate_in(
    device: &mut Device,
    projection: &DmTensor<bf16, Chip, Cluster, Slice, m![R / 512, D]>,
    gate: &DmTensor<bf16, Chip, Cluster, Slice, m![R / 512, D]>,
    mask: &DmTensor<f32, Chip, Cluster, Slice, m![R/512,1 #8]>,
) -> DmTensor<bf16, Chip, Cluster, Slice, m![R / 512, D]> {
    let mut out: DmTensor<bf16, Chip, Cluster, Slice, m![R / 512, D]> = DmTensor::new();
    for row in 0..R::SIZE / 2048 {
        let proj_row = projection
            .view()
            .tile::<m![R / 2048], 1, m![1 # { R::SIZE / 2048 },R/512%4,D]>(row);
        let gate_row = gate
            .view()
            .tile::<m![R / 2048], 1, m![1 # { R::SIZE / 2048 },R/512%4,D]>(row);
        let mask_row = mask
            .view()
            .tile::<m![R / 2048], 1, m![1 # { R::SIZE / 2048 },R/512%4,1 #8]>(row);
        let proj_row: VrfTensor<f32, Chip, Cluster, Slice, m![R / 512 % 4, D]> = device
            .sub
            .begin(proj_row)
            .fetch::<m![R / 512 % 4, D / 16], m![D % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![R / 512 % 4, D / 8], m![D % 8]>()
            .to_vrf();
        let mask_row: VrfTensor<f32, Chip, Cluster, Slice, m![R/512%4,1 #8]> = device
            .sub
            .begin(mask_row)
            .fetch::<m![R / 512 % 4], m![1 #8]>()
            .collect::<m![R / 512 % 4], m![1 #8]>()
            .to_vrf();
        let sigmoid: DmTensor<bf16, Chip, Cluster, Slice, m![R / 512 % 4, D]> = device
            .main
            .begin(gate_row)
            .fetch::<m![R / 512 % 4, D / 16], m![D % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![R / 512 % 4, D / 8], m![D % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![R / 512 % 4, D / 4], m![D % 4]>()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_widen_concat::<m![R / 512 % 4, D / 8], m![D % 8]>()
            .vector_final()
            .cast::<bf16, m![D % 8 # 16]>()
            .commit_trim::<m![D % 8]>()
            .commit();
        let product: DmTensor<bf16, Chip, Cluster, Slice, m![R / 512 % 4, D]> = device
            .main
            .begin(sigmoid.view())
            .fetch::<m![R / 512 % 4, D / 16], m![D % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![R / 512 % 4, D / 8], m![D % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![R / 512 % 4, D / 4], m![D % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &proj_row)
            .vector_widen_concat::<m![R / 512 % 4, D / 8], m![D % 8]>()
            .vector_final()
            .cast::<bf16, m![D % 8 # 16]>()
            .commit_trim::<m![D % 8]>()
            .commit();
        device
            .main
            .begin(product.view())
            .fetch::<m![R / 512 % 4, D / 16], m![D % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![R / 512 % 4, D / 8], m![D % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![R / 512 % 4, D / 4], m![D % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &mask_row)
            .vector_widen_concat::<m![R / 512 % 4, D / 8], m![D % 8]>()
            .vector_final()
            .cast::<bf16, m![D % 8 # 16]>()
            .commit_trim::<m![D % 8]>()
            .commit_view(
                out.view_mut()
                    .tile::<m![R / 2048], 1, m![1 #{!} { R::SIZE / 2048 },R/512%4,D]>(row),
            );
    }
    out
}

/// Applies `projection * sigmoid(gate)` over 4-row sub-tiles with BF16 rounding.
fn gate_out(device: &mut Device, projection: &Normalized, gate: &Normalized) -> Normalized {
    let mut out: DmTensor<bf16, Chip, Cluster, Slice, m![R / 512, C]> = DmTensor::new();
    for row in 0..R::SIZE / 2048 {
        let proj_row = projection
            .view()
            .tile::<m![R / 2048], 1, m![1 # { R::SIZE / 2048 },R/512%4,C]>(row);
        let gate_row = gate
            .view()
            .tile::<m![R / 2048], 1, m![1 # { R::SIZE / 2048 },R/512%4,C]>(row);
        let proj_row: VrfTensor<f32, Chip, Cluster, Slice, m![R / 512 % 4, C]> = device
            .sub
            .begin(proj_row)
            .fetch::<m![R / 512 % 4, C / 16], m![C % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![R / 512 % 4, C / 8], m![C % 8]>()
            .to_vrf();
        let sigmoid: DmTensor<bf16, Chip, Cluster, Slice, m![R / 512 % 4, C]> = device
            .main
            .begin(gate_row)
            .fetch::<m![R / 512 % 4, C / 16], m![C % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![R / 512 % 4, C / 8], m![C % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![R / 512 % 4, C / 4], m![C % 4]>()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_widen_concat::<m![R / 512 % 4, C / 8], m![C % 8]>()
            .vector_final()
            .cast::<bf16, m![C % 8 # 16]>()
            .commit_trim::<m![C % 8]>()
            .commit();
        let product: DmTensor<bf16, Chip, Cluster, Slice, m![R / 512 % 4, C]> = device
            .main
            .begin(sigmoid.view())
            .fetch::<m![R / 512 % 4, C / 16], m![C % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![R / 512 % 4, C / 8], m![C % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![R / 512 % 4, C / 4], m![C % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &proj_row)
            .vector_widen_concat::<m![R / 512 % 4, C / 8], m![C % 8]>()
            .vector_final()
            .cast::<bf16, m![C % 8 # 16]>()
            .commit_trim::<m![C % 8]>()
            .commit();
        product.view().to_dm_view(
            &mut device.tdma,
            out.view_mut()
                .tile::<m![R / 2048], 1, m![1 #{!} {R::SIZE/2048},R/512%4,C]>(row),
        );
    }
    out
}

/// Normalizes BF16 tile rows `[R / 512, C]` in FP32 with HBM `gamma` and `beta` into BF16.
fn norm_dm(
    device: &mut Device,
    input: &Normalized,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
) -> Normalized {
    let mut out: DmTensor<bf16, Chip, Cluster, Slice, m![R / 512, C]> = DmTensor::new();
    let gamma: DmTensor<f32, Chip, Cluster, Slice, m![C]> = gamma.to_dm(&mut device.tdma);
    let beta: DmTensor<f32, Chip, Cluster, Slice, m![C]> = beta.to_dm(&mut device.tdma);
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
    for chunk in 0..R::SIZE / 4096 {
        let mean: DmTensor<f32, Chip, Cluster, Slice, m![R / 512 % 8,1 # 8]> = ve_row_mean!(
            device.main,
            input
                .view()
                .tile::<m![R / 4096], 1, m![1 # { R::SIZE / 4096 },R / 512 % 8,C]>(chunk),
            cast_f32,
            [R / 512 % 8],
            C
        );
        let mean_vrf: VrfTensor<f32, Chip, Cluster, Slice, m![R / 512 % 8,1 # 8]> =
            ve_stat_to_vrf!(device.sub, mean.view(), [R / 512 % 8]);
        let square_sum: DmTensor<f32, Chip, Cluster, Slice, m![R / 512 % 8,1 # 8]> =
            ve_row_square_sum!(
                device.main,
                input
                    .view()
                    .tile::<m![R / 4096], 1, m![1 # { R::SIZE / 4096 },R / 512 % 8,C]>(chunk),
                &mean_vrf,
                cast_f32,
                [R / 512 % 8],
                C
            );
        let deviation: DmTensor<f32, Chip, Cluster, Slice, m![R / 512 % 8,1 # 8]> =
            ve_row_std!(device.main, square_sum.view(), [R / 512 % 8], C, 1e-5f32);
        let deviation_vrf: VrfTensor<f32, Chip, Cluster, Slice, m![R / 512 % 8,1 # 8]> =
            ve_stat_to_vrf!(device.sub, deviation.view(), [R / 512 % 8]);

        let standardized: DmTensor<f32, Chip, Cluster, Slice, m![R / 512 % 8, C]> =
            ve_normalize_rows!(
                device.main,
                input
                    .view()
                    .tile::<m![R / 4096], 1, m![1#{R::SIZE/4096},R/512%8,C]>(chunk),
                &mean_vrf,
                div &deviation_vrf,
                cast_f32,
                [R / 512 % 8],
                C
            );
        ve_affine_bf16!(
            device.main,
            standardized.view(),
            &gamma,
            &beta,
            [R / 512 % 8],
            C,
            out.view_mut()
                .tile::<m![R / 4096], 1, m![1 #{!} { R::SIZE / 4096 },R / 512 % 8,C]>(chunk)
        );
    }
    out
}
/// Normalizes FP32 input tile rows `[R / 512, C]` in FP32 with HBM `gamma` and `beta` into BF16.
fn norm_input_f32(
    device: &mut Device,
    input: &InputNormalized,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
) -> Normalized {
    let mut out: DmTensor<bf16, Chip, Cluster, Slice, m![R / 512, C]> = DmTensor::new();
    let gamma: DmTensor<f32, Chip, Cluster, Slice, m![C]> = gamma.to_dm(&mut device.tdma);
    let beta: DmTensor<f32, Chip, Cluster, Slice, m![C]> = beta.to_dm(&mut device.tdma);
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
    for chunk in 0..R::SIZE / 4096 {
        let mean: DmTensor<f32, Chip, Cluster, Slice, m![R / 512 % 8,1 # 8]> = ve_row_mean!(
            device.main,
            input
                .view()
                .tile::<m![R / 4096], 1, m![1 # { R::SIZE / 4096 },R / 512 % 8,C]>(chunk),
            f32,
            [R / 512 % 8],
            C
        );
        let mean_vrf: VrfTensor<f32, Chip, Cluster, Slice, m![R / 512 % 8,1 # 8]> =
            ve_stat_to_vrf!(device.sub, mean.view(), [R / 512 % 8]);
        let square_sum: DmTensor<f32, Chip, Cluster, Slice, m![R / 512 % 8,1 # 8]> =
            ve_row_square_sum!(
                device.main,
                input
                    .view()
                    .tile::<m![R / 4096], 1, m![1 # { R::SIZE / 4096 },R / 512 % 8,C]>(chunk),
                &mean_vrf,
                f32,
                [R / 512 % 8],
                C
            );
        let deviation: DmTensor<f32, Chip, Cluster, Slice, m![R / 512 % 8,1 # 8]> =
            ve_row_std!(device.main, square_sum.view(), [R / 512 % 8], C, 1e-5f32);
        let deviation_vrf: VrfTensor<f32, Chip, Cluster, Slice, m![R / 512 % 8,1 # 8]> =
            ve_stat_to_vrf!(device.sub, deviation.view(), [R / 512 % 8]);

        let standardized: DmTensor<f32, Chip, Cluster, Slice, m![R / 512 % 8, C]> =
            ve_normalize_rows!(
                device.main,
                input
                    .view()
                    .tile::<m![R / 4096], 1, m![1#{R::SIZE/4096},R/512%8,C]>(chunk),
                &mean_vrf,
                div &deviation_vrf,
                cast_f32,
                [R / 512 % 8],
                C
            );
        ve_affine_bf16!(
            device.main,
            standardized.view(),
            &gamma,
            &beta,
            [R / 512 % 8],
            C,
            out.view_mut()
                .tile::<m![R / 4096], 1, m![1 #{!} { R::SIZE / 4096 },R / 512 % 8,C]>(chunk)
        );
    }
    out
}
pub fn input_out_hbm(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, m![P, C]>,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
    p_weight: &WeightIn,
    g_weight: &WeightIn,
    mask: &HbmTensor<f32, Chip, m![P,1 #8]>,
    normalized_input: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
    out_a: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
    out_b: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
) {
    for row_tile in 0..8 {
        let z_tile = unsafe { z.view().reshape::<Chip, m![I, K, C]>() }
            .tile::<m![I / 64], 1, m![1 #8,I%64,K,C]>(row_tile);
        let z: DmTensor<f32, Chip, m![K / 256], m![K % 256], m![I % 64, C]> =
            z_tile.to_dm(&mut device.tdma);
        let z: InputNormalized = unsafe { z.reshape() };
        let normalized = norm_input_f32(device, &z, gamma, beta);
        unsafe {
            normalized
                .view()
                .reshape::<Chip, m![K / 256], m![K % 256], m![I % 64, C]>()
        }
        .to_hbm_view(
            &mut device.tdma,
            normalized_input
                .view_mut()
                .tile::<m![I / 64], 1, m![1 #{!}8,I%64,K,C]>(row_tile),
        );
        let projection = project_in(device, &normalized, p_weight);
        let gate = project_in(device, &normalized, g_weight);
        let mask_tile = unsafe { mask.view().reshape::<Chip, m![I,K,1 #8]>() }
            .tile::<m![I / 64], 1, m![1 #8,I%64,K,1 #8]>(row_tile);
        let mask: DmTensor<f32, Chip, m![K / 256], m![K % 256], m![I%64,1 #8]> =
            mask_tile.to_dm(&mut device.tdma);
        let mask: TileMask = unsafe { mask.reshape() };
        let gated = gate_in(device, &projection, &gate, &mask);
        let mut half: DmTensor<bf16, Chip, Cluster, Slice, m![R / 512, C]> = DmTensor::new();
        unsafe {
            gated
                .view()
                .reshape::<Chip, Cluster, Slice, m![R / 512, Half, C]>()
        }
        .tile::<m![Half], 1, m![R/512,1 #2,C]>(0)
        .to_dm_view(&mut device.tdma, half.view_mut());
        let mut pack: DmTensor<bf16, Chip, m![I % 64 / 32], m![I%32,1 #8], m![K, C]> =
            DmTensor::new();
        unsafe {
            half.view()
                .reshape::<Chip, m![K / 256], m![K % 256], m![I % 64, C]>()
        }
        .to_dm_view(&mut device.tdma, pack.view_mut());
        let packed: DmTensor<bf16, Chip, m![I % 64 / 32], m![I%32,1 #8], m![C, K]> = device
            .main
            .begin(pack.view())
            .fetch::<m![K / 4, C / 16, K % 4], m![C % 16]>()
            .collect::<m![K / 4, C / 16, K % 4], m![C % 16]>()
            .transpose::<m![K / 4, C], m![K%4 #16]>()
            .commit_trim::<m![K % 4]>()
            .commit();
        packed.view().to_hbm_view(
            &mut device.tdma,
            out_a
                .view_mut()
                .tile::<m![I / 64], 1, m![C,1 #{!}8,I%64,K]>(row_tile),
        );
        let mut half: DmTensor<bf16, Chip, Cluster, Slice, m![R / 512, C]> = DmTensor::new();
        unsafe {
            gated
                .view()
                .reshape::<Chip, Cluster, Slice, m![R / 512, Half, C]>()
        }
        .tile::<m![Half], 1, m![R/512,1 #2,C]>(1)
        .to_dm_view(&mut device.tdma, half.view_mut());
        let mut pack: DmTensor<bf16, Chip, m![I % 64 / 32], m![I%32,1 #8], m![K, C]> =
            DmTensor::new();
        unsafe {
            half.view()
                .reshape::<Chip, m![K / 256], m![K % 256], m![I % 64, C]>()
        }
        .to_dm_view(&mut device.tdma, pack.view_mut());
        let packed: DmTensor<bf16, Chip, m![I % 64 / 32], m![I%32,1 #8], m![C, K]> = device
            .main
            .begin(pack.view())
            .fetch::<m![K / 4, C / 16, K % 4], m![C % 16]>()
            .collect::<m![K / 4, C / 16, K % 4], m![C % 16]>()
            .transpose::<m![K / 4, C], m![K%4 #16]>()
            .commit_trim::<m![K % 4]>()
            .commit();
        packed.view().to_hbm_view(
            &mut device.tdma,
            out_b
                .view_mut()
                .tile::<m![I / 64], 1, m![C,1 #{!}8,I%64,K]>(row_tile),
        );
    }
}
pub fn input_in_hbm(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, m![P, C]>,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
    p_weight: &WeightIn,
    g_weight: &WeightIn,
    mask: &HbmTensor<f32, Chip, m![P,1 #8]>,
    normalized_input: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
    out_a: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
    out_b: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
) {
    for row_tile in 0..8 {
        let z_tile = unsafe { z.view().reshape::<Chip, m![I, K, C]>() }
            .tile::<m![K / 64], 1, m![I,1 #8,K%64,C]>(row_tile);
        let z: DmTensor<f32, Chip, m![I / 4 % 2], m![I % 4, K % 64], m![I / 8, C]> =
            z_tile.to_dm(&mut device.tdma);
        let z: InputNormalized = unsafe { z.reshape() };
        let normalized = norm_input_f32(device, &z, gamma, beta);
        unsafe {
            normalized
                .view()
                .reshape::<Chip, m![I / 4 % 2], m![I % 4, K % 64], m![I / 8, C]>()
        }
        .to_hbm_view(
            &mut device.tdma,
            normalized_input
                .view_mut()
                .tile::<m![K / 64], 1, m![I,1 #{!}8,K%64,C]>(row_tile),
        );
        let projection = project_in(device, &normalized, p_weight);
        let gate = project_in(device, &normalized, g_weight);
        let mask_tile = unsafe { mask.view().reshape::<Chip, m![I,K,1 #8]>() }
            .tile::<m![K / 64], 1, m![I,1 #8,K%64,1 #8]>(row_tile);
        let mask: DmTensor<f32, Chip, m![I / 4 % 2], m![I % 4, K % 64], m![I/8,1 #8]> =
            mask_tile.to_dm(&mut device.tdma);
        let mask: TileMask = unsafe { mask.reshape() };
        let gated = gate_in(device, &projection, &gate, &mask);
        let mut half: DmTensor<bf16, Chip, Cluster, Slice, m![R / 512, C]> = DmTensor::new();
        unsafe {
            gated
                .view()
                .reshape::<Chip, Cluster, Slice, m![R / 512, Half, C]>()
        }
        .tile::<m![Half], 1, m![R/512,1 #2,C]>(0)
        .to_dm_view(&mut device.tdma, half.view_mut());
        let mut pack: DmTensor<bf16, Chip, m![K % 64 / 32], m![K%32,1 #8], m![I, C]> =
            DmTensor::new();
        unsafe {
            half.view()
                .reshape::<Chip, m![I / 4 % 2], m![I % 4, K % 64], m![I / 8, C]>()
        }
        .to_dm_view(&mut device.tdma, pack.view_mut());
        let packed: DmTensor<bf16, Chip, m![K % 64 / 32], m![K%32,1 #8], m![C, I]> = device
            .main
            .begin(pack.view())
            .fetch::<m![I / 4, C / 16, I % 4], m![C % 16]>()
            .collect::<m![I / 4, C / 16, I % 4], m![C % 16]>()
            .transpose::<m![I / 4, C], m![I%4 #16]>()
            .commit_trim::<m![I % 4]>()
            .commit();
        packed.view().to_hbm_view(
            &mut device.tdma,
            out_a
                .view_mut()
                .tile::<m![K / 64], 1, m![C,1 #{!}8,K%64,I]>(row_tile),
        );
        let mut half: DmTensor<bf16, Chip, Cluster, Slice, m![R / 512, C]> = DmTensor::new();
        unsafe {
            gated
                .view()
                .reshape::<Chip, Cluster, Slice, m![R / 512, Half, C]>()
        }
        .tile::<m![Half], 1, m![R/512,1 #2,C]>(1)
        .to_dm_view(&mut device.tdma, half.view_mut());
        let mut pack: DmTensor<bf16, Chip, m![K % 64 / 32], m![K%32,1 #8], m![I, C]> =
            DmTensor::new();
        unsafe {
            half.view()
                .reshape::<Chip, m![I / 4 % 2], m![I % 4, K % 64], m![I / 8, C]>()
        }
        .to_dm_view(&mut device.tdma, pack.view_mut());
        let packed: DmTensor<bf16, Chip, m![K % 64 / 32], m![K%32,1 #8], m![C, I]> = device
            .main
            .begin(pack.view())
            .fetch::<m![I / 4, C / 16, I % 4], m![C % 16]>()
            .collect::<m![I / 4, C / 16, I % 4], m![C % 16]>()
            .transpose::<m![I / 4, C], m![I%4 #16]>()
            .commit_trim::<m![I % 4]>()
            .commit();
        packed.view().to_hbm_view(
            &mut device.tdma,
            out_b
                .view_mut()
                .tile::<m![K / 64], 1, m![C,1 #{!}8,K%64,I]>(row_tile),
        );
    }
}
pub fn epilogue_planar_channel(
    device: &mut Device,
    product: &HbmTensor<bf16, Chip, m![C, J / 128, I, J % 128]>,
    normalized_input: &HbmTensor<bf16, Chip, m![I, K, C]>,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
    p_weight: &WeightOut,
    g_weight: &WeightOut,
) -> HbmTensor<bf16, Chip, m![P, C]> {
    let mut output = HbmTensor::<bf16, Chip, m![I, J, C]>::new();
    for row_tile in 0..I::SIZE / 64 {
        type TileCluster = m![I % 64 / 32];
        type ChannelSlice = m![I % 32, C / 16];
        type RowSlice = m![I % 32, J / { J::SIZE / 8 }];
        let product_tile = product
            .view()
            .tile::<m![I / 64], 1, m![C,J/128,1 # {I::SIZE/64},I%64,J%128]>(row_tile);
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
        let product_tile: DmTensor<
            bf16,
            Chip,
            TileCluster,
            RowSlice,
            m![J % { J::SIZE / 8 }, C],
        > = device
            .main
            .begin(product_tile.view())
            .fetch::<m![J / { J::SIZE / 8 }, J % { J::SIZE / 8 }], m![C % 16]>()
            .switch::<RowSlice, m![J % { J::SIZE / 8 }, C / 16]>(SwitchConfig::InterTranspose {
                slice1: 8,
                slice0: 1,
                time0: J::SIZE / 8,
            })
            .collect::<m![J % { J::SIZE / 8 }, C / 16], m![C % 16]>()
            .commit_trim::<m![C % 16]>()
            .commit();
        let normalized_input_tile =
            unsafe { normalized_input.view().reshape::<Chip, m![I, J, C]>() }
                .tile::<m![I / 64], 1, m![1 # {I::SIZE/64},I%64,J,C]>(row_tile);
        let normalized_input_tile: DmTensor<
            bf16,
            Chip,
            TileCluster,
            RowSlice,
            m![J % { J::SIZE / 8 }, C],
        > = normalized_input_tile.to_dm(&mut device.tdma);
        // The R axis is an opaque batch of independent complete-C rows in both helpers.
        let product_tile: Normalized = unsafe { product_tile.reshape() };
        let normalized_input_tile: Normalized = unsafe { normalized_input_tile.reshape() };
        let normalized = norm_dm(device, &product_tile, gamma, beta);
        let projected = project_out(device, &normalized, p_weight);
        let gate = project_out(device, &normalized_input_tile, g_weight);
        let projected: Normalized = unsafe { projected.reshape() };
        let gate: Normalized = unsafe { gate.reshape() };
        let gated = gate_out(device, &projected, &gate);
        unsafe {
            gated
                .view()
                .reshape::<Chip, TileCluster, RowSlice, m![J % { J::SIZE / 8 }, C]>()
        }
        .to_hbm_view(
            &mut device.tdma,
            output
                .view_mut()
                .tile::<m![I / 64], 1, m![1 #{!} {I::SIZE/64},I%64,J,C]>(row_tile),
        );
    }
    unsafe { output.reshape() }
}
pub fn outgoing_front(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, m![P, C]>,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
    p_weight: &HbmTensor<bf16, Chip, m![D, C]>,
    g_weight: &HbmTensor<bf16, Chip, m![D, C]>,
    mask: &HbmTensor<f32, Chip, m![P,1 #8]>,
    normalized_input: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
    a: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
    b: &mut HbmTensor<bf16, Chip, m![C, I, K]>,
) {
    let p_weight: WeightIn = p_weight.to_dm(&mut device.tdma);
    let g_weight: WeightIn = g_weight.to_dm(&mut device.tdma);
    input_out_hbm(
        device,
        z,
        gamma,
        beta,
        &p_weight,
        &g_weight,
        mask,
        normalized_input,
        a,
        b,
    );
}
pub fn incoming_front(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, m![P, C]>,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
    p_weight: &HbmTensor<bf16, Chip, m![D, C]>,
    g_weight: &HbmTensor<bf16, Chip, m![D, C]>,
    mask: &HbmTensor<f32, Chip, m![P,1 #8]>,
    normalized_input: &mut HbmTensor<bf16, Chip, m![I, K, C]>,
    a: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
    b: &mut HbmTensor<bf16, Chip, m![C, K, I]>,
) {
    let p_weight: WeightIn = p_weight.to_dm(&mut device.tdma);
    let g_weight: WeightIn = g_weight.to_dm(&mut device.tdma);
    input_in_hbm(
        device,
        z,
        gamma,
        beta,
        &p_weight,
        &g_weight,
        mask,
        normalized_input,
        a,
        b,
    );
}
pub fn epilogue(
    device: &mut Device,
    product: &HbmTensor<bf16, Chip, m![C, J / 128, I, J % 128]>,
    normalized_input: &HbmTensor<bf16, Chip, m![I, K, C]>,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
    p_weight: &HbmTensor<bf16, Chip, m![E, C]>,
    g_weight: &HbmTensor<bf16, Chip, m![E, C]>,
) -> HbmTensor<bf16, Chip, m![P, C]> {
    let p_weight: WeightOut = p_weight.to_dm(&mut device.tdma);
    let g_weight: WeightOut = g_weight.to_dm(&mut device.tdma);
    epilogue_planar_channel(
        device,
        product,
        normalized_input,
        gamma,
        beta,
        &p_weight,
        &g_weight,
    )
}

/// The contraction over `k` of every channel plane.
pub mod planar {
    //! N512 bounded-scratch three-launch triangle pipeline. 32K-row projection tiles; 256-row contraction tiles.
    use furiosa_opt_std::prelude::*;
    axes![
        R = 32768,
        P = 262144,
        C = 128,
        D = 256,
        E = 128,
        I = 512,
        J = 512,
        K = 512,
        Half = 2
    ];
    use crate::nn::Chip;
    type Cluster = m![R / 256 % 2];
    pub type WeightIn = DmTensor<bf16, Chip, Cluster, m![D / 8, R % 8], m![D % 8, C]>;
    pub type WeightOut = DmTensor<bf16, Chip, Cluster, m![E / 8, R % 16], m![E % 8, C]>;

    /// Four J128 output planes keep both HBM stacks active during 256-byte writes: layout [C,J/128,I,J%128].
    pub fn contraction(
        device: &mut Device,
        a: &HbmTensor<bf16, Chip, m![C, I, K]>,
        b: &HbmTensor<bf16, Chip, m![C, I, K]>,
        output: &mut HbmTensor<bf16, Chip, m![C, J / 128, I, J % 128]>,
    ) {
        type ContractCluster = m![C / 64];
        type ContractSlice = m![C % 64, I % 4];
        type PlaneProduct = DmTensor<bf16, Chip, ContractCluster, ContractSlice, m![I / 4, J % 128]>;

        macro_rules! load_right_trf {
            ($tile:expr) => {{
                let b_view = unsafe { b.view().reshape::<Chip, m![C, J, K]>() }
                    .tile::<m![J / 32], 1, m![C,1 # {J::SIZE/32},J%32,K]>($tile);
                let part: DmTensor<
                    bf16,
                    Chip,
                    ContractCluster,
                    m![C % 64, K / { K::SIZE / 4 }],
                    m![J % 32, K % { K::SIZE / 4 }],
                > = b_view.to_dm(&mut device.tdma);
                let trf: TrfTensor<
                    bf16,
                    Chip,
                    ContractCluster,
                    ContractSlice,
                    m![J % 8],
                    m![J / 8 % 4, K],
                > = device
                    .sub
                    .begin(part.view())
                    .fetch::<m![J % 8, J / 8 % 4], m![K % { K::SIZE / 4 }]>()
                    .switch::<ContractSlice, m![J % 8, J / 8 % 4, K / { K::SIZE / 4 }]>(
                        SwitchConfig::Broadcast1 {
                            slice1: 4,
                            slice0: 1,
                        },
                    )
                    .collect::<m![J % 8, J / 8 % 4, K / 16], m![K % 16]>()
                    .to_trf();
                trf
            }};
        }

        macro_rules! contract_subtile {
            ($left:expr, $trf:expr, $prod:expr, $sub:expr) => {
                device
                    .main
                    .begin($left.view())
                    .fetch::<m![I / 4], m![K]>()
                    .collect::<m![I / 4, K / 16], m![K % 16]>()
                    .contract_outer::<m![I / 4, K / 32, J / 8 % 4], m![K % 32], _, _, _>(&$trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![I / 4, J / 8 % 4]>()
                    .contract_lane::<m![I / 4, J / 8 % 4], m![J % 8]>(LaneMode::Interleaved)
                    .cast::<bf16, m![J%8 #16]>()
                    .commit_trim::<m![J % 8]>()
                    .commit_view(
                        $prod
                            .view_mut()
                            .tile::<m![J / 32 % 4], 1, m![I/4,1 #{!} 4,J%32]>($sub),
                    );
            };
        }

        let mut product0: PlaneProduct = DmTensor::new();
        let first_trf = load_right_trf!(0);
        let left: DmTensor<bf16, Chip, ContractCluster, ContractSlice, m![I / 4, K]> =
            a.to_dm(&mut device.tdma);
        contract_subtile!(left, first_trf, product0, 0);
        let right_trf = load_right_trf!(1);
        contract_subtile!(left, right_trf, product0, 1);
        let right_trf = load_right_trf!(2);
        contract_subtile!(left, right_trf, product0, 2);
        let right_trf = load_right_trf!(3);
        contract_subtile!(left, right_trf, product0, 3);
        product0.view().to_hbm_view(
            &mut device.tdma,
            output
                .view_mut()
                .tile::<m![J / 128], 1, m![C,1 #{!} 4,I,J%128]>(0),
        );

        macro_rules! contract_plane {
            ($plane:expr, $base:expr) => {{
                let mut product: PlaneProduct = DmTensor::new();
                let right_trf = load_right_trf!($base);
                contract_subtile!(left, right_trf, product, 0);
                let right_trf = load_right_trf!($base + 1);
                contract_subtile!(left, right_trf, product, 1);
                let right_trf = load_right_trf!($base + 2);
                contract_subtile!(left, right_trf, product, 2);
                let right_trf = load_right_trf!($base + 3);
                contract_subtile!(left, right_trf, product, 3);
                product.view().to_hbm_view(
                    &mut device.tdma,
                    output
                        .view_mut()
                        .tile::<m![J / 128], 1, m![C,1 #{!} 4,I,J%128]>($plane),
                );
            }};
        }
        contract_plane!(1, 4);
        contract_plane!(2, 8);
        contract_plane!(3, 12);
    }
}
pub use planar::contraction;
