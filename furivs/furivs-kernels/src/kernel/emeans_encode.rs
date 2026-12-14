//! Encoder composed with assignment inside one device launch.

use super::{B, Centers, Chip, Cluster, P, Slice, U, V, Z};
use crate::kernel::ops::slice_norm_sq;
use furiosa_opt_std::prelude::*;

pub(super) type PackedCenters<N, K> = HbmTensor<bf16, Chip, m![N, K]>;
pub(super) type Keys<Q> = HbmTensor<i32, Chip, m![B / Q, Q]>;
pub(super) type Encoding<K> = HbmTensor<f32, Chip, m![P, K]>;
type FeatureRows<K> = DmTensor<f32, Chip, Cluster, Slice, m![K]>;
type BroadcastNorm = crate::kernel::ops::BroadcastNorm<Chip, Cluster, Slice, Z>;

/// Largest finite BF16 value (`0x7f7f_0000` in f32). Clamping squared norms to this
/// prevents BF16 overflow to `+inf`, which would make `norm - high = NaN` and poison
/// every lane through `0.0 * NaN` in `lo_mask * lo`.
const BF16_MAX: f32 = 3.38953139e38;

/// The masks distinguish features from padding/counts and place norm hi/lo + constants.
pub(super) fn encoding_templates<K: AxisName>(
    dim: usize,
    metric: furivs_core::metric::Metric,
) -> Vec<f32> {
    assert!(dim + 4 <= K::SIZE);
    let mut templates = vec![0.; P::SIZE * K::SIZE];
    templates[..dim].fill(1.);
    if metric == furivs_core::metric::Metric::L2 {
        templates[K::SIZE + dim] = 1.;
        templates[2 * K::SIZE + dim + 1] = 1.;
    }
    templates[3 * K::SIZE + dim + 2..3 * K::SIZE + dim + 4].fill(1.);
    templates
}

fn norm_operand(
    device: &mut Device,
    norm: &BroadcastNorm,
) -> VrfTensor<f32, Chip, Cluster, Slice, m![1 # 8]> {
    device
        .sub
        .begin(unsafe { norm.view().reshape::<Chip, Cluster, Slice, m![1 # 8]>() })
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf()
}

pub(super) fn encode<N: AxisName, S: AxisName, K: AxisName>(
    device: &mut Device,
    centers: &Centers<N, S>,
    packed: &mut PackedCenters<N, K>,
    encoding: &Encoding<K>,
    spherical: bool,
) {
    const {
        assert!(N::SIZE == 4096 && S::SIZE >= K::SIZE);
    }
    let mask: FeatureRows<K> = encoding
        .view()
        .tile::<m![P], 1, m![1 # P, K]>(0)
        .to_dm(&mut device.tdma);
    let hi_mask: FeatureRows<K> = encoding
        .view()
        .tile::<m![P], 1, m![1 # P, K]>(1)
        .to_dm(&mut device.tdma);
    let lo_mask: FeatureRows<K> = encoding
        .view()
        .tile::<m![P], 1, m![1 # P, K]>(2)
        .to_dm(&mut device.tdma);
    let constants: FeatureRows<K> = encoding
        .view()
        .tile::<m![P], 1, m![1 # P, K]>(3)
        .to_dm(&mut device.tdma);
    for t in 0..N::SIZE / U::SIZE {
        // Keep the S-float physical row pitch while naming its first K values K.
        // Deep uses K=128 and S=160; padding marks the remaining 32 floats unread.
        let source = unsafe { centers.view().reshape::<Chip, m![N / 256, U, K # S]>() }
            .tile::<m![N / 256], 1, m![1 # (N / 256), U, K # S]>(t);
        let input: FeatureRows<K> = source.to_dm(&mut device.tdma);
        let feature_mask: VrfTensor<f32, Chip, Cluster, Slice, m![K]> = device
            .sub
            .begin(mask.view())
            .fetch::<m![K / 8], m![K % 8]>()
            .collect::<m![K / 8], m![K % 8]>()
            .to_vrf();
        let mut values: FeatureRows<K> = device
            .main
            .begin(input.view())
            .fetch::<m![K / 8], m![K % 8]>()
            .collect::<m![K / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![K / 4], m![K % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &feature_mask)
            .vector_widen_concat::<m![K / 8], m![K % 8]>()
            .vector_final()
            .commit_trim::<m![K % 8]>()
            .commit();
        if spherical {
            let square: BroadcastNorm = slice_norm_sq(device, &values);
            let denom: BroadcastNorm = device
                .main
                .begin(square.view())
                .fetch::<m![1], m![Z]>()
                .collect::<m![1], m![Z]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Z / 4], m![Z % 4]>()
                .vector_fp_unary(FpUnaryOp::Sqrt)
                .vector_widen_concat::<m![Z / 8], m![Z % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, f32::MIN_POSITIVE)
                .vector_final()
                .commit_trim::<m![Z % 8]>()
                .commit();
            let denom = norm_operand(device, &denom);
            let normalized: FeatureRows<K> = device
                .main
                .begin(values.view())
                .fetch::<m![K / 8], m![K % 8]>()
                .collect::<m![K / 8], m![K % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![K / 4], m![K % 4]>()
                .vector_fp_div(&denom)
                .vector_widen_concat::<m![K / 8], m![K % 8]>()
                .vector_final()
                .commit_trim::<m![K % 8]>()
                .commit();
            normalized
                .view()
                .to_dm_view(&mut device.tdma, values.view_mut());
        }
        let rounded: DmTensor<bf16, Chip, Cluster, Slice, m![K]> = device
            .main
            .begin(values.view())
            .fetch::<m![K / 8], m![K % 8]>()
            .collect::<m![K / 8], m![K % 8]>()
            .cast::<bf16, m![K % 8 # 16]>()
            .commit_trim::<m![K % 8]>()
            .commit();
        let rounded_f32: FeatureRows<K> = device
            .main
            .begin(rounded.view())
            .fetch::<m![K / 16], m![K % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![K / 8], m![K % 8]>()
            .commit_trim::<m![K % 8]>()
            .commit();
        // L2's augmented norm must use the rounded coordinates used by the dot product.
        // Keep this path straight-line (no runtime branch on `spherical`) so furiosa-opt's
        // LIR static SRAM allocator sees identical tensor lifetimes; clamping `norm` to
        // BF16_MAX prevents `norm - high = NaN` and `0.0 * NaN` lane poisoning.
        let norm: BroadcastNorm = slice_norm_sq(device, &rounded_f32);
        let norm: BroadcastNorm = device
            .main
            .begin(norm.view())
            .fetch::<m![1], m![Z]>()
            .collect::<m![1], m![Z]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Min, BF16_MAX)
            .vector_final()
            .commit_trim::<m![Z % 8]>()
            .commit();
        // Sixteen real copies fill a BF16 fetch flit. Padding eight values to
        // sixteen would introduce an extra collect time packet after fetch_cast.
        let mut norm16 = DmTensor::<f32, Chip, Cluster, Slice, m![V]>::new();
        unsafe {
            norm.view()
                .reshape::<Chip, Cluster, Slice, m![1 # 4, V % 2]>()
        }
        .to_dm_view(&mut device.tdma, norm16.view_mut());
        let high_bf16: DmTensor<bf16, Chip, Cluster, Slice, m![V]> = device
            .main
            .begin(norm16.view())
            .fetch::<m![V / 8], m![V % 8]>()
            .collect::<m![V / 8], m![V % 8]>()
            .cast::<bf16, m![V % 8 # 16]>()
            .commit_trim::<m![V % 8]>()
            .commit();
        let high: DmTensor<f32, Chip, Cluster, Slice, m![V]> = device
            .main
            .begin(high_bf16.view())
            .fetch::<m![V / 16], m![V % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![V / 8], m![V % 8]>()
            .commit_trim::<m![V % 8]>()
            .commit();
        let hi: VrfTensor<f32, Chip, Cluster, Slice, m![1 # 16]> = unsafe {
            device
                .sub
                .begin(high.view())
                .fetch::<m![V / 8], m![V % 8]>()
                .collect::<m![V / 8], m![V % 8]>()
                .to_vrf::<m![V]>()
                .reshape()
        };
        let low: BroadcastNorm = device
            .main
            .begin(norm.view())
            .fetch::<m![1], m![Z]>()
            .collect::<m![1], m![Z]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Z / 4], m![Z % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &hi)
            .vector_widen_concat::<m![Z / 8], m![Z % 8]>()
            .vector_final()
            .commit_trim::<m![Z % 8]>()
            .commit();
        let lo = norm_operand(device, &low);
        let high_values: VrfTensor<f32, Chip, Cluster, Slice, m![K]> = device
            .main
            .begin(hi_mask.view())
            .fetch::<m![K / 8], m![K % 8]>()
            .collect::<m![K / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![K / 4], m![K % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &hi)
            .vector_widen_concat::<m![K / 8], m![K % 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);
        let norm_header: FeatureRows<K> = device
            .main
            .begin(lo_mask.view())
            .fetch::<m![K / 8], m![K % 8]>()
            .collect::<m![K / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![K / 4], m![K % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &lo)
            .vector_widen_concat::<m![K / 8], m![K % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &high_values)
            .vector_final()
            .commit_trim::<m![K % 8]>()
            .commit();
        // Keep at most one full K-vector live in the 8 KiB/slice VRF.
        let norm_header_values: VrfTensor<f32, Chip, Cluster, Slice, m![K]> = device
            .sub
            .begin(norm_header.view())
            .fetch::<m![K / 8], m![K % 8]>()
            .collect::<m![K / 8], m![K % 8]>()
            .to_vrf();
        let header: FeatureRows<K> = device
            .main
            .begin(constants.view())
            .fetch::<m![K / 8], m![K % 8]>()
            .collect::<m![K / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &norm_header_values)
            .vector_final()
            .commit_trim::<m![K % 8]>()
            .commit();
        let header_values: VrfTensor<f32, Chip, Cluster, Slice, m![K]> = device
            .sub
            .begin(header.view())
            .fetch::<m![K / 8], m![K % 8]>()
            .collect::<m![K / 8], m![K % 8]>()
            .to_vrf();
        let encoded: DmTensor<bf16, Chip, Cluster, Slice, m![K]> = device
            .main
            .begin(rounded_f32.view())
            .fetch::<m![K / 8], m![K % 8]>()
            .collect::<m![K / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &header_values)
            .vector_final()
            .cast::<bf16, m![K % 8 # 16]>()
            .commit_trim::<m![K % 8]>()
            .commit();
        unsafe {
            encoded
                .view()
                .reshape::<Chip, Cluster, m![N % 256], m![K]>()
        }
        .to_hbm_view(
            &mut device.tdma,
            packed
                .view_mut()
                .tile::<m![N / 256], 1, m![1 #{!} (N / 256), N % 256, K]>(t),
        );
    }
}
