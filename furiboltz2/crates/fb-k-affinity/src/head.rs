//! The affinity module's head at 256 tokens: the masked mean of its pair state, the MLPs of the two affinity heads
//! over the pooled row and the ensemble of the two heads.
use furiosa_opt_std::prelude::*;

/// One affinity MLP layer over a 512-wide row: `bf16(max(f32(bf16(x) · bf16(W)ᵀ) + b, floor))` as upstream's autocast
/// linear; FP32 bias, `floor` is `0` for a ReLU and `−MAX` for none.
pub mod dense {
    use super::*;
    axes![K = 512, O = 512, P = 2];
    pub type Chip = m![1];
    pub type Cl = m![1 #2];
    pub type Sl = m![O/8,1 #4];
    pub type Input = HbmTensor<f32, Chip, m![K]>;
    pub type Weight = HbmTensor<f32, Chip, m![O, K]>;
    pub type Bias = HbmTensor<f32, Chip, m![O]>;
    pub type Output = HbmTensor<f32, Chip, m![O]>;
    pub type InputDm = DmTensor<f32, Chip, Cl, Sl, m![K]>;
    pub type WeightDm = DmTensor<f32, Chip, Cl, Sl, m![O % 8, K]>;
    pub type OutputDm = DmTensor<f32, Chip, Cl, Sl, m![O % 8]>;
    type Xb = DmTensor<bf16, Chip, Cl, Sl, m![K]>;
    type Wb = DmTensor<bf16, Chip, Cl, Sl, m![O % 8, K]>;
    fn xhi(device: &mut Device, input: &InputDm) -> Xb {
        device.main
            .begin(input.view())
            .fetch::<m![K / 8], m![K % 8]>()
            .collect::<m![K / 8], m![K % 8]>()
            .cast::<bf16, m![K%8 #16]>()
            .commit_trim::<m![K % 8]>()
            .commit()
    }
    fn whi(device: &mut Device, weights: &WeightDm) -> Wb {
        device.main
            .begin(weights.view())
            .fetch::<m![O % 8, K / 8], m![K % 8]>()
            .collect::<m![O % 8, K / 8], m![K % 8]>()
            .cast::<bf16, m![K%8 #16]>()
            .commit_trim::<m![K % 8]>()
            .commit()
    }
    fn ce(device: &mut Device, input: &Xb, weights: &Wb) -> OutputDm {
        let wt: TrfTensor<bf16, Chip, Cl, Sl, m![O % 8], m![K]> = device
            .sub
            .begin(weights.view())
            .fetch::<m![O % 8, K / 16], m![K % 16]>()
            .collect::<m![O % 8, K / 16], m![K % 16]>()
            .to_trf();
        device.main
            .begin(input.view())
            .fetch::<m![K / 16], m![K % 16]>()
            .collect::<m![K / 16], m![K % 16]>()
            .contract_outer::<m![K / 32], m![K % 32], _, _, _>(&wt)
            .contract_packet::<m![1]>()
            .contract_time::<m![1]>()
            .contract_lane::<m![1], m![O % 8]>(LaneMode::Interleaved)
            .commit_trim::<m![O % 8]>()
            .commit()
    }
    fn epilogue(device: &mut Device, input: &OutputDm, bias: &OutputDm, floor: &OutputDm) -> OutputDm {
        let bias: VrfTensor<f32, Chip, Cl, Sl, m![O % 8]> = device
            .sub
            .begin(bias.view())
            .fetch::<m![1], m![O % 8]>()
            .collect::<m![1], m![O % 8]>()
            .to_vrf();
        let floor: VrfTensor<f32, Chip, Cl, Sl, m![O % 8]> = device
            .sub
            .begin(floor.view())
            .fetch::<m![1], m![O % 8]>()
            .collect::<m![1], m![O % 8]>()
            .to_vrf();
        device.main
            .begin(input.view())
            .fetch::<m![1], m![O % 8]>()
            .collect::<m![1], m![O % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias)
            .vector_clip(ClipBinaryOpF32::Max, &floor)
            .vector_final()
            .commit_trim::<m![O % 8]>()
            .commit()
    }
    /// `f32(bf16(x))` of an eight-value row, the row duplicated to fill a BF16 flit.
    pub fn round_dm(device: &mut Device, input: &OutputDm) -> OutputDm {
        let rounded: DmTensor<bf16, Chip, Cl, Sl, m![P, O % 8]> = device
            .main
            .begin(input.view())
            .fetch::<m![P], m![O % 8]>()
            .collect::<m![P], m![O % 8]>()
            .cast::<bf16, m![O%8 #16]>()
            .commit_trim::<m![O % 8]>()
            .commit();
        let widened: DmTensor<f32, Chip, Cl, Sl, m![P, O % 8]> = device
            .main
            .begin(rounded.view())
            .fetch::<m![1], m![P, O % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![P], m![O % 8]>()
            .commit_trim::<m![O % 8]>()
            .commit();
        let mut out: OutputDm = DmTensor::new();
        widened.view()
            .tile::<m![P], 1, m![1 #2,O%8]>(0)
            .to_dm_view(&mut device.tdma, out.view_mut());
        out
    }
    /// `b` holds BF16-rounded biases, as CPU autocast rounds them.
    pub fn forward_dm(
        device: &mut Device,
        input: &InputDm,
        weights: &WeightDm,
        bias: &OutputDm,
        floor: &OutputDm,
    ) -> OutputDm {
        let input_bf16 = xhi(device, input);
        let weights_bf16 = whi(device, weights);
        let product = ce(device, &input_bf16, &weights_bf16);
        let activated = epilogue(device, &product, bias, floor);
        round_dm(device, &activated)
    }
    #[device(chip = 1)]
    pub fn forward(device: &mut Device, input: &Input, weights: &Weight, bias: &Bias, floor: &Bias) -> Output {
        let input = input.to_dm(&mut device.tdma);
        let weights = weights.to_dm(&mut device.tdma);
        let bias = bias.to_dm(&mut device.tdma);
        let floor = floor.to_dm(&mut device.tdma);
        forward_dm(device, &input, &weights, &bias, &floor).to_hbm(&mut device.tdma)
    }
}

/// The masked mean of the pair state over the pairs a mask keeps, `Σ_r z_r m_r / (Σ_r m_r + 1e-7)` per channel (FP32).
pub mod pool {
    use super::*;
    pub use crate::preparation::Pairs as R;
    axes![C = 128, P = 2];
    pub type Chip = m![1];
    pub type Cl = m![1 #2];
    pub type Sl = m![C/8,1 #16];
    type WorkCl = m![R / 32 % 2];
    type WorkSl = m![C / 8, R / 2 % 16];
    axes![L = 128];
    pub type State = HbmTensor<f32, Chip, m![R, C]>;
    pub type Mask = HbmTensor<f32, Chip, m![R]>;
    pub type Output = HbmTensor<f32, Chip, m![C]>;
    pub type OutputDm = DmTensor<f32, Chip, Cl, Sl, m![C % 8]>;
    type WorkDm = DmTensor<f32, Chip, WorkCl, WorkSl, m![C % 8]>;
    fn add(device: &mut Device, lhs: &WorkDm, rhs: &WorkDm) -> WorkDm {
        device.main
            .begin_interleaved::<P, _, _, _, _, _>(lhs.view(), rhs.view())
            .fetch::<m![P], m![C % 8]>()
            .collect::<m![P], m![C % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<P, m![1]>()
            .vector_clip_zip(ClipBinaryOpF32::Add)
            .vector_final()
            .commit_trim::<m![C % 8]>()
            .commit()
    }
    pub fn forward_dm(device: &mut Device, state: &State, mask: &Mask) -> OutputDm {
        let mut sum: WorkDm = DmTensor::new();
        sum.view_mut().memset(0f32, &mut device.sub);
        let mut count: WorkDm = DmTensor::new();
        count.view_mut().memset(0f32, &mut device.sub);
        let mut zeros: WorkDm = DmTensor::new();
        zeros.view_mut().memset(0f32, &mut device.sub);
        #[unroll]
        for tile in 0..16 {
            let state_tile: DmTensor<f32, Chip, WorkCl, WorkSl, m![R % 4096 / 64, R % 2, C % 8]> = state
                .view()
                .tile::<m![R / 4096], 1, m![1 #16,R%4096,C]>(tile)
                .to_dm(&mut device.tdma);
            let state_tile = unsafe { state_tile.reshape::<Chip, WorkCl, WorkSl, m![L, C % 8]>() };
            let mask_tile: DmTensor<f32, Chip, WorkCl, WorkSl, m![R % 4096 / 64, R % 2]> = mask
                .view()
                .tile::<m![R / 4096], 1, m![1 #16,R%4096]>(tile)
                .to_dm(&mut device.tdma);
            let mask_tile = unsafe { mask_tile.reshape::<Chip, WorkCl, WorkSl, m![L]>() };
            let mv: VrfTensor<f32, Chip, WorkCl, WorkSl, m![L,1 #8]> = device
                .sub
                .begin(mask_tile.view())
                .fetch::<m![L], m![1 #8]>()
                .collect::<m![L], m![1 #8]>()
                .to_vrf();
            let tile_sum: WorkDm = device
                .main
                .begin(state_tile.view())
                .fetch::<m![L], m![C % 8]>()
                .collect::<m![L], m![C % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![L, C % 8 / 4], m![C % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &mv)
                .vector_intra_slice_reduce::<L, m![C % 8 / 4], m![C % 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_concat::<m![1], m![C % 8]>()
                .vector_final()
                .commit_trim::<m![C % 8]>()
                .commit();
            let nv: VrfTensor<f32, Chip, WorkCl, WorkSl, m![1 #8]> = device
                .sub
                .begin(mask_tile.view())
                .fetch::<m![L / 8], m![L % 8]>()
                .collect::<m![L / 8], m![L % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![L / 4], m![L % 4]>()
                .vector_intra_slice_reduce::<L, m![1], m![1 #4]>(IntraSliceReduceOpF32::Add)
                .vector_widen_pad::<m![1 #8]>()
                .vector_final()
                .to_vrf();
            let tile_count: WorkDm = device
                .main
                .begin(zeros.view())
                .fetch::<m![1], m![C % 8]>()
                .collect::<m![1], m![C % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![C % 8 / 4], m![C % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &nv)
                .vector_widen_concat::<m![1], m![C % 8]>()
                .vector_final()
                .commit_trim::<m![C % 8]>()
                .commit();
            sum = add(device, &sum, &tile_sum);
            count = add(device, &count, &tile_count);
        }
        let sum: DmTensor<f32, Chip, WorkCl, Sl, m![C % 8]> = device
            .main
            .begin(sum.view())
            .fetch::<m![1], m![C % 8]>()
            .collect::<m![1], m![C % 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<Sl, m![1]>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![C % 8]>()
            .commit();
        let count: DmTensor<f32, Chip, WorkCl, Sl, m![C % 8]> = device
            .main
            .begin(count.view())
            .fetch::<m![1], m![C % 8]>()
            .collect::<m![1], m![C % 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<Sl, m![1]>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![C % 8]>()
            .commit();
        let other_sum: DmTensor<f32, Chip, WorkCl, Sl, m![C % 8]> =
            sum.cluster_swap().to_dm(&mut device.tdma);
        let other_count: DmTensor<f32, Chip, WorkCl, Sl, m![C % 8]> =
            count.cluster_swap().to_dm(&mut device.tdma);
        // Both clusters hold the complete reduction; relabel only the redundant spatial row bit.
        let local_sum: OutputDm = unsafe { sum.reshape() };
        let remote_sum: OutputDm = unsafe { other_sum.reshape() };
        let local_count: OutputDm = unsafe { count.reshape() };
        let remote_count: OutputDm = unsafe { other_count.reshape() };
        let sum: OutputDm = device
            .main
            .begin_interleaved::<P, _, _, _, _, _>(local_sum.view(), remote_sum.view())
            .fetch::<m![P], m![C % 8]>()
            .collect::<m![P], m![C % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<P, m![1]>()
            .vector_clip_zip(ClipBinaryOpF32::Add)
            .vector_final()
            .commit_trim::<m![C % 8]>()
            .commit();
        let count: OutputDm = device
            .main
            .begin_interleaved::<P, _, _, _, _, _>(local_count.view(), remote_count.view())
            .fetch::<m![P], m![C % 8]>()
            .collect::<m![P], m![C % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<P, m![1]>()
            .vector_clip_zip(ClipBinaryOpF32::Add)
            .vector_final()
            .commit_trim::<m![C % 8]>()
            .commit();
        let den: VrfTensor<f32, Chip, Cl, Sl, m![C % 8]> = device
            .sub
            .begin(count.view())
            .fetch::<m![1], m![C % 8]>()
            .collect::<m![1], m![C % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, 1e-7f32)
            .vector_final()
            .to_vrf();
        device.main
            .begin(sum.view())
            .fetch::<m![1], m![C % 8]>()
            .collect::<m![1], m![C % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![C % 8 / 4], m![C % 4]>()
            .vector_fp_div(&den)
            .vector_widen_concat::<m![1], m![C % 8]>()
            .vector_final()
            .commit_trim::<m![C % 8]>()
            .commit()
    }
    #[device(chip = 1)]
    pub fn forward(device: &mut Device, state: &State, mask: &Mask) -> Output {
        forward_dm(device, state, mask).to_hbm(&mut device.tdma)
    }
}

/// The 128 pooled channels zero-padded to the 512-wide row of the MLP.
pub mod pad {
    use super::*;
    use super::{dense as l, pool as p};
    use l::{Chip, K};
    type Cl = m![1 #2];
    type Sl = m![1 #256];
    use p::C;
    #[device(chip = 1)]
    pub fn forward(device: &mut Device, input: &p::Output) -> l::Input {
        let input: DmTensor<f32, Chip, Cl, Sl, m![C]> = input.to_dm(&mut device.tdma);
        let input = unsafe { input.reshape::<Chip, Cl, Sl, m![K % 128]>() };
        let mut padded: DmTensor<f32, Chip, Cl, Sl, m![K]> = DmTensor::new();
        padded.view_mut().memset(0f32, &mut device.sub);
        input.view().to_dm_view(
            &mut device.tdma,
            padded.view_mut().tile::<m![K / 128], 1, m![1 #{!}4,K%128]>(0),
        );
        padded.to_hbm(&mut device.tdma)
    }
}

/// The two heads' ensemble, all in FP32 as upstream runs it with autocast off: `p_k = σ(l_k)`, `p = (p₁ + p₂) / 2` and
/// `v = ((v₁ + v₂) / 2) · coefficient + mw_term + bias`. Scalars sit in element 0 of 512-wide rows.
pub mod ensemble {
    use super::dense::{Chip, Cl, O, Output, OutputDm, Sl};
    use super::*;
    axes![P = 2];
    pub type Factors = HbmTensor<f32, Chip, m![O]>;
    fn sigmoid(device: &mut Device, input: &OutputDm) -> OutputDm {
        device.main
            .begin(input.view())
            .fetch::<m![1], m![O % 8]>()
            .collect::<m![1], m![O % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![O % 8 / 4], m![O % 4]>()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_widen_concat::<m![1], m![O % 8]>()
            .vector_final()
            .commit_trim::<m![O % 8]>()
            .commit()
    }
    fn add(device: &mut Device, lhs: &OutputDm, rhs: &OutputDm) -> OutputDm {
        device.main
            .begin_interleaved::<P, _, _, _, _, _>(lhs.view(), rhs.view())
            .fetch::<m![P], m![O % 8]>()
            .collect::<m![P], m![O % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<P, m![1]>()
            .vector_clip_zip(ClipBinaryOpF32::Add)
            .vector_final()
            .commit_trim::<m![O % 8]>()
            .commit()
    }
    fn half(device: &mut Device, input: &OutputDm) -> OutputDm {
        device.main
            .begin(input.view())
            .fetch::<m![1], m![O % 8]>()
            .collect::<m![1], m![O % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![O % 8 / 4], m![O % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.5f32)
            .vector_widen_concat::<m![1], m![O % 8]>()
            .vector_final()
            .commit_trim::<m![O % 8]>()
            .commit()
    }
    fn scale(device: &mut Device, input: &OutputDm, factor: &OutputDm) -> OutputDm {
        let factor: VrfTensor<f32, Chip, Cl, Sl, m![O % 8]> = device
            .sub
            .begin(factor.view())
            .fetch::<m![1], m![O % 8]>()
            .collect::<m![1], m![O % 8]>()
            .to_vrf();
        device.main
            .begin(input.view())
            .fetch::<m![1], m![O % 8]>()
            .collect::<m![1], m![O % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![O % 8 / 4], m![O % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &factor)
            .vector_widen_concat::<m![1], m![O % 8]>()
            .vector_final()
            .commit_trim::<m![O % 8]>()
            .commit()
    }
    #[device(chip = 1)]
    pub fn forward(
        device: &mut Device,
        v1: &Output,
        l1: &Output,
        v2: &Output,
        l2: &Output,
        model_coef: &Factors,
        mw_term: &Factors,
        bias: &Factors,
    ) -> (Output, Output, Output, Output) {
        let value_1: OutputDm = v1.to_dm(&mut device.tdma);
        let value_2: OutputDm = v2.to_dm(&mut device.tdma);
        let logit_1: OutputDm = l1.to_dm(&mut device.tdma);
        let logit_2: OutputDm = l2.to_dm(&mut device.tdma);
        let p1 = sigmoid(device, &logit_1);
        let p2 = sigmoid(device, &logit_2);
        let value = add(device, &value_1, &value_2);
        let value = half(device, &value);
        let prob = add(device, &p1, &p2);
        let prob = half(device, &prob);
        let mc: OutputDm = model_coef.to_dm(&mut device.tdma);
        let mw: OutputDm = mw_term.to_dm(&mut device.tdma);
        let bi: OutputDm = bias.to_dm(&mut device.tdma);
        let value = scale(device, &value, &mc);
        let value = add(device, &value, &mw);
        let value = add(device, &value, &bi);
        (
            value.to_hbm(&mut device.tdma),
            prob.to_hbm(&mut device.tdma),
            p1.to_hbm(&mut device.tdma),
            p2.to_hbm(&mut device.tdma),
        )
    }
}
