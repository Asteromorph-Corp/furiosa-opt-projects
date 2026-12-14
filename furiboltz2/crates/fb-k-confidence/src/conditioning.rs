//! The confidence module's input conditioning: the LayerNorms of its single and pair inputs, and the pair terms built
//! from the single state (`s_i` over partners, `s_j` over tokens, and `bf16(s_i · s_j)`).
use crate::layout::TokenLayout;
use fb_prim::shape::{tokens128, tokens256, tokens512};
use furiosa_opt_std::prelude::*;

axes![Channels = 128];

use fb_prim::nn::Chip;

type Statistic<Cluster, Slice, Local> = DmTensor<f32, Chip, Cluster, Slice, m![{ Local }, 1 # 8]>;

type StatisticRegisters<Cluster, Slice, Local> = VrfTensor<f32, Chip, Cluster, Slice, m![{ Local }, 1 # 8]>;

/// `(x − mean) · (1 / sqrt(var + 1e-5)) · γ + β` of each row, all in FP32: the standardized value is kept in DM before
/// the affine product, the order of upstream's LayerNorm under autocast.
fn layer_norm<Rows: AxisName, Features: AxisName, Cluster: M, Slice: M, Local: M>(
    device: &mut Device,
    input: &HbmTensor<f32, Chip, m![Rows, Features]>,
    weight: &HbmTensor<f32, Chip, m![Features]>,
    bias: &HbmTensor<f32, Chip, m![Features]>,
) -> HbmTensor<f32, Chip, m![Rows, Features]> {
    let x: DmTensor<f32, Chip, Cluster, Slice, m![{ Local }, Features]> = input.to_dm(&mut device.tdma);
    let mean: Statistic<Cluster, Slice, Local> = device
        .main
        .begin(x.view())
        .fetch::<m![{ Local }, Features / 8], m![Features % 8]>()
        .collect::<m![{ Local }, Features / 8], m![Features % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Local }, Features / 4], m![Features % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), const { 1.0f32 / Features::SIZE as f32 })
        .vector_intra_slice_reduce::<Features, m![{ Local }], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let mean = statistic_registers::<Cluster, Slice, Local>(device, &mean);
    let squares: Statistic<Cluster, Slice, Local> = device
        .main
        .begin(x.view())
        .fetch::<m![{ Local }, Features / 8], m![Features % 8]>()
        .collect::<m![{ Local }, Features / 8], m![Features % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Local }, Features / 4], m![Features % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &mean)
        .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul0), BinaryArgMode::Mode00, 0.0f32)
        .vector_intra_slice_reduce::<Features, m![{ Local }], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let reciprocal: Statistic<Cluster, Slice, Local> = device
        .main
        .begin(squares.view())
        .fetch::<m![{ Local }], m![1 # 8]>()
        .collect::<m![{ Local }], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), const { 1.0f32 / Features::SIZE as f32 })
        .vector_fp_binary(FpBinaryOp::AddF, 1e-5f32)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let reciprocal = statistic_registers::<Cluster, Slice, Local>(device, &reciprocal);
    let weight: DmTensor<f32, Chip, Cluster, Slice, m![Features]> = weight.to_dm(&mut device.tdma);
    let bias: DmTensor<f32, Chip, Cluster, Slice, m![Features]> = bias.to_dm(&mut device.tdma);
    let weight = feature_registers::<Cluster, Slice, Features>(device, &weight);
    let bias = feature_registers::<Cluster, Slice, Features>(device, &bias);
    let standardized: DmTensor<f32, Chip, Cluster, Slice, m![{ Local }, Features]> = device
        .main
        .begin(x.view())
        .fetch::<m![{ Local }, Features / 8], m![Features % 8]>()
        .collect::<m![{ Local }, Features / 8], m![Features % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Local }, Features / 4], m![Features % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &mean)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &reciprocal)
        .vector_widen_concat::<m![{ Local }, Features / 8], m![Features % 8]>()
        .vector_final()
        .commit_trim::<m![Features % 8]>()
        .commit();
    let normalized: DmTensor<f32, Chip, Cluster, Slice, m![{ Local }, Features]> = device
        .main
        .begin(standardized.view())
        .fetch::<m![{ Local }, Features / 8], m![Features % 8]>()
        .collect::<m![{ Local }, Features / 8], m![Features % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Local }, Features / 4], m![Features % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &weight)
        .vector_widen_concat::<m![{ Local }, Features / 8], m![Features % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, &bias)
        .vector_final()
        .commit_trim::<m![Features % 8]>()
        .commit();
    normalized.to_hbm(&mut device.tdma)
}

fn statistic_registers<Cluster: M, Slice: M, Local: M>(
    device: &mut Device,
    statistic: &Statistic<Cluster, Slice, Local>,
) -> StatisticRegisters<Cluster, Slice, Local> {
    device
        .sub
        .begin(statistic.view())
        .fetch::<m![{ Local }], m![1 # 8]>()
        .collect::<m![{ Local }], m![1 # 8]>()
        .to_vrf()
}

fn feature_registers<Cluster: M, Slice: M, Features: AxisName>(
    device: &mut Device,
    vector: &DmTensor<f32, Chip, Cluster, Slice, m![Features]>,
) -> VrfTensor<f32, Chip, Cluster, Slice, m![Features]> {
    device
        .sub
        .begin(vector.view())
        .fetch::<m![Features / 8], m![Features % 8]>()
        .collect::<m![Features / 8], m![Features % 8]>()
        .to_vrf()
}

type Single<T, D, Element> = DmTensor<D, Chip, <T as TokenLayout>::Cluster, <T as TokenLayout>::TokenSlice, Element>;

type PartnerQuads<P> = m![P / 4];

/// `f32(bf16(f32(a_i) · f32(b_j)))` of every token pair and channel: one BF16 rounding of the FP32 product, as
/// upstream.
fn outer_product<T: TokenLayout<Partners = P>, P: AxisName>(
    device: &mut Device,
    left: &HbmTensor<bf16, Chip, m![T, Channels]>,
    right: &HbmTensor<bf16, Chip, m![P, Channels]>,
) -> HbmTensor<f32, Chip, m![T, P, Channels]> {
    let left: Single<T, bf16, m![Channels]> = left.to_dm(&mut device.tdma);
    let right: Single<T, bf16, m![P, Channels]> = right.to_dm(&mut device.tdma);
    let mut product: Single<T, f32, m![P, Channels]> = DmTensor::new();
    for quad in 0..P::SIZE / 4 {
        let partners: VrfTensor<f32, Chip, T::Cluster, T::TokenSlice, m![P % 4, Channels]> = device
            .sub
            .begin(right.view().tile::<PartnerQuads<P>, 1, m![1 # ({ PartnerQuads<P> }), P % 4, Channels]>(quad))
            .fetch::<m![P % 4, Channels / 16], m![Channels % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![P % 4, Channels / 8], m![Channels % 8]>()
            .to_vrf();
        let rounded: Single<T, bf16, m![P % 4, Channels]> = device
            .main
            .begin(left.view())
            .fetch::<m![P % 4, Channels / 16], m![Channels % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![P % 4, Channels / 8], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![P % 4, Channels / 4], m![Channels % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &partners)
            .vector_widen_concat::<m![P % 4, Channels / 8], m![Channels % 8]>()
            .vector_final()
            .cast::<bf16, m![Channels % 8 # 16]>()
            .commit_trim::<m![Channels % 8]>()
            .commit();
        device
            .main
            .begin(rounded.view())
            .fetch::<m![P % 4, Channels / 16], m![Channels % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![P % 4, Channels / 8], m![Channels % 8]>()
            .commit_trim::<m![Channels % 8]>()
            .commit_view(
                product
                    .view_mut()
                    .tile::<PartnerQuads<P>, 1, m![1 #{!} ({ PartnerQuads<P> }), P % 4, Channels]>(quad),
            );
    }
    product.to_hbm(&mut device.tdma)
}

fn broadcast_rows<T: TokenLayout<Partners = P>, P: AxisName>(
    device: &mut Device,
    rows: &HbmTensor<bf16, Chip, m![T, Channels]>,
) -> HbmTensor<bf16, Chip, m![T, P, Channels]> {
    let row: Single<T, bf16, m![Channels]> = rows.to_dm(&mut device.tdma);
    let repeated: Single<T, bf16, m![P, Channels]> = device
        .sub
        .begin(row.view())
        .fetch::<m![P, Channels / 16], m![Channels % 16]>()
        .collect::<m![P, Channels / 16], m![Channels % 16]>()
        .commit_trim::<m![Channels % 16]>()
        .commit();
    repeated.to_hbm(&mut device.tdma)
}

fn broadcast_columns<T: TokenLayout<Partners = P>, P: AxisName>(
    device: &mut Device,
    columns: &HbmTensor<bf16, Chip, m![P, Channels]>,
) -> HbmTensor<bf16, Chip, m![T, P, Channels]> {
    let columns: Single<T, bf16, m![P, Channels]> = columns.to_dm(&mut device.tdma);
    columns.to_hbm(&mut device.tdma)
}

macro_rules! entries {
    () => {
        #[device(chip = 1)]
        pub fn outer_product(
            device: &mut Device,
            left: &HbmTensor<bf16, Chip, m![Tokens, Channels]>,
            right: &HbmTensor<bf16, Chip, m![Partners, Channels]>,
        ) -> HbmTensor<f32, Chip, m![Tokens, Partners, Channels]> {
            super::outer_product::<Tokens, Partners>(device, left, right)
        }

        #[device(chip = 1)]
        pub fn broadcast_rows(
            device: &mut Device,
            rows: &HbmTensor<bf16, Chip, m![Tokens, Channels]>,
        ) -> HbmTensor<bf16, Chip, m![Tokens, Partners, Channels]> {
            super::broadcast_rows::<Tokens, Partners>(device, rows)
        }

        #[device(chip = 1)]
        pub fn broadcast_columns(
            device: &mut Device,
            columns: &HbmTensor<bf16, Chip, m![Partners, Channels]>,
        ) -> HbmTensor<bf16, Chip, m![Tokens, Partners, Channels]> {
            super::broadcast_columns::<Tokens, Partners>(device, columns)
        }
    };
}

pub mod n128 {
    use super::*;
    use fb_k_trunk::kernel::ops_trunk::norm_s::{C as SingleChannels, Rows as SingleRows};
    use fb_k_trunk::kernel::ops_trunk::norm_z::{C as PairChannels, Rows as PairRows};
    pub use tokens128::{Partners, Tokens};
    entries!();

    pub type SingleInput = HbmTensor<f32, Chip, m![SingleRows, SingleChannels]>;

    pub type PairInput = HbmTensor<f32, Chip, m![PairRows, PairChannels]>;

    #[device(chip = 1)]
    pub fn normalize_single(
        device: &mut Device,
        input: &SingleInput,
        weight: &HbmTensor<f32, Chip, m![SingleChannels]>,
        bias: &HbmTensor<f32, Chip, m![SingleChannels]>,
    ) -> SingleInput {
        super::layer_norm::<
            SingleRows,
            SingleChannels,
            m![SingleRows / 64 % 2],
            m![SingleRows % 64, 1 # 4],
            m![SingleRows / 128],
        >(device, input, weight, bias)
    }

    #[device(chip = 1)]
    pub fn normalize_pair(
        device: &mut Device,
        input: &PairInput,
        weight: &HbmTensor<f32, Chip, m![PairChannels]>,
        bias: &HbmTensor<f32, Chip, m![PairChannels]>,
    ) -> PairInput {
        super::layer_norm::<
            PairRows,
            PairChannels,
            m![PairRows / 256 % 2],
            m![PairRows % 256, 1 # 1],
            m![PairRows / 512],
        >(device, input, weight, bias)
    }
}

pub mod n256 {
    use super::*;
    pub use tokens256::{Partners, Tokens};
    entries!();
}

pub mod n512 {
    use super::*;
    pub use tokens512::{Partners, Tokens};
    entries!();
}
