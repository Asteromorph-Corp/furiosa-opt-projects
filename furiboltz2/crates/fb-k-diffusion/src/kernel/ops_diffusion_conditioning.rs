//! Boltz-2's `PairwiseConditioning` (`boltz/model/modules/encodersv2.py`) and the token transformer's 24 pair-bias
//! heads (`DiffusionConditioning.token_trans_proj_z`), computed once per prediction. Under CPU autocast the LayerNorm,
//! the Linear and the conditioned pair round to BF16 and the residual adds stay FP32; each bias head is
//! `bf16(Linear(LayerNorm(z)))`.
use crate::kernel::ops_diffusion_step_layout::{Ach, Chip};
use fb_prim::nn::Module;
use fb_prim::nn::ops::{DividedFirst, LayerNorm, Linear, OutputChunks, RoundedAtCommit, Separate};
use furiosa_opt_std::prelude::*;

axes![Layer = 24, Pack = 2, Src = 128, In = 256];

pub trait PairTiles<Key: AxisName>: AxisName {
    type Cluster: M;
    type Rows: M;
}

type Slice<Tok, Key> = m![Tok % 32, Key / 4 % 8];

type Tile<Tok, Key, D, Element> = DmTensor<
    D,
    Chip,
    <Tok as PairTiles<Key>>::Cluster,
    Slice<Tok, Key>,
    m![{ <Tok as PairTiles<Key>>::Rows }, { Element }],
>;

type Whole<Tok, Key, D, Element> =
    DmTensor<D, Chip, <Tok as PairTiles<Key>>::Cluster, Slice<Tok, Key>, Element>;

type KeyBlock<Key> = m![Key / 32];

type ReadBlock<Tok, Key, Channels> = m![Tok, 1 # ({ KeyBlock<Key> }), Key % 32, Channels];

type WriteBlock<Tok, Key, Channels> = m![Tok, 1 #{!} ({ KeyBlock<Key> }), Key % 32, Channels];

fn widen<Tok: PairTiles<Key>, Key: AxisName, Channels: AxisName>(
    device: &mut Device,
    x: &Tile<Tok, Key, bf16, m![Channels]>,
) -> Tile<Tok, Key, f32, m![Channels]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![{ Tok::Rows }, Channels / 16], m![Channels % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Tok::Rows }, Channels / 8], m![Channels % 8]>()
        .commit_trim::<m![Channels % 8]>()
        .commit()
}

fn round<Tok: PairTiles<Key>, Key: AxisName>(
    device: &mut Device,
    x: &Tile<Tok, Key, f32, m![Ach]>,
) -> Tile<Tok, Key, bf16, m![Ach]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![{ Tok::Rows }, Ach / 8], m![Ach % 8]>()
        .collect::<m![{ Tok::Rows }, Ach / 8], m![Ach % 8]>()
        .cast::<bf16, m![Ach % 8 # 16]>()
        .commit_trim::<m![Ach % 8]>()
        .commit()
}

fn initial_projection<Tok: PairTiles<Key>, Key: AxisName>(
    device: &mut Device,
    pairs: DmTensor<f32, Chip, Tok::Cluster, Slice<Tok, Key>, m![{ Tok::Rows }, Pack, Src]>,
    norm: &LayerNorm<Separate<Tok::Cluster, Slice<Tok, Key>, In>, DividedFirst>,
    linear: &Linear<Whole<Tok, Key, bf16, m![Ach, In]>, OutputChunks<m![32]>>,
) -> Tile<Tok, Key, f32, m![Ach]> {
    // SAFETY: the two halves of `Pack` are the 256 input features in order.
    let pairs: Tile<Tok, Key, f32, m![In]> = unsafe { pairs.reshape() };
    let normalized = norm.forward(device, &pairs);
    let projected = linear.forward(device, &normalized);
    widen::<Tok, Key, Ach>(device, &projected)
}

fn initial_weights<Tok: PairTiles<Key>, Key: AxisName>(
    device: &mut Device,
    norm: &HbmTensor<f32, Chip, m![Pack, In]>,
    weight: &HbmTensor<bf16, Chip, m![Ach, In]>,
) -> (
    LayerNorm<Separate<Tok::Cluster, Slice<Tok, Key>, In>, DividedFirst>,
    Linear<Whole<Tok, Key, bf16, m![Ach, In]>, OutputChunks<m![32]>>,
) {
    let gamma = norm.view().tile::<m![Pack], 1, m![1 # 2, In]>(0).to_dm(&mut device.tdma);
    let beta = norm.view().tile::<m![Pack], 1, m![1 # 2, In]>(1).to_dm(&mut device.tdma);
    let weight = weight.to_dm(&mut device.tdma);
    (LayerNorm::new(Separate::new(gamma, beta)), Linear::new(weight))
}

fn initialize<Tok: PairTiles<Key>, Key: AxisName>(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, m![Tok, Key, Src]>,
    relative: &HbmTensor<f32, Chip, m![Tok, Key, Src]>,
    norm: &HbmTensor<f32, Chip, m![Pack, In]>,
    weight: &HbmTensor<bf16, Chip, m![Ach, In]>,
) -> HbmTensor<f32, Chip, m![Tok, Key, Ach]> {
    let (norm, linear) = initial_weights::<Tok, Key>(device, norm, weight);
    let mut output = HbmTensor::new();
    for block in 0..Key::SIZE / 32 {
        let mut pairs: DmTensor<f32, Chip, Tok::Cluster, Slice<Tok, Key>, m![{ Tok::Rows }, Pack, Src]> =
            DmTensor::new();
        z.view().tile::<KeyBlock<Key>, 1, ReadBlock<Tok, Key, Src>>(block).to_dm_view(
            &mut device.tdma,
            pairs.view_mut().tile::<m![Pack], 1, m![{ Tok::Rows }, 1 #{!} 2, Src]>(0),
        );
        relative.view().tile::<KeyBlock<Key>, 1, ReadBlock<Tok, Key, Src>>(block).to_dm_view(
            &mut device.tdma,
            pairs.view_mut().tile::<m![Pack], 1, m![{ Tok::Rows }, 1 #{!} 2, Src]>(1),
        );
        let projected = initial_projection::<Tok, Key>(device, pairs, &norm, &linear);
        projected.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<KeyBlock<Key>, 1, WriteBlock<Tok, Key, Ach>>(block),
        );
    }
    output
}

fn initialize_bf16_relative<Tok: PairTiles<Key>, Key: AxisName>(
    device: &mut Device,
    z: HbmTensorView<'_, f32, Chip, m![Tok, Key, Src]>,
    relative: HbmTensorView<'_, bf16, Chip, m![Tok, Key, Src]>,
    norm: &HbmTensor<f32, Chip, m![Pack, In]>,
    weight: &HbmTensor<bf16, Chip, m![Ach, In]>,
) -> HbmTensor<f32, Chip, m![Tok, Key, Ach]> {
    let (norm, linear) = initial_weights::<Tok, Key>(device, norm, weight);
    let mut output = HbmTensor::new();
    for block in 0..Key::SIZE / 32 {
        let mut pairs: DmTensor<f32, Chip, Tok::Cluster, Slice<Tok, Key>, m![{ Tok::Rows }, Pack, Src]> =
            DmTensor::new();
        z.tile::<KeyBlock<Key>, 1, ReadBlock<Tok, Key, Src>>(block).to_dm_view(
            &mut device.tdma,
            pairs.view_mut().tile::<m![Pack], 1, m![{ Tok::Rows }, 1 #{!} 2, Src]>(0),
        );
        let position: Tile<Tok, Key, bf16, m![Src]> = relative
            .tile::<KeyBlock<Key>, 1, ReadBlock<Tok, Key, Src>>(block)
            .to_dm(&mut device.tdma);
        let position = widen::<Tok, Key, Src>(device, &position);
        position.view().to_dm_view(
            &mut device.tdma,
            pairs.view_mut().tile::<m![Pack], 1, m![{ Tok::Rows }, 1 #{!} 2, Src]>(1),
        );
        let projected = initial_projection::<Tok, Key>(device, pairs, &norm, &linear);
        projected.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<KeyBlock<Key>, 1, WriteBlock<Tok, Key, Ach>>(block),
        );
    }
    output
}

fn round_to_bf16<Tok: PairTiles<Key>, Key: AxisName>(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, m![Tok, Key, Ach]>,
) -> HbmTensor<bf16, Chip, m![Tok, Key, Ach]> {
    let mut output = HbmTensor::new();
    for block in 0..Key::SIZE / 32 {
        let x: Tile<Tok, Key, f32, m![Ach]> = z
            .view()
            .tile::<KeyBlock<Key>, 1, ReadBlock<Tok, Key, Ach>>(block)
            .to_dm(&mut device.tdma);
        let y = round::<Tok, Key>(device, &x);
        y.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<KeyBlock<Key>, 1, WriteBlock<Tok, Key, Ach>>(block),
        );
    }
    output
}

/// `f32(bf16(z))`: the BF16 rounding of a residual stream under autocast, kept in FP32 for the next add.
fn round_widen<Tok: PairTiles<Key>, Key: AxisName>(
    device: &mut Device,
    z: &HbmTensor<f32, Chip, m![Tok, Key, Ach]>,
) -> HbmTensor<f32, Chip, m![Tok, Key, Ach]> {
    let mut output = HbmTensor::new();
    for block in 0..Key::SIZE / 32 {
        let x: Tile<Tok, Key, f32, m![Ach]> = z
            .view()
            .tile::<KeyBlock<Key>, 1, ReadBlock<Tok, Key, Ach>>(block)
            .to_dm(&mut device.tdma);
        let y = round::<Tok, Key>(device, &x);
        let y = widen::<Tok, Key, Ach>(device, &y);
        y.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<KeyBlock<Key>, 1, WriteBlock<Tok, Key, Ach>>(block),
        );
    }
    output
}

/// The 24 layers' pair-bias heads `bf16(Linear(LayerNorm(z)))`, packed in the order the attention tile reads them.
fn token_bias<Tok: PairTiles<Key>, Key: AxisName, Head: AxisName>(
    device: &mut Device,
    z: &HbmTensor<bf16, Chip, m![Tok, Key, Ach]>,
    norms: &HbmTensor<f32, Chip, m![Layer, Pack, Ach]>,
    weights: &HbmTensor<bf16, Chip, m![Layer, Head, Ach]>,
) -> HbmTensor<bf16, Chip, m![Layer, Head, Tok % 32, Tok / 32, Key]> {
    let mut bias: DmTensor<bf16, Chip, m![Head / 8], m![Head % 8, Tok % 32], m![Layer, Tok / 32, Key]> =
        DmTensor::new();
    for layer in 0..Layer::SIZE {
        let norm: Whole<Tok, Key, f32, m![Pack, Ach]> = norms
            .view()
            .tile::<m![Layer], 1, m![1 # 24, Pack, Ach]>(layer)
            .to_dm(&mut device.tdma);
        let weight: Whole<Tok, Key, bf16, m![Head, Ach]> = weights
            .view()
            .tile::<m![Layer], 1, m![1 # 24, Head, Ach]>(layer)
            .to_dm(&mut device.tdma);
        let norm = LayerNorm::<_, DividedFirst>::new(&norm);
        let heads = Linear::<_, RoundedAtCommit>::in_registers(device, weight.view());
        for block in 0..Key::SIZE / 32 {
            let x: Tile<Tok, Key, bf16, m![Ach]> = z
                .view()
                .tile::<KeyBlock<Key>, 1, ReadBlock<Tok, Key, Ach>>(block)
                .to_dm(&mut device.tdma);
            let x = widen::<Tok, Key, Ach>(device, &x);
            let x = norm.forward(device, &x);
            let y = heads.forward(device, &x);
            let y = to_attention_tile::<Tok, Key, Head>(device, &y);
            y.view().to_dm_view(
                &mut device.tdma,
                bias.view_mut()
                    .tile::<m![Layer], 1, m![1 #{!} 24, Tok / 32, Key]>(layer)
                    .tile::<KeyBlock<Key>, 1, m![1 #{!} 24, Tok / 32, 1 #{!} ({ KeyBlock<Key> }), Key % 32]>(block),
            );
        }
    }
    bias.to_hbm(&mut device.tdma)
}

/// One block of bias heads moved to the attention tile's slices; the inter-slice move needs 8-byte strides, so the
/// BF16 values widen to FP32 and repeat twice, and a transpose drops the repeat.
fn to_attention_tile<Tok: PairTiles<Key>, Key: AxisName, Head: AxisName>(
    device: &mut Device,
    heads: &Tile<Tok, Key, bf16, m![Head]>,
) -> DmTensor<bf16, Chip, m![Head / 8], m![Head % 8, Tok % 32], m![Tok / 32, Key % 32]> {
    let spread: Tile<Tok, Key, f32, m![Head, 1 # 4]> = device
        .main
        .begin(heads.view())
        .fetch::<m![{ Tok::Rows }, Head / 4], m![Head % 4, 1 # 4]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Tok::Rows }, Head / 2], m![Head % 2, 1 # 4]>()
        .commit_trim::<m![Head % 2, 1 # 4]>()
        .commit();
    let spread: DmTensor<f32, Chip, m![Head / 8], m![Head % 8, Tok % 32], m![Tok / 32, Key % 32, 1 # 4]> =
        spread.to_dm(&mut device.tdma);
    let dense: DmTensor<f32, Chip, m![Head / 8], m![Head % 8, Tok % 32], m![Tok / 32, Key % 32]> = device
        .main
        .begin(spread.view())
        .fetch::<m![Tok / 32, Key % 32 / 2, Key % 2], m![1 # 4]>()
        .collect::<m![Tok / 32, Key % 32 / 2, Key % 2], m![1 # 8]>()
        .transpose::<m![Tok / 32, Key % 32 / 2], m![Key % 2 # 8]>()
        .commit_trim::<m![Key % 2]>()
        .commit();
    device
        .main
        .begin(dense.view())
        .fetch::<m![Tok / 32, Key % 32 / 8], m![Key % 8]>()
        .collect::<m![Tok / 32, Key % 32 / 8], m![Key % 8]>()
        .cast::<bf16, m![Key % 8 # 16]>()
        .commit_trim::<m![Key % 8]>()
        .commit()
}

macro_rules! entries {
    () => {
        pub type PairState = HbmTensor<bf16, Chip, m![Tok, Key, Ach]>;
        pub type PairF32 = HbmTensor<f32, Chip, m![Tok, Key, Ach]>;
        pub type BiasPack = HbmTensor<bf16, Chip, m![Layer, Head, Tok % 32, Tok / 32, Key]>;
        pub type BiasNorm = HbmTensor<f32, Chip, m![Layer, Pack, Ach]>;
        pub type BiasWeight = HbmTensor<bf16, Chip, m![Layer, Head, Ach]>;

        #[device(chip = 1)]
        pub fn initialize_bf16_relative(
            device: &mut Device,
            z: HbmTensorView<'_, f32, Chip, m![Tok, Key, Src]>,
            relative: HbmTensorView<'_, bf16, Chip, m![Tok, Key, Src]>,
            norm: &HbmTensor<f32, Chip, m![Pack, In]>,
            weight: &HbmTensor<bf16, Chip, m![Ach, In]>,
        ) -> PairF32 {
            super::initialize_bf16_relative::<Tok, Key>(device, z, relative, norm, weight)
        }

        #[device(chip = 1)]
        pub fn round_to_bf16(device: &mut Device, z: &PairF32) -> PairState {
            super::round_to_bf16::<Tok, Key>(device, z)
        }

        #[device(chip = 1)]
        pub fn round_widen(device: &mut Device, z: &PairF32) -> PairF32 {
            super::round_widen::<Tok, Key>(device, z)
        }

        #[device(chip = 1)]
        pub fn token_bias(device: &mut Device, z: &PairState, norms: &BiasNorm, weights: &BiasWeight) -> BiasPack {
            super::token_bias::<Tok, Key, Head>(device, z, norms, weights)
        }
    };
}

pub mod n128 {
    use super::*;
    pub use super::{In, Layer, Pack as P, Src};
    pub use crate::kernel::ops_diffusion_step_layout::n128::{Ach, Chip, Head, Key, Tok};

    impl PairTiles<Key> for Tok {
        type Cluster = m![Tok / 64];
        type Rows = m![Tok / 32 % 2, Key % 4];
    }

    entries!();
}

pub mod n256 {
    use super::*;
    pub use super::{In, Layer, Pack as P, Src};
    pub use crate::kernel::ops_diffusion_step_layout::n256::{Ach, Chip, Head, Key, Tok};

    impl PairTiles<Key> for Tok {
        type Cluster = m![Tok / 128];
        type Rows = m![Tok / 32 % 4, Key % 4];
    }

    entries!();

    pub type Input = HbmTensor<f32, Chip, m![Tok, Key, Src]>;

    #[device(chip = 1)]
    pub fn initialize(
        device: &mut Device,
        z: &Input,
        relative: &Input,
        norm: &HbmTensor<f32, Chip, m![Pack, In]>,
        weight: &HbmTensor<bf16, Chip, m![Ach, In]>,
    ) -> PairF32 {
        super::initialize::<Tok, Key>(device, z, relative, norm, weight)
    }

    pub fn norm_pair(
        device: &mut Device,
        x: &DmTensor<f32, Chip, m![Tok / 128], m![Tok % 32, Key / 4 % 8], m![Tok / 32 % 4, Key % 4, Ach]>,
        norm: &DmTensor<f32, Chip, m![Tok / 128], m![Tok % 32, Key / 4 % 8], m![Pack, Ach]>,
    ) -> DmTensor<bf16, Chip, m![Tok / 128], m![Tok % 32, Key / 4 % 8], m![Tok / 32 % 4, Key % 4, Ach]> {
        type Cl = m![Tok / 128];
        type Sl = m![Tok % 32, Key / 4 % 8];
        type Stat = DmTensor<f32, Chip, Cl, Sl, m![Tok / 32 % 4, Key % 4, 1 # 8]>;
        let mean: Stat = device.main.begin(x.view())
            .fetch::<m![Tok / 32 % 4, Key % 4, Ach / 8], m![Ach % 8]>()
            .collect::<m![Tok / 32 % 4, Key % 4, Ach / 8], m![Ach % 8]>().vector_init().vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Tok / 32 % 4, Key % 4, Ach / 4], m![Ach % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), const { 1.0f32 / Ach::SIZE as f32 })
            .vector_intra_slice_reduce::<Ach, m![Tok / 32 % 4, Key % 4], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>().vector_final().commit_trim::<m![1 # 8]>().commit();
        let mean: VrfTensor<f32, Chip, Cl, Sl, m![Tok / 32 % 4, Key % 4, 1 # 8]> = device.sub.begin(mean.view())
            .fetch::<m![Tok / 32 % 4, Key % 4], m![1 # 8]>().collect::<m![Tok / 32 % 4, Key % 4], m![1 # 8]>().to_vrf();
        let squares: Stat = device.main.begin(x.view())
            .fetch::<m![Tok / 32 % 4, Key % 4, Ach / 8], m![Ach % 8]>()
            .collect::<m![Tok / 32 % 4, Key % 4, Ach / 8], m![Ach % 8]>().vector_init().vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Tok / 32 % 4, Key % 4, Ach / 4], m![Ach % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &mean)
            .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul0), BinaryArgMode::Mode00, 0.0f32)
            .vector_intra_slice_reduce::<Ach, m![Tok / 32 % 4, Key % 4], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>().vector_final().commit_trim::<m![1 # 8]>().commit();
        let deviation: Stat = device.main.begin(squares.view())
            .fetch::<m![Tok / 32 % 4, Key % 4], m![1 # 8]>().collect::<m![Tok / 32 % 4, Key % 4], m![1 # 8]>().vector_init()
            .vector_intra_slice_tag(TagMode::Zero).vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), const { 1.0f32 / Ach::SIZE as f32 })
            .vector_fp_binary(FpBinaryOp::AddF, 1e-5f32).vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_widen_pad::<m![1 # 8]>().vector_final().commit_trim::<m![1 # 8]>().commit();
        let deviation: VrfTensor<f32, Chip, Cl, Sl, m![Tok / 32 % 4, Key % 4, 1 # 8]> = device.sub.begin(deviation.view())
            .fetch::<m![Tok / 32 % 4, Key % 4], m![1 # 8]>().collect::<m![Tok / 32 % 4, Key % 4], m![1 # 8]>().to_vrf();
        let gamma: VrfTensor<f32, Chip, Cl, Sl, m![Ach]> = device.sub.begin(norm.view().tile::<m![Pack], 1, m![1 # 2, Ach]>(0))
            .fetch::<m![Ach / 8], m![Ach % 8]>().collect::<m![Ach / 8], m![Ach % 8]>().to_vrf();
        let beta: VrfTensor<f32, Chip, Cl, Sl, m![Ach]> = device.sub.begin(norm.view().tile::<m![Pack], 1, m![1 # 2, Ach]>(1))
            .fetch::<m![Ach / 8], m![Ach % 8]>().collect::<m![Ach / 8], m![Ach % 8]>().to_vrf();
        let standardized: DmTensor<f32, Chip, Cl, Sl, m![Tok / 32 % 4, Key % 4, Ach]> = device.main.begin(x.view())
            .fetch::<m![Tok / 32 % 4, Key % 4, Ach / 8], m![Ach % 8]>().collect::<m![Tok / 32 % 4, Key % 4, Ach / 8], m![Ach % 8]>()
            .vector_init().vector_intra_slice_tag(TagMode::Zero).vector_narrow_split::<m![Tok / 32 % 4, Key % 4, Ach / 4], m![Ach % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &mean).vector_fp_div(&deviation)
            .vector_widen_concat::<m![Tok / 32 % 4, Key % 4, Ach / 8], m![Ach % 8]>().vector_final().commit_trim::<m![Ach % 8]>().commit();
        device.main.begin(standardized.view())
            .fetch::<m![Tok / 32 % 4, Key % 4, Ach / 8], m![Ach % 8]>().collect::<m![Tok / 32 % 4, Key % 4, Ach / 8], m![Ach % 8]>()
            .vector_init().vector_intra_slice_tag(TagMode::Zero).vector_narrow_split::<m![Tok / 32 % 4, Key % 4, Ach / 4], m![Ach % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gamma)
            .vector_widen_concat::<m![Tok / 32 % 4, Key % 4, Ach / 8], m![Ach % 8]>().vector_clip(ClipBinaryOpF32::Add, &beta)
            .vector_final().cast::<bf16, m![Ach % 8 # 16]>().commit_trim::<m![Ach % 8]>().commit()
    }
}

pub mod n512 {
    use super::*;
    pub use super::{In, Layer, Pack as P, Src};
    pub use crate::kernel::ops_diffusion_step_layout::n512::{Ach, Chip, Head, Key, Tok};

    impl PairTiles<Key> for Tok {
        type Cluster = m![Tok / 256];
        type Rows = m![Tok / 32 % 8, Key % 4];
    }

    entries!();
}
