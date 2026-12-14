//! 512 tokens of at most 128 MSA rows: fused like the deep shapes with the per-pair outer product; above 384
//! logical tokens the projections walk their contraction in chunks.
use crate::averaging::{AveragingFront, FrontLayout};
use crate::transition::{FusedTransition, TransitionLayout};
use fb_prim::nn::ops::switch::{Broadcast1, InterTranspose};
use crate::source::CopyInto;
use fb_prim::nn::layout::Place;
use fb_prim::nn::rows::{
    AsRows, InTiles, OneTile, ProjectionLayout, RowLayout, RowProjection, Rowwise, Selected,
};
use fb_prim::nn::Module;
use fb_prim::nn::ops::{
    AddBiasedUpdate, AddHalves, AverageLayout, Cast, Divided, LayerNorm, Linear, MaskedOperands,
    OuterProduct, PairWeightedAverage, OneSum, PieceSums, RoundedPartials,
    ScaledFirstReciprocalPass, Direct,
};
use furiosa_opt_std::prelude::*;
pub mod linear_64_to_64 {
    use super::*;
    axes![R = 65536, K = 64, O = 64, B = 16384];
    type Cl = m![R % 16384 / 8192];
    type Sl = m![R % 16384 / 32 % 256];
    impl ProjectionLayout for R {
        type Walk = Selected<InTiles<m![16384]>>;
    }
    impl<Features: AxisName> RowLayout<Features, Selected<InTiles<m![16384]>>> for R {
        type Place = Place<Cl, Sl, m![R % 16384 % 32]>;
    }
    #[device(chip = 1)]
    pub fn forward(
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, m![R, K]>,
        weights: &HbmTensor<bf16, Chip, m![O, K]>,
    ) -> HbmTensor<bf16, Chip, m![R, O]> {
        RowProjection::<R, K, _>::stage(device, weights).forward(device, input)
    }
}
pub mod linear_64_to_256 {
    use super::*;
    axes![R = 65536, K = 64, O = 256, B = 16384];
}
pub mod linear_256_to_64 {
    use super::*;
    axes![R = 65536, K = 256, O = 64, B = 16384, G = 2];
    type Cl = m![R % 16384 / 8192];
    type Sl = m![R % 16384 / 32 % 256];
    impl ProjectionLayout for R {
        type Walk = Selected<InTiles<m![16384]>>;
    }
    impl<Features: AxisName> RowLayout<Features, Selected<InTiles<m![16384]>>> for R {
        type Place = Place<Cl, Sl, m![R % 16384 % 32]>;
    }
    impl<Features: AxisName> RowLayout<Features, InTiles<m![16384]>> for R {
        type Place = Place<Cl, Sl, m![R % 16384 % 32]>;
    }
    #[device(chip = 1)]
    pub fn forward(
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, m![R, K]>,
        weights: &HbmTensor<bf16, Chip, m![O, K]>,
    ) -> HbmTensor<bf16, Chip, m![R, O]> {
        RowProjection::<R, K, _>::stage(device, weights).forward(device, input)
    }

    #[device(chip = 1)]
    pub fn forward_chunked(
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, m![R, K]>,
        weights: &HbmTensor<bf16, Chip, m![O, K]>,
    ) -> HbmTensor<bf16, Chip, m![R, O]> {
        let linear = Linear::<_, RoundedPartials<m![32], m![32]>>::new(
            weights.to_dm::<Cl, Sl, m![O, K]>(&mut device.tdma),
        );
        Rowwise::<_, R, K, InTiles<m![16384]>>::of(linear).forward(device, input)
    }
}
pub mod linear_64_to_128 {
    use super::*;
    axes![R = 65536, K = 64, O = 128, B = 16384];
    type Cl = m![R % 16384 / 8192];
    type Sl = m![R % 16384 / 32 % 256];
    impl ProjectionLayout for R {
        type Walk = Selected<InTiles<m![16384]>>;
    }
    impl<Features: AxisName> RowLayout<Features, Selected<InTiles<m![16384]>>> for R {
        type Place = Place<Cl, Sl, m![R % 16384 % 32]>;
    }
    #[device(chip = 1)]
    pub fn forward(
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, m![R, K]>,
        weights: &HbmTensor<bf16, Chip, m![O, K]>,
    ) -> HbmTensor<bf16, Chip, m![R, O]> {
        RowProjection::<R, K, _>::stage(device, weights).forward(device, input)
    }
}
pub mod linear_128_to_128 {
    use super::*;
    axes![R = 262144, K = 128, O = 128, B = 16384];
    type Cl = m![R % 16384 / 8192];
    type Sl = m![R % 16384 / 32 % 256];
    impl ProjectionLayout for R {
        type Walk = Selected<InTiles<m![16384]>>;
    }
    impl<Features: AxisName> RowLayout<Features, Selected<InTiles<m![16384]>>> for R {
        type Place = Place<Cl, Sl, m![R % 16384 % 32]>;
    }
    #[device(chip = 1)]
    pub fn forward(
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, m![R, K]>,
        weights: &HbmTensor<bf16, Chip, m![O, K]>,
    ) -> HbmTensor<bf16, Chip, m![R, O]> {
        RowProjection::<R, K, _>::stage(device, weights).forward(device, input)
    }
}
pub mod linear_1024_to_128 {
    use super::*;
    axes![R = 262144, K = 1024, O = 128, B = 16384, G = 2];
    type Cl = m![R % 16384 / 8192];
    type Sl = m![R % 16384 / 32 % 256];
    impl ProjectionLayout for R {
        type Walk = Selected<InTiles<m![16384]>>;
    }
    impl<Features: AxisName> RowLayout<Features, Selected<InTiles<m![16384]>>> for R {
        type Place = Place<Cl, Sl, m![R % 16384 % 32]>;
    }
    impl<Features: AxisName> RowLayout<Features, InTiles<m![16384]>> for R {
        type Place = Place<Cl, Sl, m![R % 16384 % 32]>;
    }
    #[device(chip = 1)]
    pub fn forward(
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, m![R, K]>,
        weights: &HbmTensor<bf16, Chip, m![O, K]>,
        bias: &HbmTensor<bf16, Chip, m![O]>,
    ) -> HbmTensor<bf16, Chip, m![R, O]> {
        RowProjection::<R, K, _>::stage_with_bias(device, weights, bias).forward(device, input)
    }

    #[device(chip = 1)]
    pub fn forward_chunked(
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, m![R, K]>,
        weights: &HbmTensor<bf16, Chip, m![O, K]>,
    ) -> HbmTensor<bf16, Chip, m![R, O]> {
        let linear = Linear::<_, RoundedPartials<m![128], m![32]>>::new(
            weights.to_dm::<Cl, Sl, m![O, K]>(&mut device.tdma),
        );
        Rowwise::<_, R, K, InTiles<m![16384]>>::of(linear).forward(device, input)
    }
}
pub mod linear_384_to_64 {
    use super::*;
    axes![R = 512, K = 384, O = 64, B = 512];
    type Cl = m![R % 512 / 256];
    type Sl = m![R%512/2%128,1 #2];
    impl ProjectionLayout for R {
        type Walk = Selected<OneTile<m![512]>>;
    }
    impl<Features: AxisName> RowLayout<Features, Selected<OneTile<m![512]>>> for R {
        type Place = Place<Cl, Sl, m![R % 512 % 2]>;
    }
    #[device(chip = 1)]
    pub fn forward(
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, m![R, K]>,
        weights: &HbmTensor<bf16, Chip, m![O, K]>,
    ) -> HbmTensor<bf16, Chip, m![R, O]> {
        RowProjection::<R, K, _>::stage(device, weights).forward(device, input)
    }
}

axes![
    M = 128,
    N = 512,
    I = 512,
    J = 512,
    R = 65536,
    PR = 262144,
    PO = 512,
    C = 64,
    Z = 128,
    H = 8,
    D = 32,
    O = 256,
    U = 1024,
    HC = 64,
    HD = 64,
    G = 2,
    F = 384
];
use fb_prim::nn::Chip;
type Cl = m![I / 256];
type Sl = m![I % 256];
pub type SequenceState = HbmTensor<f32, Chip, m![M, N, C]>;
pub type PairState = HbmTensor<f32, Chip, m![I, J, Z]>;
pub type PairUpdate = HbmTensor<bf16, Chip, m![I, J, Z]>;
pub type SequenceValues = HbmTensor<bf16, Chip, m![M, N, C]>;
impl<Features: AxisName> RowLayout<Features, InTiles<m![16384]>> for R {
    type Place = Place<m![R % 16384 / 8192], m![R / 32 % 256], m![R % 32]>;
}
impl<Features: AxisName> RowLayout<Features, InTiles<m![16384]>> for PR {
    type Place = Place<m![PR % 16384 / 8192], m![PR / 32 % 256], m![PR % 32]>;
}
#[device(chip = 1)]
pub fn norm_sequences(
    device: &mut Device,
    input: &HbmTensor<f32, Chip, m![M, N, C]>,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
) -> HbmTensor<bf16, Chip, m![M, N, C]> {
    let rows = Rowwise::<_, R, C, InTiles<m![16384]>>::of(LayerNorm::<_, Divided>::new(Direct {
        weight: gamma,
        bias: beta,
    }));
    unsafe { rows.forward(device, AsRows::new(input)).reshape() }
}
#[device(chip = 1)]
pub fn norm_pairs(
    device: &mut Device,
    input: &HbmTensor<f32, Chip, m![I, J, Z]>,
    gamma: &HbmTensor<f32, Chip, m![Z]>,
    beta: &HbmTensor<f32, Chip, m![Z]>,
) -> HbmTensor<bf16, Chip, m![I, J, Z]> {
    let rows = Rowwise::<_, PR, Z, InTiles<m![16384]>>::of(
        LayerNorm::<_, ScaledFirstReciprocalPass>::new(Direct {
            weight: gamma,
            bias: beta,
        }),
    );
    unsafe { rows.forward(device, AsRows::new(input)).reshape() }
}

#[device(chip = 1)]
pub fn cast_features(device: &mut Device, input: &HbmTensor<f32, Chip, m![M, N, C]>) -> SequenceValues {
    let rows = Rowwise::<_, R, C, InTiles<m![16384]>>::of(Cast);
    unsafe { rows.forward(device, AsRows::new(input)).reshape() }
}
#[device(chip = 1)]
pub fn cast_single(
    device: &mut Device,
    input: HbmTensorView<'_, f32, Chip, m![N, F]>,
) -> HbmTensor<bf16, Chip, m![N, F]> {
    crate::msa::CastSingle::<m![N / 256], m![N % 256]>::new().forward(device, input)
}
#[device(chip = 1)]
pub fn initialize_sequences(
    device: &mut Device,
    msa: &SequenceValues,
    single: &HbmTensor<bf16, Chip, m![N, C]>,
) -> SequenceState {
    crate::msa::Initialize::<m![N / 256], m![N % 256]>::new().forward(device, (msa, single))
}
#[device(chip = 1)]
pub fn add_to_sequences(
    device: &mut Device,
    base: &HbmTensor<f32, Chip, m![M, N, C]>,
    update: &HbmTensor<bf16, Chip, m![M, N, C]>,
) -> HbmTensor<f32, Chip, m![M, N, C]> {
    let rows = Rowwise::<_, R, C, InTiles<m![16384]>>::of(AddHalves);
    unsafe {
        rows.forward(device, (AsRows::new(base), AsRows::new(update)))
            .reshape()
    }
}
#[device(chip = 1)]
pub fn add_to_pairs(
    device: &mut Device,
    base: &HbmTensor<f32, Chip, m![I, J, Z]>,
    update: &HbmTensor<bf16, Chip, m![I, J, Z]>,
) -> HbmTensor<f32, Chip, m![I, J, Z]> {
    let rows = Rowwise::<_, PR, Z, InTiles<m![16384]>>::of(AddHalves);
    unsafe {
        rows.forward(device, (AsRows::new(base), AsRows::new(update)))
            .reshape()
    }
}
/// `z + (outer_product_mean + bias)` in FP32, the bias added after the chunked projection.
#[device(chip = 1)]
pub fn add_outer_product(
    device: &mut Device,
    base: &PairState,
    update: &HbmTensor<bf16, Chip, m![I, J, Z]>,
    bias: &HbmTensor<f32, Chip, m![Z]>,
) -> PairState {
    let rows = Rowwise::<_, PR, Z, InTiles<m![16384]>>::of(AddBiasedUpdate::new(bias));
    unsafe {
        rows.forward(device, (AsRows::new(base), AsRows::new(update)))
            .reshape()
    }
}

#[device(chip = 1)]
pub fn pair_softmax(
    device: &mut Device,
    bias: &HbmTensor<bf16, Chip, m![I, J, Z]>,
    mask: &HbmTensor<f32, Chip, m![I, J]>,
) -> HbmTensor<bf16, Chip, m![H, I, J]> {
    crate::msa::PairSoftmax::<m![I / 256], m![I % 256], H>::new().forward(device, (bias, mask))
}
pub struct Averaging;
impl AverageLayout for Averaging {
    type Cluster = m![I / 256];
    type ClusterQueries = m![I % 256];
    type Tile = m![I / 32 % 8];
    type Tiles = m![8];
    type TileQueries = m![I % 32];
}
#[device(chip = 1)]
pub fn pair_weighted_average(
    device: &mut Device,
    weights: &HbmTensor<bf16, Chip, m![H, I, J]>,
    values: &HbmTensor<bf16, Chip, m![M, J, H, D]>,
    gate: &HbmTensor<bf16, Chip, m![M, I, H, D]>,
) -> HbmTensor<bf16, Chip, m![M, I, H, D]> {
    PairWeightedAverage::<Averaging>::new().forward(device, (weights, values, gate))
}

#[device(chip = 1)]
pub fn left_operands(
    device: &mut Device,
    projected: &HbmTensor<bf16, Chip, m![M, I, Z]>,
    mask: &HbmTensor<f32, Chip, m![M,I,1 #8]>,
) -> HbmTensor<bf16, Chip, m![I, HC, M]> {
    MaskedOperands::<Cl, Sl, HC>::new().forward(device, (projected, mask, 0))
}
#[device(chip = 1)]
pub fn right_operands(
    device: &mut Device,
    projected: &HbmTensor<bf16, Chip, m![M, I, Z]>,
    mask: &HbmTensor<f32, Chip, m![M,I,1 #8]>,
) -> HbmTensor<bf16, Chip, m![I, HC, M]> {
    MaskedOperands::<Cl, Sl, HC>::new().forward(device, (projected, mask, 1))
}
#[device(chip = 1)]
pub fn outer_product(
    device: &mut Device,
    lhs: &HbmTensor<bf16, Chip, m![I, HC, M]>,
    rhs: &HbmTensor<bf16, Chip, m![I, HC, M]>,
) -> HbmTensor<bf16, Chip, m![I, J, U]> {
    OuterProduct::<Cl, Sl, J, HD, U>::new().forward(device, (lhs, rhs))
}

mod resident_rows {
    use furiosa_opt_std::prelude::*;
    axes![M = 256, N = 256, I = 256, C = 64, O = 256];
}
use resident_rows::{C as RR_C, I as RR_I, M as RR_M, N as RR_N, O as RR_O};
pub struct AveragingFrontPlace;
impl FrontLayout for AveragingFrontPlace {
    type Cluster = m![RR_I / 128];
    type Slice = m![RR_I % 128, RR_M / 64 % 2];
    type Rows = m![RR_M % 64];
    type Tile = m![128];
    type Staging = CopyInto;
}
#[device(chip = 1)]
pub fn averaging_front(
    device: &mut Device,
    input: &HbmTensor<f32, m![1], m![M, N, C]>,
    gamma: &HbmTensor<f32, m![1], m![C]>,
    beta: &HbmTensor<f32, m![1], m![C]>,
    wv: HbmTensorView<'_, bf16, m![1], m![O, C]>,
    wg: HbmTensorView<'_, bf16, m![1], m![O, C]>,
) -> (
    HbmTensor<bf16, m![1], m![M, I, O]>,
    HbmTensor<bf16, m![1], m![M, I, O]>,
) {
    // SAFETY: the state and the weights under the names of the 256-token rows, in the same order.
    let (state, gamma, beta, wv, wg) = unsafe {
        (
            input
                .view()
                .reshape::<Chip, m![RR_M, RR_N, RR_C]>()
                .reshape::<Chip, m![RR_M, RR_I, RR_C]>(),
            gamma.view().reshape::<Chip, m![RR_C]>(),
            beta.view().reshape::<Chip, m![RR_C]>(),
            wv.reshape::<Chip, m![RR_O, RR_C]>(),
            wg.reshape::<Chip, m![RR_O, RR_C]>(),
        )
    };
    let (values, gates) =
        AveragingFront::<AveragingFrontPlace>::new().forward(device, (state, gamma, beta, wv, wg));
    unsafe { (values.reshape(), gates.reshape()) }
}
/// `Sum` is how the down projection sums: in one piece, or in rounded pieces of 32 hidden units above 384 tokens.
pub struct TransitionPlace<Sum>(core::marker::PhantomData<Sum>);
impl<Sum> TransitionLayout for TransitionPlace<Sum> {
    type Cluster = m![RR_I / 128];
    type Input = m![RR_I % 128, RR_M / 32 % 2];
    type InputRows = m![RR_M % 32];
    type Stripe = m![RR_M / 32 % 2];
    type Hidden = m![RR_I % 128, RR_O / 128];
    type Units = m![RR_O % 128];
    type UnitHalf = m![RR_O / 128];
    type Down = m![RR_I % 128, RR_C / 32];
    type Channels = m![RR_C % 32];
    type ChannelHalf = m![RR_C / 32];
    type Output = m![RR_I % 128, 2];
    type Rows = m![RR_M % 64];
    type Tile = m![64];
    type Gather = Broadcast1<2, 1>;
    type Exchange = InterTranspose<2, 1, 4>;
    type Staging = CopyInto;
    type DownSum = Sum;
}
#[device(chip = 1)]
pub fn fused_transition(
    device: &mut Device,
    input: &HbmTensor<f32, m![1], m![M, N, C]>,
    gamma: &HbmTensor<f32, m![1], m![C]>,
    beta: &HbmTensor<f32, m![1], m![C]>,
    w1: HbmTensorView<'_, bf16, m![1], m![O, C]>,
    w2: HbmTensorView<'_, bf16, m![1], m![O, C]>,
    w3: HbmTensorView<'_, bf16, m![1], m![C, O]>,
) -> HbmTensor<f32, m![1], m![M, N, C]> {
    // SAFETY: the state and the weights under the names of the 256-token rows, in the same order.
    let (state, gamma, beta, w1, w2, w3) = unsafe {
        (
            input
                .view()
                .reshape::<Chip, m![RR_M, RR_N, RR_C]>()
                .reshape::<Chip, m![RR_M, RR_I, RR_C]>(),
            gamma.view().reshape::<Chip, m![RR_C]>(),
            beta.view().reshape::<Chip, m![RR_C]>(),
            w1.reshape::<Chip, m![RR_O, RR_C]>(),
            w2.reshape::<Chip, m![RR_O, RR_C]>(),
            w3.reshape::<Chip, m![RR_C, RR_O]>(),
        )
    };
    let output = FusedTransition::<TransitionPlace<OneSum>>::new()
        .forward(device, (state, gamma, beta, (w1, w2, w3)));
    unsafe { output.reshape::<Chip, m![RR_M, RR_N, RR_C]>().reshape() }
}
/// [`fused_transition`] with its projections in chunks of the contraction, above 384 logical tokens.
#[device(chip = 1)]
pub fn fused_transition_in_chunks(
    device: &mut Device,
    input: &HbmTensor<f32, m![1], m![M, N, C]>,
    gamma: &HbmTensor<f32, m![1], m![C]>,
    beta: &HbmTensor<f32, m![1], m![C]>,
    w1: HbmTensorView<'_, bf16, m![1], m![O, C]>,
    w2: HbmTensorView<'_, bf16, m![1], m![O, C]>,
    w3: HbmTensorView<'_, bf16, m![1], m![C, O]>,
) -> HbmTensor<f32, m![1], m![M, N, C]> {
    // SAFETY: the state and the weights under the names of the 256-token rows, in the same order.
    let (state, gamma, beta, w1, w2, w3) = unsafe {
        (
            input
                .view()
                .reshape::<Chip, m![RR_M, RR_N, RR_C]>()
                .reshape::<Chip, m![RR_M, RR_I, RR_C]>(),
            gamma.view().reshape::<Chip, m![RR_C]>(),
            beta.view().reshape::<Chip, m![RR_C]>(),
            w1.reshape::<Chip, m![RR_O, RR_C]>(),
            w2.reshape::<Chip, m![RR_O, RR_C]>(),
            w3.reshape::<Chip, m![RR_C, RR_O]>(),
        )
    };
    let output = FusedTransition::<TransitionPlace<PieceSums>>::new()
        .forward(device, (state, gamma, beta, (w1, w2, w3)));
    unsafe { output.reshape::<Chip, m![RR_M, RR_N, RR_C]>().reshape() }
}
