//! 256 tokens of up to 8192 MSA rows: as 128 tokens of 8192 rows, the outer product fused with its projection.
use crate::averaging::{AveragingFront, FrontLayout};
use crate::outer_product::{OperandFront, OperandFrontLayout, Relayout};
use crate::source::{CopyEverywhere, Relabeled};
use fb_prim::nn::layout::Place;
use fb_prim::nn::rows::{
    AsRows, InTiles, ProjectionLayout, RowLayout, RowProjection, Rowwise, Selected,
};
use fb_prim::nn::Module;
use fb_prim::nn::ops::switch::{Broadcast1, InterTranspose};
use crate::transition::{FusedTransition, TransitionLayout};
use fb_prim::nn::ops::{AddHalves, AverageLayout, Cast, InBlocksResident, OneSum, PairWeightedAverage};
use furiosa_opt_std::prelude::*;
pub mod linear_64_to_64 {
    use super::*;
    axes![R = 2097152, K = 64, O = 64, B = 16384];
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
        d: &mut Device,
        x: &HbmTensor<bf16, Chip, m![R, K]>,
        w: &HbmTensor<bf16, Chip, m![O, K]>,
    ) -> HbmTensor<bf16, Chip, m![R, O]> {
        RowProjection::<R, K, _>::stage(d, w).forward(d, x)
    }
}
pub mod linear_64_to_256 {
    use super::*;
    axes![R = 2097152, K = 64, O = 256, B = 16384];
}
pub mod linear_256_to_64 {
    use super::*;
    axes![R = 2097152, K = 256, O = 64, B = 16384];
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
        d: &mut Device,
        x: &HbmTensor<bf16, Chip, m![R, K]>,
        w: &HbmTensor<bf16, Chip, m![O, K]>,
    ) -> HbmTensor<bf16, Chip, m![R, O]> {
        RowProjection::<R, K, _>::stage(d, w).forward(d, x)
    }
}
pub mod linear_64_to_128 {
    use super::*;
    axes![R = 2097152, K = 64, O = 128, B = 16384];
}
pub mod linear_1024_to_128 {
    use super::*;
    axes![R = 65536, K = 1024, O = 128, B = 16384];
}

/// The outer-product mean fused with its projection, over every MSA row in one kernel.
pub mod outer_product_mean {
    use fb_prim::nn::Module;
    use fb_prim::nn::ops::FusedOuterProductMean;
    use furiosa_opt_std::prelude::*;
    axes![
        I = 256,
        J = 256,
        M = 8192,
        HC = 64,
        HD = 64,
        U = 1024,
        Z = 128
    ];
    use fb_prim::nn::Chip;
    #[device(chip = 1)]
    pub fn forward(
        d: &mut Device,
        a: &HbmTensor<bf16, Chip, m![I, HC, M]>,
        b: &HbmTensor<bf16, Chip, m![J, HD, M]>,
        weight: &HbmTensor<bf16, Chip, m![Z, U]>,
        bias: &HbmTensor<bf16, Chip, m![Z]>,
    ) -> HbmTensor<bf16, Chip, m![I, J, Z]> {
        FusedOuterProductMean::<m![J / 64 % 2], m![J / 8 % 8, I / 4 % 32]>::new()
            .forward(d, (a, b, weight, bias))
    }
}

axes![
    M = 8192,
    N = 256,
    I = 256,
    J = 256,
    R = 2097152,
    PR = 65536,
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
pub type SequenceState = HbmTensor<f32, Chip, m![M, N, C]>;
pub type PairState = HbmTensor<f32, Chip, m![I, J, Z]>;
pub type PairUpdate = HbmTensor<bf16, Chip, m![I, J, Z]>;
pub type SequenceValues = HbmTensor<bf16, Chip, m![M, N, C]>;

impl<Features: AxisName> RowLayout<Features, InTiles<m![16384]>> for R {
    type Place = Place<m![R % 16384 / 8192], m![R / 32 % 256], m![R % 32]>;
}
#[device(chip = 1)]
pub fn cast_features(d: &mut Device, x: &HbmTensor<f32, Chip, m![M, N, C]>) -> SequenceValues {
    let rows = Rowwise::<_, R, C, InTiles<m![16384]>>::of(Cast);
    unsafe { rows.forward(d, AsRows::new(x)).reshape() }
}
#[device(chip = 1)]
pub fn initialize_sequences(
    d: &mut Device,
    a: &SequenceValues,
    s: &HbmTensor<bf16, Chip, m![N, C]>,
) -> SequenceState {
    crate::msa::Initialize::<m![N / 128], m![N%128,1 #2]>::new().forward(d, (a, s))
}
#[device(chip = 1)]
pub fn add_to_sequences(
    d: &mut Device,
    base: &HbmTensor<f32, Chip, m![M, N, C]>,
    update: &HbmTensor<bf16, Chip, m![M, N, C]>,
) -> HbmTensor<f32, Chip, m![M, N, C]> {
    let rows = Rowwise::<_, R, C, InTiles<m![16384]>>::of(AddHalves);
    unsafe {
        rows.forward(d, (AsRows::new(base), AsRows::new(update)))
            .reshape()
    }
}

pub struct Averaging;
impl AverageLayout for Averaging {
    type Cluster = m![I / 128];
    type ClusterQueries = m![I % 128];
    type Tile = m![I / 32 % 4];
    type Tiles = m![4];
    type TileQueries = m![I % 32];
}
#[device(chip = 1)]
pub fn pair_weighted_average(
    d: &mut Device,
    w: &HbmTensor<bf16, Chip, m![H, I, J]>,
    v: &HbmTensor<bf16, Chip, m![M, J, H, D]>,
    gate: &HbmTensor<bf16, Chip, m![M, I, H, D]>,
) -> HbmTensor<bf16, Chip, m![M, I, H, D]> {
    PairWeightedAverage::<Averaging, InBlocksResident>::new().forward(d, (w, v, gate))
}

pub struct OperandFrontPlace;
impl FrontLayout for OperandFrontPlace {
    type Cluster = m![I / 128];
    type Slice = m![I % 128, M / 64 % 2];
    type Rows = m![M % 64];
    type Tile = m![128];
    type Staging = CopyEverywhere;
}
impl OperandFrontLayout for OperandFrontPlace {
    type Operands = m![I % 128, 1 # 2];
    type Stripe = m![M / 64 % 2];
    type Gather = Broadcast1<2, 1>;
}
#[device(chip = 1)]
pub fn operand_front(
    d: &mut Device,
    input: &HbmTensor<f32, Chip, m![M, N, C]>,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
    w: HbmTensorView<'_, bf16, Chip, m![Z, C]>,
    mask: &HbmTensor<f32, Chip, m![M,I,1 #8]>,
) -> (
    HbmTensor<bf16, Chip, m![M / 128, I, HC, M % 128]>,
    HbmTensor<bf16, Chip, m![M / 128, I, HC, M % 128]>,
) {
    OperandFront::<OperandFrontPlace, HC>::new()
        .forward(d, (Relabeled::new(input), gamma, beta, w, mask))
}

#[device(chip = 1)]
pub fn relayout_operands(
    d: &mut Device,
    src: &HbmTensor<bf16, Chip, m![M / 128, I, HC, M % 128]>,
) -> HbmTensor<bf16, Chip, m![I, HC, M]> {
    Relayout::<m![I % 8 / 4], m![I % 4, HC], m![8]>::new().forward(d, src)
}

pub struct AveragingFrontPlace;
impl FrontLayout for AveragingFrontPlace {
    type Cluster = m![I / 128];
    type Slice = m![I % 128, M / 64 % 2];
    type Rows = m![M % 64];
    type Tile = m![128];
    type Staging = CopyEverywhere;
}
#[device(chip = 1)]
pub fn averaging_front(
    d: &mut Device,
    input: &HbmTensor<f32, Chip, m![M, N, C]>,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
    wv: HbmTensorView<'_, bf16, Chip, m![O, C]>,
    wg: HbmTensorView<'_, bf16, Chip, m![O, C]>,
) -> (
    HbmTensor<bf16, Chip, m![M, I, O]>,
    HbmTensor<bf16, Chip, m![M, I, O]>,
) {
    AveragingFront::<AveragingFrontPlace>::new()
        .forward(d, (Relabeled::new(input), gamma, beta, wv, wg))
}

pub struct TransitionPlace;
impl TransitionLayout for TransitionPlace {
    type Cluster = m![I / 128];
    type Input = m![I % 128, M / 32 % 2];
    type InputRows = m![M % 32];
    type Stripe = m![M / 32 % 2];
    type Hidden = m![I % 128, O / 128];
    type Units = m![O % 128];
    type UnitHalf = m![O / 128];
    type Down = m![I % 128, C / 32];
    type Channels = m![C % 32];
    type ChannelHalf = m![C / 32];
    type Output = m![I % 128, 2];
    type Rows = m![M % 64];
    type Tile = m![64];
    type Gather = Broadcast1<2, 1>;
    type Exchange = InterTranspose<2, 1, 4>;
    type Staging = CopyEverywhere;
    type DownSum = OneSum;
}
#[device(chip = 1)]
pub fn fused_transition(
    d: &mut Device,
    input: &HbmTensor<f32, Chip, m![M, N, C]>,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
    w1: HbmTensorView<'_, bf16, Chip, m![O, C]>,
    w2: HbmTensorView<'_, bf16, Chip, m![O, C]>,
    w3: HbmTensorView<'_, bf16, Chip, m![C, O]>,
) -> HbmTensor<f32, Chip, m![M, N, C]> {
    let output = FusedTransition::<TransitionPlace>::new().forward(
        d,
        (
            Relabeled::<_, _, I, _>::new(input),
            gamma,
            beta,
            (w1, w2, w3),
        ),
    );
    unsafe { output.reshape() }
}
