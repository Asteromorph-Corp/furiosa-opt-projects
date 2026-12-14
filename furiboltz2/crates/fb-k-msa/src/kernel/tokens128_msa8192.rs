//! 128 tokens of up to 8192 MSA rows: LayerNorm fused into the projections, the transition one kernel, the outer
//! product one contraction over the rows.
use crate::averaging::{AveragingFront, FrontLayout};
use crate::transition::{FusedTransition, TransitionLayout};
use crate::outer_product::{OperandFront, OperandFrontLayout, Relayout};
use crate::source::{CopyEverywhere, Relabeled};
use fb_prim::nn::layout::Place;
use fb_prim::nn::rows::{
    AsRows, InTiles, ProjectionLayout, RowLayout, RowProjection, Rowwise, Selected,
};
use fb_prim::nn::Module;
use fb_prim::nn::ops::switch::{Broadcast1, InterTranspose};
use fb_prim::nn::ops::{
    AddHalves, AverageLayout, Cast, InBlocks, OneSum, PairCounts, PairSums, PairWeightedAverage,
    ProjectedMean, RelabeledWeights, ResidentProducts,
};
use furiosa_opt_std::prelude::*;
pub mod linear_64_to_64 {
    use super::*;
    axes![R = 1048576, K = 64, O = 64, B = 16384];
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
    axes![R = 1048576, K = 64, O = 256, B = 16384];
}
pub mod linear_256_to_64 {
    use super::*;
    axes![R = 1048576, K = 256, O = 64, B = 16384];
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
pub mod linear_64_to_128 {
    use super::*;
    axes![R = 1048576, K = 64, O = 128, B = 16384];
}
pub mod linear_1024_to_128 {
    use super::*;
    axes![R = 16384, K = 1024, O = 128, B = 16384];
}

axes![
    M = 8192,
    N = 128,
    I = 128,
    J = 128,
    R = 1048576,
    PR = 16384,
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
pub fn cast_features(device: &mut Device, input: &HbmTensor<f32, Chip, m![M, N, C]>) -> SequenceValues {
    let rows = Rowwise::<_, R, C, InTiles<m![16384]>>::of(Cast);
    unsafe { rows.forward(device, AsRows::new(input)).reshape() }
}
#[device(chip = 1)]
pub fn initialize_sequences(
    device: &mut Device,
    msa: &SequenceValues,
    single: &HbmTensor<bf16, Chip, m![N, C]>,
) -> SequenceState {
    crate::msa::Initialize::<m![N / 64], m![N%64,1 #4]>::new().forward(device, (msa, single))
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

pub struct Averaging;
impl AverageLayout for Averaging {
    type Cluster = m![I / 64];
    type ClusterQueries = m![I % 64];
    type Tile = m![I / 32 % 2];
    type Tiles = m![2];
    type TileQueries = m![I % 32];
}
#[device(chip = 1)]
pub fn pair_weighted_average(
    device: &mut Device,
    weights: &HbmTensor<bf16, Chip, m![H, I, J]>,
    values: &HbmTensor<bf16, Chip, m![M, J, H, D]>,
    gate: &HbmTensor<bf16, Chip, m![M, I, H, D]>,
) -> HbmTensor<bf16, Chip, m![M, I, H, D]> {
    PairWeightedAverage::<Averaging, InBlocks>::new().forward(device, (weights, values, gate))
}

/// The resident FP32 sums of the outer product's pairs, which the host lends to `db_contract_into` and
/// `db_project_from_dm`.
pub type DbRaw = PairSums<m![J / 64], m![J / 8 % 8, I / 4], I, J, HC, HD>;
use self::linear_1024_to_128::{K as ProductInputs, O as ProductOutputs};
/// The outer products `Σ_m a_i ⊗ b_j` of one block of MSA rows, added to the resident sums.
#[device(chip = 1)]
pub fn contract_products(
    device: &mut Device,
    lhs: &HbmTensor<bf16, Chip, m![I, HC, M]>,
    rhs: &HbmTensor<bf16, Chip, m![I, HC, M]>,
    out: &mut DbRaw,
) {
    ResidentProducts::new().forward(device, (lhs, rhs, out))
}
#[device(chip = 1)]
pub fn project_products(
    device: &mut Device,
    raw: &DbRaw,
    counts: &HbmTensor<f32, Chip, m![I,J,1 #8]>,
    weight: &HbmTensor<bf16, Chip, m![ProductOutputs, ProductInputs]>,
    bias: &HbmTensor<bf16, Chip, m![ProductOutputs]>,
) -> PairUpdate {
    ProjectedMean::<Z, U>::new().forward(device, (raw, counts, RelabeledWeights::new(weight, bias)))
}
#[device(chip = 1)]
pub fn pair_counts(
    device: &mut Device,
    lhs: &HbmTensor<bf16, Chip, m![I, HC, M]>,
    rhs: &HbmTensor<bf16, Chip, m![I, HC, M]>,
) -> HbmTensor<f32, Chip, m![I,J,1 #8]> {
    PairCounts::<m![J / 64], m![I, J / 32 % 2], J, HD>::new().forward(device, (lhs, rhs))
}

pub struct OperandFrontPlace;
impl FrontLayout for OperandFrontPlace {
    type Cluster = m![I / 64];
    type Slice = m![I % 64, M / 32 % 4];
    type Rows = m![M % 32];
    type Tile = m![128];
    type Staging = CopyEverywhere;
}
impl OperandFrontLayout for OperandFrontPlace {
    type Operands = m![I % 64, 1 # 4];
    type Stripe = m![M / 32 % 4];
    type Gather = Broadcast1<4, 1>;
}
#[device(chip = 1)]
pub fn operand_front(
    device: &mut Device,
    input: &HbmTensor<f32, Chip, m![M, N, C]>,
    gamma: &HbmTensor<f32, Chip, m![C]>,
    beta: &HbmTensor<f32, Chip, m![C]>,
    weights: HbmTensorView<'_, bf16, Chip, m![Z, C]>,
    mask: &HbmTensor<f32, Chip, m![M,I,1 #8]>,
) -> (
    HbmTensor<bf16, Chip, m![M / 128, I, HC, M % 128]>,
    HbmTensor<bf16, Chip, m![M / 128, I, HC, M % 128]>,
) {
    OperandFront::<OperandFrontPlace, HC>::new()
        .forward(device, (Relabeled::new(input), gamma, beta, weights, mask))
}

#[device(chip = 1)]
pub fn relayout_operands(
    device: &mut Device,
    src: &HbmTensor<bf16, Chip, m![M / 128, I, HC, M % 128]>,
) -> HbmTensor<bf16, Chip, m![I, HC, M]> {
    Relayout::<m![I % 8 / 4], m![I % 4, HC], m![8]>::new().forward(device, src)
}

mod resident_rows {
    use furiosa_opt_std::prelude::*;
    axes![M = 4096, N = 256, I = 256, C = 64, O = 256];
}
use resident_rows::{C as RR_C, I as RR_I, M as RR_M, N as RR_N, O as RR_O};
pub struct AveragingFrontPlace;
impl FrontLayout for AveragingFrontPlace {
    type Cluster = m![RR_I / 128];
    type Slice = m![RR_I % 128, RR_M / 64 % 2];
    type Rows = m![RR_M % 64];
    type Tile = m![128];
    type Staging = CopyEverywhere;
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
pub struct TransitionPlace;
impl TransitionLayout for TransitionPlace {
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
    type Staging = CopyEverywhere;
    type DownSum = OneSum;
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
    let output =
        FusedTransition::<TransitionPlace>::new().forward(device, (state, gamma, beta, (w1, w2, w3)));
    unsafe { output.reshape::<Chip, m![RR_M, RR_N, RR_C]>().reshape() }
}
