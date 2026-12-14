//! 256 tokens of at most 128 MSA rows: fused averaging front and transition, per-pair outer product.
use crate::averaging::{AveragingFront, FrontLayout};
use crate::source::{CopyEverywhere, Relabeled};
use crate::transition::{FusedTransition, TransitionLayout};
use fb_prim::nn::layout::Place;
use fb_prim::nn::ops::switch::{Broadcast1, InterTranspose};
use fb_prim::nn::ops::{AverageLayout, OneSum};
use fb_prim::nn::rows::{InTiles, OneTile, ProjectionLayout, RowLayout, RowProjection, Selected};
use fb_prim::nn::Module;
use furiosa_opt_std::prelude::*;
pub mod linear_64_to_64 {
    use super::*;
    axes![R = 32768, K = 64, O = 64, B = 16384];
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
pub mod linear_256_to_64 {
    use super::*;
    axes![R = 32768, K = 256, O = 64, B = 16384];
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
    axes![R = 32768, K = 64, O = 128, B = 16384];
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
pub mod linear_128_to_128 {
    use super::*;
    axes![R = 65536, K = 128, O = 128, B = 16384];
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
pub mod linear_1024_to_128 {
    use super::*;
    axes![R = 65536, K = 1024, O = 128, B = 16384];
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
        bias: &HbmTensor<bf16, Chip, m![O]>,
    ) -> HbmTensor<bf16, Chip, m![R, O]> {
        RowProjection::<R, K, _>::stage_with_bias(d, w, bias).forward(d, x)
    }
}
pub mod linear_384_to_64 {
    use super::*;
    axes![R = 256, K = 384, O = 64, B = 256];
    type Cl = m![R % 256 / 128];
    type Sl = m![R%256/2%64,1 #4];
    impl ProjectionLayout for R {
        type Walk = Selected<OneTile<m![256]>>;
    }
    impl<Features: AxisName> RowLayout<Features, Selected<OneTile<m![256]>>> for R {
        type Place = Place<Cl, Sl, m![R % 256 % 2]>;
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

axes![
    M = 128,
    N = 256,
    I = 256,
    J = 256,
    R = 32768,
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
    F = 384,
    StatisticLanes = 8
];
use fb_prim::nn::Chip;
type Cl = m![I / 128];
type Sl = m![I%128,1 #2];
type PairRows = PR;
type Walk = InTiles<m![16384]>;
type SingleCluster = m![N / 128];
type SingleSlice = m![N%128,1 #2];
type ProductSlice = m![I/4%32,1 #2,I%4];
impl<Features: AxisName> RowLayout<Features, InTiles<m![16384]>> for R {
    type Place = Place<m![R % 16384 / 8192], m![R / 32 % 256], m![R % 32]>;
}
impl<Features: AxisName> RowLayout<Features, InTiles<m![16384]>> for PR {
    type Place = Place<m![PR % 16384 / 8192], m![PR / 32 % 256], m![PR % 32]>;
}
pub struct Averaging;
impl AverageLayout for Averaging {
    type Cluster = m![I / 128];
    type ClusterQueries = m![I % 128];
    type Tile = m![I / 32 % 4];
    type Tiles = m![4];
    type TileQueries = m![I % 32];
}

pub struct AveragingFrontPlace;
impl FrontLayout for AveragingFrontPlace {
    type Cluster = m![I / 128];
    type Slice = m![I % 128, M / 32 % 2];
    type Rows = m![M % 32];
    type Tile = m![64];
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

crate::shallow::shallow_entries!();

/// The tiled MSA module's running maximum or sum of the averaging softmax, `[I, H, StatisticLanes]`, in the first lane.
pub type SoftmaxStatistic = HbmTensor<f32, Chip, m![I, H, StatisticLanes]>;

/// One key tile's update `(m', s')` of the running maximum and sum, for the tiled MSA module.
#[device(chip = 1)]
pub fn pair_softmax_statistics(
    d: &mut Device,
    bias: &HbmTensor<bf16, Chip, m![I, J, Z]>,
    mask: &HbmTensor<f32, Chip, m![I, J]>,
    previous_max: &SoftmaxStatistic,
    previous_sum: &SoftmaxStatistic,
) -> (SoftmaxStatistic, SoftmaxStatistic) {
    crate::msa::PairSoftmaxStatistics::<Cl, Sl, H, StatisticLanes>::new()
        .forward(d, (bias, mask, previous_max, previous_sum))
}

/// The averaging weights of one key tile from the softmax statistics of all key tiles, for the tiled MSA module.
#[device(chip = 1)]
pub fn pair_softmax_weights(
    d: &mut Device,
    bias: &HbmTensor<bf16, Chip, m![I, J, Z]>,
    mask: &HbmTensor<f32, Chip, m![I, J]>,
    maximum: &SoftmaxStatistic,
    sum: &SoftmaxStatistic,
) -> HbmTensor<bf16, Chip, m![H, I, J]> {
    crate::msa::PairSoftmaxWeights::<Cl, Sl, H, StatisticLanes>::new().forward(d, (bias, mask, maximum, sum))
}
