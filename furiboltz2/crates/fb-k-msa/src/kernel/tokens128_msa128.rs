//! 128 tokens of at most 128 MSA rows: fused averaging front and transition, per-pair outer product.
use crate::averaging::{AveragingFront, FrontLayout};
use crate::source::CopyEverywhere;
use crate::transition::{FusedTransition, TransitionLayout};
use fb_prim::nn::layout::Place;
use fb_prim::nn::ops::switch::{Broadcast1, InterTranspose};
use fb_prim::nn::ops::{AverageLayout, OneSum};
use fb_prim::nn::rows::{OneTile, ProjectionLayout, RowLayout, RowProjection, Selected, Whole};
use fb_prim::nn::Module;
use furiosa_opt_std::prelude::*;
pub mod linear_64_to_64 {
    use super::*;
    axes![R = 16384, K = 64, O = 64, B = 16384];
    type Cl = m![R % 16384 / 8192];
    type Sl = m![R % 16384 / 32 % 256];
    impl ProjectionLayout for R {
        type Walk = Selected<OneTile<m![16384]>>;
    }
    impl<Features: AxisName> RowLayout<Features, Selected<OneTile<m![16384]>>> for R {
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
    axes![R = 16384, K = 256, O = 64, B = 16384];
    type Cl = m![R % 16384 / 8192];
    type Sl = m![R % 16384 / 32 % 256];
    impl ProjectionLayout for R {
        type Walk = Selected<OneTile<m![16384]>>;
    }
    impl<Features: AxisName> RowLayout<Features, Selected<OneTile<m![16384]>>> for R {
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
    axes![R = 16384, K = 64, O = 128, B = 16384];
    type Cl = m![R % 16384 / 8192];
    type Sl = m![R % 16384 / 32 % 256];
    impl ProjectionLayout for R {
        type Walk = Selected<OneTile<m![16384]>>;
    }
    impl<Features: AxisName> RowLayout<Features, Selected<OneTile<m![16384]>>> for R {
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
    axes![R = 16384, K = 128, O = 128, B = 16384];
    type Cl = m![R % 16384 / 8192];
    type Sl = m![R % 16384 / 32 % 256];
    impl ProjectionLayout for R {
        type Walk = Selected<OneTile<m![16384]>>;
    }
    impl<Features: AxisName> RowLayout<Features, Selected<OneTile<m![16384]>>> for R {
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
    axes![R = 16384, K = 1024, O = 128, B = 16384];
    type Cl = m![R % 16384 / 8192];
    type Sl = m![R % 16384 / 32 % 256];
    impl ProjectionLayout for R {
        type Walk = Selected<OneTile<m![16384]>>;
    }
    impl<Features: AxisName> RowLayout<Features, Selected<OneTile<m![16384]>>> for R {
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
    axes![R = 128, K = 384, O = 64, B = 128];
    type Cl = m![R % 128 / 64];
    type Sl = m![R%128/2%32,1 #8];
    impl ProjectionLayout for R {
        type Walk = Selected<OneTile<m![128]>>;
    }
    impl<Features: AxisName> RowLayout<Features, Selected<OneTile<m![128]>>> for R {
        type Place = Place<Cl, Sl, m![R % 128 % 2]>;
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
    N = 128,
    I = 128,
    J = 128,
    R = 16384,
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
type Cl = m![I / 64];
type Sl = m![I%64,1 #4];
type PairRows = R;
type Walk = Whole;
type SingleCluster = m![N / 64];
type SingleSlice = m![N%64,1 #4];
type ProductSlice = m![I/4%16,1 #4,I%4];
impl<Features: AxisName> RowLayout<Features, Whole> for R {
    type Place = Place<m![R / 8192], m![R / 32 % 256], m![R % 32]>;
}
pub struct Averaging;
impl AverageLayout for Averaging {
    type Cluster = m![I / 64];
    type ClusterQueries = m![I % 64];
    type Tile = m![I / 32 % 2];
    type Tiles = m![2];
    type TileQueries = m![I % 32];
}

mod resident_rows {
    use furiosa_opt_std::prelude::*;
    axes![M = 64, N = 256, I = 256, C = 64, O = 256];
}
use resident_rows::{C as RR_C, I as RR_I, M as RR_M, N as RR_N, O as RR_O};

pub struct AveragingFrontPlace;
impl FrontLayout for AveragingFrontPlace {
    type Cluster = m![RR_I / 128];
    type Slice = m![RR_I % 128, RR_M / 16 % 2];
    type Rows = m![RR_M % 16];
    type Tile = m![32];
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
        AveragingFront::<AveragingFrontPlace>::new().forward(d, (state, gamma, beta, wv, wg));
    unsafe { (values.reshape(), gates.reshape()) }
}

pub struct TransitionPlace;
impl TransitionLayout for TransitionPlace {
    type Cluster = m![RR_I / 128];
    type Input = m![RR_I % 128, RR_M / 16 % 2];
    type InputRows = m![RR_M % 16];
    type Stripe = m![RR_M / 16 % 2];
    type Hidden = m![RR_I % 128, RR_O / 128];
    type Units = m![RR_O % 128];
    type UnitHalf = m![RR_O / 128];
    type Down = m![RR_I % 128, RR_C / 32];
    type Channels = m![RR_C % 32];
    type ChannelHalf = m![RR_C / 32];
    type Output = m![RR_I % 128, 2];
    type Rows = m![RR_M % 32];
    type Tile = m![32];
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
        FusedTransition::<TransitionPlace>::new().forward(d, (state, gamma, beta, (w1, w2, w3)));
    unsafe { output.reshape::<Chip, m![RR_M, RR_N, RR_C]>().reshape() }
}

crate::shallow::shallow_entries!();
