//! The outer-product mean of a deep MSA as compositions of fb_prim leaf ops; operands go through HBM in [`TileMajor`]
//! order, then [`Relayout`] makes the `[Query, Channels, Msa]` order the contraction reads.
use crate::averaging::FrontLayout;
use crate::source::{MsaTiles, Source, Staging};
use core::marker::PhantomData;
use fb_prim::nn::ops::switch::{Context, Main, Route};
use fb_prim::nn::ops::{Divided, LayerNorm, Linear, MaskedOperands, RoundedAtCommit, Separate};
use fb_prim::nn::{Chip, Module};
use furiosa_opt_std::prelude::*;

/// An operand in tile-major order `[Msa / 128, Query, Channels, Msa % 128]`: writes into the middle axis of
/// `[Query, Channels, Msa]` make the compiler's resource stage quadratic in the rows.
pub type TileMajor<Msa, Query, Channels> = m![Msa / 128, Query, Channels, Msa % 128];

/// The operand `[Query, Channels, Msa]` from its [`TileMajor`] order, `Block` queries a pass: each slice of
/// `Cluster` and `Slice` takes one `(query, channel)` row of every MSA row and stores it into its place.
pub struct Relayout<Cluster, Slice, Block>(PhantomData<(Cluster, Slice, Block)>);

impl<Cluster, Slice, Block> Relayout<Cluster, Slice, Block> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'x, Cluster: M, Slice: M, Block: Count, Msa: AxisName, Query: AxisName, Channels: AxisName>
    Module<&'x HbmTensor<bf16, Chip, TileMajor<Msa, Query, Channels>>> for Relayout<Cluster, Slice, Block>
{
    type Output = HbmTensor<bf16, Chip, m![Query, Channels, Msa]>;

    fn forward(
        &self,
        device: &mut Device,
        operand: &'x HbmTensor<bf16, Chip, TileMajor<Msa, Query, Channels>>,
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        for block in 0..Query::SIZE / <Block as M>::SIZE {
            let rows: DmTensor<bf16, Chip, Cluster, Slice, m![Msa]> = operand
                .view()
                .tile::<m![Query / ({ Block })], 1, m![
                    Msa / 128,
                    1 # ({ m![Query / ({ Block })] }),
                    Query % ({ Block }),
                    Channels,
                    Msa % 128
                ]>(block)
                .to_dm(&mut device.tdma);
            rows.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<m![Query / ({ Block })], 1, m![
                    1 #{!} ({ m![Query / ({ Block })] }),
                    Query % ({ Block }),
                    Channels,
                    Msa
                ]>(block),
            );
        }
        output
    }
}

/// Where an operand front computes: normalize and project, then the switch gathers each query's stripes of MSA rows.
pub trait OperandFrontLayout: FrontLayout {
    type Operands: M;
    type Stripe: M;
    type Gather: Route;
}

/// The front of the outer-product mean: `p = Linear(LayerNorm(m))`, then the masked operands `[bf16(a · mask) | bf16(0
/// · a + mask)]`, written in [`TileMajor`] order for every tile of 128 MSA rows.
pub struct OperandFront<Layout, Operand>(PhantomData<(Layout, Operand)>);

impl<Layout, Operand> OperandFront<Layout, Operand> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

type Operands<Msa, Query, Operand> = (
    HbmTensor<bf16, Chip, TileMajor<Msa, Query, Operand>>,
    HbmTensor<bf16, Chip, TileMajor<Msa, Query, Operand>>,
);

/// `bf16(bf16(LayerNorm(m)) · Wᵀ)` with the LayerNorm in [`Divided`] order and the products summed in FP32, then each
/// half masked and rounded to BF16 once.
impl<'w, 'x, Layout, State, Norm, Features, Channels, Operand>
    Module<(
        State,
        Norm,
        Norm,
        HbmTensorView<'w, bf16, Chip, m![Channels, Features]>,
        &'x RowMask<State::Msa, State::Query>,
    )> for OperandFront<Layout, Operand>
where
    Layout: OperandFrontLayout,
    State: MsaTiles<Features = Features>,
    Norm: Source<f32, m![Features]>,
    Features: AxisName,
    Channels: AxisName,
    Operand: AxisName,
{
    type Output = Operands<State::Msa, State::Query, Operand>;

    fn forward(
        &self,
        device: &mut Device,
        (state, weight, bias, projection, mask): (
            State,
            Norm,
            Norm,
            HbmTensorView<'w, bf16, Chip, m![Channels, Features]>,
            &'x RowMask<State::Msa, State::Query>,
        ),
    ) -> Self::Output {
        let projection: DmTensor<bf16, Chip, Layout::Cluster, Layout::Slice, m![Channels, Features]> =
            Layout::Staging::stage(device, projection);
        let projection = Linear::<_, RoundedAtCommit>::in_registers(device, projection.view());
        let weight: DmTensor<f32, Chip, Layout::Cluster, Layout::Slice, m![Features]> =
            Layout::Staging::stage(device, weight);
        let bias: DmTensor<f32, Chip, Layout::Cluster, Layout::Slice, m![Features]> =
            Layout::Staging::stage(device, bias);
        let norm = LayerNorm::<_, Divided>::new(Separate::new(weight, bias));
        let pack = MaskedOperands::<Layout::Cluster, Layout::Operands, Operand>::new();
        let mut left = HbmTensor::new();
        let mut right = HbmTensor::new();
        for tile in 0..<State::Msa as AxisName>::SIZE / 128 {
            let rows: DmTensor<f32, Chip, Layout::Cluster, Layout::Slice, m![{ Layout::Rows }, Features]> =
                state.msa_tile::<Layout::Tile>(tile).to_dm(&mut device.tdma);
            let normalized = norm.forward(device, &rows);
            let projected = projection.forward(device, &normalized);
            let row_mask: DmTensor<f32, Chip, Layout::Cluster, Layout::Slice, m![{ Layout::Rows }, 1 # 8]> = mask
                .view()
                .tile::<OperandTiles<State::Msa>, 1, MaskTile<State::Msa, State::Query>>(tile)
                .to_dm(&mut device.tdma);
            let projected = Main::switch::<
                Layout::Gather,
                m![{ Layout::Rows }, Channels / 16],
                m![Channels % 16],
                Layout::Operands,
                m![{ Layout::Rows }, Channels / 16, { Layout::Stripe }],
                m![{ Layout::Rows }, Channels / 16, { Layout::Stripe }],
                m![Channels % 16],
                m![Channels % 16],
                m![{ OperandRows<State::Msa> }, Channels],
                _,
                _,
                _,
                _,
            >(device, projected.view());
            let row_mask = Main::switch::<
                Layout::Gather,
                m![{ Layout::Rows }],
                m![1 # 8],
                Layout::Operands,
                m![{ Layout::Rows }, { Layout::Stripe }],
                m![{ Layout::Rows }, { Layout::Stripe }],
                m![1 # 8],
                m![1 # 8],
                m![{ OperandRows<State::Msa> }, 1 # 8],
                _,
                _,
                _,
                _,
            >(device, row_mask.view());
            let operand = pack.forward(device, (&projected, &row_mask, 0));
            operand.view().to_hbm_view(
                &mut device.tdma,
                left.view_mut().tile::<OperandTiles<State::Msa>, 1, WriteOperand<State::Msa, State::Query, Operand>>(tile),
            );
            let operand = pack.forward(device, (&projected, &row_mask, 1));
            operand.view().to_hbm_view(
                &mut device.tdma,
                right.view_mut().tile::<OperandTiles<State::Msa>, 1, WriteOperand<State::Msa, State::Query, Operand>>(tile),
            );
        }
        (left, right)
    }
}

/// The row mask `[Msa, Query, 1 # 8]` of the MSA state, one FP32 value a row padded to a flit.
type RowMask<Msa, Query> = HbmTensor<f32, Chip, m![Msa, Query, 1 # 8]>;

type OperandRows<Msa> = m![Msa % 128];

type OperandTiles<Msa> = m![Msa / 128];

type MaskTile<Msa, Query> = m![1 # ({ OperandTiles<Msa> }), Msa % 128, Query, 1 # 8];

type WriteOperand<Msa, Query, Operand> = m![1 #{!} ({ OperandTiles<Msa> }), Query, Operand, Msa % 128];
