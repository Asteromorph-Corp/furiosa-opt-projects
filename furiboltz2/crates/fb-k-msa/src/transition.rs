//! The MSA transition of a deep MSA in one kernel: `m + W₃(SwiGLU(W₁, W₂)(LayerNorm(m)))`, weights resident in the
//! tensor registers, every tile of MSA rows passing through four placements by the switch.
use crate::source::{MsaTiles, Source, Staging};
use core::marker::PhantomData;
use fb_prim::nn::ops::switch::{Context, Main, Route};
use fb_prim::nn::ops::{
    AddHalves, Divided, LayerNorm, Linear, OutputBlock, Paired, PairedGatedProduct, Separate, ToFp32,
};
use fb_prim::nn::{Chip, Module};
use furiosa_opt_std::prelude::*;

axes![Halves = 2];

/// Where a fused transition computes: a tile of `Tile` MSA rows of the cluster's queries, two slices a query, in the
/// norm, hidden-unit, down-projection and result phases.
pub trait TransitionLayout {
    type Cluster: M;
    type Input: M;
    type InputRows: M;
    type Stripe: M;
    type Hidden: M;
    type Units: M;
    type UnitHalf: M;
    type Down: M;
    type Channels: M;
    type ChannelHalf: M;
    type Output: M;
    type Rows: M;
    type Tile: Count;
    type Gather: Route;
    type Exchange: Route;
    type Staging: Staging;
    type DownSum;
}

pub struct FusedTransition<Layout>(PhantomData<Layout>);

impl<Layout> FusedTransition<Layout> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

type Weights<'w, Hidden, Features> = (
    HbmTensorView<'w, bf16, Chip, m![Hidden, Features]>,
    HbmTensorView<'w, bf16, Chip, m![Hidden, Features]>,
    HbmTensorView<'w, bf16, Chip, m![Features, Hidden]>,
);

/// `m + f32(bf16(bf16(f32(bf16(silu(a))) · f32(b)) · W₃ᵀ))` with `[a | b] = bf16(bf16(LayerNorm(m)) · [W₁ | W₂]ᵀ)`:
/// the LayerNorm in [`Divided`] order rounds once, each projection's BF16 products sum in FP32 and round at commit,
/// the gated product rounds once, and the residual adds in FP32.
impl<'w, Layout, State, Norm, Features, Hidden>
    Module<(State, Norm, Norm, Weights<'w, Hidden, Features>)> for FusedTransition<Layout>
where
    Layout: TransitionLayout,
    State: MsaTiles<Features = Features>,
    Norm: Source<f32, m![Features]>,
    Features: AxisName,
    Hidden: AxisName,
    Linear<
        TrfTensor<bf16, Chip, Layout::Cluster, Layout::Down, m![{ Layout::Channels } % 8], m![{ Layout::Channels } / 8, Hidden]>,
        OutputBlock<Layout::Channels, Layout::DownSum>,
    >: for<'a> Module<
            &'a DmTensor<bf16, Chip, Layout::Cluster, Layout::Down, m![{ Layout::Rows }, Hidden]>,
            Output = DmTensor<bf16, Chip, Layout::Cluster, Layout::Down, m![{ Layout::Rows }, { Layout::Channels }]>,
        >,
{
    type Output = MsaState<State::Msa, State::Query, Features>;

    fn forward(
        &self,
        device: &mut Device,
        (state, weight, bias, (gate, up, down)): (State, Norm, Norm, Weights<'w, Hidden, Features>),
    ) -> Self::Output {
        let mut paired: DmTensor<bf16, Chip, Layout::Cluster, Layout::Hidden, m![Halves, { Layout::Units }, Features]> =
            DmTensor::new();
        gate.to_dm_view(
            &mut device.tdma,
            paired.view_mut().tile::<m![Halves], 1, m![1 #{!} 2, { Layout::Units }, Features]>(0),
        );
        up.to_dm_view(
            &mut device.tdma,
            paired.view_mut().tile::<m![Halves], 1, m![1 #{!} 2, { Layout::Units }, Features]>(1),
        );
        let paired = Linear::<_, Paired<Layout::Units>>::in_registers(device, paired.view());
        let down: DmTensor<bf16, Chip, Layout::Cluster, Layout::Down, m![{ Layout::Channels }, Hidden]> =
            down.to_dm(&mut device.tdma);
        let down = Linear::<_, OutputBlock<Layout::Channels, Layout::DownSum>>::in_registers(device, down.view());
        let weight: DmTensor<f32, Chip, Layout::Cluster, Layout::Input, m![Features]> =
            Layout::Staging::stage(device, weight);
        let bias: DmTensor<f32, Chip, Layout::Cluster, Layout::Input, m![Features]> =
            Layout::Staging::stage(device, bias);
        let norm = LayerNorm::<_, Divided>::new(Separate::new(weight, bias));
        let product = PairedGatedProduct::<Layout::Rows, Layout::Units>::new();
        let widen = ToFp32;
        let add = AddHalves;
        let mut output = HbmTensor::new();
        for tile in 0..<State::Msa as AxisName>::SIZE / <Layout::Tile as M>::SIZE {
            let rows: DmTensor<f32, Chip, Layout::Cluster, Layout::Input, m![{ Layout::InputRows }, Features]> =
                state.msa_tile::<Layout::Tile>(tile).to_dm(&mut device.tdma);
            let normalized = norm.forward(device, &rows);
            let normalized = Main::switch::<
                Layout::Gather,
                m![{ Layout::InputRows }, Features / 16],
                m![Features % 16],
                Layout::Hidden,
                m![{ Layout::InputRows }, Features / 16, { Layout::Stripe }],
                m![{ Layout::InputRows }, Features / 16, { Layout::Stripe }],
                m![Features % 16],
                m![Features % 16],
                m![{ Layout::Rows }, Features],
                _,
                _,
                _,
                _,
            >(device, normalized.view());
            let projected = paired.forward(device, &normalized);
            let hidden = product.forward(device, &projected);
            let hidden = Main::switch::<
                Layout::Gather,
                m![{ Layout::Rows }, { Layout::Units } / 16],
                m![{ Layout::Units } % 16],
                Layout::Down,
                m![{ Layout::Rows }, { Layout::Units } / 16, { Layout::UnitHalf }],
                m![{ Layout::Rows }, { Layout::Units } / 16, { Layout::UnitHalf }],
                m![{ Layout::Units } % 16],
                m![{ Layout::Units } % 16],
                m![{ Layout::Rows }, Hidden],
                _,
                _,
                _,
                _,
            >(device, hidden.view());
            let update = down.forward(device, &hidden);
            let update = widen.forward(device, &update);
            let residual = Main::switch::<
                Layout::Exchange,
                m![{ Layout::InputRows }, { Layout::ChannelHalf }, { Layout::Channels } / 8],
                m![{ Layout::Channels } % 8],
                Layout::Down,
                m![{ Layout::InputRows }, { Layout::Channels } / 8, { Layout::Stripe }],
                m![{ Layout::InputRows }, { Layout::Channels } / 8, { Layout::Stripe }],
                m![{ Layout::Channels } % 8],
                m![{ Layout::Channels } % 8],
                m![{ Layout::Rows }, { Layout::Channels }],
                _,
                _,
                _,
                _,
            >(device, rows.view());
            let sum = add.forward(device, (&residual, &update));
            // Every channel of a row in one slice, for whole-row HBM writes.
            let sum = Main::switch::<
                Layout::Gather,
                m![{ Layout::Rows }, { Layout::Channels } / 8],
                m![{ Layout::Channels } % 8],
                Layout::Output,
                m![{ Layout::Rows }, { Layout::Channels } / 8, { Layout::ChannelHalf }],
                m![{ Layout::Rows }, { Layout::Channels } / 8, { Layout::ChannelHalf }],
                m![{ Layout::Channels } % 8],
                m![{ Layout::Channels } % 8],
                m![{ Layout::Rows }, Features],
                _,
                _,
                _,
                _,
            >(device, sum.view());
            sum.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<TileIndex<State::Msa, Layout::Tile>, 1, WriteTile<
                    State::Msa,
                    State::Query,
                    Features,
                    Layout::Tile,
                >>(tile),
            );
        }
        output
    }
}

type MsaState<Msa, Query, Features> = HbmTensor<f32, Chip, m![Msa, Query, Features]>;

type TileIndex<Msa, Tile> = m![Msa / ({ Tile })];

type WriteTile<Msa, Query, Features, Tile> =
    m![1 #{!} ({ TileIndex<Msa, Tile> }), Msa % ({ Tile }), Query, Features];
