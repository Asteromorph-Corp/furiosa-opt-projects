//! `bf16(f32(bf16(silu(a))) · f32(b))` of two BF16 tensors: the gated product of a SwiGLU feed-forward whose
//! projections ran as kernels of their own.
use super::Spread;
use super::gate::{Block, Interleaved, Multiply};
use crate::nn::{Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// The gated product of `Rows` rows a slice holds, SiLU computed `Tile` rows at a time.
pub struct GatedProduct<Rows, Tile> {
    rows: PhantomData<(Rows, Tile)>,
}

impl<Rows, Tile> GatedProduct<Rows, Tile> {
    pub fn new() -> Self {
        Self { rows: PhantomData }
    }
}

type TileIndex<Rows, Tile> = m![{ Rows } / ({ Tile })];

type TileRows<Rows, Tile> = m![{ Rows } % ({ Tile })];

impl<'x, Cluster: M, Slice: M, Rows: M, Tile: Count, Units: AxisName>
    Module<(
        &'x Spread<bf16, Cluster, Slice, Rows, m![Units]>,
        &'x Spread<bf16, Cluster, Slice, Rows, m![Units]>,
    )> for GatedProduct<Rows, Tile>
{
    type Output = Spread<bf16, Cluster, Slice, Rows, m![Units]>;

    fn forward(
        &self,
        device: &mut Device,
        (gate, up): (
            &'x Spread<bf16, Cluster, Slice, Rows, m![Units]>,
            &'x Spread<bf16, Cluster, Slice, Rows, m![Units]>,
        ),
    ) -> Self::Output {
        let activated = silu::<_, _, Rows, Tile, Units>(device, gate);
        Multiply::<Rows, Interleaved>::new().forward(device, (&activated, up))
    }
}

/// `bf16(sigmoid(a) · a)` of each value in FP32, rounded once, `Tile` rows at a time.
fn silu<Cluster: M, Slice: M, Rows: M, Tile: Count, Units: AxisName>(
    device: &mut Device,
    gate: &Spread<bf16, Cluster, Slice, Rows, m![Units]>,
) -> Spread<bf16, Cluster, Slice, Rows, m![Units]> {
    let mut activated: Spread<bf16, Cluster, Slice, Rows, m![Units]> = DmTensor::new();
    for tile in 0..<Rows as M>::SIZE / Tile::SIZE {
        let part = gate
            .view()
            .tile::<TileIndex<Rows, Tile>, 1, m![1 # ({ TileIndex<Rows, Tile> }), { TileRows<Rows, Tile> }, Units]>(
                tile,
            );
        let registers: VrfTensor<f32, Chip, Cluster, Slice, m![{ TileRows<Rows, Tile> }, Units]> =
            device
                .sub
                .begin(part)
                .fetch::<m![{ TileRows<Rows, Tile> }, Units / 16], m![Units % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![{ TileRows<Rows, Tile> }, Units / 8], m![Units % 8]>()
                .to_vrf();
        let part = gate
            .view()
            .tile::<TileIndex<Rows, Tile>, 1, m![1 # ({ TileIndex<Rows, Tile> }), { TileRows<Rows, Tile> }, Units]>(
                tile,
            );
        let tile_activated: Spread<bf16, Cluster, Slice, TileRows<Rows, Tile>, m![Units]> = device
            .main
            .begin(part)
            .fetch::<m![{ TileRows<Rows, Tile> }, Units / 16], m![Units % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ TileRows<Rows, Tile> }, Units / 8], m![Units % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ TileRows<Rows, Tile> }, Units / 4], m![Units % 4]>()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &registers)
            .vector_widen_concat::<m![{ TileRows<Rows, Tile> }, Units / 8], m![Units % 8]>()
            .vector_final()
            .cast::<bf16, m![Units % 8 # 16]>()
            .commit_trim::<m![Units % 8]>()
            .commit();
        tile_activated.view().to_dm_view(
            &mut device.tdma,
            activated
                .view_mut()
                .tile::<TileIndex<Rows, Tile>, 1, m![1 #{!} ({ TileIndex<Rows, Tile> }), { TileRows<Rows, Tile> }, Units]>(
                    tile,
                ),
        );
    }
    activated
}

/// The gated product of a paired projection `[Rows, Halves, Units]`, the gate half first: `bf16(f32(bf16(silu(a))) ·
/// f32(b))`.
/// SiLU keeps `a` in the stash for its product and the up half is copied out on the main context.
pub struct PairedGatedProduct<Rows, Units> {
    rows: PhantomData<(Rows, Units)>,
}

impl<Rows, Units> PairedGatedProduct<Rows, Units> {
    pub fn new() -> Self {
        Self { rows: PhantomData }
    }
}

impl<'x, Cluster: M, Slice: M, Rows: M, Halves: AxisName, Units: M>
    Module<&'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Halves, { Units }]>> for PairedGatedProduct<Rows, Units>
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Units }]>;

    fn forward(
        &self,
        device: &mut Device,
        projected: &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Halves, { Units }]>,
    ) -> Self::Output {
        let gate = projected
            .view()
            .tile::<m![Halves], 1, m![{ Rows }, 1 # ({ m![Halves] }), { Units }]>(0);
        let activated: DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Units }]> = device
            .main
            .begin(gate)
            .fetch::<m![{ Rows }, { Units } / 16], m![{ Units } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Rows }, { Units } / 8], m![{ Units } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Rows }, { Units } / 4], m![{ Units } % 4]>()
            .vector_stash()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
            .vector_widen_concat::<m![{ Rows }, { Units } / 8], m![{ Units } % 8]>()
            .vector_final()
            .cast::<bf16, m![{ Units } % 8 # 16]>()
            .commit_trim::<m![{ Units } % 8]>()
            .commit();
        let up: DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Units }]> = device
            .main
            .begin(
                projected
                    .view()
                    .tile::<m![Halves], 1, m![{ Rows }, 1 # ({ m![Halves] }), { Units }]>(1),
            )
            .fetch::<m![{ Rows }, { Units } / 16], m![{ Units } % 16]>()
            .collect::<m![{ Rows }, { Units } / 16], m![{ Units } % 16]>()
            .commit_trim::<m![{ Units } % 16]>()
            .commit();
        Multiply::<Rows, Block<Units, Interleaved>>::new().forward(device, (&activated, &up))
    }
}
