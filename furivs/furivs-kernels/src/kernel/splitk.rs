//! Split-K IVF list scan with on-device top-k for wide `f4e2m1` embeddings.
//!
//! Splits the reduction dimension across multiple 2048-dim chunks using three straight-line
//! device kernels (`first`, `accum`, `finalize`) so LIR SRAM lifetimes remain uniform:
//! - `first`: computes the first chunk's `f32` partial dot products into `PartialDots`.
//! - `accum`: accumulates a middle chunk's `f32` dot products onto `prev_dots` into `PartialDots`.
//! - `finalize`: adds the final chunk's dot products onto `prev_dots`, converts to `i32`
//!   fixed-point keys with per-row norms, and runs the 10-pass masked top-k reduction into
//!   `ScanOutput`.

use super::ops::{
    self, BlockCodes, BlockNorms, QueryTrf, ScanKeys, ScanRanks, UnitCluster as Cluster,
    UnitSlice as Slice,
};
use furiosa_opt_std::prelude::*;

pub use super::ops::{Chip, TileUnits};

axes![
    QueryRows = 1024,
    ChunkDim = 2048,
    ShardBlocks = 20480,
    UnitRows = 128,
    UnitBlocks = 4,
    UnitSlots = 8,
    TopK = 10,
    LaunchTiles = 4,
    TileBlockOffsets = 16
];

pub const ROWS: usize = 32;
pub const SHIFT: i32 = 3;
pub const CODE_BYTES: usize = ChunkDim::SIZE / 2;
pub const UNITS: usize = LaunchTiles::SIZE * TileUnits::SIZE;

const _: () = {
    assert!(UnitRows::SIZE == UnitBlocks::SIZE * ROWS);
    assert!(ChunkDim::SIZE % 64 == 0);
    assert!(TileBlockOffsets::SIZE == LaunchTiles::SIZE * UnitBlocks::SIZE);
    assert!(ShardBlocks::SIZE * ROWS * (ChunkDim::SIZE / 2) <= i32::MAX as usize);
};

type BlockRows = Broadcast<ROWS>;

pub type QueryTable = HbmTensor<f8e4m3, Chip, m![QueryRows, ChunkDim]>;
pub type BaseChunk = HbmTensor<f4e2m1, Chip, m![ShardBlocks, UnitRows % ({ BlockRows }), ChunkDim]>;
pub type NormTable = HbmTensor<i32, Chip, m![ShardBlocks, UnitRows % ({ BlockRows })]>;
pub type BlockOffsets = HbmTensor<i32, Chip, m![TileBlockOffsets, TileUnits]>;
pub type SlotOffsets = HbmTensor<i32, Chip, m![LaunchTiles, TileUnits, UnitSlots]>;
pub type PartialDots = HbmTensor<
    f32,
    Chip,
    m![
        LaunchTiles,
        TileUnits,
        UnitSlots / 8,
        UnitRows,
        UnitSlots % 8
    ],
>;
pub type ScanOutput = ops::ScanOutput<LaunchTiles, UnitSlots, TopK>;

type TileDots = DmTensor<f32, Chip, Cluster, Slice, m![UnitSlots / 8, UnitRows, UnitSlots % 8]>;

pub fn topology() -> Topology {
    finalize.topology()
}

/// Loads per-block-step active unit counts (`v0..v3`, where `v0 >= v1 >= v2 >= v3`).
///
/// The host sorts work units in descending order of block count (`nblk` in `1..=4`), so units
/// with a `j`-th block occupy the contiguous prefix `0..valid[j]`. Each block step passes
/// `valid[j]` to `sparse_prefix` (`v0` also bounds `load_queries`) to skip HBM gathers on
/// inactive units. They are passed as separate `HbmScalar<i32>` arguments because device entries
/// take individual scalars and the compiler resolves SPM array indices before loop unrolling.
fn read_valid(device: &mut Device, counts: [&HbmScalar<i32>; 4]) -> [i32; 4] {
    [
        counts[0].to_spm(&mut device.tdma),
        counts[1].to_spm(&mut device.tdma),
        counts[2].to_spm(&mut device.tdma),
        counts[3].to_spm(&mut device.tdma),
    ]
}

// The current compiler resolves SPM scalar array indices before loop unrolling.
fn for_each_block(
    device: &mut Device,
    valid: [i32; 4],
    mut block: impl FnMut(&mut Device, usize, i32),
) {
    block(device, 0, valid[0]);
    block(device, 1, valid[1]);
    block(device, 2, valid[2]);
    block(device, 3, valid[3]);
}

fn load_prev_vrf(
    device: &mut Device,
    prev: &TileDots,
    index: usize,
) -> VrfTensor<
    f32,
    Chip,
    Cluster,
    Slice,
    m![UnitSlots / 8, UnitRows % ({ BlockRows }), UnitSlots % 8],
> {
    device
        .sub
        .begin(prev.view().tile::<
            m![UnitRows / ({ BlockRows })],
            1,
            m![UnitSlots / 8, 1 # UnitBlocks, UnitRows % ({ BlockRows }), UnitSlots % 8],
        >(index))
        .fetch::<m![UnitSlots / 8, UnitRows % ({ BlockRows })], m![UnitSlots % 8]>()
        .collect::<m![UnitSlots / 8, UnitRows % ({ BlockRows })], m![UnitSlots % 8]>()
        .to_vrf()
}

#[allow(clippy::too_many_arguments)]
#[device(chip = 1)]
pub fn first(
    device: &mut Device,
    q: &QueryTable,
    base: &BaseChunk,
    blocks: &BlockOffsets,
    slots: &SlotOffsets,
    v0: &HbmScalar<i32>,
    v1: &HbmScalar<i32>,
    v2: &HbmScalar<i32>,
    v3: &HbmScalar<i32>,
    out: &mut PartialDots,
) {
    let valid = read_valid(device, [v0, v1, v2, v3]);
    for t in 0..LaunchTiles::SIZE {
        let q_trf: QueryTrf<f8e4m3, UnitSlots, ChunkDim> =
            ops::load_queries(device, q, slots, valid[0], t);
        let mut acc = TileDots::new();
        for_each_block(device, valid, |device, j, count| {
            let codes: BlockCodes<f4e2m1, UnitRows, ChunkDim, BlockRows> =
                ops::load_block_codes::<
                    f4e2m1,
                    ShardBlocks,
                    ChunkDim,
                    UnitRows,
                    UnitBlocks,
                    TileBlockOffsets,
                    BlockRows,
                >(device, base, blocks, t, j, count);
            let dst = acc.view_mut().tile::<
                m![UnitRows / ({ BlockRows })],
                1,
                m![UnitSlots / 8, 1 #{!} UnitBlocks, UnitRows % ({ BlockRows }), UnitSlots % 8],
            >(j);
            ops::contract_e2m1::<UnitSlots, ChunkDim, UnitRows, BlockRows, _>(
                device, &codes, &q_trf, dst,
            );
        });
        let view = out.view_mut().tile::<
            m![LaunchTiles],
            1,
            m![1 #{!} LaunchTiles, TileUnits, UnitSlots / 8, UnitRows, UnitSlots % 8],
        >(t);
        acc.view().to_hbm_view(&mut device.tdma, view);
    }
}

#[allow(clippy::too_many_arguments)]
#[device(chip = 1)]
pub fn accum(
    device: &mut Device,
    q: &QueryTable,
    base: &BaseChunk,
    blocks: &BlockOffsets,
    slots: &SlotOffsets,
    v0: &HbmScalar<i32>,
    v1: &HbmScalar<i32>,
    v2: &HbmScalar<i32>,
    v3: &HbmScalar<i32>,
    prev_dots: &PartialDots,
    out: &mut PartialDots,
) {
    let valid = read_valid(device, [v0, v1, v2, v3]);
    for t in 0..LaunchTiles::SIZE {
        let q_trf: QueryTrf<f8e4m3, UnitSlots, ChunkDim> =
            ops::load_queries(device, q, slots, valid[0], t);
        let prev: TileDots = prev_dots
            .view()
            .tile::<
                m![LaunchTiles],
                1,
                m![1 # LaunchTiles, TileUnits, UnitSlots / 8, UnitRows, UnitSlots % 8],
            >(t)
            .to_dm(&mut device.tdma);
        let mut acc = TileDots::new();
        for_each_block(device, valid, |device, j, count| {
            let prev_vrf = load_prev_vrf(device, &prev, j);
            let codes: BlockCodes<f4e2m1, UnitRows, ChunkDim, BlockRows> =
                ops::load_block_codes::<
                    f4e2m1,
                    ShardBlocks,
                    ChunkDim,
                    UnitRows,
                    UnitBlocks,
                    TileBlockOffsets,
                    BlockRows,
                >(device, base, blocks, t, j, count);
            let dst = acc.view_mut().tile::<
                m![UnitRows / ({ BlockRows })],
                1,
                m![UnitSlots / 8, 1 #{!} UnitBlocks, UnitRows % ({ BlockRows }), UnitSlots % 8],
            >(j);
            ops::contract_e2m1_add::<UnitSlots, ChunkDim, UnitRows, BlockRows, _>(
                device, &codes, &q_trf, &prev_vrf, dst,
            );
        });
        let view = out.view_mut().tile::<
            m![LaunchTiles],
            1,
            m![1 #{!} LaunchTiles, TileUnits, UnitSlots / 8, UnitRows, UnitSlots % 8],
        >(t);
        acc.view().to_hbm_view(&mut device.tdma, view);
    }
}

#[allow(clippy::too_many_arguments)]
#[device(chip = 1)]
pub fn finalize(
    device: &mut Device,
    q: &QueryTable,
    base: &BaseChunk,
    norms: &NormTable,
    blocks: &BlockOffsets,
    norm_blocks: &BlockOffsets,
    slots: &SlotOffsets,
    v0: &HbmScalar<i32>,
    v1: &HbmScalar<i32>,
    v2: &HbmScalar<i32>,
    v3: &HbmScalar<i32>,
    prev_dots: &PartialDots,
) -> ScanOutput {
    let valid = read_valid(device, [v0, v1, v2, v3]);
    let mut out = ScanOutput::new();
    for t in 0..LaunchTiles::SIZE {
        let q_trf: QueryTrf<f8e4m3, UnitSlots, ChunkDim> =
            ops::load_queries(device, q, slots, valid[0], t);
        let prev: TileDots = prev_dots
            .view()
            .tile::<
                m![LaunchTiles],
                1,
                m![1 # LaunchTiles, TileUnits, UnitSlots / 8, UnitRows, UnitSlots % 8],
            >(t)
            .to_dm(&mut device.tdma);
        let mut keys = ScanKeys::<UnitSlots, UnitRows>::new();
        for_each_block(device, valid, |device, j, count| {
            let prev_vrf = load_prev_vrf(device, &prev, j);
            let codes: BlockCodes<f4e2m1, UnitRows, ChunkDim, BlockRows> =
                ops::load_block_codes::<
                    f4e2m1,
                    ShardBlocks,
                    ChunkDim,
                    UnitRows,
                    UnitBlocks,
                    TileBlockOffsets,
                    BlockRows,
                >(device, base, blocks, t, j, count);
            let norms_vrf: BlockNorms<UnitRows, BlockRows> =
                ops::load_block_norms::<
                    ShardBlocks,
                    UnitRows,
                    UnitBlocks,
                    TileBlockOffsets,
                    BlockRows,
                >(device, norms, norm_blocks, t, j);
            let mut sum = DmTensor::<
                f32,
                Chip,
                Cluster,
                Slice,
                m![UnitSlots / 8, UnitRows % ({ BlockRows }), UnitSlots % 8],
            >::new();
            ops::contract_e2m1_add::<UnitSlots, ChunkDim, UnitRows, BlockRows, _>(
                device,
                &codes,
                &q_trf,
                &prev_vrf,
                sum.view_mut(),
            );
            let mut raw = DmTensor::<
                i32,
                Chip,
                Cluster,
                Slice,
                m![UnitSlots / 8, UnitRows % ({ BlockRows }), UnitSlots % 8],
            >::new();
            device
                .main
                .begin(sum.view())
                .fetch::<m![UnitSlots / 8, UnitRows % ({ BlockRows })], m![UnitSlots % 8]>()
                .collect::<m![UnitSlots / 8, UnitRows % ({ BlockRows })], m![UnitSlots % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fp_to_fxp(31)
                .vector_final()
                .commit_trim::<m![UnitSlots % 8]>()
                .commit_view(raw.view_mut());
            ops::pack_fxp_keys::<UnitSlots, UnitRows, UnitBlocks, BlockRows>(
                device, &raw, &norms_vrf, &mut keys, j, SHIFT,
            );
        });
        let mut ranks = ScanRanks::<UnitSlots, TopK>::new();
        ops::rank_list(device, &keys, &mut ranks);
        ops::write_ranks(device, &ranks, &mut out, t);
    }
    out
}
