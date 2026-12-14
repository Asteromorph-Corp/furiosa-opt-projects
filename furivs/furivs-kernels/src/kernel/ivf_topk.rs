//! IVF list scan with on-device top-k. Each unit and query slot returns the keys of its
//! `KT` best rows for the host to rerank.
//!
//! Scores stay in i32: with `n = round(|x'|^2 / (2t))` in dot units, `g = q8.x8 - n` (larger is closer).
//! A key packs `g` and the row: `key = ((q8.x8 >> RS) << 10) - nm`, where the host stores per row
//! `nm = ((n >> RS) << 10) - (C << 10) - (row mod 1024)`, `C = 2^20`; so `key ~ ((g >> RS) << 10) + C + id`
//! with `id` the row's global index mod 1024 (unique within a unit of `R <= 1024` consecutive rows).
//! Valid rows give distinct positive keys; padding rows (and unused block steps, whose norms point at a
//! padding block) saturate negative and are never picked. Each of the `KT` rank passes per slot
//! takes the largest key strictly below the previous rank, stored negated.

use super::ops::{
    self, BlockCodes, BlockNorms, QueryTrf, ScanKeys, ScanOutput, ScanRanks,
    UnitCluster as Cluster, UnitSlice as Slice,
};
use furiosa_opt_std::prelude::*;

pub use super::ops::{Chip, TileUnits};

fn group_keys<S: AxisName, R: AxisName, RB: AxisName, RG: AxisName, Cluster: M, Slice: M>(
    device: &mut Device,
    keys: &DmTensor<i32, Chip, Cluster, Slice, m![S / 8, R, S % 8]>,
) -> DmTensor<i32, Chip, Cluster, Slice, m![S / 8, RB, S % 8]> {
    const {
        assert!(R::SIZE == RB::SIZE * RG::SIZE);
    }
    let mut grp = DmTensor::<i32, Chip, Cluster, Slice, m![S / 8, RB, S % 8]>::new();
    // SAFETY: regroups `R` as `[RB, RG]` in place (a group is `RG` consecutive rows).
    let kv: DmTensorView<'_, i32, Chip, Cluster, Slice, m![S / 8, RB, RG, S % 8]> =
        unsafe { keys.view().reshape() };
    device
        .main
        .begin(kv)
        .fetch::<m![S / 8, RB, RG], m![S % 8]>()
        .collect::<m![S / 8, RB, RG], m![S % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![S / 8, RB, RG, S / 4 % 2], m![S % 4]>()
        .vector_intra_slice_reduce::<RG, m![S / 8, RB, S / 4 % 2], m![S % 4]>(
            IntraSliceReduceOpI32::Max,
        )
        .vector_widen_concat::<m![S / 8, RB], m![S % 8]>()
        .vector_final()
        .commit_trim::<m![S % 8]>()
        .commit_view(grp.view_mut());
    grp
}

/// Loads per-block-step active unit counts (`v0..v7`, where `v0 >= v1 >= ... >= v7`).
///
/// The host sorts work units in descending order of block count (`nblk` in `1..=UnitBlocks`),
/// so units with a `j`-th block occupy the contiguous prefix `0..valid[j]`. Each block step
/// passes `valid[j]` to `sparse_prefix` (`v0` also bounds `load_queries`) to skip HBM gathers
/// on inactive units. Passed as separate `HbmScalar<i32>` arguments because device entries take
/// individual scalars and the compiler resolves SPM array indices before loop unrolling.
fn read_valid(device: &mut Device, counts: [&HbmScalar<i32>; 8]) -> [i32; 8] {
    [
        counts[0].to_spm(&mut device.tdma),
        counts[1].to_spm(&mut device.tdma),
        counts[2].to_spm(&mut device.tdma),
        counts[3].to_spm(&mut device.tdma),
        counts[4].to_spm(&mut device.tdma),
        counts[5].to_spm(&mut device.tdma),
        counts[6].to_spm(&mut device.tdma),
        counts[7].to_spm(&mut device.tdma),
    ]
}

fn score_i8<S: AxisName, K: AxisName, R: AxisName, J: AxisName, Rows: Count>(
    device: &mut Device,
    codes: &BlockCodes<i8, R, K, Rows>,
    queries: &QueryTrf<i8, S, K>,
    norms: &BlockNorms<R, Rows>,
    keys: &mut ScanKeys<S, R>,
    index: usize,
    shift: i32,
) {
    device
        .main
        .begin(codes.view())
        .fetch::<m![S / 8, R % ({ Rows })], m![K]>()
        .fetch_cast::<i8>()
        .collect::<m![S / 8, R % ({ Rows }), K / 32], m![K % 32]>()
        .contract_outer::<m![S / 8, R % ({ Rows }), K / 64], m![K % 64], _, _, _>(queries)
        .contract_packet::<m![1]>()
        .contract_time::<m![S / 8, R % ({ Rows })]>()
        .contract_lane::<m![S / 8, R % ({ Rows })], m![S % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::ArithRightShift, shift)
        .vector_fxp(FxpBinaryOp::LeftShiftSat, 10)
        .vector_fxp(FxpBinaryOp::SubFxpSat, norms)
        .vector_final()
        .commit_trim::<m![S % 8]>()
        .commit_view(
            keys.view_mut()
                .tile::<m![R / ({ Rows })], 1, m![S / 8, 1 #{!} J, R % ({ Rows }), S % 8]>(index),
        );
}

fn score_e2m1<S: AxisName, K: AxisName, R: AxisName, J: AxisName, Rows: Count>(
    device: &mut Device,
    codes: &BlockCodes<f4e2m1, R, K, Rows>,
    queries: &QueryTrf<f8e4m3, S, K>,
    norms: &BlockNorms<R, Rows>,
    keys: &mut ScanKeys<S, R>,
    index: usize,
    shift: i32,
) {
    let mut raw = DmTensor::<i32, Chip, Cluster, Slice, m![S / 8, R % ({ Rows }), S % 8]>::new();
    device
        .main
        .begin(codes.view())
        .fetch::<m![S / 8, R % ({ Rows })], m![K]>()
        .fetch_table_lookup::<f8e4m3>()
        .collect::<m![S / 8, R % ({ Rows }), K / 32], m![K % 32]>()
        .contract_outer::<m![S / 8, R % ({ Rows }), K / 64], m![K % 64], _, _, _>(queries)
        .contract_packet::<m![1]>()
        .contract_time::<m![S / 8, R % ({ Rows })]>()
        .contract_lane::<m![S / 8, R % ({ Rows })], m![S % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fp_to_fxp(31)
        .vector_final()
        .commit_trim::<m![S % 8]>()
        .commit_view(raw.view_mut());
    ops::pack_fxp_keys::<S, R, J, Rows>(device, &raw, norms, keys, index, shift);
}

fn scan_tile<
    D: MaterializableScalar,
    Q: MaterializableScalar + FetchCast<Q>,
    I: AxisName,
    K: AxisName,
    B: AxisName,
    R: AxisName,
    J: BlockSchedule,
    S: AxisName,
    KT: AxisName,
    T: AxisName,
    TJ: AxisName,
    Rows: Count,
    Score,
    Rank,
>(
    device: &mut Device,
    q: &HbmTensor<Q, Chip, m![I, K]>,
    base: &HbmTensor<D, Chip, m![B, R % ({ Rows }), K]>,
    norms: &HbmTensor<i32, Chip, m![B, R % ({ Rows })]>,
    blocks: &HbmTensor<i32, Chip, m![TJ, TileUnits]>,
    norm_blocks: &HbmTensor<i32, Chip, m![TJ, TileUnits]>,
    slots: &HbmTensor<i32, Chip, m![T, TileUnits, S]>,
    valid: [i32; 8],
    out: &mut ScanOutput<T, S, KT>,
    t: usize,
    score: Score,
    rank: Rank,
) where
    Score: Fn(
        &mut Device,
        &BlockCodes<D, R, K, Rows>,
        &QueryTrf<Q, S, K>,
        &BlockNorms<R, Rows>,
        &mut ScanKeys<S, R>,
        usize,
    ),
    Rank: FnOnce(&mut Device, &ScanKeys<S, R>, &mut ScanRanks<S, KT>),
{
    let queries = ops::load_queries(device, q, slots, valid[0], t);
    let mut keys = ScanKeys::<S, R>::new();
    let mut block = |device: &mut Device, index, count| {
        let codes =
            ops::load_block_codes::<D, B, K, R, J, TJ, Rows>(device, base, blocks, t, index, count);
        let norms =
            ops::load_block_norms::<B, R, J, TJ, Rows>(device, norms, norm_blocks, t, index);
        score(device, &codes, &queries, &norms, &mut keys, index);
    };

    const {
        assert!(R::SIZE == J::SIZE * Rows::SIZE);
    }
    J::run(valid, |d, index, count| block(d, index, count), device);

    let mut ranks = ScanRanks::<S, KT>::new();
    rank(device, &keys, &mut ranks);
    ops::write_ranks(device, &ranks, out, t);
}

#[derive(Clone, Debug)]
pub(crate) struct BlockSteps<const N: usize>;

impl<const N: usize> AxisName for BlockSteps<N> {
    const NAME: Ident = Ident::J;
    const SIZE: usize = N;
}

pub(crate) trait BlockSchedule: AxisName {
    fn run(valid: [i32; 8], block: impl FnMut(&mut Device, usize, i32), device: &mut Device);
}

// The current compiler resolves SPM scalar array indices before loop unrolling.
impl BlockSchedule for BlockSteps<2> {
    fn run(valid: [i32; 8], mut block: impl FnMut(&mut Device, usize, i32), device: &mut Device) {
        block(device, 0, valid[0]);
        block(device, 1, valid[1]);
    }
}

impl BlockSchedule for BlockSteps<4> {
    fn run(valid: [i32; 8], mut block: impl FnMut(&mut Device, usize, i32), device: &mut Device) {
        BlockSteps::<2>::run(valid, &mut block, device);
        block(device, 2, valid[2]);
        block(device, 3, valid[3]);
    }
}

impl BlockSchedule for BlockSteps<8> {
    fn run(valid: [i32; 8], mut block: impl FnMut(&mut Device, usize, i32), device: &mut Device) {
        BlockSteps::<4>::run(valid, &mut block, device);
        block(device, 4, valid[4]);
        block(device, 5, valid[5]);
        block(device, 6, valid[6]);
        block(device, 7, valid[7]);
    }
}

pub(crate) struct TileUnroll<const N: usize>;

pub(crate) trait TileSchedule {
    fn run<T: AxisName>(tile: impl FnMut(usize));
}

impl TileSchedule for TileUnroll<1> {
    fn run<T: AxisName>(mut tile: impl FnMut(usize)) {
        const {
            assert!(T::SIZE == 1);
        }
        tile(0);
    }
}

impl TileSchedule for TileUnroll<2> {
    fn run<T: AxisName>(mut tile: impl FnMut(usize)) {
        const {
            assert!(T::SIZE % 2 == 0);
        }
        for p in 0..T::SIZE / 2 {
            tile(2 * p + 0);
            tile(2 * p + 1);
        }
    }
}

impl TileSchedule for TileUnroll<4> {
    fn run<T: AxisName>(mut tile: impl FnMut(usize)) {
        const {
            assert!(T::SIZE % 4 == 0);
        }
        for p in 0..T::SIZE / 4 {
            tile(4 * p + 0);
            tile(4 * p + 1);
            tile(4 * p + 2);
            tile(4 * p + 3);
        }
    }
}

fn scan_tiles<T: AxisName, S: AxisName, KT: AxisName, Schedule: TileSchedule>(
    device: &mut Device,
    mut tile: impl FnMut(&mut Device, &mut ScanOutput<T, S, KT>, usize),
) -> ScanOutput<T, S, KT> {
    let mut out = ScanOutput::new();
    Schedule::run::<T>(|t| tile(device, &mut out, t));
    out
}

mod axes {
    use furiosa_opt_std::prelude::*;

    axes![
        ShardBlocks = 1,
        QueryRows = 1,
        Width = 1,
        TopK = 1,
        UnitRows = 1,
        RowGroups = 1,
        GroupSize = 1,
        UnitSlots = 1,
        TileBlockOffsets = 1
    ];
}

use std::marker::PhantomData;

#[derive(Clone, Debug)]
pub(crate) struct Axis<Name, const SIZE: usize>(PhantomData<Name>);

impl<Name: AxisName, const SIZE: usize> AxisName for Axis<Name, SIZE> {
    const NAME: Ident = Name::NAME;
    const SIZE: usize = SIZE;
}

pub(crate) trait Codec {
    type Code: MaterializableScalar;
    type Query: MaterializableScalar + FetchCast<Self::Query>;
    const E2M1: bool;

    fn score<S: AxisName, K: AxisName, R: AxisName, J: AxisName, Rows: Count>(
        device: &mut Device,
        codes: &BlockCodes<Self::Code, R, K, Rows>,
        queries: &QueryTrf<Self::Query, S, K>,
        norms: &BlockNorms<R, Rows>,
        keys: &mut ScanKeys<S, R>,
        index: usize,
        shift: i32,
    );
}

pub(crate) struct Int8;

impl Codec for Int8 {
    type Code = i8;
    type Query = i8;
    const E2M1: bool = false;

    fn score<S: AxisName, K: AxisName, R: AxisName, J: AxisName, Rows: Count>(
        device: &mut Device,
        codes: &BlockCodes<i8, R, K, Rows>,
        queries: &QueryTrf<i8, S, K>,
        norms: &BlockNorms<R, Rows>,
        keys: &mut ScanKeys<S, R>,
        index: usize,
        shift: i32,
    ) {
        score_i8::<S, K, R, J, Rows>(device, codes, queries, norms, keys, index, shift);
    }
}

pub(crate) struct E2M1;

impl Codec for E2M1 {
    type Code = f4e2m1;
    type Query = f8e4m3;
    const E2M1: bool = true;

    fn score<S: AxisName, K: AxisName, R: AxisName, J: AxisName, Rows: Count>(
        device: &mut Device,
        codes: &BlockCodes<f4e2m1, R, K, Rows>,
        queries: &QueryTrf<f8e4m3, S, K>,
        norms: &BlockNorms<R, Rows>,
        keys: &mut ScanKeys<S, R>,
        index: usize,
        shift: i32,
    ) {
        score_e2m1::<S, K, R, J, Rows>(device, codes, queries, norms, keys, index, shift);
    }
}

pub(crate) trait Ranking {
    fn rank<S: AxisName, R: AxisName, KT: AxisName>(
        device: &mut Device,
        keys: &ScanKeys<S, R>,
        ranks: &mut ScanRanks<S, KT>,
    );
}

pub(crate) struct AllRows;
pub(crate) struct Grouped<const GROUPS: usize, const SIZE: usize>;

impl Ranking for AllRows {
    fn rank<S: AxisName, R: AxisName, KT: AxisName>(
        device: &mut Device,
        keys: &ScanKeys<S, R>,
        ranks: &mut ScanRanks<S, KT>,
    ) {
        ops::rank_list(device, keys, ranks);
    }
}

// One winner per group. Layout creation shuffles nearby rows within each list.
impl<const GROUPS: usize, const SIZE: usize> Ranking for Grouped<GROUPS, SIZE> {
    fn rank<S: AxisName, R: AxisName, KT: AxisName>(
        device: &mut Device,
        keys: &ScanKeys<S, R>,
        ranks: &mut ScanRanks<S, KT>,
    ) {
        let groups = group_keys::<
            S,
            R,
            Axis<axes::RowGroups, GROUPS>,
            Axis<axes::GroupSize, SIZE>,
            _,
            _,
        >(device, keys);
        ops::rank_list(device, &groups, ranks);
    }
}

/// Shard storage and per-unit block geometry for a quantized IVF list-scan kernel.
pub(crate) trait BaseShape {
    /// Quantization codec (`Int8` or `E2M1`).
    type Codec: Codec;
    /// Padded vector width (dimensions per row; hardware axis `K`).
    type Width: AxisName;
    /// Number of row blocks per HBM shard (hardware axis `B`).
    type ShardBlocks: AxisName;
    /// Total rows scanned by one work unit (`UnitBlocks * BlockRows`; hardware axis `R`).
    type UnitRows: AxisName;
    /// Consecutive blocks scanned per work unit (hardware axis `J`).
    type UnitBlocks: BlockSchedule;
    /// Rows per block (broadcast count inside `R % BlockRows`).
    type BlockRows: Count;
    /// Right-shift applied to raw `i32` dot products before packing into 22-bit keys.
    const SCORE_SHIFT: i32;
}

/// Concrete [`BaseShape`] parameterized by codec and shard/unit geometry.
pub(crate) struct Base<
    Codec,
    const WIDTH: usize,
    const SHARD_BLOCKS: usize,
    const BLOCK_ROWS: usize,
    const UNIT_BLOCKS: usize,
    const UNIT_ROWS: usize,
    const SCORE_SHIFT: i32,
>(PhantomData<Codec>);

impl<
    C: Codec,
    const WIDTH: usize,
    const SHARD_BLOCKS: usize,
    const BLOCK_ROWS: usize,
    const UNIT_BLOCKS: usize,
    const UNIT_ROWS: usize,
    const SCORE_SHIFT: i32,
> BaseShape
    for Base<C, { WIDTH }, { SHARD_BLOCKS }, BLOCK_ROWS, UNIT_BLOCKS, { UNIT_ROWS }, SCORE_SHIFT>
where
    BlockSteps<UNIT_BLOCKS>: BlockSchedule,
{
    type Codec = C;
    type Width = Axis<axes::Width, { WIDTH }>;
    type ShardBlocks = Axis<axes::ShardBlocks, { SHARD_BLOCKS }>;
    type UnitRows = Axis<axes::UnitRows, { UNIT_ROWS }>;
    type UnitBlocks = BlockSteps<UNIT_BLOCKS>;
    type BlockRows = Broadcast<BLOCK_ROWS>;
    const SCORE_SHIFT: i32 = SCORE_SHIFT;
}

pub(crate) trait LaunchShape: AxisName {
    type BlockAxis: AxisName;
    type Schedule: TileSchedule;
}

#[derive(Clone, Debug)]
pub(crate) struct Launch<const TILES: usize, const BLOCK_OFFSETS: usize, const UNROLL: usize>;

impl<const TILES: usize, const BLOCK_OFFSETS: usize, const UNROLL: usize> AxisName
    for Launch<TILES, BLOCK_OFFSETS, UNROLL>
{
    const NAME: Ident = Ident::T;
    const SIZE: usize = TILES;
}

impl<const TILES: usize, const BLOCK_OFFSETS: usize, const UNROLL: usize> LaunchShape
    for Launch<TILES, BLOCK_OFFSETS, UNROLL>
where
    TileUnroll<UNROLL>: TileSchedule,
{
    type BlockAxis = Axis<axes::TileBlockOffsets, BLOCK_OFFSETS>;
    type Schedule = TileUnroll<UNROLL>;
}

/// Full compile-time configuration for an IVF list-scan kernel entry point.
pub(crate) trait ScanProfile: AxisName {
    /// Shard/block geometry and quantization codec.
    type Base: BaseShape;
    /// In-unit key ranking strategy (`AllRows` or `Grouped`).
    type Rank: Ranking;
    /// Maximum query rows per batch (hardware axis `I`).
    type QueryRows: AxisName;
    /// Query slots processed per work unit (hardware axis `S`).
    type UnitSlots: AxisName;
    /// Top-k candidate keys emitted per query slot (hardware axis `KT`).
    type TopK: AxisName;
    /// Tile/unroll launch geometry for full launches.
    type Full: LaunchShape;
    /// Tile/unroll launch geometry for tail launches.
    type Tail: LaunchShape;
}

/// Concrete [`ScanProfile`] combining a [`BaseShape`], ranking mode, launch shapes,
/// query batch capacity (`QUERIES`), query slots per unit (`SLOTS`), emitted keys per slot (`TOPK`),
/// and a unique SDK registry identifier (`REGISTRY_ID`).
pub(crate) struct Profile<
    Base,
    Rank,
    Full,
    Tail,
    const QUERIES: usize,
    const SLOTS: usize,
    const TOPK: usize,
    const REGISTRY_ID: usize,
>(PhantomData<(Base, Rank, Full, Tail)>);

impl<
    Base,
    Rank,
    Full,
    Tail,
    const QUERIES: usize,
    const SLOTS: usize,
    const TOPK: usize,
    const REGISTRY_ID: usize,
> Clone for Profile<Base, Rank, Full, Tail, QUERIES, SLOTS, TOPK, REGISTRY_ID>
{
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<
    Base,
    Rank,
    Full,
    Tail,
    const QUERIES: usize,
    const SLOTS: usize,
    const TOPK: usize,
    const REGISTRY_ID: usize,
> std::fmt::Debug for Profile<Base, Rank, Full, Tail, QUERIES, SLOTS, TOPK, REGISTRY_ID>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ScanProfile").field(&REGISTRY_ID).finish()
    }
}

// The SDK uses AxisName::SIZE as the registry key for a type parameter on a device entry.
impl<
    Base: 'static,
    Rank: 'static,
    Full: 'static,
    Tail: 'static,
    const QUERIES: usize,
    const SLOTS: usize,
    const TOPK: usize,
    const REGISTRY_ID: usize,
> AxisName for Profile<Base, Rank, Full, Tail, QUERIES, SLOTS, TOPK, REGISTRY_ID>
{
    const NAME: Ident = Ident::I;
    const SIZE: usize = REGISTRY_ID;
}

impl<
    Base: BaseShape + 'static,
    Rank: Ranking + 'static,
    Full: LaunchShape,
    Tail: LaunchShape,
    const QUERIES: usize,
    const SLOTS: usize,
    const TOPK: usize,
    const REGISTRY_ID: usize,
> ScanProfile for Profile<Base, Rank, Full, Tail, QUERIES, SLOTS, TOPK, REGISTRY_ID>
{
    type Base = Base;
    type Rank = Rank;
    type QueryRows = Axis<axes::QueryRows, QUERIES>;
    type UnitSlots = Axis<axes::UnitSlots, SLOTS>;
    type TopK = Axis<axes::TopK, TOPK>;
    type Full = Full;
    type Tail = Tail;
}

// The tile axis identifies both the profile and the launch when DeviceFn is selected.
pub(crate) struct Tiles<P, L>(PhantomData<(P, L)>);

impl<P, L> Clone for Tiles<P, L> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<P, L: LaunchShape> std::fmt::Debug for Tiles<P, L> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Tiles").field(&L::SIZE).finish()
    }
}

impl<P: 'static, L: LaunchShape + 'static> AxisName for Tiles<P, L> {
    const NAME: Ident = Ident::T;
    const SIZE: usize = L::SIZE;
}

type Data<P> = <P as ScanProfile>::Base;
type Encoding<P> = <Data<P> as BaseShape>::Codec;
pub(crate) type Code<P> = <Encoding<P> as Codec>::Code;
pub(crate) type Query<P> = <Encoding<P> as Codec>::Query;
pub(crate) type Width<P> = <Data<P> as BaseShape>::Width;
pub(crate) type ShardBlocks<P> = <Data<P> as BaseShape>::ShardBlocks;
type UnitRows<P> = <Data<P> as BaseShape>::UnitRows;
pub(crate) type UnitBlocks<P> = <Data<P> as BaseShape>::UnitBlocks;
type BlockRows<P> = <Data<P> as BaseShape>::BlockRows;
pub(crate) type BaseMap<P> = m![
    { Symbol<ShardBlocks<P>> },
    { Symbol<UnitRows<P>> } % ({ BlockRows<P> }),
    { Symbol<Width<P>> }
];
pub(crate) type NormMap<P> = m![
    { Symbol<ShardBlocks<P>> },
    { Symbol<UnitRows<P>> } % ({ BlockRows<P> })
];
pub(crate) type Full<P> = <P as ScanProfile>::Full;
pub(crate) type Tail<P> = <P as ScanProfile>::Tail;
pub(crate) type BlockAxis<L> = <L as LaunchShape>::BlockAxis;

pub(crate) const fn rows<P: ScanProfile>() -> usize {
    BlockRows::<P>::SIZE
}
pub(crate) const fn score_shift<P: ScanProfile>() -> u32 {
    Data::<P>::SCORE_SHIFT as u32
}
pub(crate) const fn e2m1<P: ScanProfile>() -> bool {
    Encoding::<P>::E2M1
}

#[device(chip = 1)]
pub(crate) fn scan<P: ScanProfile, L: LaunchShape>(
    device: &mut Device,
    q: &HbmTensor<Query<P>, Chip, m![{ Symbol<P::QueryRows> }, { Symbol<Width<P>> }]>,
    base: &HbmTensor<Code<P>, Chip, BaseMap<P>>,
    norms: &HbmTensor<i32, Chip, NormMap<P>>,
    blocks: &HbmTensor<i32, Chip, m![{ Symbol<BlockAxis<L>> }, TileUnits]>,
    norm_blocks: &HbmTensor<i32, Chip, m![{ Symbol<BlockAxis<L>> }, TileUnits]>,
    slots: &HbmTensor<i32, Chip, m![{ Symbol<Tiles<P, L>> }, TileUnits, { Symbol<P::UnitSlots> }]>,
    v0: &HbmScalar<i32>,
    v1: &HbmScalar<i32>,
    v2: &HbmScalar<i32>,
    v3: &HbmScalar<i32>,
    v4: &HbmScalar<i32>,
    v5: &HbmScalar<i32>,
    v6: &HbmScalar<i32>,
    v7: &HbmScalar<i32>,
) -> ScanOutput<Tiles<P, L>, P::UnitSlots, P::TopK> {
    const {
        assert!(BlockAxis::<L>::SIZE == L::SIZE * UnitBlocks::<P>::SIZE);
        assert!(Full::<P>::SIZE != Tail::<P>::SIZE);
    }
    let valid = read_valid(device, [v0, v1, v2, v3, v4, v5, v6, v7]);
    scan_tiles::<Tiles<P, L>, P::UnitSlots, P::TopK, L::Schedule>(device, |device, out, t| {
        scan_tile::<
            Code<P>,
            Query<P>,
            P::QueryRows,
            Width<P>,
            ShardBlocks<P>,
            UnitRows<P>,
            UnitBlocks<P>,
            P::UnitSlots,
            P::TopK,
            Tiles<P, L>,
            BlockAxis<L>,
            BlockRows<P>,
            _,
            _,
        >(
            device,
            q,
            base,
            norms,
            blocks,
            norm_blocks,
            slots,
            valid,
            out,
            t,
            |d, codes, q, norms, keys, j| {
                Encoding::<P>::score::<P::UnitSlots, Width<P>, UnitRows<P>, UnitBlocks<P>, BlockRows<P>>(
                    d,
                    codes,
                    q,
                    norms,
                    keys,
                    j,
                    Data::<P>::SCORE_SHIFT,
                );
            },
            |d, keys, ranks| P::Rank::rank::<P::UnitSlots, UnitRows<P>, P::TopK>(d, keys, ranks),
        );
    })
}

type I8K128B6144 = Base<Int8, 128, 6144, 256, 2, 512, 5>;
type I8K128B49152 = Base<Int8, 128, 49152, 256, 2, 512, 5>;
type I8K960B24576 = Base<Int8, 960, 24576, 64, 8, 512, 8>;
type I8K1536B40960 = Base<Int8, 1536, 40960, 32, 8, 256, 9>;
type I8K384B12288 = Base<Int8, 384, 12288, 128, 4, 512, 4>;
type I8K768B24576 = Base<Int8, 768, 24576, 64, 8, 512, 8>;
type F4K1536B20480 = Base<E2M1, 1536, 20480, 64, 4, 256, 3>;
type F4K960B12288 = Base<E2M1, 960, 12288, 128, 4, 512, 0>;
type F4K3072B20480 = Base<E2M1, 3072, 20480, 32, 4, 128, 3>;
type F4K4096B20480 = Base<E2M1, 4096, 20480, 16, 8, 128, 3>;

pub(crate) type I8K128B6144Q4096 =
    Profile<I8K128B6144, AllRows, Launch<8, 16, 2>, Launch<2, 4, 2>, 4096, 32, 10, 1>;
pub(crate) type I8K128B49152Q4096 =
    Profile<I8K128B49152, Grouped<128, 4>, Launch<16, 32, 2>, Launch<2, 4, 2>, 4096, 16, 6, 2>;
pub(crate) type I8K960B24576Q1024 =
    Profile<I8K960B24576, AllRows, Launch<8, 64, 2>, Launch<2, 16, 2>, 1024, 32, 10, 3>;
pub(crate) type I8K1536B40960Q1024 =
    Profile<I8K1536B40960, AllRows, Launch<8, 64, 2>, Launch<2, 16, 2>, 1024, 16, 10, 4>;
pub(crate) type I8K960B24576Q4096 =
    Profile<I8K960B24576, AllRows, Launch<16, 128, 2>, Launch<10, 80, 2>, 4096, 64, 6, 5>;
pub(crate) type I8K1536B40960Q4096 =
    Profile<I8K1536B40960, AllRows, Launch<8, 64, 2>, Launch<2, 16, 2>, 4096, 16, 10, 6>;
pub(crate) type I8K384B12288Q1024 =
    Profile<I8K384B12288, AllRows, Launch<8, 32, 2>, Launch<2, 8, 2>, 1024, 32, 10, 7>;
pub(crate) type I8K128B6144Q64 =
    Profile<I8K128B6144, AllRows, Launch<2, 4, 2>, Launch<1, 2, 1>, 64, 8, 10, 8>;
pub(crate) type I8K128B49152Q64 =
    Profile<I8K128B49152, Grouped<128, 4>, Launch<2, 4, 2>, Launch<1, 2, 1>, 64, 8, 6, 9>;
pub(crate) type I8K960B24576Q64 =
    Profile<I8K960B24576, AllRows, Launch<2, 16, 2>, Launch<1, 8, 1>, 64, 8, 10, 10>;
pub(crate) type I8K1536B40960Q64 =
    Profile<I8K1536B40960, AllRows, Launch<2, 16, 2>, Launch<1, 8, 1>, 64, 8, 10, 11>;
pub(crate) type F4K1536B20480Q1024 =
    Profile<F4K1536B20480, AllRows, Launch<8, 32, 4>, Launch<2, 8, 2>, 1024, 16, 10, 12>;
pub(crate) type F4K1536B20480Q64 =
    Profile<F4K1536B20480, AllRows, Launch<2, 8, 2>, Launch<1, 4, 1>, 64, 8, 10, 13>;
pub(crate) type F4K960B12288Q1024 =
    Profile<F4K960B12288, AllRows, Launch<8, 32, 2>, Launch<2, 8, 2>, 1024, 32, 10, 14>;
pub(crate) type F4K960B12288Q64 =
    Profile<F4K960B12288, AllRows, Launch<2, 8, 2>, Launch<1, 4, 1>, 64, 8, 10, 15>;
pub(crate) type I8K960B24576Q8192 =
    Profile<I8K960B24576, AllRows, Launch<16, 128, 2>, Launch<10, 80, 2>, 8192, 64, 6, 16>;
pub(crate) type I8K768B24576Q1024 =
    Profile<I8K768B24576, AllRows, Launch<8, 64, 2>, Launch<2, 16, 2>, 1024, 32, 10, 17>;
pub(crate) type I8K768B24576Q64 =
    Profile<I8K768B24576, AllRows, Launch<2, 16, 2>, Launch<1, 8, 1>, 64, 8, 10, 18>;
pub(crate) type F4K3072B20480Q1024 =
    Profile<F4K3072B20480, AllRows, Launch<8, 32, 4>, Launch<2, 8, 2>, 1024, 8, 10, 19>;
pub(crate) type F4K3072B20480Q64 =
    Profile<F4K3072B20480, AllRows, Launch<2, 8, 2>, Launch<1, 4, 1>, 64, 8, 10, 20>;
pub(crate) type F4K4096B20480Q1024 =
    Profile<F4K4096B20480, AllRows, Launch<8, 64, 2>, Launch<2, 16, 2>, 1024, 8, 10, 21>;
pub(crate) type F4K4096B20480Q64 =
    Profile<F4K4096B20480, AllRows, Launch<2, 16, 2>, Launch<1, 8, 1>, 64, 8, 10, 22>;
pub(crate) type I8K128B6144Q8192 =
    Profile<I8K128B6144, AllRows, Launch<16, 32, 2>, Launch<4, 8, 2>, 8192, 64, 10, 23>;

const _: () = {
    const IDS: [usize; 23] = [
        I8K128B6144Q4096::SIZE,
        I8K128B49152Q4096::SIZE,
        I8K960B24576Q1024::SIZE,
        I8K1536B40960Q1024::SIZE,
        I8K960B24576Q4096::SIZE,
        I8K1536B40960Q4096::SIZE,
        I8K384B12288Q1024::SIZE,
        I8K128B6144Q64::SIZE,
        I8K128B49152Q64::SIZE,
        I8K960B24576Q64::SIZE,
        I8K1536B40960Q64::SIZE,
        F4K1536B20480Q1024::SIZE,
        F4K1536B20480Q64::SIZE,
        F4K960B12288Q1024::SIZE,
        F4K960B12288Q64::SIZE,
        I8K960B24576Q8192::SIZE,
        I8K768B24576Q1024::SIZE,
        I8K768B24576Q64::SIZE,
        F4K3072B20480Q1024::SIZE,
        F4K3072B20480Q64::SIZE,
        F4K4096B20480Q1024::SIZE,
        F4K4096B20480Q64::SIZE,
        I8K128B6144Q8192::SIZE,
    ];
    let mut i = 0;
    while i < IDS.len() {
        let mut j = i + 1;
        while j < IDS.len() {
            assert!(IDS[i] != IDS[j], "duplicate SDK registry profile ID");
            j += 1;
        }
        i += 1;
    }
};
