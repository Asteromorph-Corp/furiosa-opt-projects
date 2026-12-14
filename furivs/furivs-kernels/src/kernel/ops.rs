//! Shared device operations composed inside RNGD kernels.

use furiosa_opt_std::prelude::*;

axes![
    BroadcastLanes = 16,
    TileUnits = 512
];

pub type Chip = m![1];
pub(super) type UnitCluster = m![TileUnits / 256];
pub(super) type UnitSlice = m![TileUnits % 256];

pub(super) type BroadcastNorm<Chip, Cluster, Slice, Lanes> =
    DmTensor<f32, Chip, Cluster, Slice, m![Lanes]>;
pub(super) type QueryTrf<Scalar, UnitSlots, Dim> =
    TrfTensor<Scalar, Chip, UnitCluster, UnitSlice, m![UnitSlots % 8], m![UnitSlots / 8, Dim]>;
pub(super) type BlockCodes<Scalar, UnitRows, Dim, BlockRows> =
    DmTensor<Scalar, Chip, UnitCluster, UnitSlice, m![UnitRows % ({ BlockRows }), Dim]>;
pub(super) type BlockNorms<UnitRows, BlockRows> =
    VrfTensor<i32, Chip, UnitCluster, UnitSlice, m![UnitRows % ({ BlockRows })]>;
pub(super) type ScanKeys<UnitSlots, UnitRows> =
    DmTensor<i32, Chip, UnitCluster, UnitSlice, m![UnitSlots / 8, UnitRows, UnitSlots % 8]>;
pub(super) type ScanRanks<UnitSlots, TopK> =
    DmTensor<i32, Chip, UnitCluster, UnitSlice, m![UnitSlots / 8, TopK, UnitSlots % 8]>;
pub(super) type ScanOutput<LaunchTiles, UnitSlots, TopK> =
    HbmTensor<i32, Chip, m![LaunchTiles, TileUnits, UnitSlots / 8, TopK, UnitSlots % 8]>;

/// Sums squares for one complete row per slice and copies the result to all eight lanes.
pub(super) fn slice_norm_sq<Chip: M, Cluster: M, Slice: M, Dim: AxisName, Lanes: AxisName>(
    device: &mut Device,
    values: &DmTensor<f32, Chip, Cluster, Slice, m![Dim]>,
) -> BroadcastNorm<Chip, Cluster, Slice, Lanes> {
    const {
        assert!(Dim::SIZE > 0 && Dim::SIZE % 8 == 0 && Lanes::SIZE == 8);
    }
    // DM DMA broadcasts at least eight bytes. Reduce two copies so the statistic
    // is a contiguous pair of identical f32s, then repeat that pair into eight lanes.
    let repeated: DmTensor<f32, Chip, Cluster, Slice, m![BroadcastLanes % 2, Dim]> =
        values.to_dm(&mut device.tdma);
    let pair: DmTensor<f32, Chip, Cluster, Slice, m![BroadcastLanes % 2]> = device
        .main
        .begin(repeated.view())
        .fetch::<m![BroadcastLanes % 2, Dim / 8], m![Dim % 8]>()
        .collect::<m![BroadcastLanes % 2, Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![BroadcastLanes % 2, Dim / 4], m![Dim % 4]>()
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode00,
            0.0f32,
        )
        .vector_intra_slice_reduce::<Dim, m![BroadcastLanes % 2], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![1], m![BroadcastLanes % 2 # 8]>()
        .commit_trim::<m![BroadcastLanes % 2]>()
        .commit();
    // SAFETY: both mappings hold two contiguous f32s per slice.
    let pair = unsafe { pair.reshape::<Chip, Cluster, Slice, m![Lanes % 2]>() };
    pair.to_dm(&mut device.tdma)
}

/// Extracts the top `TopK` keys per query slot via `TopK` masked intra-slice min passes.
/// Output ranks store negated keys (`-key`) in ascending order (rank 0 is minus the largest key).
pub(super) fn rank_list<
    UnitSlots: AxisName,
    UnitRows: AxisName,
    TopK: AxisName,
    Cluster: M,
    Slice: M,
>(
    device: &mut Device,
    keys: &DmTensor<i32, Chip, Cluster, Slice, m![UnitSlots / 8, UnitRows, UnitSlots % 8]>,
    ranks: &mut DmTensor<i32, Chip, Cluster, Slice, m![UnitSlots / 8, TopK, UnitSlots % 8]>,
) {
    // Rank 0: minus the largest key.
    device
        .main
        .begin(keys.view())
        .fetch::<m![UnitSlots / 8, UnitRows], m![UnitSlots % 8]>()
        .collect::<m![UnitSlots / 8, UnitRows], m![UnitSlots % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp_with_mode(FxpBinaryOp::SubFxpSat, BinaryArgMode::Mode10, 0)
        .vector_narrow_split::<m![UnitSlots / 8, UnitRows, UnitSlots / 4 % 2], m![UnitSlots % 4]>()
        .vector_intra_slice_reduce::<UnitRows, m![UnitSlots / 8, UnitSlots / 4 % 2], m![UnitSlots % 4]>(
            IntraSliceReduceOpI32::Min,
        )
        .vector_widen_concat::<m![UnitSlots / 8], m![UnitSlots % 8]>()
        .vector_final()
        .commit_trim::<m![UnitSlots % 8]>()
        .commit_view(
            ranks
                .view_mut()
                .tile::<m![TopK], 1, m![UnitSlots / 8, 1 #{!} TopK, UnitSlots % 8]>(0),
        );
    // Rank k: minus the largest key below rank k - 1's (`ranks[k - 1]` holds its negation).
    // Device loops start at zero.
    for k in 0..TopK::SIZE - 1 {
        let prev: VrfTensor<i32, Chip, Cluster, Slice, m![UnitSlots / 8, UnitSlots % 8]> = device
            .sub
            .begin(
                ranks
                    .view()
                    .tile::<m![TopK], 1, m![UnitSlots / 8, 1 # TopK, UnitSlots % 8]>(k),
            )
            .fetch::<m![UnitSlots / 8], m![UnitSlots % 8]>()
            .collect::<m![UnitSlots / 8], m![UnitSlots % 8]>()
            .to_vrf();
        device
            .main
            .begin(keys.view())
            .fetch::<m![UnitSlots / 8, UnitRows], m![UnitSlots % 8]>()
            .collect::<m![UnitSlots / 8, UnitRows], m![UnitSlots % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_stash()
            .vector_fxp(FxpBinaryOp::AddFxp, &prev)
            .vector_fxp(FxpBinaryOp::ArithRightShift, 31)
            .vector_fxp(FxpBinaryOp::MulInt, Stash)
            .vector_narrow_split::<m![UnitSlots / 8, UnitRows, UnitSlots / 4 % 2], m![UnitSlots % 4]>()
            .vector_intra_slice_reduce::<UnitRows, m![UnitSlots / 8, UnitSlots / 4 % 2], m![UnitSlots % 4]>(
                IntraSliceReduceOpI32::Min,
            )
            .vector_widen_concat::<m![UnitSlots / 8], m![UnitSlots % 8]>()
            .vector_final()
            .commit_trim::<m![UnitSlots % 8]>()
            .commit_view(
                ranks
                    .view_mut()
                    .tile::<m![TopK], 1, m![UnitSlots / 8, 1 #{!} TopK, UnitSlots % 8]>(k + 1),
            );
    }
}

/// Gathers up to `valid` active units' query slots for one tile and packs them into TRF.
pub(super) fn load_queries<
    Scalar: MaterializableScalar + FetchCast<Scalar>,
    QueryRows: AxisName,
    Dim: AxisName,
    LaunchTiles: AxisName,
    UnitSlots: AxisName,
>(
    device: &mut Device,
    queries: &HbmTensor<Scalar, Chip, m![QueryRows, Dim]>,
    slots: &HbmTensor<i32, Chip, m![LaunchTiles, TileUnits, UnitSlots]>,
    valid: i32,
    tile: usize,
) -> QueryTrf<Scalar, UnitSlots, Dim> {
    let mut offsets = HbmTensor::<i32, Chip, m![TileUnits, UnitSlots]>::new();
    slots
        .view()
        .tile::<m![LaunchTiles], 1, m![1 # LaunchTiles, TileUnits, UnitSlots]>(tile)
        .to_hbm_view(&mut device.tdma, offsets.view_mut());
    let rows: DmTensor<Scalar, Chip, UnitCluster, UnitSlice, m![UnitSlots, Dim]> = queries
        .gather::<m![QueryRows], m![Dim]>()
        .by_byte_offsets::<m![TileUnits, UnitSlots]>(&offsets)
        .sparse_prefix((valid - (tile * TileUnits::SIZE) as i32) * UnitSlots::SIZE as i32)
        .to_dm(&mut device.tdma);
    device
        .sub
        .begin(rows.view())
        .fetch::<m![UnitSlots % 8, UnitSlots / 8], m![Dim]>()
        .fetch_cast::<Scalar>()
        .collect::<m![UnitSlots % 8, UnitSlots / 8, Dim / 32], m![Dim % 32]>()
        .to_trf()
}

/// Gathers one block step of quantized base codes for active units in a tile.
#[allow(clippy::too_many_arguments)]
pub(super) fn load_block_codes<
    Scalar: MaterializableScalar,
    ShardBlocks: AxisName,
    Dim: AxisName,
    UnitRows: AxisName,
    UnitBlocks: AxisName,
    TileBlockOffsets: AxisName,
    BlockRows: Count,
>(
    device: &mut Device,
    base: &HbmTensor<Scalar, Chip, m![ShardBlocks, UnitRows % ({ BlockRows }), Dim]>,
    blocks: &HbmTensor<i32, Chip, m![TileBlockOffsets, TileUnits]>,
    tile: usize,
    block: usize,
    valid: i32,
) -> BlockCodes<Scalar, UnitRows, Dim, BlockRows> {
    let valid = valid - (tile * TileUnits::SIZE) as i32;
    let mut offsets = HbmTensor::<i32, Chip, m![TileUnits]>::new();
    blocks
        .view()
        .tile::<m![TileBlockOffsets], 1, m![1 # TileBlockOffsets, TileUnits]>(
            tile * UnitBlocks::SIZE + block,
        )
        .to_hbm_view(&mut device.tdma, offsets.view_mut());
    base.gather::<m![ShardBlocks], m![UnitRows % ({ BlockRows }), Dim]>()
        .by_byte_offsets::<m![TileUnits]>(&offsets)
        .sparse_prefix(valid)
        .to_dm(&mut device.tdma)
}

/// Gathers one block step of packed row norms into VRF (unused units read the padding norm).
pub(super) fn load_block_norms<
    ShardBlocks: AxisName,
    UnitRows: AxisName,
    UnitBlocks: AxisName,
    TileBlockOffsets: AxisName,
    BlockRows: Count,
>(
    device: &mut Device,
    norms: &HbmTensor<i32, Chip, m![ShardBlocks, UnitRows % ({ BlockRows })]>,
    norm_blocks: &HbmTensor<i32, Chip, m![TileBlockOffsets, TileUnits]>,
    tile: usize,
    block: usize,
) -> BlockNorms<UnitRows, BlockRows> {
    // Unused units read the padding norm, so stale DM codes still produce negative keys.
    let mut norm_offsets = HbmTensor::<i32, Chip, m![TileUnits]>::new();
    norm_blocks
        .view()
        .tile::<m![TileBlockOffsets], 1, m![1 # TileBlockOffsets, TileUnits]>(
            tile * UnitBlocks::SIZE + block,
        )
        .to_hbm_view(&mut device.tdma, norm_offsets.view_mut());
    let norms: DmTensor<i32, Chip, UnitCluster, UnitSlice, m![UnitRows % ({ BlockRows })]> = norms
        .gather::<m![ShardBlocks], m![UnitRows % ({ BlockRows })]>()
        .by_byte_offsets::<m![TileUnits]>(&norm_offsets)
        .to_dm(&mut device.tdma);
    device
        .sub
        .begin(norms.view())
        .fetch::<m![UnitRows % ({ BlockRows }) / 8], m![UnitRows % 8]>()
        .collect::<m![UnitRows % ({ BlockRows }) / 8], m![UnitRows % 8]>()
        .to_vrf()
}

/// Contracts one block of `f4e2m1` base codes against `f8e4m3` queries in TRF into `f32` dot products.
pub(super) fn contract_e2m1<
    UnitSlots: AxisName,
    Dim: AxisName,
    UnitRows: AxisName,
    BlockRows: Count,
    OutMap: M,
>(
    device: &mut Device,
    codes: &BlockCodes<f4e2m1, UnitRows, Dim, BlockRows>,
    queries: &QueryTrf<f8e4m3, UnitSlots, Dim>,
    out: DmTensorViewMut<'_, f32, Chip, UnitCluster, UnitSlice, OutMap>,
) {
    device
        .main
        .begin(codes.view())
        .fetch::<m![UnitSlots / 8, UnitRows % ({ BlockRows })], m![Dim]>()
        .fetch_table_lookup::<f8e4m3>()
        .collect::<m![UnitSlots / 8, UnitRows % ({ BlockRows }), Dim / 32], m![Dim % 32]>()
        .contract_outer::<m![UnitSlots / 8, UnitRows % ({ BlockRows }), Dim / 64], m![Dim % 64], _, _, _>(queries)
        .contract_packet::<m![1]>()
        .contract_time::<m![UnitSlots / 8, UnitRows % ({ BlockRows })]>()
        .contract_lane::<m![UnitSlots / 8, UnitRows % ({ BlockRows })], m![UnitSlots % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![UnitSlots % 8]>()
        .commit_view(out);
}

/// Contracts one block of `f4e2m1` base codes against `f8e4m3` queries and adds `prev` (`f32`) in VRF.
pub(super) fn contract_e2m1_add<
    UnitSlots: AxisName,
    Dim: AxisName,
    UnitRows: AxisName,
    BlockRows: Count,
    OutMap: M,
>(
    device: &mut Device,
    codes: &BlockCodes<f4e2m1, UnitRows, Dim, BlockRows>,
    queries: &QueryTrf<f8e4m3, UnitSlots, Dim>,
    prev: &VrfTensor<
        f32,
        Chip,
        UnitCluster,
        UnitSlice,
        m![UnitSlots / 8, UnitRows % ({ BlockRows }), UnitSlots % 8],
    >,
    out: DmTensorViewMut<'_, f32, Chip, UnitCluster, UnitSlice, OutMap>,
) {
    device
        .main
        .begin(codes.view())
        .fetch::<m![UnitSlots / 8, UnitRows % ({ BlockRows })], m![Dim]>()
        .fetch_table_lookup::<f8e4m3>()
        .collect::<m![UnitSlots / 8, UnitRows % ({ BlockRows }), Dim / 32], m![Dim % 32]>()
        .contract_outer::<m![UnitSlots / 8, UnitRows % ({ BlockRows }), Dim / 64], m![Dim % 64], _, _, _>(queries)
        .contract_packet::<m![1]>()
        .contract_time::<m![UnitSlots / 8, UnitRows % ({ BlockRows })]>()
        .contract_lane::<m![UnitSlots / 8, UnitRows % ({ BlockRows })], m![UnitSlots % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, prev)
        .vector_final()
        .commit_trim::<m![UnitSlots % 8]>()
        .commit_view(out);
}

/// Shifts raw `i32` dot products, subtracts packed row norms, and writes one block step into `keys`.
pub(super) fn pack_fxp_keys<
    UnitSlots: AxisName,
    UnitRows: AxisName,
    UnitBlocks: AxisName,
    BlockRows: Count,
>(
    device: &mut Device,
    raw: &DmTensor<
        i32,
        Chip,
        UnitCluster,
        UnitSlice,
        m![UnitSlots / 8, UnitRows % ({ BlockRows }), UnitSlots % 8],
    >,
    norms: &BlockNorms<UnitRows, BlockRows>,
    keys: &mut ScanKeys<UnitSlots, UnitRows>,
    index: usize,
    shift: i32,
) {
    device
        .main
        .begin(raw.view())
        .fetch::<m![UnitSlots / 8, UnitRows % ({ BlockRows })], m![UnitSlots % 8]>()
        .collect::<m![UnitSlots / 8, UnitRows % ({ BlockRows })], m![UnitSlots % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::ArithRightShift, shift)
        .vector_fxp(FxpBinaryOp::LeftShiftSat, 10)
        .vector_fxp(FxpBinaryOp::SubFxpSat, norms)
        .vector_final()
        .commit_trim::<m![UnitSlots % 8]>()
        .commit_view(keys.view_mut().tile::<
            m![UnitRows / ({ BlockRows })],
            1,
            m![UnitSlots / 8, 1 #{!} UnitBlocks, UnitRows % ({ BlockRows }), UnitSlots % 8],
        >(index));
}

/// Writes one tile of ranked top-k keys from DM to HBM.
pub(super) fn write_ranks<LaunchTiles: AxisName, UnitSlots: AxisName, TopK: AxisName>(
    device: &mut Device,
    ranks: &ScanRanks<UnitSlots, TopK>,
    out: &mut ScanOutput<LaunchTiles, UnitSlots, TopK>,
    tile: usize,
) {
    let view = out.view_mut().tile::<
        m![LaunchTiles],
        1,
        m![1 #{!} LaunchTiles, TileUnits, UnitSlots / 8, TopK, UnitSlots % 8],
    >(tile);
    ranks.view().to_hbm_view(&mut device.tdma, view);
}
