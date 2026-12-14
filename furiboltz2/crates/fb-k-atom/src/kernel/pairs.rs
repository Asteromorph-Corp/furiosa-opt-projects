//! The atom pair embedding of upstream `AtomEncoder` (`boltz/model/modules/encodersv2.py`): `p = c_to_p_q(c)_q +
//! c_to_p_k(c)_k + embed_atompair_ref_pos(d) · v + …` over each query atom's 128 window keys, `p += p_mlp(p)`, and the
//! pair-bias projections of a LayerNorm of `p`. The geometry stays FP32.
use super::ops_atom::{
    AtomWindows, Flits, Lanes, LoadCluster, LoadSlice, PairChannels, PairOutputs, Position, RowCluster, RowSlice, Two,
};
use super::ops_diffusion_attention::window::{Chip, Key, Query};
use super::precision::ConditioningPrecision;
use super::rows::{Rows, add_rows, low_half, round};
use fb_prim::nn::precision::Halves;
use furiosa_opt_std::prelude::*;

pub(crate) type PairMajor<Cluster, Slice, T, X> = DmTensor<T, Chip, Cluster, Slice, m![Query % 8, Key, { X }]>;
pub(crate) type ChannelMajor<Cluster, Slice, T, X> = DmTensor<T, Chip, Cluster, Slice, m![Query % 8, { X }, Key]>;
pub(crate) type Plane<Cluster, Slice> = DmTensor<f32, Chip, Cluster, Slice, m![Query % 8, Key]>;
pub(crate) type KeyWindow<Cluster, Slice, T, X> = DmTensor<T, Chip, Cluster, Slice, m![{ X }, Key]>;
pub(crate) type KeyMask<Cluster, Slice> = DmTensor<f32, Chip, Cluster, Slice, m![Key]>;
pub(crate) type Vector<Cluster, Slice, X> = DmTensor<f32, Chip, Cluster, Slice, m![{ X }]>;
/// 16 → 16 pair weights `[W | 0]` `[PairOutputs, Flits, PairChannels]` in every slice (`model::atom::pack16`).
pub(crate) type PairWeights<Cluster, Slice> = DmTensor<bf16, Chip, Cluster, Slice, m![PairOutputs, Flits, PairChannels]>;
pub(crate) type KeyIndex<Window> = HbmTensor<i32, Chip, m![Window, Query / 8, Key]>;
/// One pair term of every atom `[Window, Query, PairChannels]`, as one launch writes it and the next reads it.
pub(crate) type PairTermRows<Window, T> = HbmTensor<T, Chip, m![Window, Query, PairChannels]>;

fn channel_registers<Cluster: M, Slice: M>(
    device: &mut Device,
    vector: &Vector<Cluster, Slice, m![PairChannels]>,
) -> VrfTensor<f32, Chip, Cluster, Slice, m![PairChannels]> {
    device.sub.begin(vector.view()).fetch::<m![PairChannels / 8], m![PairChannels % 8]>().collect::<m![PairChannels / 8], m![PairChannels % 8]>().to_vrf()
}

fn lane_registers<Cluster: M, Slice: M>(
    device: &mut Device,
    vector: &Vector<Cluster, Slice, m![Lanes]>,
) -> VrfTensor<f32, Chip, Cluster, Slice, m![Lanes]> {
    device.sub.begin(vector.view()).fetch::<m![1], m![Lanes]>().collect::<m![1], m![Lanes]>().to_vrf()
}

pub(crate) fn key_registers<Cluster: M, Slice: M>(
    device: &mut Device,
    mask: &KeyMask<Cluster, Slice>,
) -> VrfTensor<f32, Chip, Cluster, Slice, m![Key]> {
    device.sub.begin(mask.view()).fetch::<m![Key / 8], m![Key % 8]>().collect::<m![Key / 8], m![Key % 8]>().to_vrf()
}

fn plane_registers<Cluster: M, Slice: M>(
    device: &mut Device,
    plane: &Plane<Cluster, Slice>,
) -> VrfTensor<f32, Chip, Cluster, Slice, m![Query % 8, Key]> {
    device
        .sub
        .begin(plane.view())
        .fetch::<m![Query % 8, Key / 8], m![Key % 8]>()
        .collect::<m![Query % 8, Key / 8], m![Key % 8]>()
        .to_vrf()
}

pub(crate) fn query_channel_registers<Cluster: M, Slice: M>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, f32, m![PairChannels]>,
) -> VrfTensor<f32, Chip, Cluster, Slice, m![Query % 8, PairChannels]> {
    device
        .sub
        .begin(rows.view())
        .fetch::<m![Query % 8, PairChannels / 8], m![PairChannels % 8]>()
        .collect::<m![Query % 8, PairChannels / 8], m![PairChannels % 8]>()
        .to_vrf()
}

fn pair_channel_registers<Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    weights: &DmTensor<bf16, Chip, Cluster, Slice, m![PairChannels, Width]>,
) -> TrfTensor<bf16, Chip, Cluster, Slice, m![PairChannels % 8], m![PairChannels / 8, Width]> {
    device
        .sub
        .begin(weights.view())
        .fetch::<m![PairChannels % 8, PairChannels / 8, Width / 16], m![Width % 16]>()
        .collect::<m![PairChannels % 8, PairChannels / 8, Width / 16], m![Width % 16]>()
        .to_trf()
}

/// The contraction of BF16 atom rows `$rows` against the 128 → 16 weights, FP32 sums.
macro_rules! pair_channel_sums {
    ($device:expr, $rows:expr, $weights:expr, $width:ident) => {
        $device
            .main
            .begin($rows.view())
            .fetch::<m![Query % 8, $width / 16], m![$width % 16]>()
            .collect::<m![Query % 8, $width / 16], m![$width % 16]>()
            .contract_outer::<m![Query % 8, $width / 32, PairChannels / 8], m![$width % 32], _, _, _>(&$weights)
            .contract_packet::<m![1]>()
            .contract_time::<m![Query % 8, PairChannels / 8]>()
            .contract_lane::<m![Query % 8, PairChannels / 8], m![PairChannels % 8]>(LaneMode::Interleaved)
    };
}

/// `bf16(x · Wᵀ)` of BF16 atom rows, 128 → 16 pair channels (`c_to_p_trans_q` and `_k`): FP32 sums rounded once.
pub(crate) fn project_pair_channels<Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Width]>,
    weights: &DmTensor<bf16, Chip, Cluster, Slice, m![PairChannels, Width]>,
) -> Rows<Cluster, Slice, bf16, m![PairChannels]> {
    let weights = pair_channel_registers(device, weights);
    pair_channel_sums!(device, rows, weights, Width)
        .cast::<bf16, m![PairChannels % 8 # 16]>()
        .commit_trim::<m![PairChannels % 8]>()
        .commit()
}

/// `x · Wᵀ` of BF16 atom rows, 128 → 16 pair channels, the FP32 sums unrounded.
fn project_pair_channel_sums<Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    rows: &Rows<Cluster, Slice, bf16, m![Width]>,
    weights: &DmTensor<bf16, Chip, Cluster, Slice, m![PairChannels, Width]>,
) -> Rows<Cluster, Slice, f32, m![PairChannels]> {
    let weights = pair_channel_registers(device, weights);
    pair_channel_sums!(device, rows, weights, Width).commit_trim::<m![PairChannels % 8]>().commit()
}

/// `x · Wᵀ` of atom rows, 128 → 16 pair channels, to FP32 precision from the halves of `x` and `W`.
pub(crate) fn project_pair_channels_halves<Cluster: M, Slice: M, Width: AxisName>(
    device: &mut Device,
    (high, low): (&Rows<Cluster, Slice, bf16, m![Width]>, &Rows<Cluster, Slice, bf16, m![Width]>),
    weights: &Halves<DmTensor<bf16, Chip, Cluster, Slice, m![PairChannels, Width]>>,
) -> Rows<Cluster, Slice, f32, m![PairChannels]> {
    three_product_sum!(device, (high, low), (&weights.high, &weights.low), project_pair_channel_sums, add_rows)
}

pub(crate) fn position_registers<Cluster: M, Slice: M>(
    device: &mut Device,
    weights: &DmTensor<bf16, Chip, Cluster, Slice, m![PairChannels, Position]>,
) -> TrfTensor<bf16, Chip, Cluster, Slice, m![PairChannels % 8], m![PairChannels / 8, Position]> {
    device
        .sub
        .begin(weights.view())
        .fetch::<m![PairChannels % 8, PairChannels / 8, Position / 16], m![Position % 16]>()
        .collect::<m![PairChannels % 8, PairChannels / 8, Position / 16], m![Position % 16]>()
        .to_trf()
}

/// `x · W_posᵀ` in FP32, `W_pos` zero-padded to `[16, 32]`; no rounding.
pub(crate) fn project_position<Cluster: M, Slice: M>(
    device: &mut Device,
    position: &Rows<Cluster, Slice, bf16, m![Position]>,
    weights: &TrfTensor<bf16, Chip, Cluster, Slice, m![PairChannels % 8], m![PairChannels / 8, Position]>,
) -> Rows<Cluster, Slice, f32, m![PairChannels]> {
    device
        .main
        .begin(position.view())
        .fetch::<m![Query % 8, Position / 16], m![Position % 16]>()
        .collect::<m![Query % 8, Position / 16], m![Position % 16]>()
        .contract_outer::<m![Query % 8, Position / 32, PairChannels / 8], m![Position % 32], _, _, _>(weights)
        .contract_packet::<m![1]>()
        .contract_time::<m![Query % 8, PairChannels / 8]>()
        .contract_lane::<m![Query % 8, PairChannels / 8], m![PairChannels % 8]>(LaneMode::Interleaved)
        .commit_trim::<m![PairChannels % 8]>()
        .commit()
}

/// `−(a + b)` of FP32 rows `[Query % 8, PairChannels]`.
fn negated_sum<Cluster: M, Slice: M>(
    device: &mut Device,
    lhs: &Rows<Cluster, Slice, f32, m![PairChannels]>,
    rhs: &Rows<Cluster, Slice, f32, m![PairChannels]>,
) -> Rows<Cluster, Slice, f32, m![PairChannels]> {
    device
        .main
        .begin_interleaved::<Two, _, _, _, _, _>(lhs.view(), rhs.view())
        .fetch::<m![Query % 8, PairChannels / 8, Two], m![PairChannels % 8]>()
        .collect::<m![Query % 8, PairChannels / 8, Two], m![PairChannels % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Two, m![Query % 8, PairChannels / 8]>()
        .vector_narrow_split::<m![Query % 8, PairChannels / 4], m![PairChannels % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0)
        .vector_widen_concat::<m![Query % 8, PairChannels / 8], m![PairChannels % 8]>()
        .vector_final()
        .commit_trim::<m![PairChannels % 8]>()
        .commit()
}

/// `W_pos · pos_hi` and `W_pos · pos_lo` of the FP32 position's BF16 halves, whose sum is `W_pos · pos` (BF16 `W_pos`).
pub(crate) fn position_projections<Cluster: M, Slice: M>(
    device: &mut Device,
    position: &Rows<Cluster, Slice, f32, m![Position]>,
    weights: &DmTensor<bf16, Chip, Cluster, Slice, m![PairChannels, Position]>,
) -> (Rows<Cluster, Slice, f32, m![PairChannels]>, Rows<Cluster, Slice, f32, m![PairChannels]>) {
    let weights = position_registers(device, weights);
    let high = round(device, position);
    let low = low_half(device, position, &high);
    (project_position(device, &high, &weights), project_position(device, &low, &weights))
}

/// `W_hi · pos_hi` and `W_hi · pos_lo + W_lo · pos_hi` of the halves, whose sum is `W_pos · pos` to FP32 precision.
pub(crate) fn position_projections_halves<Cluster: M, Slice: M>(
    device: &mut Device,
    position: &Rows<Cluster, Slice, f32, m![Position]>,
    weights: &Halves<DmTensor<bf16, Chip, Cluster, Slice, m![PairChannels, Position]>>,
) -> (Rows<Cluster, Slice, f32, m![PairChannels]>, Rows<Cluster, Slice, f32, m![PairChannels]>) {
    let (high_weights, low_weights) = (position_registers(device, &weights.high), position_registers(device, &weights.low));
    let high = round(device, position);
    let low = low_half(device, position, &high);
    let high_term = project_position(device, &high, &high_weights);
    let low_term = project_position(device, &low, &high_weights);
    let low_weight_term = project_position(device, &high, &low_weights);
    (high_term, add_rows(device, &low_term, &low_weight_term))
}

/// Each atom's position projections `(key, query)`: the key side `W_pos · pos + w_mask`, the query side `−W_pos · pos`,
/// from the two parts of `W_pos · pos` the precision projects ([`ConditioningPrecision::position_projections`]).
pub(crate) fn position_terms<Cluster: M, Slice: M>(
    device: &mut Device,
    (high_term, low_term): (Rows<Cluster, Slice, f32, m![PairChannels]>, Rows<Cluster, Slice, f32, m![PairChannels]>),
    mask_weight: &Vector<Cluster, Slice, m![PairChannels]>,
) -> (Rows<Cluster, Slice, f32, m![PairChannels]>, Rows<Cluster, Slice, f32, m![PairChannels]>) {
    let query = negated_sum(device, &high_term, &low_term);
    let mask_weight = channel_registers(device, mask_weight);
    let key: Rows<Cluster, Slice, f32, m![PairChannels]> = device
        .main
        .begin_interleaved::<Two, _, _, _, _, _>(high_term.view(), low_term.view())
        .fetch::<m![Query % 8, PairChannels / 8, Two], m![PairChannels % 8]>()
        .collect::<m![Query % 8, PairChannels / 8, Two], m![PairChannels % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Two, m![Query % 8, PairChannels / 8]>()
        .vector_narrow_split::<m![Query % 8, PairChannels / 4], m![PairChannels % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![Query % 8, PairChannels / 8], m![PairChannels % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, &mask_weight)
        .vector_final()
        .commit_trim::<m![PairChannels % 8]>()
        .commit();
    (key, query)
}

/// Each window's 128 key rows of an FP32 pair-term table, channel-major. The DMA writes whole rows (8-byte aligned
/// strides on the NPU); the transpose engine turns them channel-major, two rows at a time for FP32.
pub(crate) fn gather_keys<Window: AtomWindows>(
    device: &mut Device,
    table: &PairTermRows<Window, f32>,
    index: &KeyIndex<Window>,
) -> KeyWindow<RowCluster<Window>, RowSlice<Window>, f32, m![PairChannels]> {
    let rows: DmTensor<f32, Chip, RowCluster<Window>, RowSlice<Window>, m![Key, PairChannels]> = table
        .gather::<m![Window, Query], m![PairChannels]>()
        .by_byte_offsets::<m![Window, Query / 8, Key]>(index)
        .to_dm(&mut device.tdma);
    device
        .main
        .begin(rows.view())
        .fetch::<m![Key / 2, PairChannels / 8, Key % 2], m![PairChannels % 8]>()
        .collect::<m![Key / 2, PairChannels / 8, Key % 2], m![PairChannels % 8]>()
        .transpose::<m![Key / 2, PairChannels / 8, PairChannels % 8], m![Key % 2 # 8]>()
        .commit_trim::<m![Key % 2]>()
        .commit()
}

/// Each window's 128 key rows of a BF16 pair-term table, channel-major, four rows at a time.
pub(crate) fn gather_keys_bf16<Window: AtomWindows>(
    device: &mut Device,
    table: &PairTermRows<Window, bf16>,
    index: &KeyIndex<Window>,
) -> KeyWindow<RowCluster<Window>, RowSlice<Window>, bf16, m![PairChannels]> {
    let rows: DmTensor<bf16, Chip, RowCluster<Window>, RowSlice<Window>, m![Key, PairChannels]> = table
        .gather::<m![Window, Query], m![PairChannels]>()
        .by_byte_offsets::<m![Window, Query / 8, Key]>(index)
        .to_dm(&mut device.tdma);
    device
        .main
        .begin(rows.view())
        .fetch::<m![Key / 4, PairChannels / 8, Key % 4], m![PairChannels % 8]>()
        .collect::<m![Key / 4, PairChannels / 8, Key % 4], m![PairChannels % 8 # 16]>()
        .transpose::<m![Key / 4, PairChannels / 8, PairChannels % 8], m![Key % 4 # 16]>()
        .commit_trim::<m![Key % 4]>()
        .commit()
}

/// Each window's 128 key-geometry rows `[x, y, z, 1, code, 1, 0, 0]`, lanes first.
pub(crate) fn gather_geometry<Window: AtomWindows>(
    device: &mut Device,
    table: &HbmTensor<f32, Chip, m![{ <Window as AtomWindows>::GeometryRows }, Lanes]>,
    index: &KeyIndex<Window>,
) -> KeyWindow<RowCluster<Window>, RowSlice<Window>, f32, m![Lanes]> {
    let rows: DmTensor<f32, Chip, RowCluster<Window>, RowSlice<Window>, m![Key, Lanes]> = table
        .gather::<m![{ <Window as AtomWindows>::GeometryRows }], m![Lanes]>()
        .by_byte_offsets::<m![Window, Query / 8, Key]>(index)
        .to_dm(&mut device.tdma);
    device
        .main
        .begin(rows.view())
        .fetch::<m![Key / 2, Key % 2], m![Lanes]>()
        .collect::<m![Key / 2, Key % 2], m![Lanes]>()
        .transpose::<m![Key / 2, Lanes], m![Key % 2 # 8]>()
        .commit_trim::<m![Key % 2]>()
        .commit()
}

/// `Σ_g select_g · (key_g − query_g)²` over the eight geometry lanes, as a stream the two planes finish
/// differently. A macro, not a function: the stream would cross a call.
macro_rules! geometry_sum {
    ($device:expr, $keys:expr, $queries:expr, $select:expr) => {{
        let queries: VrfTensor<f32, Chip, Cluster, Slice, m![Query % 8, Lanes]> = $device
            .sub
            .begin($queries.view())
            .fetch::<m![Query % 8], m![Lanes]>()
            .collect::<m![Query % 8], m![Lanes]>()
            .to_vrf();
        let select = lane_registers($device, $select);
        $device
            .main
            .begin($keys.view())
            .fetch::<m![Query % 8, Key / 8, Lanes], m![Key % 8]>()
            .collect::<m![Query % 8, Key / 8, Lanes], m![Key % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Query % 8, Key / 8, Lanes, Key / 4 % 2], m![Key % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &queries)
            .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul0), BinaryArgMode::Mode00, 0.0f32)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &select)
            .vector_intra_slice_reduce::<Lanes, m![Query % 8, Key / 8, Key / 4 % 2], m![Key % 4]>(
                IntraSliceReduceOpF32::Add,
            )
    }};
}

/// `1 / (1 + |d|²)` for each pair, from key rows `[x, y, z, 1, code_k, 1, 0, 0]`, query rows
/// `[x, y, z, 0, code_q, 0, 0, 0]` and `select = (1, 1, 1, 1, 0, 0, 0, 0)`.
fn inverse_distance<Cluster: M, Slice: M>(
    device: &mut Device,
    keys: &KeyWindow<Cluster, Slice, f32, m![Lanes]>,
    queries: &Rows<Cluster, Slice, f32, m![Lanes]>,
    select: &Vector<Cluster, Slice, m![Lanes]>,
) -> Plane<Cluster, Slice> {
    geometry_sum!(device, keys, queries, select)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_concat::<m![Query % 8, Key / 8], m![Key % 8]>()
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit()
}

/// `v = max(0, 1 − (code_k − code_q)²)` for each pair with `select = (0, 0, 0, 0, −1, 1, 0, 0)`: 1 when both atoms
/// are valid and share a residue, else 0.
fn same_residue<Cluster: M, Slice: M>(
    device: &mut Device,
    keys: &KeyWindow<Cluster, Slice, f32, m![Lanes]>,
    queries: &Rows<Cluster, Slice, f32, m![Lanes]>,
    select: &Vector<Cluster, Slice, m![Lanes]>,
) -> Plane<Cluster, Slice> {
    geometry_sum!(device, keys, queries, select)
        .vector_widen_concat::<m![Query % 8, Key / 8], m![Key % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit()
}

/// `lhs $op rhs` of two FP32 channel-major pair tensors: one interleaved stream, combined by the FP ALU.
macro_rules! zip_pairs {
    ($device:expr, $lhs:expr, $rhs:expr, $op:expr) => {
        $device
            .main
            .begin_interleaved::<Two, _, _, _, _, _>($lhs.view(), $rhs.view())
            .fetch::<m![Query % 8, PairChannels, Key / 8, Two], m![Key % 8]>()
            .collect::<m![Query % 8, PairChannels, Key / 8, Two], m![Key % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Two, m![Query % 8, PairChannels, Key / 8]>()
            .vector_narrow_split::<m![Query % 8, PairChannels, Key / 8, Key / 4 % 2], m![Key % 4]>()
            .vector_fp_zip($op)
            .vector_widen_concat::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
            .vector_final()
            .commit_trim::<m![Key % 8]>()
            .commit()
    };
}

pub(crate) fn add_pairs<Cluster: M, Slice: M>(
    device: &mut Device,
    lhs: &ChannelMajor<Cluster, Slice, f32, m![PairChannels]>,
    rhs: &ChannelMajor<Cluster, Slice, f32, m![PairChannels]>,
) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
    zip_pairs!(device, lhs, rhs, FpBinaryOp::AddF)
}

fn subtract_pairs<Cluster: M, Slice: M>(
    device: &mut Device,
    lhs: &ChannelMajor<Cluster, Slice, f32, m![PairChannels]>,
    rhs: &ChannelMajor<Cluster, Slice, f32, m![PairChannels]>,
) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
    zip_pairs!(device, lhs, rhs, FpBinaryOp::SubF)
}

fn relu_pairs<Cluster: M, Slice: M>(
    device: &mut Device,
    pairs: &ChannelMajor<Cluster, Slice, f32, m![PairChannels]>,
) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
    device
        .main
        .begin(pairs.view())
        .fetch::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .collect::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, 0f32)
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit()
}

/// `x[q, key] · s[c]`: a plane broadcast over the channels and scaled per channel.
fn plane_times_channels<Cluster: M, Slice: M>(
    device: &mut Device,
    plane: &Plane<Cluster, Slice>,
    scale: &Vector<Cluster, Slice, m![PairChannels]>,
) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
    let scale = channel_registers(device, scale);
    device
        .main
        .begin(plane.view())
        .fetch::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .collect::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Query % 8, PairChannels, Key / 8, Key / 4 % 2], m![Key % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale)
        .vector_widen_concat::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit()
}

/// `x[q, key] · s[q, c]`: a plane broadcast over the channels and scaled per query and channel.
fn plane_times_query_channels<Cluster: M, Slice: M>(
    device: &mut Device,
    plane: &Plane<Cluster, Slice>,
    scale: &Rows<Cluster, Slice, f32, m![PairChannels]>,
) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
    let scale = query_channel_registers(device, scale);
    device
        .main
        .begin(plane.view())
        .fetch::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .collect::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Query % 8, PairChannels, Key / 8, Key / 4 % 2], m![Key % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale)
        .vector_widen_concat::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit()
}

pub(crate) struct PairInputs<'a, Cluster: M, Slice: M, T: Scalar> {
    /// Each key's geometry row `[x, y, z, 1, code, 1, 0, 0]`.
    pub key_geometry: &'a KeyWindow<Cluster, Slice, f32, m![Lanes]>,
    /// Each key's position term `W_pos · bf16(pos) + w_mask`.
    pub key_position: &'a KeyWindow<Cluster, Slice, f32, m![PairChannels]>,
    pub key_conditioning: &'a KeyWindow<Cluster, Slice, T, m![PairChannels]>,
    /// 1 for keys inside the input, 0 past it.
    pub key_in_range: &'a KeyMask<Cluster, Slice>,
    /// Each query's geometry row `[x, y, z, 0, code, 0, 0, 0]`.
    pub query_geometry: &'a Rows<Cluster, Slice, f32, m![Lanes]>,
    /// Each query's position term `−W_pos · pos`.
    pub query_position: &'a Rows<Cluster, Slice, f32, m![PairChannels]>,
    pub query_conditioning: &'a Rows<Cluster, Slice, T, m![PairChannels]>,
    pub select_distance: &'a Vector<Cluster, Slice, m![Lanes]>,
    pub select_residue: &'a Vector<Cluster, Slice, m![Lanes]>,
    pub distance_weight: &'a Vector<Cluster, Slice, m![PairChannels]>,
}

/// `p0 = v · (KW_key + dn · w_dist) + ((in_range · ck_key + v · QWN_query) + cq_query)`, FP32 channel-major: upstream's
/// `embed_atompair_ref_pos(d) · v`, `embed_atompair_ref_dist(1 / (1 + |d|²)) · v`, `embed_atompair_mask(v) · v` and
/// the two `c_to_p_trans` terms, in upstream's order of additions. The conditioning terms are precision `P`'s.
pub(crate) fn initial_pairs<Cluster: M, Slice: M, P: ConditioningPrecision>(
    device: &mut Device,
    inputs: &PairInputs<'_, Cluster, Slice, P::Stored>,
) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
    let inverse = inverse_distance(device, inputs.key_geometry, inputs.query_geometry, inputs.select_distance);
    let same = same_residue(device, inputs.key_geometry, inputs.query_geometry, inputs.select_residue);
    let distance = plane_times_channels(device, &inverse, inputs.distance_weight);
    let key_position: ChannelMajor<Cluster, Slice, f32, m![PairChannels]> = device
        .main
        .begin(inputs.key_position.view())
        .fetch::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .collect::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .commit_trim::<m![Key % 8]>()
        .commit();
    let geometry: ChannelMajor<Cluster, Slice, f32, m![PairChannels]> = {
        let same = plane_registers(device, &same);
        device
            .main
            .begin_interleaved::<Two, _, _, _, _, _>(key_position.view(), distance.view())
            .fetch::<m![Query % 8, PairChannels, Key / 8, Two], m![Key % 8]>()
            .collect::<m![Query % 8, PairChannels, Key / 8, Two], m![Key % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Two, m![Query % 8, PairChannels, Key / 8]>()
            .vector_narrow_split::<m![Query % 8, PairChannels, Key / 8, Key / 4 % 2], m![Key % 4]>()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &same)
            .vector_widen_concat::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
            .vector_final()
            .commit_trim::<m![Key % 8]>()
            .commit()
    };
    let query_position = plane_times_query_channels(device, &same, inputs.query_position);
    let key_conditioning = P::key_conditioning_pairs(device, inputs.key_conditioning, inputs.key_in_range);
    let conditioning: ChannelMajor<Cluster, Slice, f32, m![PairChannels]> = {
        let query_conditioning = P::query_conditioning_registers(device, inputs.query_conditioning);
        device
            .main
            .begin_interleaved::<Two, _, _, _, _, _>(key_conditioning.view(), query_position.view())
            .fetch::<m![Query % 8, PairChannels, Key / 8, Two], m![Key % 8]>()
            .collect::<m![Query % 8, PairChannels, Key / 8, Two], m![Key % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Two, m![Query % 8, PairChannels, Key / 8]>()
            .vector_narrow_split::<m![Query % 8, PairChannels, Key / 8, Key / 4 % 2], m![Key % 4]>()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &query_conditioning)
            .vector_final()
            .commit_trim::<m![Key % 8]>()
            .commit()
    };
    add_pairs(device, &geometry, &conditioning)
}

/// `in_range · ck_key` for every query, channel-major FP32, from a window's 128 key terms `$keys` in `$element`.
macro_rules! mask_key_terms {
    ($device:expr, $keys:expr, $in_range:expr, bf16) => {
        mask_key_terms!(
            @mask
            $device,
            $device
                .main
                .begin($keys.view())
                .fetch::<m![Query % 8, PairChannels, Key / 16], m![Key % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>(),
            $in_range
        )
    };
    ($device:expr, $keys:expr, $in_range:expr, f32) => {
        mask_key_terms!(
            @mask
            $device,
            $device
                .main
                .begin($keys.view())
                .fetch::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
                .collect::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>(),
            $in_range
        )
    };
    (@mask $device:expr, $stream:expr, $in_range:expr) => {{
        let in_range = key_registers($device, $in_range);
        $stream
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Query % 8, PairChannels, Key / 8, Key / 4 % 2], m![Key % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &in_range)
            .vector_widen_concat::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
            .vector_final()
            .commit_trim::<m![Key % 8]>()
            .commit()
    }};
}

/// The keys' BF16 `c_to_p_trans_k` terms masked by range, channel-major FP32 (the fast precision's).
pub(crate) fn masked_key_conditioning<Cluster: M, Slice: M>(
    device: &mut Device,
    keys: &KeyWindow<Cluster, Slice, bf16, m![PairChannels]>,
    in_range: &KeyMask<Cluster, Slice>,
) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
    mask_key_terms!(device, keys, in_range, bf16)
}

/// The keys' FP32 `c_to_p_trans_k` terms masked by range, channel-major (the faithful precision's).
pub(crate) fn masked_key_conditioning_f32<Cluster: M, Slice: M>(
    device: &mut Device,
    keys: &KeyWindow<Cluster, Slice, f32, m![PairChannels]>,
    in_range: &KeyMask<Cluster, Slice>,
) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
    mask_key_terms!(device, keys, in_range, f32)
}

/// Pair-major BF16 `[Query % 8, Key, PairChannels]` to channel-major FP32, exact.
pub(crate) fn to_channel_major<Cluster: M, Slice: M>(
    device: &mut Device,
    pairs: &PairMajor<Cluster, Slice, bf16, m![PairChannels]>,
) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
    let transposed: ChannelMajor<Cluster, Slice, bf16, m![PairChannels]> = device
        .main
        .begin(pairs.view())
        .fetch::<m![Query % 8, Key / 4, PairChannels / 8, Key % 4], m![PairChannels % 8]>()
        .collect::<m![Query % 8, Key / 4, PairChannels / 8, Key % 4], m![PairChannels % 8 # 16]>()
        .transpose::<m![Query % 8, Key / 4, PairChannels / 8, PairChannels % 8], m![Key % 4 # 16]>()
        .commit_trim::<m![Key % 4]>()
        .commit();
    device
        .sub
        .begin(transposed.view())
        .fetch::<m![Query % 8, PairChannels, Key / 16], m![Key % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .commit_trim::<m![Key % 8]>()
        .commit()
}

/// Pair-major FP32 `[Query % 8, Key, PairChannels]` to channel-major, two rows at a time as [`gather_keys`] turns them.
pub(crate) fn to_channel_major_f32<Cluster: M, Slice: M>(
    device: &mut Device,
    pairs: &PairMajor<Cluster, Slice, f32, m![PairChannels]>,
) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
    device
        .main
        .begin(pairs.view())
        .fetch::<m![Query % 8, Key / 2, PairChannels / 8, Key % 2], m![PairChannels % 8]>()
        .collect::<m![Query % 8, Key / 2, PairChannels / 8, Key % 2], m![PairChannels % 8]>()
        .transpose::<m![Query % 8, Key / 2, PairChannels / 8, PairChannels % 8], m![Key % 2 # 8]>()
        .commit_trim::<m![Key % 2]>()
        .commit()
}

/// The two BF16 halves `bf16(x)` and `bf16(x − bf16(x))` of channel-major FP32 pairs, pair-major for a contraction.
fn pair_halves<Cluster: M, Slice: M>(
    device: &mut Device,
    pairs: &ChannelMajor<Cluster, Slice, f32, m![PairChannels]>,
) -> (PairMajor<Cluster, Slice, bf16, m![PairChannels]>, PairMajor<Cluster, Slice, bf16, m![PairChannels]>) {
    let high = to_pair_major(device, pairs);
    let widened = to_channel_major(device, &high);
    let remainder = subtract_pairs(device, pairs, &widened);
    (high, to_pair_major(device, &remainder))
}

/// `bf16(x)` of channel-major FP32 pairs, turned pair-major for a contraction.
pub(crate) fn to_pair_major<Cluster: M, Slice: M>(
    device: &mut Device,
    pairs: &ChannelMajor<Cluster, Slice, f32, m![PairChannels]>,
) -> PairMajor<Cluster, Slice, bf16, m![PairChannels]> {
    device
        .main
        .begin(pairs.view())
        .fetch::<m![Query % 8, Key / 8, PairChannels / 4, PairChannels % 4], m![Key % 8]>()
        .collect::<m![Query % 8, Key / 8, PairChannels / 4, PairChannels % 4], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Key % 8 # 16]>()
        .transpose::<m![Query % 8, Key / 8, PairChannels / 4, Key % 8], m![PairChannels % 4 # 16]>()
        .commit_trim::<m![PairChannels % 4]>()
        .commit()
}

/// `bf16(max(x, 0))` of channel-major FP32 pairs, turned pair-major for a contraction.
fn relu_to_pair_major<Cluster: M, Slice: M>(
    device: &mut Device,
    pairs: &ChannelMajor<Cluster, Slice, f32, m![PairChannels]>,
) -> PairMajor<Cluster, Slice, bf16, m![PairChannels]> {
    device
        .main
        .begin(pairs.view())
        .fetch::<m![Query % 8, Key / 8, PairChannels / 4, PairChannels % 4], m![Key % 8]>()
        .collect::<m![Query % 8, Key / 8, PairChannels / 4, PairChannels % 4], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, 0f32)
        .vector_final()
        .cast::<bf16, m![Key % 8 # 16]>()
        .transpose::<m![Query % 8, Key / 8, PairChannels / 4, Key % 8], m![PairChannels % 4 # 16]>()
        .commit_trim::<m![PairChannels % 4]>()
        .commit()
}

/// 16 → 16 pair weights in the tensor registers: each pair's channels are read twice (`Flits`, a time broadcast).
fn pair_weight_registers<Cluster: M, Slice: M>(
    device: &mut Device,
    weights: &PairWeights<Cluster, Slice>,
) -> TrfTensor<bf16, Chip, Cluster, Slice, m![PairOutputs % 8], m![PairOutputs / 8, Flits, PairChannels]> {
    device
        .sub
        .begin(weights.view())
        .fetch::<m![PairOutputs % 8, PairOutputs / 8, Flits], m![PairChannels]>()
        .collect::<m![PairOutputs % 8, PairOutputs / 8, Flits], m![PairChannels]>()
        .to_trf()
}

/// The contraction of pair-major BF16 pairs `$pairs` against 16 → 16 weights, FP32 sums.
macro_rules! pair_sums {
    ($device:expr, $pairs:expr, $weights:expr) => {
        $device
            .main
            .begin($pairs.view())
            .fetch::<m![Query % 8, Key, Flits], m![PairChannels]>()
            .collect::<m![Query % 8, Key, Flits], m![PairChannels]>()
            .contract_outer::<m![Query % 8, Key, PairOutputs / 8], m![Flits, PairChannels], _, _, _>(&$weights)
            .contract_packet::<m![1]>()
            .contract_time::<m![Query % 8, Key, PairOutputs / 8]>()
            .contract_lane::<m![Query % 8, Key, PairOutputs / 8], m![PairOutputs % 8]>(LaneMode::Interleaved)
    };
}

/// `bf16(x · Wᵀ)` of pair-major BF16 pairs, 16 → 16 channels: FP32 sums rounded once.
pub(crate) fn project_pairs<Cluster: M, Slice: M>(
    device: &mut Device,
    pairs: &PairMajor<Cluster, Slice, bf16, m![PairChannels]>,
    weights: &PairWeights<Cluster, Slice>,
) -> PairMajor<Cluster, Slice, bf16, m![PairChannels]> {
    let weights = pair_weight_registers(device, weights);
    let output: PairMajor<Cluster, Slice, bf16, m![PairOutputs]> = pair_sums!(device, pairs, weights)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![PairOutputs % 8 # 16]>()
        .commit_trim::<m![PairOutputs % 8]>()
        .commit();
    // SAFETY: the 16 outputs are the next layer's 16 inputs.
    unsafe { output.reshape::<Chip, Cluster, Slice, m![Query % 8, Key, PairChannels]>() }
}

/// `bf16(max(x · Wᵀ, 0))` of pair-major BF16 pairs, 16 → 16 channels: FP32 sums, ReLU in FP32, rounded once.
fn project_pairs_relu<Cluster: M, Slice: M>(
    device: &mut Device,
    pairs: &PairMajor<Cluster, Slice, bf16, m![PairChannels]>,
    weights: &PairWeights<Cluster, Slice>,
) -> PairMajor<Cluster, Slice, bf16, m![PairChannels]> {
    let weights = pair_weight_registers(device, weights);
    let output: PairMajor<Cluster, Slice, bf16, m![PairOutputs]> = pair_sums!(device, pairs, weights)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, 0f32)
        .vector_final()
        .cast::<bf16, m![PairOutputs % 8 # 16]>()
        .commit_trim::<m![PairOutputs % 8]>()
        .commit();
    // SAFETY: the 16 outputs are the next layer's 16 inputs.
    unsafe { output.reshape::<Chip, Cluster, Slice, m![Query % 8, Key, PairChannels]>() }
}

/// `p = p0 + p_mlp(p0)` with `p_mlp = (ReLU, Linear 16 → 16) × 3`, each Linear rounding to BF16 as upstream.
pub(crate) fn pair_mlp<Cluster: M, Slice: M>(
    device: &mut Device,
    p0: &ChannelMajor<Cluster, Slice, f32, m![PairChannels]>,
    weights: [&PairWeights<Cluster, Slice>; 3],
) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
    let hidden = relu_to_pair_major(device, p0);
    let hidden = project_pairs_relu(device, &hidden, weights[0]);
    let hidden = project_pairs_relu(device, &hidden, weights[1]);
    let hidden = project_pairs(device, &hidden, weights[2]);
    let update = to_channel_major(device, &hidden);
    add_pairs(device, p0, &update)
}

/// `x · Wᵀ` of pair-major BF16 pairs, 16 → 16 channels, the FP32 sums unrounded and turned channel-major.
fn project_pair_sums<Cluster: M, Slice: M>(
    device: &mut Device,
    pairs: &PairMajor<Cluster, Slice, bf16, m![PairChannels]>,
    weights: &PairWeights<Cluster, Slice>,
) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
    let weights = pair_weight_registers(device, weights);
    let output: PairMajor<Cluster, Slice, f32, m![PairOutputs]> =
        pair_sums!(device, pairs, weights).commit_trim::<m![PairOutputs % 8]>().commit();
    // SAFETY: the 16 outputs are the next layer's 16 inputs.
    let output = unsafe { output.reshape::<Chip, Cluster, Slice, m![Query % 8, Key, PairChannels]>() };
    to_channel_major_f32(device, &output)
}

/// `x · Wᵀ` of channel-major FP32 pairs, 16 → 16 channels, to FP32 precision from the halves of `x` and `W`.
fn project_pairs_halves<Cluster: M, Slice: M>(
    device: &mut Device,
    pairs: &ChannelMajor<Cluster, Slice, f32, m![PairChannels]>,
    weights: &Halves<PairWeights<Cluster, Slice>>,
) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
    let (high, low) = pair_halves(device, pairs);
    three_product_sum!(device, (&high, &low), (&weights.high, &weights.low), project_pair_sums, add_pairs)
}

/// `p + p_mlp(p)` in FP32 (the faithful precision's): each of the three Linears from the halves of its input and
/// weight, the ReLUs in FP32.
pub(crate) fn pair_mlp_halves<Cluster: M, Slice: M>(
    device: &mut Device,
    p0: &ChannelMajor<Cluster, Slice, f32, m![PairChannels]>,
    weights: [&Halves<PairWeights<Cluster, Slice>>; 3],
) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
    let hidden = relu_pairs(device, p0);
    let hidden = project_pairs_halves(device, &hidden, weights[0]);
    let hidden = relu_pairs(device, &hidden);
    let hidden = project_pairs_halves(device, &hidden, weights[1]);
    let hidden = relu_pairs(device, &hidden);
    let update = project_pairs_halves(device, &hidden, weights[2]);
    add_pairs(device, p0, &update)
}

/// `(p − mean) / sqrt(var + 1e-5)` over the 16 pair channels, FP32 statistics, shared by every bias head.
pub(crate) fn normalize_pairs<Cluster: M, Slice: M>(
    device: &mut Device,
    pairs: &ChannelMajor<Cluster, Slice, f32, m![PairChannels]>,
) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
    let mean: Plane<Cluster, Slice> = device
        .main
        .begin(pairs.view())
        .fetch::<m![Query % 8, Key / 8, PairChannels], m![Key % 8]>()
        .collect::<m![Query % 8, Key / 8, PairChannels], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Query % 8, Key / 8, PairChannels, Key / 4 % 2], m![Key % 4]>()
        .vector_intra_slice_reduce::<PairChannels, m![Query % 8, Key / 8, Key / 4 % 2], m![Key % 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(16f32)
        .vector_widen_concat::<m![Query % 8, Key / 8], m![Key % 8]>()
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit();
    let centred: ChannelMajor<Cluster, Slice, f32, m![PairChannels]> = {
        let mean = plane_registers(device, &mean);
        device
            .main
            .begin(pairs.view())
            .fetch::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
            .collect::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Query % 8, PairChannels, Key / 8, Key / 4 % 2], m![Key % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &mean)
            .vector_widen_concat::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
            .vector_final()
            .commit_trim::<m![Key % 8]>()
            .commit()
    };
    let variance: Plane<Cluster, Slice> = device
        .main
        .begin(centred.view())
        .fetch::<m![Query % 8, Key / 8, PairChannels], m![Key % 8]>()
        .collect::<m![Query % 8, Key / 8, PairChannels], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Query % 8, Key / 8, PairChannels, Key / 4 % 2], m![Key % 4]>()
        .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul0), BinaryArgMode::Mode00, 0.0f32)
        .vector_intra_slice_reduce::<PairChannels, m![Query % 8, Key / 8, Key / 4 % 2], m![Key % 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(16f32)
        .vector_widen_concat::<m![Query % 8, Key / 8], m![Key % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, 1e-5f32)
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit();
    let reciprocal: Plane<Cluster, Slice> = device
        .main
        .begin(variance.view())
        .fetch::<m![Query % 8, Key / 8], m![Key % 8]>()
        .collect::<m![Query % 8, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Query % 8, Key / 8, Key / 4 % 2], m![Key % 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_concat::<m![Query % 8, Key / 8], m![Key % 8]>()
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit();
    let reciprocal = plane_registers(device, &reciprocal);
    device
        .main
        .begin(centred.view())
        .fetch::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .collect::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Query % 8, PairChannels, Key / 8, Key / 4 % 2], m![Key % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &reciprocal)
        .vector_widen_concat::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit()
}

/// `bf16(p̂ · γ + β)` of normalized pairs, pair-major for a bias projection.
pub(crate) fn affine_pairs<Cluster: M, Slice: M>(
    device: &mut Device,
    normalized: &ChannelMajor<Cluster, Slice, f32, m![PairChannels]>,
    gamma: &Vector<Cluster, Slice, m![PairChannels]>,
    beta: &Vector<Cluster, Slice, m![PairChannels]>,
) -> PairMajor<Cluster, Slice, bf16, m![PairChannels]> {
    let gamma = channel_registers(device, gamma);
    let beta = channel_registers(device, beta);
    let scaled: ChannelMajor<Cluster, Slice, f32, m![PairChannels]> = device
        .main
        .begin(normalized.view())
        .fetch::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .collect::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Query % 8, PairChannels, Key / 8, Key / 4 % 2], m![Key % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &gamma)
        .vector_fp_binary(FpBinaryOp::AddF, &beta)
        .vector_widen_concat::<m![Query % 8, PairChannels, Key / 8], m![Key % 8]>()
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit();
    to_pair_major(device, &scaled)
}

/// `bf16(LayerNorm(p))` over the 16 pair channels, pair-major for a bias projection.
pub(crate) fn norm_pairs<Cluster: M, Slice: M>(
    device: &mut Device,
    pairs: &ChannelMajor<Cluster, Slice, f32, m![PairChannels]>,
    gamma: &Vector<Cluster, Slice, m![PairChannels]>,
    beta: &Vector<Cluster, Slice, m![PairChannels]>,
) -> PairMajor<Cluster, Slice, bf16, m![PairChannels]> {
    let normalized = normalize_pairs(device, pairs);
    affine_pairs(device, &normalized, gamma, beta)
}

/// Item `slot` of a stacked HBM tensor `[Stack, Item]` loaded into every slice of a window count's rows.
pub(crate) fn load_slot<Window: AtomWindows, T: MaterializableScalar, Stack: AxisName, Item: M>(
    device: &mut Device,
    stack: &HbmTensor<T, Chip, m![Stack, { Item }]>,
    slot: usize,
) -> DmTensor<T, Chip, RowCluster<Window>, RowSlice<Window>, Item> {
    // SAFETY: the broadcast placement holds the same bytes as the row placement.
    unsafe {
        stack
            .view()
            .tile::<m![Stack], 1, m![1 # Stack, { Item }]>(slot)
            .to_dm::<LoadCluster<Window>, LoadSlice<Window>, Item>(&mut device.tdma)
            .reshape()
    }
}

pub(crate) fn load_all<Window: AtomWindows, T: MaterializableScalar, Item: M>(
    device: &mut Device,
    tensor: &HbmTensor<T, Chip, Item>,
) -> DmTensor<T, Chip, RowCluster<Window>, RowSlice<Window>, Item> {
    // SAFETY: the broadcast placement holds the same bytes as the row placement.
    unsafe { tensor.to_dm::<LoadCluster<Window>, LoadSlice<Window>, Item>(&mut device.tdma).reshape() }
}
