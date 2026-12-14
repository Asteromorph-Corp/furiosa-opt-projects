//! The token transformer's weight-streaming projections: a slice's BF16 rows are cached once in the tensor registers
//! and each weight is streamed past them on a ring of 32 slices (the switch broadcasts every piece of the group's
//! weight around the ring). BF16 products are summed in FP32 over all inputs; a transpose turns the output-major rows
//! back into the channel shard.
use super::{Groups, Lanes, Rows, Shard, Stored, Streamed};
use crate::kernel::ops_diffusion_step_layout::{Ch, Chip, Grp, Hid};
use furiosa_opt_std::prelude::*;

axes![Outputs = 48, Up = 96, Gathered = 768, RingOuter = 16, RingInner = 2];

pub type RingCluster = m![Grp / 8];
pub type RingSlice = m![Grp % 8, RingOuter, RingInner];

/// An element of rows on the ring slices: BF16, or FP32 in faithful; it fixes how a row splits into 32-byte packets.
pub trait RowElement: MaterializableScalar {
    type Packets: M;
    type Packet: M;
    const ZERO: Self;
}

impl RowElement for bf16 {
    type Packets = m![Outputs / 16];
    type Packet = m![Outputs % 16];
    const ZERO: Self = bf16::from_f32(0.);
}

impl RowElement for f32 {
    type Packets = m![Outputs / 8];
    type Packet = m![Outputs % 8];
    const ZERO: Self = 0.;
}

pub type WeightShape = m![Grp, Outputs % 2, Ch / 96, Ch / 16 % 2, Outputs / 2, Ch / 32 % 3, Ch % 16];
pub type Weight = HbmTensor<bf16, Chip, WeightShape>;
pub type BiasShape = m![Grp, Outputs];
pub type GatheredWeightShape =
    m![Grp, Outputs % 2, Gathered / 96, Gathered / 16 % 2, Outputs / 2, Gathered / 32 % 3, Gathered % 16];

pub type RowCache<R, Input> =
    TrfTensor<bf16, Chip, RingCluster, RingSlice, m![{ Lanes<R> } # 8], m![{ Streamed<R> }, Input]>;
pub type RingRows<R, Output, T> = DmTensor<T, Chip, RingCluster, RingSlice, m![Output, { Stored<R> }]>;
pub type GatheredRows<R, Element> = DmTensor<bf16, Chip, RingCluster, m![Grp % 8, { super::Ring<R> }], Element>;

pub fn pack_weights<T: Clone>(values: &[T]) -> eyre::Result<Vec<T>> {
    eyre::ensure!(values.len() == 768 * 768, "expected a 768 × 768 weight");
    let mut packed = Vec::with_capacity(values.len());
    for group in 0..16 {
        for output_parity in 0..2 {
            for input_block in 0..8 {
                for input_half in 0..2 {
                    for output_pair in 0..24 {
                        for input_third in 0..3 {
                            for input in 0..16 {
                                let output = group * 48 + output_pair * 2 + output_parity;
                                let column = input_block * 96 + input_third * 32 + input_half * 16 + input;
                                packed.push(values[output * 768 + column].clone());
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(packed)
}

pub fn pack_gathered_weights<T: Clone>(values: &[T]) -> eyre::Result<Vec<T>> {
    eyre::ensure!(values.len() == 768 * 768, "expected a 768 × 768 weight");
    let mut permuted = Vec::with_capacity(values.len());
    for output in 0..768 {
        for half in 0..2 {
            for third in 0..3 {
                for group in 0..8 {
                    for lane in 0..16 {
                        permuted.push(values[output * 768 + half * 384 + group * 48 + third * 16 + lane].clone());
                    }
                }
            }
        }
    }
    pack_weights(&permuted)
}

pub fn cache_rows<R: Rows, Element: M>(
    device: &mut Device,
    rows: GatheredRows<R, Element>,
) -> RowCache<R, Ch> {
    let rows: DmTensor<bf16, Chip, RingCluster, RingSlice, Element> = unsafe { rows.reshape() };
    device
        .sub
        .begin(rows.view())
        .fetch::<m![{ Lanes<R> } # 8, { Streamed<R> }, Ch / 16], m![Ch % 16]>()
        .collect::<m![{ Lanes<R> } # 8, { Streamed<R> }, Ch / 16], m![Ch % 16]>()
        .to_trf()
}

pub fn gather<R: Rows>(
    device: &mut Device,
    x: &Shard<R, bf16>,
) -> GatheredRows<R, m![{ Stored<R> }, Ch / 384, Ch % 48 / 16, Ch / 48 % 8, Ch % 16]> {
    let peer: DmTensor<bf16, Chip, RingCluster, m![Ch / 48 % 8, { super::Ring<R> }], m![{ Stored<R> }, Ch / 384, Ch % 48]> =
        x.to_dm(&mut device.tdma);
    device
        .main
        .begin(peer.view())
        .fetch::<m![{ Stored<R> }, Ch / 384, Ch % 48 / 16], m![Ch % 16]>()
        .switch::<m![Grp % 8, { super::Ring<R> }], m![{ Stored<R> }, Ch / 384, Ch % 48 / 16, Ch / 48 % 8]>(
            SwitchConfig::Broadcast1 { slice1: 8, slice0: 32 },
        )
        .collect::<m![{ Stored<R> }, Ch / 384, Ch % 48 / 16, Ch / 48 % 8], m![Ch % 16]>()
        .commit_trim::<m![Ch % 16]>()
        .commit()
}

pub fn gather_peers<R: Rows>(
    device: &mut Device,
    x: &DmTensor<bf16, Chip, RingCluster, m![{ super::Ring<R> }, Ch / 48 % 8], m![{ Stored<R> }, Ch / 384, Ch % 48]>,
) -> GatheredRows<R, m![{ Stored<R> }, Ch / 384, Ch % 48 / 16, Ch / 48 % 8, Ch % 16]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![{ Stored<R> }, Ch / 384, Ch % 48 / 16], m![Ch % 16]>()
        .switch::<m![Grp % 8, { super::Ring<R> }], m![{ Stored<R> }, Ch / 384, Ch % 48 / 16, Ch / 48 % 8]>(
            SwitchConfig::TransposedBroadcast1 { slice1: 32, slice0: 8 },
        )
        .collect::<m![{ Stored<R> }, Ch / 384, Ch % 48 / 16, Ch / 48 % 8], m![Ch % 16]>()
        .commit_trim::<m![Ch % 16]>()
        .commit()
}

pub fn in_gathered_order<R: Rows>(
    rows: GatheredRows<R, m![{ Stored<R> }, Ch / 384, Ch % 48 / 16, Ch / 48 % 8, Ch % 16]>,
) -> GatheredRows<R, m![{ Stored<R> }, Gathered]> {
    unsafe { rows.reshape() }
}

pub fn cache_gathered<R: Rows, Element: M>(device: &mut Device, rows: GatheredRows<R, Element>) -> RowCache<R, Gathered> {
    let rows: DmTensor<bf16, Chip, RingCluster, RingSlice, m![{ Stored<R> }, Gathered]> = unsafe { rows.reshape() };
    device
        .sub
        .begin(rows.view())
        .fetch::<m![{ Lanes<R> } # 8, { Streamed<R> }, Gathered / 16], m![Gathered % 16]>()
        .collect::<m![{ Lanes<R> } # 8, { Streamed<R> }, Gathered / 16], m![Gathered % 16]>()
        .to_trf()
}

pub type RingWeight<Output, Input> =
    DmTensor<bf16, Chip, RingCluster, m![Grp % 8, Output % 2, Input / 96, Input / 16 % 2], m![Output / 2, Input / 32 % 3, Input % 16]>;

fn ring_weight<Output: AxisName, Input: AxisName>(
    device: &mut Device,
    weight: HbmTensorView<'_, bf16, Chip, impl M>,
) -> RingWeight<Output, Input> {
    weight.to_dm(&mut device.tdma)
}

pub fn contract<R: Rows, Output: AxisName, Input: AxisName>(
    device: &mut Device,
    cache: &RowCache<R, Input>,
    weight: HbmTensorView<'_, bf16, Chip, impl M>,
) -> RingRows<R, Output, f32> {
    let weight = ring_weight::<Output, Input>(device, weight);
    device
        .main
        .begin(weight.view())
        .fetch::<m![Output / 2, Input / 32 % 3], m![Input % 16]>()
        .switch::<RingSlice, m![Output / 2, Output % 2, Input / 96, Input / 32 % 3, Input / 16 % 2]>(
            SwitchConfig::Broadcast01 { slice1: 16, slice0: 2, time0: 3 },
        )
        .collect::<m![Output, Input / 16], m![Input % 16]>()
        .contract_outer::<m![Output, Input / 32, { Streamed<R> }], m![Input % 32], _, _, _>(cache)
        .contract_packet::<m![1]>()
        .contract_time::<m![Output, { Streamed<R> }]>()
        .contract_lane::<m![Output, { Streamed<R> }], m![{ Lanes<R> } # 8]>(LaneMode::Interleaved)
        .commit_trim::<m![{ Lanes<R> }]>()
        .commit()
}

/// `bf16(x · Wᵀ)`: the FP32 sums rounded as they leave the engine, an autocast Linear without bias.
pub fn contract_rounded<R: Rows, Output: AxisName, Input: AxisName>(
    device: &mut Device,
    cache: &RowCache<R, Input>,
    weight: HbmTensorView<'_, bf16, Chip, impl M>,
) -> RingRows<R, Output, bf16> {
    let weight = ring_weight::<Output, Input>(device, weight);
    device
        .main
        .begin(weight.view())
        .fetch::<m![Output / 2, Input / 32 % 3], m![Input % 16]>()
        .switch::<RingSlice, m![Output / 2, Output % 2, Input / 96, Input / 32 % 3, Input / 16 % 2]>(
            SwitchConfig::Broadcast01 { slice1: 16, slice0: 2, time0: 3 },
        )
        .collect::<m![Output, Input / 16], m![Input % 16]>()
        .contract_outer::<m![Output, Input / 32, { Streamed<R> }], m![Input % 32], _, _, _>(cache)
        .contract_packet::<m![1]>()
        .contract_time::<m![Output, { Streamed<R> }]>()
        .contract_lane::<m![Output, { Streamed<R> }], m![{ Lanes<R> } # 8]>(LaneMode::Interleaved)
        .cast::<bf16, m![{ Lanes<R> } # 16]>()
        .commit_trim::<m![{ Lanes<R> }]>()
        .commit()
}

/// `bf16(x · Wᵀ + f32(b))` of the 768-wide projection: the bias is added in FP32, rounded once.
pub fn contract_biased<R: Rows>(
    device: &mut Device,
    cache: &RowCache<R, Ch>,
    weight: HbmTensorView<'_, bf16, Chip, impl M>,
    bias: HbmTensorView<'_, bf16, Chip, impl M>,
) -> RingRows<R, Outputs, bf16> {
    let sums = contract::<R, Outputs, Ch>(device, cache, weight);
    let bias: DmTensor<bf16, Chip, RingCluster, RingSlice, m![Outputs]> = bias.to_dm(&mut device.tdma);
    let bias: DmTensor<f32, Chip, RingCluster, RingSlice, m![Outputs]> = device
        .sub
        .begin(bias.view())
        .fetch::<m![Outputs / 16], m![Outputs % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Outputs / 8], m![Outputs % 8]>()
        .commit_trim::<m![Outputs % 8]>()
        .commit();
    let bias: VrfTensor<f32, Chip, RingCluster, RingSlice, m![Outputs, { Groups<R> }, 1 # 8]> = device
        .sub
        .begin(bias.view())
        .fetch::<m![Outputs, { Groups<R> }], m![1 # 8]>()
        .collect::<m![Outputs, { Groups<R> }], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(sums.view())
        .fetch::<m![Outputs, { Streamed<R> }], m![{ Lanes<R> } # 8]>()
        .collect::<m![Outputs, { Streamed<R> }], m![{ Lanes<R> } # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &bias)
        .vector_final()
        .cast::<bf16, m![{ Lanes<R> } # 16]>()
        .commit_trim::<m![{ Lanes<R> }]>()
        .commit()
}

pub fn transpose<R: Rows, Output: AxisName>(
    device: &mut Device,
    x: &RingRows<R, Output, bf16>,
) -> DmTensor<bf16, Chip, RingCluster, RingSlice, m![{ Stored<R> }, Output]> {
    device
        .sub
        .begin(x.view())
        .fetch::<m![Output / 4, { Streamed<R> }, Output % 4], m![{ Lanes<R> }]>()
        .collect::<m![Output / 4, { Streamed<R> }, Output % 4], m![{ Lanes<R> } # 16]>()
        .transpose::<m![Output / 4, { Streamed<R> }, { Lanes<R> }], m![Output % 4 # 16]>()
        .commit_trim::<m![Output % 4]>()
        .commit()
}

pub fn to_shard<R: Rows>(device: &mut Device, x: &RingRows<R, Outputs, bf16>) -> Shard<R, bf16> {
    let rows = transpose::<R, Outputs>(device, x);
    unsafe { rows.reshape() }
}

pub fn to_hidden<R: Rows>(device: &mut Device, x: &RingRows<R, Up, bf16>) -> super::Hidden<R, bf16> {
    let rows = transpose::<R, Up>(device, x);
    unsafe { rows.reshape() }
}

pub fn transpose_fp32<R: Rows, Output: AxisName>(
    device: &mut Device,
    sums: &RingRows<R, Output, f32>,
) -> DmTensor<f32, Chip, RingCluster, RingSlice, m![{ Stored<R> }, Output]> {
    device
        .sub
        .begin(sums.view())
        .fetch::<m![Output / 2, { Streamed<R> }, Output % 2], m![{ Lanes<R> }]>()
        .collect::<m![Output / 2, { Streamed<R> }, Output % 2], m![{ Lanes<R> } # 8]>()
        .transpose::<m![Output / 2, { Streamed<R> }, { Lanes<R> }], m![Output % 2 # 8]>()
        .commit_trim::<m![Output % 2]>()
        .commit()
}

pub fn to_shard_fp32<R: Rows>(device: &mut Device, sums: &RingRows<R, Outputs, f32>) -> Shard<R, f32> {
    let rows = transpose_fp32::<R, Outputs>(device, sums);
    unsafe { rows.reshape() }
}

pub fn to_hidden_fp32<R: Rows>(device: &mut Device, sums: &RingRows<R, Up, f32>) -> super::Hidden<R, f32> {
    let rows = transpose_fp32::<R, Up>(device, sums);
    unsafe { rows.reshape() }
}

pub fn project<R: Rows>(
    device: &mut Device,
    cache: &RowCache<R, Ch>,
    weight: HbmTensorView<'_, bf16, Chip, impl M>,
) -> Shard<R, bf16> {
    let rows = contract_rounded::<R, Outputs, Ch>(device, cache, weight);
    to_shard::<R>(device, &rows)
}

pub fn project_gathered<R: Rows>(
    device: &mut Device,
    cache: &RowCache<R, Gathered>,
    weight: HbmTensorView<'_, bf16, Chip, impl M>,
) -> Shard<R, bf16> {
    let rows = contract_rounded::<R, Outputs, Gathered>(device, cache, weight);
    to_shard::<R>(device, &rows)
}

pub fn gather_hidden<R: Rows>(
    device: &mut Device,
    x: &super::Hidden<R, bf16>,
) -> DmTensor<bf16, Chip, RingCluster, RingSlice, m![{ Stored<R> }, Hid / 768, Hid % 96 / 16, Hid / 96 % 8, Hid % 16]> {
    let peer: DmTensor<bf16, Chip, RingCluster, m![Hid / 96 % 8, { super::Ring<R> }], m![{ Stored<R> }, Hid / 768, Hid % 96]> =
        x.to_dm(&mut device.tdma);
    let rows: DmTensor<
        bf16,
        Chip,
        RingCluster,
        m![Grp % 8, { super::Ring<R> }],
        m![{ Stored<R> }, Hid / 768, Hid % 96 / 16, Hid / 96 % 8, Hid % 16],
    > = device
        .main
        .begin(peer.view())
        .fetch::<m![{ Stored<R> }, Hid / 768, Hid % 96 / 16], m![Hid % 16]>()
        .switch::<m![Grp % 8, { super::Ring<R> }], m![{ Stored<R> }, Hid / 768, Hid % 96 / 16, Hid / 96 % 8]>(
            SwitchConfig::Broadcast1 { slice1: 8, slice0: 32 },
        )
        .collect::<m![{ Stored<R> }, Hid / 768, Hid % 96 / 16, Hid / 96 % 8], m![Hid % 16]>()
        .commit_trim::<m![Hid % 16]>()
        .commit();
    unsafe { rows.reshape() }
}
