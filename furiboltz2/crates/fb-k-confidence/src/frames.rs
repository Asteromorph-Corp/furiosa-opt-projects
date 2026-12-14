//! Predicted frames of ligand tokens: a ligand atom's frame is itself and its two nearest atoms of the same chain,
//! chosen on the device for each sample ([`nearest_three`]) and overlaid on the static frames of its bucket
//! ([`n256::overlay_frames`]). Ties between equal distances are not resolved as upstream's sort does; each choice
//! returns how many atoms tied, and the host rejects a sample where that exceeds one.
use crate::layout::TokenLayout;
pub use crate::scores::{FrameAtoms, FrameIndices};
use fb_prim::shape::{tokens256, tokens512};
use furiosa_opt_std::prelude::*;

axes![LigandAtoms = 128, Neighbours = 128, FrameLanes = 8];

use fb_prim::nn::Chip;

type AtomCluster = m![LigandAtoms / 64];

type AtomSlice = m![LigandAtoms / 2 % 32, 1 # 8];

type Matrix = DmTensor<f32, Chip, AtomCluster, AtomSlice, m![LigandAtoms % 2, Neighbours]>;

type AtomValues = DmTensor<f32, Chip, AtomCluster, AtomSlice, m![LigandAtoms % 2]>;

type FrameRows = DmTensor<f32, Chip, AtomCluster, AtomSlice, m![LigandAtoms % 2, FrameLanes]>;

pub type Distances = HbmTensor<f32, Chip, m![LigandAtoms, Neighbours]>;

pub type NeighbourValues = HbmTensor<f32, Chip, m![Neighbours]>;

pub type AtomOffsets = HbmTensor<f32, Chip, m![LigandAtoms]>;

pub type FrameSlots = HbmTensor<f32, Chip, m![LigandAtoms, FrameLanes]>;

pub type Slot = HbmTensor<f32, Chip, m![FrameLanes]>;

fn atom_registers(device: &mut Device, values: &AtomValues) -> VrfTensor<f32, Chip, AtomCluster, AtomSlice, m![LigandAtoms % 2, 1 # 8]> {
    device
        .sub
        .begin(values.view())
        .fetch::<m![LigandAtoms % 2], m![1 # 8]>()
        .collect::<m![LigandAtoms % 2], m![1 # 8]>()
        .to_vrf()
}

fn row_minimum(device: &mut Device, x: &Matrix) -> AtomValues {
    device
        .main
        .begin(x.view())
        .fetch::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .collect::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![LigandAtoms % 2, Neighbours / 4], m![Neighbours % 4]>()
        .vector_intra_slice_reduce::<Neighbours, m![LigandAtoms % 2], m![1 # 4]>(IntraSliceReduceOpF32::Min)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![1], m![LigandAtoms % 2 # 8]>()
        .commit_trim::<m![LigandAtoms % 2]>()
        .commit()
}

/// The nearest neighbour of each atom (the smallest label at the minimum distance) and how many neighbours share that
/// distance.
fn nearest(
    device: &mut Device,
    x: &Matrix,
    labels: &VrfTensor<f32, Chip, AtomCluster, AtomSlice, m![Neighbours]>,
) -> (AtomValues, AtomValues) {
    use BitReq::{Ignore, One, Zero};
    let closest = row_minimum(device, x);
    let closest = atom_registers(device, &closest);
    let excess: Matrix = device
        .main
        .begin(x.view())
        .fetch::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .collect::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![LigandAtoms % 2, Neighbours / 4], m![Neighbours % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &closest)
        .vector_widen_concat::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .vector_final()
        .commit_trim::<m![Neighbours % 8]>()
        .commit();
    let candidates: Matrix = device
        .main
        .begin(excess.view())
        .fetch::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .collect::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0f32), Cmp::False, Cmp::False, Cmp::False]))
        .vector_logic(LogicBinaryOpF32::BitAnd, 0f32)
        .vector_narrow_split::<m![LigandAtoms % 2, Neighbours / 4], m![Neighbours % 4]>()
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(TagGuard::matches([Zero, Ignore, Ignore, Ignore]), f32::INFINITY)
                .rf(TagGuard::matches([One, Ignore, Ignore, Ignore]), labels),
        )
        .vector_widen_concat::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .vector_final()
        .commit_trim::<m![Neighbours % 8]>()
        .commit();
    let ties: AtomValues = device
        .main
        .begin(excess.view())
        .fetch::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .collect::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0f32), Cmp::False, Cmp::False, Cmp::False]))
        .vector_logic(LogicBinaryOpF32::BitAnd, 0f32)
        .vector_narrow_split::<m![LigandAtoms % 2, Neighbours / 4], m![Neighbours % 4]>()
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(TagGuard::matches([One, Ignore, Ignore, Ignore]), 1f32)
                .imm(TagGuard::matches([Zero, Ignore, Ignore, Ignore]), 0f32),
        )
        .vector_intra_slice_reduce::<Neighbours, m![LigandAtoms % 2], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![1], m![LigandAtoms % 2 # 8]>()
        .commit_trim::<m![LigandAtoms % 2]>()
        .commit();
    (row_minimum(device, &candidates), ties)
}

fn exclude(
    device: &mut Device,
    x: &Matrix,
    chosen: &AtomValues,
    labels: &DmTensor<f32, Chip, AtomCluster, AtomSlice, m![Neighbours]>,
) -> Matrix {
    use BitReq::{Ignore, One, Zero};
    let chosen = atom_registers(device, chosen);
    let offset: Matrix = device
        .main
        .begin(labels.view())
        .fetch::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .collect::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![LigandAtoms % 2, Neighbours / 4], m![Neighbours % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &chosen)
        .vector_widen_concat::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .vector_final()
        .commit_trim::<m![Neighbours % 8]>()
        .commit();
    let previous: VrfTensor<f32, Chip, AtomCluster, AtomSlice, m![LigandAtoms % 2, Neighbours]> = device
        .sub
        .begin(x.view())
        .fetch::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .collect::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .to_vrf();
    device
        .main
        .begin(offset.view())
        .fetch::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .collect::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0f32), Cmp::False, Cmp::False, Cmp::False]))
        .vector_logic(LogicBinaryOpF32::BitAnd, 0f32)
        .vector_narrow_split::<m![LigandAtoms % 2, Neighbours / 4], m![Neighbours % 4]>()
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(TagGuard::matches([One, Ignore, Ignore, Ignore]), f32::INFINITY)
                .rf(TagGuard::matches([Zero, Ignore, Ignore, Ignore]), &previous),
        )
        .vector_widen_concat::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .vector_final()
        .commit_trim::<m![Neighbours % 8]>()
        .commit()
}

/// `rows` with lane `slot` set to `value`: `rows + (value − rows) · slot`, exact for the small integer byte offsets
/// and counts a slot receives once from zero. A lane mask replaces the single-lane DM tile store 0.10.0 refuses.
fn write_slot(device: &mut Device, rows: &FrameRows, value: &AtomValues, slot: &Slot) -> FrameRows {
    let value = atom_registers(device, value);
    let slot: DmTensor<f32, Chip, AtomCluster, AtomSlice, m![FrameLanes]> = slot.to_dm(&mut device.tdma);
    let slot: VrfTensor<f32, Chip, AtomCluster, AtomSlice, m![FrameLanes]> = device
        .sub
        .begin(slot.view())
        .fetch::<m![1], m![FrameLanes]>()
        .collect::<m![1], m![FrameLanes]>()
        .to_vrf();
    let update: FrameRows = device
        .main
        .begin(rows.view())
        .fetch::<m![LigandAtoms % 2], m![FrameLanes]>()
        .collect::<m![LigandAtoms % 2], m![FrameLanes]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![LigandAtoms % 2, FrameLanes / 4], m![FrameLanes % 4]>()
        .vector_fp_binary_with_mode(FpBinaryOp::SubF, BinaryArgMode::Mode10, &value)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &slot)
        .vector_widen_concat::<m![LigandAtoms % 2, FrameLanes / 8], m![FrameLanes % 8]>()
        .vector_final()
        .commit_trim::<m![FrameLanes]>()
        .commit();
    let update: VrfTensor<f32, Chip, AtomCluster, AtomSlice, m![LigandAtoms % 2, FrameLanes]> = device
        .sub
        .begin(update.view())
        .fetch::<m![LigandAtoms % 2], m![FrameLanes]>()
        .collect::<m![LigandAtoms % 2], m![FrameLanes]>()
        .to_vrf();
    device
        .main
        .begin(rows.view())
        .fetch::<m![LigandAtoms % 2], m![FrameLanes]>()
        .collect::<m![LigandAtoms % 2], m![FrameLanes]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![LigandAtoms % 2, FrameLanes / 4], m![FrameLanes % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &update)
        .vector_widen_concat::<m![LigandAtoms % 2, FrameLanes / 8], m![FrameLanes % 8]>()
        .vector_final()
        .commit_trim::<m![FrameLanes]>()
        .commit()
}

fn put_atom(
    device: &mut Device,
    rows: &FrameRows,
    index: &AtomValues,
    offset: &VrfTensor<f32, Chip, AtomCluster, AtomSlice, m![LigandAtoms % 2 # 8]>,
    slot: &Slot,
) -> FrameRows {
    let value: AtomValues = device
        .main
        .begin(index.view())
        .fetch::<m![1], m![LigandAtoms % 2 # 8]>()
        .collect::<m![1], m![LigandAtoms % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![LigandAtoms % 2 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 32f32)
        .vector_fp_binary(FpBinaryOp::AddF, offset)
        .vector_widen_pad::<m![LigandAtoms % 2 # 8]>()
        .vector_final()
        .commit_trim::<m![LigandAtoms % 2]>()
        .commit();
    write_slot(device, rows, &value, slot)
}

/// The frame of each ligand atom from its chain's FP32 `distances`: atom byte offsets of `[nearest, self, second]` in
/// slots 0 to 2 (upstream's order), and the tie counts in the same slots.
#[device(chip = 1)]
pub fn nearest_three(
    device: &mut Device,
    distances: &Distances,
    labels: &NeighbourValues,
    offsets: &AtomOffsets,
    penalty: &NeighbourValues,
    frames: &FrameSlots,
    ties: &FrameSlots,
    first: &Slot,
    second: &Slot,
    third: &Slot,
) -> (FrameSlots, FrameSlots) {
    let x: Matrix = distances.to_dm(&mut device.tdma);
    let labels: DmTensor<f32, Chip, AtomCluster, AtomSlice, m![Neighbours]> = labels.to_dm(&mut device.tdma);
    let label_registers: VrfTensor<f32, Chip, AtomCluster, AtomSlice, m![Neighbours]> = device
        .sub
        .begin(labels.view())
        .fetch::<m![Neighbours / 8], m![Neighbours % 8]>()
        .collect::<m![Neighbours / 8], m![Neighbours % 8]>()
        .to_vrf();
    let penalty: DmTensor<f32, Chip, AtomCluster, AtomSlice, m![Neighbours]> = penalty.to_dm(&mut device.tdma);
    let penalty: VrfTensor<f32, Chip, AtomCluster, AtomSlice, m![Neighbours]> = device
        .sub
        .begin(penalty.view())
        .fetch::<m![Neighbours / 8], m![Neighbours % 8]>()
        .collect::<m![Neighbours / 8], m![Neighbours % 8]>()
        .to_vrf();
    let x: Matrix = device
        .main
        .begin(x.view())
        .fetch::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .collect::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![LigandAtoms % 2, Neighbours / 4], m![Neighbours % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &penalty)
        .vector_widen_concat::<m![LigandAtoms % 2, Neighbours / 8], m![Neighbours % 8]>()
        .vector_final()
        .commit_trim::<m![Neighbours % 8]>()
        .commit();
    let offsets: AtomValues = offsets.to_dm(&mut device.tdma);
    let offsets: VrfTensor<f32, Chip, AtomCluster, AtomSlice, m![LigandAtoms % 2 # 8]> = device
        .sub
        .begin(offsets.view())
        .fetch::<m![1], m![LigandAtoms % 2 # 8]>()
        .collect::<m![1], m![LigandAtoms % 2 # 8]>()
        .to_vrf();
    let mut frames: FrameRows = frames.to_dm(&mut device.tdma);
    let mut ties: FrameRows = ties.to_dm(&mut device.tdma);
    let (closest, closest_ties) = nearest(device, &x, &label_registers);
    frames = put_atom(device, &frames, &closest, &offsets, second);
    ties = write_slot(device, &ties, &closest_ties, first);
    let x = exclude(device, &x, &closest, &labels);
    let (next, next_ties) = nearest(device, &x, &label_registers);
    frames = put_atom(device, &frames, &next, &offsets, first);
    ties = write_slot(device, &ties, &next_ties, second);
    let x = exclude(device, &x, &next, &labels);
    let (last, last_ties) = nearest(device, &x, &label_registers);
    frames = put_atom(device, &frames, &last, &offsets, third);
    ties = write_slot(device, &ties, &last_ties, third);
    (frames.to_hbm(&mut device.tdma), ties.to_hbm(&mut device.tdma))
}

pub type TokenFrames<T> = HbmTensor<f32, Chip, m![T, FrameLanes]>;

pub type ChainRows<T> = HbmTensor<i32, Chip, m![T]>;

type TokenFrame<T> = DmTensor<f32, Chip, <T as TokenLayout>::Cluster, <T as TokenLayout>::TokenSlice, m![FrameLanes]>;

/// `frames · (1 − mask) + chain_frames[row] · mask` of each token, gathered from the chain's rows by byte offset.
fn overlay_frames<T: TokenLayout>(
    device: &mut Device,
    frames: &TokenFrames<T>,
    chain: &FrameSlots,
    rows: &ChainRows<T>,
    mask: &TokenFrames<T>,
) -> TokenFrames<T> {
    let previous: TokenFrame<T> = frames.to_dm(&mut device.tdma);
    let gathered: TokenFrame<T> = chain
        .gather::<m![LigandAtoms], m![FrameLanes]>()
        .by_byte_offsets::<m![T]>(rows)
        .to_dm(&mut device.tdma);
    let mask: TokenFrame<T> = mask.to_dm(&mut device.tdma);
    let keep_chain: VrfTensor<f32, Chip, T::Cluster, T::TokenSlice, m![FrameLanes]> = device
        .sub
        .begin(mask.view())
        .fetch::<m![1], m![FrameLanes]>()
        .collect::<m![1], m![FrameLanes]>()
        .to_vrf();
    let keep_static: VrfTensor<f32, Chip, T::Cluster, T::TokenSlice, m![FrameLanes]> = device
        .sub
        .begin(mask.view())
        .fetch::<m![1], m![FrameLanes]>()
        .collect::<m![1], m![FrameLanes]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![FrameLanes / 4], m![FrameLanes % 4]>()
        .vector_fp_binary_with_mode(FpBinaryOp::SubF, BinaryArgMode::Mode10, 1f32)
        .vector_widen_concat::<m![1], m![FrameLanes]>()
        .vector_final()
        .to_vrf();
    let update: TokenFrame<T> = device
        .main
        .begin(gathered.view())
        .fetch::<m![1], m![FrameLanes]>()
        .collect::<m![1], m![FrameLanes]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![FrameLanes / 4], m![FrameLanes % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &keep_chain)
        .vector_widen_concat::<m![1], m![FrameLanes]>()
        .vector_final()
        .commit_trim::<m![FrameLanes]>()
        .commit();
    let update: VrfTensor<f32, Chip, T::Cluster, T::TokenSlice, m![FrameLanes]> = device
        .sub
        .begin(update.view())
        .fetch::<m![1], m![FrameLanes]>()
        .collect::<m![1], m![FrameLanes]>()
        .to_vrf();
    let merged: TokenFrame<T> = device
        .main
        .begin(previous.view())
        .fetch::<m![1], m![FrameLanes]>()
        .collect::<m![1], m![FrameLanes]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![FrameLanes / 4], m![FrameLanes % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &keep_static)
        .vector_fp_binary(FpBinaryOp::AddF, &update)
        .vector_widen_concat::<m![1], m![FrameLanes]>()
        .vector_final()
        .commit_trim::<m![FrameLanes]>()
        .commit();
    merged.to_hbm(&mut device.tdma)
}

/// The first four lanes of every token's frame as i32 byte offsets, exact for offsets below `2²⁴`.
fn frame_indices<T: TokenLayout>(device: &mut Device, frames: &TokenFrames<T>) -> FrameIndices<T> {
    // Two four-lane rows share one eight-lane store: trim at the commit rather than reshape a tiled DM view.
    let first = frames.view().tile::<m![FrameLanes], 4, m![T, FrameLanes = 4 # 8]>(0);
    let entries: DmTensor<f32, Chip, T::Cluster, T::PairedSlice, m![T % 2, FrameLanes = 4]> =
        first.to_dm(&mut device.tdma);
    let integers: DmTensor<i32, Chip, T::Cluster, T::PairedSlice, m![T % 2, FrameLanes = 4]> = device
        .main
        .begin(entries.view())
        .fetch::<m![T % 2], m![FrameLanes = 4 # 8]>()
        .collect::<m![T % 2], m![FrameLanes = 4 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fp_to_fxp(31)
        .vector_final()
        .commit_trim::<m![FrameLanes = 4]>()
        .commit();
    let packed = integers.to_hbm::<m![T, FrameLanes = 4]>(&mut device.tdma);
    // SAFETY: equal dense HBM layouts; this only renames the four-lane axis.
    unsafe { packed.reshape::<Chip, m![T, FrameAtoms]>() }
}

macro_rules! entries {
    () => {
        #[device(chip = 1)]
        pub fn overlay_frames(
            device: &mut Device,
            frames: &TokenFrames<Tokens>,
            chain: &FrameSlots,
            rows: &ChainRows<Tokens>,
            mask: &TokenFrames<Tokens>,
        ) -> TokenFrames<Tokens> {
            super::overlay_frames::<Tokens>(device, frames, chain, rows, mask)
        }

        #[device(chip = 1)]
        pub fn frame_indices(device: &mut Device, frames: &TokenFrames<Tokens>) -> FrameIndices<Tokens> {
            super::frame_indices::<Tokens>(device, frames)
        }
    };
}

pub mod n256 {
    use super::*;
    pub use tokens256::Tokens;
    entries!();
}

pub mod n512 {
    use super::*;
    pub use tokens512::Tokens;
    entries!();
}
