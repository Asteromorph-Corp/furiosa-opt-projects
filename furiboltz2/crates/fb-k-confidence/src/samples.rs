//! Per-sample vectors of the diffusion samples a run scores: the confidence scores packed into slots, the ranking
//! score, and the selection of the best sample with its coordinates. A score vector has [`Slots`] FP32 entries, one per
//! sample; a score is stored as [`Score`], the same value twice, the smallest HBM tensor a kernel writes.
use furiosa_opt_std::prelude::*;

axes![Slots = 128, Copies = 2, Candidates = 16, Atoms = 16384, AtomChannels = 8];

use fb_prim::nn::Chip;

type Everywhere = m![1 # 2];

type EverySlice = m![1 # 256];

pub type Scores = HbmTensor<f32, Chip, m![Slots]>;

pub type Score = HbmTensor<f32, Chip, m![Copies]>;

pub type CandidateScores = HbmTensor<f32, Chip, m![Candidates]>;

pub type SampleCoordinates = HbmTensor<f32, Chip, m![Candidates, Atoms, AtomChannels]>;

pub type Coordinates = HbmTensor<f32, Chip, m![Atoms, AtomChannels]>;

pub type SampleIndex = HbmTensor<f32, Chip, m![1 # 8]>;

pub type CandidateRamp = HbmTensor<f32, Chip, m![Candidates]>;

pub type AtomRamp = HbmTensor<f32, Chip, m![Atoms]>;

type Vector = DmTensor<f32, Chip, Everywhere, EverySlice, m![Slots]>;

type VectorRegisters = VrfTensor<f32, Chip, Everywhere, EverySlice, m![Slots]>;

/// `scores + mask · score`: `mask` is one at the sample's slot and zero elsewhere. Exact in FP32 while the slot was
/// zero.
#[device(chip = 1)]
pub fn insert_score(device: &mut Device, scores: &Scores, score: &Score, mask: &Scores) -> Scores {
    let scores: Vector = scores.to_dm(&mut device.tdma);
    let mask: Vector = mask.to_dm(&mut device.tdma);
    // SAFETY: both copies of the score are the same value; the relabel only renames the padding.
    let score = unsafe { score.view().reshape::<Chip, m![1 # 2]>() };
    let score: DmTensor<f32, Chip, Everywhere, EverySlice, m![1 # 2]> = score.to_dm(&mut device.tdma);
    let score: VrfTensor<f32, Chip, Everywhere, EverySlice, m![1 # 8]> = device
        .sub
        .begin(score.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let update: Vector = device
        .main
        .begin(mask.view())
        .fetch::<m![Slots / 8], m![Slots % 8]>()
        .collect::<m![Slots / 8], m![Slots % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Slots / 4], m![Slots % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &score)
        .vector_widen_concat::<m![Slots / 8], m![Slots % 8]>()
        .vector_final()
        .commit_trim::<m![Slots % 8]>()
        .commit();
    let update = vector_registers(device, &update);
    let inserted: Vector = device
        .main
        .begin(scores.view())
        .fetch::<m![Slots / 8], m![Slots % 8]>()
        .collect::<m![Slots / 8], m![Slots % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Slots / 4], m![Slots % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &update)
        .vector_widen_concat::<m![Slots / 8], m![Slots % 8]>()
        .vector_final()
        .commit_trim::<m![Slots % 8]>()
        .commit();
    inserted.to_hbm(&mut device.tdma)
}

#[device(chip = 1)]
pub fn candidate_scores(device: &mut Device, scores: &Scores) -> CandidateScores {
    let first = scores.view().tile::<m![Slots], 16, m![Slots = 16 # 128]>(0);
    let first: DmTensor<f32, Chip, Everywhere, EverySlice, m![Slots = 16]> = first.to_dm(&mut device.tdma);
    let first = first.to_hbm::<m![Slots = 16]>(&mut device.tdma);
    // SAFETY: sixteen dense FP32 values under either name.
    unsafe { first.reshape() }
}

/// `1` when some sample's ipTM is not zero, `max |iptm| · sample_mask > 1e-8`, else `0`: `torch.allclose(iptm, 0)` over
/// the batch.
#[device(chip = 1)]
pub fn rank_by_iptm(device: &mut Device, iptm: &Scores, sample_mask: &Scores) -> Score {
    use BitReq::{Ignore, One};
    let iptm: Vector = iptm.to_dm(&mut device.tdma);
    let mask: Vector = sample_mask.to_dm(&mut device.tdma);
    let mask = vector_registers(device, &mask);
    let magnitude: Vector = device
        .main
        .begin(iptm.view())
        .fetch::<m![Slots / 8], m![Slots % 8]>()
        .collect::<m![Slots / 8], m![Slots % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_reinterpret::<i32>()
        .vector_logic(LogicBinaryOpI32::BitAnd, 0x7fff_ffff)
        .vector_reinterpret::<f32>()
        .vector_narrow_split::<m![Slots / 4], m![Slots % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &mask)
        .vector_widen_concat::<m![Slots / 8], m![Slots % 8]>()
        .vector_final()
        .commit_trim::<m![Slots % 8]>()
        .commit();
    let largest: DmTensor<f32, Chip, Everywhere, EverySlice, m![Copies]> = device
        .main
        .begin(magnitude.view())
        .fetch::<m![Copies, Slots / 8], m![Slots % 8]>()
        .collect::<m![Copies, Slots / 8], m![Slots % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Copies, Slots / 4], m![Slots % 4]>()
        .vector_intra_slice_reduce::<Slots, m![Copies], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![1], m![Copies # 8]>()
        .commit_trim::<m![Copies]>()
        .commit();
    let nonzero: DmTensor<f32, Chip, Everywhere, EverySlice, m![Copies]> = device
        .main
        .begin(largest.view())
        .fetch::<m![1], m![Copies # 8]>()
        .collect::<m![1], m![Copies # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(1e-8f32),
            Cmp::Equal(1e-8f32),
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpF32::BitAnd, 0f32)
        .vector_narrow_trim::<m![Copies # 4]>()
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(TagGuard::matches([One, Ignore, Ignore, Ignore]), 0f32)
                .imm(TagGuard::matches([Ignore, One, Ignore, Ignore]), 0f32)
                .imm(TagGuard::all(), 1f32),
        )
        .vector_widen_pad::<m![Copies # 8]>()
        .vector_final()
        .commit_trim::<m![Copies]>()
        .commit();
    nonzero.to_hbm(&mut device.tdma)
}

/// Boltz-2's sample ranking score `0.2 · (4 · plddt + tm)` with `tm = iptm` when `by_iptm` is `1` and `tm = ptm`
/// when it is `0`, in FP32.
#[device(chip = 1)]
pub fn ranking_score(device: &mut Device, plddt: &Scores, ptm: &Scores, iptm: &Scores, by_iptm: &Score) -> Scores {
    use BitReq::{Ignore, One};
    let ptm: Vector = ptm.to_dm(&mut device.tdma);
    let iptm: Vector = iptm.to_dm(&mut device.tdma);
    let by_iptm: DmTensor<f32, Chip, Everywhere, EverySlice, m![Copies]> = by_iptm.to_dm(&mut device.tdma);
    let ptm = vector_registers(device, &ptm);
    let iptm = vector_registers(device, &iptm);
    let from_ptm: Vector = device
        .main
        .begin(by_iptm.view().tile::<m![Copies], 1, m![1 # 2]>(0))
        .fetch::<m![Slots], m![1 # 8]>()
        .collect::<m![Slots], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(1f32), Cmp::False, Cmp::False, Cmp::False]))
        .vector_logic(LogicBinaryOpF32::BitAnd, 0f32)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(TagGuard::matches([One, Ignore, Ignore, Ignore]), 0f32).rf(TagGuard::all(), &ptm),
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![Slots / 2], m![Slots % 2 # 8]>()
        .commit_trim::<m![Slots % 2]>()
        .commit();
    let from_iptm: Vector = device
        .main
        .begin(by_iptm.view().tile::<m![Copies], 1, m![1 # 2]>(0))
        .fetch::<m![Slots], m![1 # 8]>()
        .collect::<m![Slots], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0f32), Cmp::False, Cmp::False, Cmp::False]))
        .vector_logic(LogicBinaryOpF32::BitAnd, 0f32)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(TagGuard::matches([One, Ignore, Ignore, Ignore]), 0f32).rf(TagGuard::all(), &iptm),
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![Slots / 2], m![Slots % 2 # 8]>()
        .commit_trim::<m![Slots % 2]>()
        .commit();
    let from_ptm = vector_registers(device, &from_ptm);
    let from_iptm = vector_registers(device, &from_iptm);
    let plddt: Vector = plddt.to_dm(&mut device.tdma);
    let weighted: Vector = device
        .main
        .begin(plddt.view())
        .fetch::<m![Slots / 8], m![Slots % 8]>()
        .collect::<m![Slots / 8], m![Slots % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Slots / 4], m![Slots % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 4f32)
        .vector_fp_binary(FpBinaryOp::AddF, &from_ptm)
        .vector_widen_concat::<m![Slots / 8], m![Slots % 8]>()
        .vector_final()
        .commit_trim::<m![Slots % 8]>()
        .commit();
    let ranking: Vector = device
        .main
        .begin(weighted.view())
        .fetch::<m![Slots / 8], m![Slots % 8]>()
        .collect::<m![Slots / 8], m![Slots % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Slots / 4], m![Slots % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &from_iptm)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.2f32)
        .vector_widen_concat::<m![Slots / 8], m![Slots % 8]>()
        .vector_final()
        .commit_trim::<m![Slots % 8]>()
        .commit();
    ranking.to_hbm(&mut device.tdma)
}

/// The index of the candidate with the largest score, the first of them on a tie: the smallest of `index` over the
/// candidates whose score equals the maximum, and of `index + 16` over the others. Scores are finite.
#[device(chip = 1)]
pub fn best_sample(device: &mut Device, scores: &CandidateScores, index: &CandidateRamp) -> SampleIndex {
    use BitReq::{Ignore, One};
    type Candidate = DmTensor<f32, Chip, Everywhere, EverySlice, m![Candidates]>;
    type Single = DmTensor<f32, Chip, Everywhere, EverySlice, m![1 # 8]>;
    let scores: Candidate = scores.to_dm(&mut device.tdma);
    let largest: Single = device
        .main
        .begin(scores.view())
        .fetch::<m![Candidates / 8], m![Candidates % 8]>()
        .collect::<m![Candidates / 8], m![Candidates % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Candidates / 4], m![Candidates % 4]>()
        .vector_intra_slice_reduce::<Candidates, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let largest: VrfTensor<f32, Chip, Everywhere, EverySlice, m![1 # 8]> = device
        .sub
        .begin(largest.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let below: Candidate = device
        .main
        .begin(scores.view())
        .fetch::<m![Candidates / 8], m![Candidates % 8]>()
        .collect::<m![Candidates / 8], m![Candidates % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Candidates / 4], m![Candidates % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &largest)
        .vector_widen_concat::<m![Candidates / 8], m![Candidates % 8]>()
        .vector_final()
        .commit_trim::<m![Candidates % 8]>()
        .commit();
    let index: Candidate = index.to_dm(&mut device.tdma);
    let index: VrfTensor<f32, Chip, Everywhere, EverySlice, m![Candidates]> = device
        .sub
        .begin(index.view())
        .fetch::<m![Candidates / 8], m![Candidates % 8]>()
        .collect::<m![Candidates / 8], m![Candidates % 8]>()
        .to_vrf();
    let not_largest = TagGuard::not_matches([One, Ignore, Ignore, Ignore]);
    let keys: Candidate = device
        .main
        .begin(below.view())
        .fetch::<m![Candidates / 8], m![Candidates % 8]>()
        .collect::<m![Candidates / 8], m![Candidates % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0.), Cmp::False, Cmp::False, Cmp::False]))
        .vector_narrow_split::<m![Candidates / 4], m![Candidates % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0f32)
        .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(not_largest, 16f32).imm(TagGuard::all(), 0f32))
        .vector_widen_concat::<m![Candidates / 8], m![Candidates % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, &index)
        .vector_final()
        .commit_trim::<m![Candidates % 8]>()
        .commit();
    let best: Single = device
        .main
        .begin(keys.view())
        .fetch::<m![Candidates / 8], m![Candidates % 8]>()
        .collect::<m![Candidates / 8], m![Candidates % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Candidates / 4], m![Candidates % 4]>()
        .vector_intra_slice_reduce::<Candidates, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Min)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    best.to_hbm(&mut device.tdma)
}

/// The atom coordinates of sample `sample`, gathered from every candidate's coordinates by the byte offset of each atom
/// row.
#[device(chip = 1)]
pub fn sample_coordinates(
    device: &mut Device,
    coordinates: &SampleCoordinates,
    sample: &SampleIndex,
    atom: &AtomRamp,
) -> Coordinates {
    type Cluster = m![Atoms / 512 % 2];
    type Slice = m![Atoms / 2 % 256];
    let sample: DmTensor<f32, Chip, Cluster, Slice, m![1 # 8]> = sample.to_dm(&mut device.tdma);
    let sample: VrfTensor<f32, Chip, Cluster, Slice, m![1 # 8]> = device
        .sub
        .begin(sample.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let atom: DmTensor<f32, Chip, Cluster, Slice, m![Atoms / 1024, Atoms % 2]> = atom.to_dm(&mut device.tdma);
    let offsets: DmTensor<i32, Chip, Cluster, Slice, m![Atoms / 1024, Atoms % 2]> = device
        .main
        .begin(atom.view())
        .fetch::<m![Atoms / 1024], m![Atoms % 2 # 8]>()
        .collect::<m![Atoms / 1024], m![Atoms % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        // The two live atoms stay in the packet: trim its padding rather than split a padded factor into time.
        .vector_narrow_trim::<m![Atoms % 2 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), const { 1f32 / (Atoms::SIZE as f32) })
        .vector_fp_binary(FpBinaryOp::AddF, &sample)
        .vector_fp_binary(
            FpBinaryOp::MulF(FpMulAlu::Mul1),
            const { (Atoms::SIZE * AtomChannels::SIZE * 4) as f32 },
        )
        .vector_widen_pad::<m![Atoms % 2 # 8]>()
        .vector_fp_to_fxp(31)
        .vector_final()
        .commit_trim::<m![Atoms % 2]>()
        .commit();
    let offsets = offsets.to_hbm::<m![Atoms]>(&mut device.tdma);
    let gathered: DmTensor<f32, Chip, Cluster, Slice, m![Atoms / 1024, Atoms % 2, AtomChannels]> = coordinates
        .gather::<m![Candidates, Atoms], m![AtomChannels]>()
        .by_byte_offsets::<m![Atoms]>(&offsets)
        .to_dm(&mut device.tdma);
    gathered.to_hbm(&mut device.tdma)
}

fn vector_registers(device: &mut Device, vector: &Vector) -> VectorRegisters {
    device
        .sub
        .begin(vector.view())
        .fetch::<m![Slots / 8], m![Slots % 8]>()
        .collect::<m![Slots / 8], m![Slots % 8]>()
        .to_vrf()
}
