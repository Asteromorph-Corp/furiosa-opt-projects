//! Token geometry from a sample's atoms: each token's representative atom, the distances between them, and the
//! distance-bin embedding the confidence and affinity modules add to their pair states. Upstream selects the
//! representatives with a one-hot `bmm` under CPU autocast, which rounds them to BF16 ([`round_representatives`]);
//! frame geometry reads FP32.
use crate::layout::TokenLayout;
use crate::samples::{AtomChannels, Atoms, Coordinates};
use fb_prim::shape::{tokens128, tokens256, tokens512};
use furiosa_opt_std::prelude::*;

axes![Coordinate = 8, Bins = 64, Channels = 128, PairRows = 32];

use fb_prim::nn::Chip;

pub type Points<T> = HbmTensor<f32, Chip, m![T, Coordinate]>;

pub type AtomOffsets<T> = HbmTensor<i32, Chip, m![T]>;

pub type Present<T> = HbmTensor<f32, Chip, m![T]>;

pub type Distances<T, P> = HbmTensor<f32, Chip, m![T, P]>;

pub type PairDistances<Pairs> = HbmTensor<f32, Chip, m![Pairs]>;

pub type Boundaries = HbmTensor<f32, Chip, m![Bins]>;

pub type Table = HbmTensor<f32, Chip, m![Bins, Channels]>;

pub type BinOffsets<Pairs> = HbmTensor<i32, Chip, m![Pairs]>;

pub type Embedding<Pairs> = HbmTensor<f32, Chip, m![Pairs, Channels]>;

type Paired<T, D, Element> = DmTensor<D, Chip, <T as TokenLayout>::Cluster, <T as TokenLayout>::PairedSlice, Element>;

type Single<T, Element> = DmTensor<f32, Chip, <T as TokenLayout>::Cluster, <T as TokenLayout>::TokenSlice, Element>;

/// `x_rep · present` of each token: its representative atom's FP32 coordinates, gathered by byte offset, zero for
/// a token without one (its offset reads atom 0).
fn gather_representatives<T: TokenLayout>(
    device: &mut Device,
    atoms: &Coordinates,
    offsets: &AtomOffsets<T>,
    present: &Present<T>,
) -> Points<T> {
    let gathered: Paired<T, f32, m![T % 2, AtomChannels]> = atoms
        .gather::<m![Atoms], m![AtomChannels]>()
        .by_byte_offsets::<m![T]>(offsets)
        .to_dm(&mut device.tdma);
    // SAFETY: an atom row and a token's coordinates are the same eight lanes.
    let gathered = unsafe { gathered.reshape::<Chip, T::Cluster, T::PairedSlice, m![T % 2, Coordinate]>() };
    let present: Paired<T, f32, m![T % 2]> = present.to_dm(&mut device.tdma);
    let present: VrfTensor<f32, Chip, T::Cluster, T::PairedSlice, m![T % 2, 1 # 8]> = device
        .sub
        .begin(present.view())
        .fetch::<m![T % 2], m![1 # 8]>()
        .collect::<m![T % 2], m![1 # 8]>()
        .to_vrf();
    let points: Paired<T, f32, m![T % 2, Coordinate]> = device
        .main
        .begin(gathered.view())
        .fetch::<m![T % 2], m![Coordinate]>()
        .collect::<m![T % 2], m![Coordinate]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![T % 2, Coordinate / 4], m![Coordinate % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &present)
        .vector_widen_concat::<m![T % 2], m![Coordinate]>()
        .vector_final()
        .commit_trim::<m![Coordinate]>()
        .commit();
    points.to_hbm(&mut device.tdma)
}

/// `f32(bf16(x))` of each coordinate, rounded to nearest even once.
fn round_representatives<T: TokenLayout>(device: &mut Device, points: &Points<T>) -> Points<T> {
    let points: Paired<T, f32, m![T % 2, Coordinate]> = points.to_dm(&mut device.tdma);
    let rounded: Paired<T, bf16, m![T % 2, Coordinate]> = device
        .main
        .begin(points.view())
        .fetch::<m![T % 2], m![Coordinate]>()
        .collect::<m![T % 2], m![Coordinate]>()
        .cast::<bf16, m![Coordinate # 16]>()
        .commit_trim::<m![Coordinate]>()
        .commit();
    let widened: Paired<T, f32, m![T % 2, Coordinate]> = device
        .main
        .begin(rounded.view())
        .fetch::<m![1], m![T % 2, Coordinate]>()
        .fetch_cast::<f32>()
        .collect::<m![T % 2], m![Coordinate]>()
        .commit_trim::<m![Coordinate]>()
        .commit();
    widened.to_hbm(&mut device.tdma)
}

type PartnerTile<P> = m![P / 64];

/// `sqrt(Σ_c (a_c − b_c)²)` of one slice's token against `Partners` tokens in the registers, in FP32.
fn distances_to<T: TokenLayout, Partners: M>(
    device: &mut Device,
    token: &Single<T, m![Coordinate]>,
    partners: &VrfTensor<f32, Chip, T::Cluster, T::TokenSlice, m![{ Partners }, Coordinate]>,
) -> Single<T, m![{ Partners }]> {
    let squared: Single<T, m![{ Partners }]> = device
        .main
        .begin(token.view())
        .fetch::<m![{ Partners }], m![Coordinate]>()
        .collect::<m![{ Partners }], m![Coordinate]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Partners }, Coordinate / 4], m![Coordinate % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, partners)
        .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul0), BinaryArgMode::Mode00, 0f32)
        .vector_intra_slice_reduce::<Coordinate, m![{ Partners } / 2, { Partners } % 2], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![{ Partners } / 2], m![{ Partners } % 2 # 8]>()
        .commit_trim::<m![{ Partners } % 2]>()
        .commit();
    device
        .main
        .begin(squared.view())
        .fetch::<m![{ Partners } / 8], m![{ Partners } % 8]>()
        .collect::<m![{ Partners } / 8], m![{ Partners } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Partners } / 4], m![{ Partners } % 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_widen_concat::<m![{ Partners } / 8], m![{ Partners } % 8]>()
        .vector_final()
        .commit_trim::<m![{ Partners } % 8]>()
        .commit()
}

fn distances_whole<T: TokenLayout<Partners = P>, P: AxisName>(device: &mut Device, points: &Points<T>) -> Distances<T, P> {
    let token: Single<T, m![Coordinate]> = points.to_dm(&mut device.tdma);
    let partners: Single<T, m![P, Coordinate]> =
        unsafe { points.view().reshape::<Chip, m![P, Coordinate]>() }.to_dm(&mut device.tdma);
    let partners: VrfTensor<f32, Chip, T::Cluster, T::TokenSlice, m![P, Coordinate]> = device
        .sub
        .begin(partners.view())
        .fetch::<m![P], m![Coordinate]>()
        .collect::<m![P], m![Coordinate]>()
        .to_vrf();
    let distances = distances_to::<T, m![P]>(device, &token, &partners);
    distances.to_hbm(&mut device.tdma)
}

fn distances_tiles<T: TokenLayout<Partners = P>, P: AxisName>(device: &mut Device, points: &Points<T>) -> Distances<T, P> {
    let token: Single<T, m![Coordinate]> = points.to_dm(&mut device.tdma);
    // SAFETY: the same points, indexed by the partner token.
    let partners = unsafe { points.view().reshape::<Chip, m![P, Coordinate]>() };
    let mut output = HbmTensor::new();
    for tile in 0..P::SIZE / 64 {
        let tile_partners: Single<T, m![P % 64, Coordinate]> = partners
            .tile::<PartnerTile<P>, 1, m![1 # ({ PartnerTile<P> }), P % 64, Coordinate]>(tile)
            .to_dm(&mut device.tdma);
        let tile_partners: VrfTensor<f32, Chip, T::Cluster, T::TokenSlice, m![P % 64, Coordinate]> = device
            .sub
            .begin(tile_partners.view())
            .fetch::<m![P % 64], m![Coordinate]>()
            .collect::<m![P % 64], m![Coordinate]>()
            .to_vrf();
        let distances = distances_to::<T, m![P % 64]>(device, &token, &tile_partners);
        distances.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<PartnerTile<P>, 1, m![T, 1 #{!} ({ PartnerTile<P> }), P % 64]>(tile),
        );
    }
    output
}

type PairCluster<P> = m![P / 512 % 2];

type PairSlice<P> = m![P / 2 % 256];

type PairTiles<P> = m![P / 16384];

type PairAddressed<P> = m![P % 16384 / 1024, P % 2];

type PairDm<P, D, Element> = DmTensor<D, Chip, PairCluster<P>, PairSlice<P>, Element>;

/// `512 · Σ_b clamp(1e30 · (d − β_b), 0, 1)` of each pair: its bin's row offset in a [`Table`] of 128 FP32 channels.
/// Distances and boundaries of at least 2 Å differ by at least one FP32 ulp, so the scaled clamp is `d > β_b`: a
/// distance equal to a boundary stays in the lower bin.
fn bin_offsets<P: AxisName>(
    device: &mut Device,
    distances: &PairDm<P, f32, m![PairRows]>,
    boundaries: &Boundaries,
) -> PairDm<P, i32, m![PairRows]> {
    let distances: VrfTensor<f32, Chip, PairCluster<P>, PairSlice<P>, m![PairRows, 1 # 8]> = device
        .sub
        .begin(distances.view())
        .fetch::<m![PairRows], m![1 # 8]>()
        .collect::<m![PairRows], m![1 # 8]>()
        .to_vrf();
    let boundaries: PairDm<P, f32, m![Bins]> = boundaries.to_dm(&mut device.tdma);
    let beyond: PairDm<P, f32, m![PairRows, Bins]> = device
        .main
        .begin(boundaries.view())
        .fetch::<m![PairRows, Bins / 8], m![Bins % 8]>()
        .collect::<m![PairRows, Bins / 8], m![Bins % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![PairRows, Bins / 4], m![Bins % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1f32)
        .vector_fp_binary(FpBinaryOp::AddF, &distances)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 1e30f32)
        .vector_widen_concat::<m![PairRows, Bins / 8], m![Bins % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, 0f32)
        .vector_clip(ClipBinaryOpF32::Min, 1f32)
        .vector_final()
        .commit_trim::<m![Bins % 8]>()
        .commit();
    device
        .main
        .begin(beyond.view())
        .fetch::<m![PairRows, Bins / 8], m![Bins % 8]>()
        .collect::<m![PairRows, Bins / 8], m![Bins % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![PairRows, Bins / 4], m![Bins % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 512f32)
        .vector_intra_slice_reduce::<Bins, m![PairRows / 2, PairRows % 2], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_fp_to_fxp(31)
        .vector_final()
        .transpose::<m![PairRows / 2], m![PairRows % 2 # 8]>()
        .commit_trim::<m![PairRows % 2]>()
        .commit()
}

fn distance_bins_whole<P: AxisName>(
    device: &mut Device,
    distances: &PairDistances<P>,
    boundaries: &Boundaries,
) -> BinOffsets<P> {
    let distances: PairDm<P, f32, m![{ PairAddressed<P> }]> = distances.to_dm(&mut device.tdma);
    // SAFETY: a slice's 32 pairs in the order the DMA addressed them.
    let distances = unsafe { distances.reshape::<Chip, PairCluster<P>, PairSlice<P>, m![PairRows]>() };
    let offsets = bin_offsets::<P>(device, &distances, boundaries);
    let offsets = unsafe { offsets.reshape::<Chip, PairCluster<P>, PairSlice<P>, m![{ PairAddressed<P> }]>() };
    offsets.to_hbm(&mut device.tdma)
}

fn distance_bins_tiles<P: AxisName>(
    device: &mut Device,
    distances: &PairDistances<P>,
    boundaries: &Boundaries,
) -> BinOffsets<P> {
    let mut output = HbmTensor::new();
    for tile in 0..P::SIZE / 16384 {
        let tile_distances: PairDm<P, f32, m![{ PairAddressed<P> }]> = distances
            .view()
            .tile::<PairTiles<P>, 1, m![1 # ({ PairTiles<P> }), P % 16384]>(tile)
            .to_dm(&mut device.tdma);
        // SAFETY: a slice's 32 pairs in the order the DMA addressed them.
        let tile_distances = unsafe { tile_distances.reshape::<Chip, PairCluster<P>, PairSlice<P>, m![PairRows]>() };
        let offsets = bin_offsets::<P>(device, &tile_distances, boundaries);
        let offsets = unsafe { offsets.reshape::<Chip, PairCluster<P>, PairSlice<P>, m![{ PairAddressed<P> }]>() };
        offsets.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<PairTiles<P>, 1, m![1 #{!} ({ PairTiles<P> }), P % 16384]>(tile),
        );
    }
    output
}

/// The embedding row of every pair's bin, gathered from `table` by byte offset.
fn embed_bins<P: AxisName>(device: &mut Device, table: &Table, offsets: &BinOffsets<P>) -> Embedding<P> {
    let rows: PairDm<P, f32, m![P / 1024, P % 2, Channels]> = table
        .gather::<m![Bins], m![Channels]>()
        .by_byte_offsets::<m![P]>(offsets)
        .to_dm(&mut device.tdma);
    rows.to_hbm(&mut device.tdma)
}

/// The geometry kernels of one bucket, its distance and bin passes picked by `$distances` and `$bins`.
macro_rules! entries {
    ($distances:ident, $bins:ident) => {
        #[device(chip = 1)]
        pub fn gather_representatives(
            device: &mut Device,
            atoms: &Coordinates,
            offsets: &AtomOffsets<Tokens>,
            present: &Present<Tokens>,
        ) -> Points<Tokens> {
            super::gather_representatives::<Tokens>(device, atoms, offsets, present)
        }

        #[device(chip = 1)]
        pub fn round_representatives(device: &mut Device, points: &Points<Tokens>) -> Points<Tokens> {
            super::round_representatives::<Tokens>(device, points)
        }

        #[device(chip = 1)]
        pub fn token_distances(device: &mut Device, points: &Points<Tokens>) -> Distances<Tokens, Partners> {
            super::$distances::<Tokens, Partners>(device, points)
        }

        #[device(chip = 1)]
        pub fn distance_bins(
            device: &mut Device,
            distances: &PairDistances<Pairs>,
            boundaries: &Boundaries,
        ) -> BinOffsets<Pairs> {
            super::$bins::<Pairs>(device, distances, boundaries)
        }

        #[device(chip = 1)]
        pub fn embed_bins(device: &mut Device, table: &Table, offsets: &BinOffsets<Pairs>) -> Embedding<Pairs> {
            super::embed_bins::<Pairs>(device, table, offsets)
        }
    };
}

pub mod n128 {
    use super::*;
    pub use crate::layout::pairs128::Pairs;
    pub use tokens128::{Partners, Tokens};
    entries!(distances_whole, distance_bins_whole);
}

pub mod n256 {
    use super::*;
    pub use crate::layout::pairs256::Pairs;
    pub use tokens256::{Partners, Tokens};
    entries!(distances_tiles, distance_bins_tiles);
}

pub mod n512 {
    use super::*;
    pub use crate::layout::pairs512::Pairs;
    pub use tokens512::{Partners, Tokens};
    entries!(distances_tiles, distance_bins_tiles);
}
