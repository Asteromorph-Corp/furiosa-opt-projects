//! Boltz-2's confidence heads after their projections: the PAE and PDE logits chosen by chain, the pLDDT and resolved
//! logits of each token, and the expected values the scores read, `Σ_b softmax(logits + offset)_b · weight_b`. A pair
//! head reads its pairs in tiles of [`PairTile`] pairs, 32 rows to a slice.
use crate::layout::TokenLayout;
use fb_prim::shape::{tokens128, tokens256, tokens512};
use furiosa_opt_std::prelude::*;

axes![Bins = 64, PairRows = 32, SingleChannels = 384];

use fb_prim::nn::Chip;

pub type PairTile = m![16384];

type PairTiles<P> = m![P / 16384];

type PairCluster<P> = m![P % 16384 / 512 % 2];

type PairSlice<P> = m![P / 2 % 256, 1 # 1];

type SelectSlice<P> = m![P / 2 % 256];

type PairAddressed<P> = m![P % 16384 / 1024, P % 2];

type PairDm<D, P, S, Element> = DmTensor<D, Chip, PairCluster<P>, S, Element>;

type ReadTile<P, Columns> = m![1 # ({ PairTiles<P> }), P % 16384, { Columns }];

type WriteTile<P, Columns> = m![1 #{!} ({ PairTiles<P> }), P % 16384, { Columns }];

type ReadPairs<P> = m![1 # ({ PairTiles<P> }), P % 16384];

type WritePairs<P> = m![1 #{!} ({ PairTiles<P> }), P % 16384];

pub type BinValues = HbmTensor<f32, Chip, m![Bins]>;

pub type BinLogits<D, Rows> = HbmTensor<D, Chip, m![Rows, Bins]>;

pub type Values<Rows> = HbmTensor<f32, Chip, m![Rows]>;

pub trait Logit: MaterializableScalar {
    fn biased<Cluster: M, Slice: M, Rows: M>(
        device: &mut Device,
        logits: &DmTensor<Self, Chip, Cluster, Slice, m![{ Rows }, Bins]>,
        offset: &VrfTensor<f32, Chip, Cluster, Slice, m![Bins]>,
    ) -> DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Bins]>;
}

impl Logit for f32 {
    fn biased<Cluster: M, Slice: M, Rows: M>(
        device: &mut Device,
        logits: &DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Bins]>,
        offset: &VrfTensor<f32, Chip, Cluster, Slice, m![Bins]>,
    ) -> DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Bins]> {
        device
            .main
            .begin(logits.view())
            .fetch::<m![{ Rows }, Bins / 8], m![Bins % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Rows }, Bins / 8], m![Bins % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Rows }, Bins / 4], m![Bins % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, offset)
            .vector_widen_concat::<m![{ Rows }, Bins / 8], m![Bins % 8]>()
            .vector_final()
            .commit_trim::<m![Bins % 8]>()
            .commit()
    }
}

impl Logit for bf16 {
    fn biased<Cluster: M, Slice: M, Rows: M>(
        device: &mut Device,
        logits: &DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Bins]>,
        offset: &VrfTensor<f32, Chip, Cluster, Slice, m![Bins]>,
    ) -> DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Bins]> {
        device
            .main
            .begin(logits.view())
            .fetch::<m![{ Rows }, Bins / 16], m![Bins % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Rows }, Bins / 8], m![Bins % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Rows }, Bins / 4], m![Bins % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, offset)
            .vector_widen_concat::<m![{ Rows }, Bins / 8], m![Bins % 8]>()
            .vector_final()
            .commit_trim::<m![Bins % 8]>()
            .commit()
    }
}

pub trait Probabilities {
    fn weighed<Cluster: M, Slice: M, Rows: M>(
        device: &mut Device,
        probabilities: DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Bins]>,
    ) -> DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Bins]>;
}

/// The FP32 softmax, as upstream's FP32 pair heads compute it.
pub struct Exact;

impl Probabilities for Exact {
    fn weighed<Cluster: M, Slice: M, Rows: M>(
        _: &mut Device,
        probabilities: DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Bins]>,
    ) -> DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Bins]> {
        probabilities
    }
}

/// `f32(bf16(p))`: upstream's BF16 softmax output, rounded to nearest even once.
pub struct RoundedBf16;

impl Probabilities for RoundedBf16 {
    fn weighed<Cluster: M, Slice: M, Rows: M>(
        device: &mut Device,
        probabilities: DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Bins]>,
    ) -> DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Bins]> {
        let rounded: DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Bins]> = device
            .main
            .begin(probabilities.view())
            .fetch::<m![{ Rows }, Bins / 8], m![Bins % 8]>()
            .collect::<m![{ Rows }, Bins / 8], m![Bins % 8]>()
            .cast::<bf16, m![Bins % 8 # 16]>()
            .commit_trim::<m![Bins % 8]>()
            .commit();
        device
            .main
            .begin(rounded.view())
            .fetch::<m![{ Rows }, Bins / 16], m![Bins % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Rows }, Bins / 8], m![Bins % 8]>()
            .commit_trim::<m![Bins % 8]>()
            .commit()
    }
}

fn bin_registers<Cluster: M, Slice: M>(
    device: &mut Device,
    values: &BinValues,
) -> VrfTensor<f32, Chip, Cluster, Slice, m![Bins]> {
    let values: DmTensor<f32, Chip, Cluster, Slice, m![Bins]> = values.to_dm(&mut device.tdma);
    device
        .sub
        .begin(values.view())
        .fetch::<m![Bins / 8], m![Bins % 8]>()
        .collect::<m![Bins / 8], m![Bins % 8]>()
        .to_vrf()
}

fn row_statistic<Cluster: M, Slice: M, Rows: AxisName>(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cluster, Slice, m![Rows, Bins]>,
    reduction: IntraSliceReduceOpF32,
) -> VrfTensor<f32, Chip, Cluster, Slice, m![Rows, 1 # 8]> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Rows, Bins / 8], m![Bins % 8]>()
        .collect::<m![Rows, Bins / 8], m![Bins % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows, Bins / 4], m![Bins % 4]>()
        .vector_intra_slice_reduce::<Bins, m![Rows], m![1 # 4]>(reduction)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub)
}

/// `Σ_b softmax(logits + offset)_b · weight_b` of each row, all in FP32, the probabilities rounded as `P` says.
fn expectation<D: Logit, P: Probabilities, Cluster: M, Slice: M, Rows: AxisName>(
    device: &mut Device,
    logits: &DmTensor<D, Chip, Cluster, Slice, m![Rows, Bins]>,
    offset: &BinValues,
    weights: &BinValues,
) -> DmTensor<f32, Chip, Cluster, Slice, m![Rows]> {
    let offset = bin_registers(device, offset);
    let biased = D::biased::<_, _, m![Rows]>(device, logits, &offset);
    let largest = row_statistic(device, &biased, IntraSliceReduceOpF32::Max);
    let exponentials: DmTensor<f32, Chip, Cluster, Slice, m![Rows, Bins]> = device
        .main
        .begin(biased.view())
        .fetch::<m![Rows, Bins / 8], m![Bins % 8]>()
        .collect::<m![Rows, Bins / 8], m![Bins % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows, Bins / 4], m![Bins % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &largest)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Rows, Bins / 8], m![Bins % 8]>()
        .vector_final()
        .commit_trim::<m![Bins % 8]>()
        .commit();
    let total = row_statistic(device, &exponentials, IntraSliceReduceOpF32::Add);
    let probabilities: DmTensor<f32, Chip, Cluster, Slice, m![Rows, Bins]> = device
        .main
        .begin(exponentials.view())
        .fetch::<m![Rows, Bins / 8], m![Bins % 8]>()
        .collect::<m![Rows, Bins / 8], m![Bins % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows, Bins / 4], m![Bins % 4]>()
        .vector_fp_div(&total)
        .vector_widen_concat::<m![Rows, Bins / 8], m![Bins % 8]>()
        .vector_final()
        .commit_trim::<m![Bins % 8]>()
        .commit();
    let probabilities = P::weighed::<_, _, m![Rows]>(device, probabilities);
    let weights = bin_registers(device, weights);
    device
        .main
        .begin(probabilities.view())
        .fetch::<m![Rows, Bins / 8], m![Bins % 8]>()
        .collect::<m![Rows, Bins / 8], m![Bins % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows, Bins / 4], m![Bins % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &weights)
        .vector_intra_slice_reduce::<Bins, m![Rows / 2, Rows % 2], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![Rows / 2], m![Rows % 2 # 8]>()
        .commit_trim::<m![Rows % 2]>()
        .commit()
}

fn pair_expectation_whole<D: Logit, P: Probabilities, Pairs: AxisName>(
    device: &mut Device,
    logits: &BinLogits<D, Pairs>,
    offset: &BinValues,
    weights: &BinValues,
) -> Values<Pairs> {
    let logits: PairDm<D, Pairs, PairSlice<Pairs>, m![{ PairAddressed<Pairs> }, Bins]> =
        logits.to_dm(&mut device.tdma);
    // SAFETY: a slice's 32 pairs in the order the DMA addressed them.
    let logits = unsafe { logits.reshape::<Chip, PairCluster<Pairs>, PairSlice<Pairs>, m![PairRows, Bins]>() };
    let values = expectation::<D, P, _, _, PairRows>(device, &logits, offset, weights);
    let values =
        unsafe { values.reshape::<Chip, PairCluster<Pairs>, PairSlice<Pairs>, m![{ PairAddressed<Pairs> }]>() };
    values.to_hbm(&mut device.tdma)
}

fn pair_expectation_tiles<D: Logit, P: Probabilities, Pairs: AxisName>(
    device: &mut Device,
    logits: &BinLogits<D, Pairs>,
    offset: &BinValues,
    weights: &BinValues,
) -> Values<Pairs> {
    let mut output = HbmTensor::new();
    for tile in 0..Pairs::SIZE / 16384 {
        let rows: PairDm<D, Pairs, PairSlice<Pairs>, m![{ PairAddressed<Pairs> }, Bins]> = logits
            .view()
            .tile::<PairTiles<Pairs>, 1, ReadTile<Pairs, m![Bins]>>(tile)
            .to_dm(&mut device.tdma);
        // SAFETY: a slice's 32 pairs in the order the DMA addressed them.
        let rows = unsafe { rows.reshape::<Chip, PairCluster<Pairs>, PairSlice<Pairs>, m![PairRows, Bins]>() };
        let values = expectation::<D, P, _, _, PairRows>(device, &rows, offset, weights);
        let values =
            unsafe { values.reshape::<Chip, PairCluster<Pairs>, PairSlice<Pairs>, m![{ PairAddressed<Pairs> }]>() };
        values
            .view()
            .to_hbm_view(&mut device.tdma, output.view_mut().tile::<PairTiles<Pairs>, 1, WritePairs<Pairs>>(tile));
    }
    output
}

pub trait TokenHeads: TokenLayout {
    type HeadCluster: M;
    type Addressed: M;
    type HeadRows: AxisName;
    type Tile: M;
    type TileRows: M;
}

axes![Rows2 = 2, Rows4 = 4, Rows8 = 8];

impl TokenHeads for tokens128::Tokens {
    type HeadCluster = m![Self / 64 % 2];
    type Addressed = m![Self / 128, Self % 2];
    type HeadRows = Rows2;
    type Tile = m![Self / 128];
    type TileRows = m![Self % 128];
}

impl TokenHeads for tokens256::Tokens {
    type HeadCluster = m![Self % 256 / 64 % 2];
    type Addressed = m![Self % 256 / 128, Self % 2];
    type HeadRows = Rows4;
    type Tile = m![Self / 256];
    type TileRows = m![Self % 256];
}

impl TokenHeads for tokens512::Tokens {
    type HeadCluster = m![Self % 512 / 64 % 2];
    type Addressed = m![Self % 512 / 128, Self % 2];
    type HeadRows = Rows8;
    type Tile = m![Self / 512];
    type TileRows = m![Self % 512];
}

type TokenSlice<T> = m![T / 2 % 32, 1 # 8];

fn single_expectation_whole<D: Logit, P: Probabilities, T: TokenHeads<HeadRows = L>, L: AxisName>(
    device: &mut Device,
    logits: &BinLogits<D, T>,
    offset: &BinValues,
    weights: &BinValues,
) -> Values<T> {
    let logits: DmTensor<D, Chip, T::HeadCluster, TokenSlice<T>, m![{ T::Addressed }, Bins]> =
        logits.to_dm(&mut device.tdma);
    // SAFETY: a slice's tokens in the order the DMA addressed them.
    let logits = unsafe { logits.reshape::<Chip, T::HeadCluster, TokenSlice<T>, m![L, Bins]>() };
    let values = expectation::<D, P, _, _, L>(device, &logits, offset, weights);
    let values = unsafe { values.reshape::<Chip, T::HeadCluster, TokenSlice<T>, m![{ T::Addressed }]>() };
    values.to_hbm(&mut device.tdma)
}

fn single_expectation_tile<D: Logit, P: Probabilities, T: TokenHeads<HeadRows = L>, L: AxisName>(
    device: &mut Device,
    logits: &BinLogits<D, T>,
    offset: &BinValues,
    weights: &BinValues,
) -> Values<T> {
    let mut output = HbmTensor::new();
    for _ in 0..T::SIZE / <T::TileRows as M>::SIZE {
        let rows: DmTensor<D, Chip, T::HeadCluster, TokenSlice<T>, m![{ T::Addressed }, Bins]> =
            logits.view().tile::<T::Tile, 1, m![1 # 1, { T::TileRows }, Bins]>(0).to_dm(&mut device.tdma);
        // SAFETY: a slice's tokens in the order the DMA addressed them.
        let rows = unsafe { rows.reshape::<Chip, T::HeadCluster, TokenSlice<T>, m![L, Bins]>() };
        let values = expectation::<D, P, _, _, L>(device, &rows, offset, weights);
        let values = unsafe { values.reshape::<Chip, T::HeadCluster, TokenSlice<T>, m![{ T::Addressed }]>() };
        values.view().to_hbm_view(&mut device.tdma, output.view_mut().tile::<T::Tile, 1, m![1 #{!} 1, { T::TileRows }]>(0));
    }
    output
}

/// `f32(intra) · same + f32(inter) · different` of a slice's pair logits, in FP32: each pair takes the projection
/// of its own chain relation, as upstream multiplies BF16 logits by FP32 chain masks.
fn select_chain_logits<P: AxisName>(
    device: &mut Device,
    intra: &PairDm<bf16, P, SelectSlice<P>, m![PairRows, Bins]>,
    inter: &PairDm<bf16, P, SelectSlice<P>, m![PairRows, Bins]>,
    same: &PairDm<f32, P, SelectSlice<P>, m![PairRows]>,
    different: &PairDm<f32, P, SelectSlice<P>, m![PairRows]>,
) -> PairDm<f32, P, SelectSlice<P>, m![PairRows, Bins]> {
    type Mask<P> = VrfTensor<f32, Chip, PairCluster<P>, SelectSlice<P>, m![PairRows, 1 # 8]>;
    let same: Mask<P> = device
        .sub
        .begin(same.view())
        .fetch::<m![PairRows], m![1 # 8]>()
        .collect::<m![PairRows], m![1 # 8]>()
        .to_vrf();
    let different: Mask<P> = device
        .sub
        .begin(different.view())
        .fetch::<m![PairRows], m![1 # 8]>()
        .collect::<m![PairRows], m![1 # 8]>()
        .to_vrf();
    let inter: PairDm<f32, P, SelectSlice<P>, m![PairRows, Bins]> = device
        .main
        .begin(inter.view())
        .fetch::<m![PairRows, Bins / 16], m![Bins % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![PairRows, Bins / 8], m![Bins % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![PairRows, Bins / 4], m![Bins % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &different)
        .vector_widen_concat::<m![PairRows, Bins / 8], m![Bins % 8]>()
        .vector_final()
        .commit_trim::<m![Bins % 8]>()
        .commit();
    let mut selected: PairDm<f32, P, SelectSlice<P>, m![PairRows, Bins]> = DmTensor::new();
    for half in 0..2 {
        let inter: VrfTensor<f32, Chip, PairCluster<P>, SelectSlice<P>, m![PairRows, Bins % 32]> = device
            .sub
            .begin(inter.view().tile::<m![Bins / 32], 1, m![PairRows, 1 # 2, Bins % 32]>(half))
            .fetch::<m![PairRows, Bins % 32 / 8], m![Bins % 8]>()
            .collect::<m![PairRows, Bins % 32 / 8], m![Bins % 8]>()
            .to_vrf();
        device
            .main
            .begin(intra.view().tile::<m![Bins / 32], 1, m![PairRows, 1 # 2, Bins % 32]>(half))
            .fetch::<m![PairRows, Bins % 32 / 16], m![Bins % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![PairRows, Bins % 32 / 8], m![Bins % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![PairRows, Bins % 32 / 4], m![Bins % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &same)
            .vector_fp_binary(FpBinaryOp::AddF, &inter)
            .vector_widen_concat::<m![PairRows, Bins % 32 / 8], m![Bins % 8]>()
            .vector_final()
            .commit_trim::<m![Bins % 8]>()
            .commit_view(selected.view_mut().tile::<m![Bins / 32], 1, m![PairRows, 1 #{!} 2, Bins % 32]>(half));
    }
    selected
}

pub type ChainMask<P> = HbmTensor<f32, Chip, m![P]>;

fn chain_selected_whole<P: AxisName>(
    device: &mut Device,
    intra: &BinLogits<bf16, P>,
    inter: &BinLogits<bf16, P>,
    same: &ChainMask<P>,
    different: &ChainMask<P>,
) -> BinLogits<f32, P> {
    type Logits<P> = PairDm<bf16, P, SelectSlice<P>, m![{ PairAddressed<P> }, Bins]>;
    type Mask<P> = PairDm<f32, P, SelectSlice<P>, m![{ PairAddressed<P> }]>;
    let intra: Logits<P> = intra.to_dm(&mut device.tdma);
    // SAFETY: a slice's 32 pairs in the order the DMA addressed them.
    let intra = unsafe { intra.reshape::<Chip, PairCluster<P>, SelectSlice<P>, m![PairRows, Bins]>() };
    let inter: Logits<P> = inter.to_dm(&mut device.tdma);
    let inter = unsafe { inter.reshape::<Chip, PairCluster<P>, SelectSlice<P>, m![PairRows, Bins]>() };
    let same: Mask<P> = same.to_dm(&mut device.tdma);
    let same = unsafe { same.reshape::<Chip, PairCluster<P>, SelectSlice<P>, m![PairRows]>() };
    let different: Mask<P> = different.to_dm(&mut device.tdma);
    let different = unsafe { different.reshape::<Chip, PairCluster<P>, SelectSlice<P>, m![PairRows]>() };
    let selected = select_chain_logits::<P>(device, &intra, &inter, &same, &different);
    let selected = unsafe { selected.reshape::<Chip, PairCluster<P>, SelectSlice<P>, m![{ PairAddressed<P> }, Bins]>() };
    selected.to_hbm(&mut device.tdma)
}

fn chain_selected_tiles<P: AxisName>(
    device: &mut Device,
    intra: &BinLogits<bf16, P>,
    inter: &BinLogits<bf16, P>,
    same: &ChainMask<P>,
    different: &ChainMask<P>,
) -> BinLogits<f32, P> {
    type Logits<P> = PairDm<bf16, P, SelectSlice<P>, m![{ PairAddressed<P> }, Bins]>;
    type Mask<P> = PairDm<f32, P, SelectSlice<P>, m![{ PairAddressed<P> }]>;
    let mut output = HbmTensor::new();
    for tile in 0..P::SIZE / 16384 {
        let intra: Logits<P> =
            intra.view().tile::<PairTiles<P>, 1, ReadTile<P, m![Bins]>>(tile).to_dm(&mut device.tdma);
        // SAFETY: a slice's 32 pairs in the order the DMA addressed them.
        let intra = unsafe { intra.reshape::<Chip, PairCluster<P>, SelectSlice<P>, m![PairRows, Bins]>() };
        let inter: Logits<P> =
            inter.view().tile::<PairTiles<P>, 1, ReadTile<P, m![Bins]>>(tile).to_dm(&mut device.tdma);
        let inter = unsafe { inter.reshape::<Chip, PairCluster<P>, SelectSlice<P>, m![PairRows, Bins]>() };
        let same: Mask<P> = same.view().tile::<PairTiles<P>, 1, ReadPairs<P>>(tile).to_dm(&mut device.tdma);
        let same = unsafe { same.reshape::<Chip, PairCluster<P>, SelectSlice<P>, m![PairRows]>() };
        let different: Mask<P> =
            different.view().tile::<PairTiles<P>, 1, ReadPairs<P>>(tile).to_dm(&mut device.tdma);
        let different = unsafe { different.reshape::<Chip, PairCluster<P>, SelectSlice<P>, m![PairRows]>() };
        let selected = select_chain_logits::<P>(device, &intra, &inter, &same, &different);
        let selected =
            unsafe { selected.reshape::<Chip, PairCluster<P>, SelectSlice<P>, m![{ PairAddressed<P> }, Bins]>() };
        selected
            .view()
            .to_hbm_view(&mut device.tdma, output.view_mut().tile::<PairTiles<P>, 1, WriteTile<P, m![Bins]>>(tile));
    }
    output
}

pub type Single<T> = HbmTensor<f32, Chip, m![T, SingleChannels]>;

pub type LogitWeight = HbmTensor<bf16, Chip, m![Bins, SingleChannels]>;

pub type TokenLogits<T> = BinLogits<bf16, T>;

type BlockIndex<T> = m![T / 128];

type BlockCluster<T> = m![T % 128 / 64];

type BlockSlice<T> = m![T % 128 / 2 % 32, 1 # 8];

type BlockRows<T> = m![T % 128 % 2];

/// `bf16(bf16(s) · Wᵀ)` of one block's tokens: the single state rounded to BF16, FP32 sums rounded once as they commit.
fn block_logits<T: AxisName>(
    device: &mut Device,
    single: &DmTensor<f32, Chip, BlockCluster<T>, BlockSlice<T>, m![{ BlockRows<T> }, SingleChannels]>,
    weight: &DmTensor<bf16, Chip, BlockCluster<T>, BlockSlice<T>, m![Bins, SingleChannels]>,
) -> DmTensor<bf16, Chip, BlockCluster<T>, BlockSlice<T>, m![{ BlockRows<T> }, Bins]> {
    let single: DmTensor<bf16, Chip, BlockCluster<T>, BlockSlice<T>, m![{ BlockRows<T> }, SingleChannels]> = device
        .main
        .begin(single.view())
        .fetch::<m![{ BlockRows<T> }, SingleChannels / 8], m![SingleChannels % 8]>()
        .collect::<m![{ BlockRows<T> }, SingleChannels / 8], m![SingleChannels % 8]>()
        .cast::<bf16, m![SingleChannels % 8 # 16]>()
        .commit_trim::<m![SingleChannels % 8]>()
        .commit();
    let mut logits: DmTensor<bf16, Chip, BlockCluster<T>, BlockSlice<T>, m![{ BlockRows<T> }, Bins]> =
        DmTensor::new();
    for block in 0..Bins::SIZE / 32 {
        let piece = weight.view().tile::<m![Bins / 32], 1, m![1 # 2, Bins % 32, SingleChannels]>(block);
        let piece: TrfTensor<bf16, Chip, BlockCluster<T>, BlockSlice<T>, m![Bins % 8], m![Bins / 8 % 4, SingleChannels]> =
            device
                .sub
                .begin(piece)
                .fetch::<m![Bins % 8, Bins / 8 % 4], m![SingleChannels]>()
                .collect::<m![Bins % 8, Bins / 8 % 4, SingleChannels / 16], m![SingleChannels % 16]>()
                .to_trf();
        device
            .main
            .begin(single.view())
            .fetch::<m![{ BlockRows<T> }, SingleChannels / 16], m![SingleChannels % 16]>()
            .collect::<m![{ BlockRows<T> }, SingleChannels / 16], m![SingleChannels % 16]>()
            .contract_outer::<m![{ BlockRows<T> }, SingleChannels / 32, Bins / 8 % 4], m![SingleChannels % 32], _, _, _>(
                &piece,
            )
            .contract_packet::<m![1]>()
            .contract_time::<m![{ BlockRows<T> }, Bins / 8 % 4]>()
            .contract_lane::<m![{ BlockRows<T> }, Bins / 8 % 4], m![Bins % 8]>(LaneMode::Interleaved)
            .commit_trim::<m![Bins % 8]>()
            .commit_cast::<bf16>()
            .commit_view(logits.view_mut().tile::<m![Bins / 32], 1, m![{ BlockRows<T> }, 1 #{!} 2, Bins % 32]>(block));
    }
    logits
}

fn token_logits_first_block<T: AxisName>(
    device: &mut Device,
    single: &Single<T>,
    weight: &LogitWeight,
) -> TokenLogits<T> {
    let weight: DmTensor<bf16, Chip, BlockCluster<T>, BlockSlice<T>, m![Bins, SingleChannels]> =
        weight.to_dm(&mut device.tdma);
    let mut output = HbmTensor::new();
    for _ in 0..T::SIZE / 128 {
        let rows: DmTensor<f32, Chip, BlockCluster<T>, BlockSlice<T>, m![{ BlockRows<T> }, SingleChannels]> = single
            .view()
            .tile::<BlockIndex<T>, 1, m![1 # ({ BlockIndex<T> }), T % 128, SingleChannels]>(0)
            .to_dm(&mut device.tdma);
        let logits = block_logits::<T>(device, &rows, &weight);
        logits.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<BlockIndex<T>, 1, m![1 #{!} ({ BlockIndex<T> }), T % 128, Bins]>(0),
        );
    }
    output
}

fn token_logits_blocks<T: AxisName>(device: &mut Device, single: &Single<T>, weight: &LogitWeight) -> TokenLogits<T> {
    let weight: DmTensor<bf16, Chip, BlockCluster<T>, BlockSlice<T>, m![Bins, SingleChannels]> =
        weight.to_dm(&mut device.tdma);
    let mut output = HbmTensor::new();
    for block in 0..T::SIZE / 128 {
        let rows: DmTensor<f32, Chip, BlockCluster<T>, BlockSlice<T>, m![{ BlockRows<T> }, SingleChannels]> = single
            .view()
            .tile::<BlockIndex<T>, 1, m![1 # ({ BlockIndex<T> }), T % 128, SingleChannels]>(block)
            .to_dm(&mut device.tdma);
        let logits = block_logits::<T>(device, &rows, &weight);
        logits.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<BlockIndex<T>, 1, m![1 #{!} ({ BlockIndex<T> }), T % 128, Bins]>(block),
        );
    }
    output
}

/// A device copy of a borrowed distogram in the same byte order, so the reductions own the tensor they read.
fn copy_distogram<P: AxisName>(device: &mut Device, distogram: HbmTensorView<'_, bf16, Chip, m![P, Bins]>) -> BinLogits<bf16, P> {
    let distogram: DmTensor<bf16, Chip, m![P / 512 % 2], SelectSlice<P>, m![P / 1024, P % 2, Bins]> =
        distogram.to_dm(&mut device.tdma);
    distogram.to_hbm(&mut device.tdma)
}

/// `f32(bf16(p))` of each contact probability: upstream sums the probabilities in BF16.
fn round_contact<T: TokenLayout<Partners = P>, P: AxisName>(
    device: &mut Device,
    contact: &HbmTensor<f32, Chip, m![T, P]>,
) -> HbmTensor<f32, Chip, m![T, P]> {
    type Map<T, D, Element> = DmTensor<D, Chip, <T as TokenLayout>::Cluster, <T as TokenLayout>::PairedSlice, Element>;
    let contact: Map<T, f32, m![T % 2, P]> = contact.to_dm(&mut device.tdma);
    let rounded: Map<T, bf16, m![T % 2, P]> = device
        .main
        .begin(contact.view())
        .fetch::<m![T % 2, P / 8], m![P % 8]>()
        .collect::<m![T % 2, P / 8], m![P % 8]>()
        .cast::<bf16, m![P % 8 # 16]>()
        .commit_trim::<m![P % 8]>()
        .commit();
    let widened: Map<T, f32, m![T % 2, P]> = device
        .main
        .begin(rounded.view())
        .fetch::<m![T % 2, P / 16], m![P % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![T % 2, P / 8], m![P % 8]>()
        .commit_trim::<m![P % 8]>()
        .commit();
    widened.to_hbm(&mut device.tdma)
}

macro_rules! entries {
    ($pairs:ident, $pair_select:ident, $tokens:ident, $logits:ident) => {
        #[device(chip = 1)]
        pub fn pair_expectation(
            device: &mut Device,
            logits: &BinLogits<f32, Pairs>,
            offset: &BinValues,
            weights: &BinValues,
        ) -> Values<Pairs> {
            super::$pairs::<f32, Exact, Pairs>(device, logits, offset, weights)
        }

        /// The contact probability of every pair: the expectation of the BF16 distogram, its probabilities rounded.
        #[device(chip = 1)]
        pub fn contact_expectation(
            device: &mut Device,
            logits: &BinLogits<bf16, Pairs>,
            offset: &BinValues,
            weights: &BinValues,
        ) -> Values<Pairs> {
            super::$pairs::<bf16, RoundedBf16, Pairs>(device, logits, offset, weights)
        }

        /// The pLDDT of every token: the expectation of its BF16 logits, its probabilities rounded.
        #[device(chip = 1)]
        pub fn token_expectation(
            device: &mut Device,
            logits: &TokenLogits<Tokens>,
            offset: &BinValues,
            weights: &BinValues,
        ) -> Values<Tokens> {
            super::$tokens::<bf16, RoundedBf16, Tokens, _>(device, logits, offset, weights)
        }

        #[device(chip = 1)]
        pub fn chain_selected_logits(
            device: &mut Device,
            intra: &BinLogits<bf16, Pairs>,
            inter: &BinLogits<bf16, Pairs>,
            same: &ChainMask<Pairs>,
            different: &ChainMask<Pairs>,
        ) -> BinLogits<f32, Pairs> {
            super::$pair_select::<Pairs>(device, intra, inter, same, different)
        }

        #[device(chip = 1)]
        pub fn token_logits(device: &mut Device, single: &Single<Tokens>, weight: &LogitWeight) -> TokenLogits<Tokens> {
            super::$logits::<Tokens>(device, single, weight)
        }

        #[device(chip = 1)]
        pub fn copy_distogram(
            device: &mut Device,
            distogram: HbmTensorView<'_, bf16, Chip, m![Pairs, Bins]>,
        ) -> BinLogits<bf16, Pairs> {
            super::copy_distogram::<Pairs>(device, distogram)
        }

        #[device(chip = 1)]
        pub fn round_contact(
            device: &mut Device,
            contact: &HbmTensor<f32, Chip, m![Tokens, Partners]>,
        ) -> HbmTensor<f32, Chip, m![Tokens, Partners]> {
            super::round_contact::<Tokens, Partners>(device, contact)
        }
    };
}

pub mod n128 {
    use super::*;
    pub use tokens128::{Partners, Tokens};
    pub use crate::layout::pairs128::Pairs;
    entries!(pair_expectation_whole, chain_selected_whole, single_expectation_whole, token_logits_first_block);
}

pub mod n256 {
    use super::*;
    pub use tokens256::{Partners, Tokens};
    pub use crate::layout::pairs256::Pairs;
    entries!(pair_expectation_tiles, chain_selected_tiles, single_expectation_tile, token_logits_blocks);
}

pub mod n512 {
    use super::*;
    pub use tokens512::{Partners, Tokens};
    pub use crate::layout::pairs512::Pairs;
    entries!(pair_expectation_tiles, chain_selected_tiles, single_expectation_tile, token_logits_blocks);
}
