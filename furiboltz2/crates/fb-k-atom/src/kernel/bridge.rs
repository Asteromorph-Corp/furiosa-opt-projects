//! The bridges between atoms and tokens: the atom encoder pools atoms into tokens (upstream `atom_to_token_trans`),
//! the decoder broadcasts tokens back to atoms (`a_to_q_trans`), and the input embedder pools its atom rows into the
//! initial token features. Each bridge is two launches: a table written in a launch is never gathered in it.
use super::ops_atom::{
    AtomRows, AtomToTokenWeights, AtomWindows, Block, BridgeChannels, ChunkedAtoms, Chunks, EmbeddingRows,
    Embeddings, FourBlocks, HalfBlock, LoadCluster, LoadSlice, Rings, RowCluster, RowSlice, SingleChannels,
    SixBlocks, TokenAtoms, TokenLanes, TokenPlacement, TokenRows, TokenToAtomWeights, Two, Update,
};
use super::ops_diffusion_attention::window::{Channels, Chip, Query};
use super::precision::AtomPrecision;
use super::rows::{
    BlockWeights, StreamedWeights, add_tokens_rounded, halves, project_relu, project_streamed, project_streamed_halves,
    project_token, relu, relu_f32, round, widen_token, zip,
};
use fb_prim::nn::precision::Halves;
use furiosa_opt_std::prelude::*;

type TokenBlocks<Tok, T, X> = DmTensor<T, Chip, m![1 # 2], m![Tok / 8 # 256], m![Tok % 8, { X }]>;

fn token_weights<Window: AtomWindows>(
    device: &mut Device,
    weights: &AtomToTokenWeights,
) -> StreamedWeights<RowCluster<Window>, BridgeChannels, Channels> {
    // SAFETY: the broadcast placement holds the same bytes as the row cluster.
    unsafe {
        weights
            .to_dm::<LoadCluster<Window>, m![Rings, BridgeChannels % 16, Channels / 16 % 2], m![BridgeChannels / 16, Channels / 32, Channels % 16]>(
                &mut device.tdma,
            )
            .reshape()
    }
}

/// `relu(W · bf16(q))` of the atom rows, `[Query % 8, 768]` BF16: streamed weights, rounded once, then the exact ReLU.
pub(crate) fn project_to_tokens<Window: AtomWindows>(
    device: &mut Device,
    rows: &AtomRows<Window, f32, m![Channels]>,
    weights: &AtomToTokenWeights,
) -> AtomRows<Window, bf16, m![BridgeChannels]> {
    let rows = round(device, rows);
    let weights = token_weights::<Window>(device, weights);
    let projected = project_streamed(device, &rows, &weights);
    relu(device, &projected)
}

/// [`project_to_tokens`] of the faithful score model: `relu(W · q)` in FP32 from the halves of `q` and `W`.
pub(crate) fn faithful_project_to_tokens<Window: AtomWindows>(
    device: &mut Device,
    rows: &AtomRows<Window, f32, m![Channels]>,
    weights: &Halves<AtomToTokenWeights>,
) -> AtomRows<Window, f32, m![BridgeChannels]> {
    let (high, low) = halves(device, rows);
    let (weights, low_weights) = (token_weights::<Window>(device, &weights.high), token_weights::<Window>(device, &weights.low));
    let projected = project_streamed_halves(device, (&high, &low), (&weights, &low_weights));
    relu_f32(device, &projected)
}

/// Each token's atom rows `[TokenAtoms, Width]` gathered from a table `[Rows, Width]` at the host's byte offsets, and
/// their FP32 weights `w` (`1 / (count + 1e-6)`, BF16-rounded for the fast score model, 0 on padding).
fn pool_operands<Tok: TokenPlacement, Table: M, Rows: M, Width: AxisName, Element: MaterializableScalar>(
    device: &mut Device,
    table: &HbmTensor<Element, Chip, Table>,
    index: &HbmTensor<i32, Chip, m![Tok, TokenAtoms]>,
    weights: &HbmTensor<f32, Chip, m![Tok, TokenAtoms]>,
) -> (
    TokenRows<Tok, Element, m![TokenAtoms, Width]>,
    VrfTensor<f32, Chip, <Tok as TokenPlacement>::Cluster, <Tok as TokenPlacement>::Slice, m![TokenAtoms]>,
) {
    let rows: TokenRows<Tok, Element, m![TokenAtoms, Width]> =
        table.gather::<Rows, m![Width]>().by_byte_offsets::<m![Tok, TokenAtoms]>(index).to_dm(&mut device.tdma);
    let weights: TokenRows<Tok, f32, m![TokenAtoms]> = weights.to_dm(&mut device.tdma);
    let weights: VrfTensor<f32, Chip, <Tok as TokenPlacement>::Cluster, <Tok as TokenPlacement>::Slice, m![TokenAtoms]> =
        device.sub.begin(weights.view()).fetch::<m![TokenAtoms / 8], m![TokenAtoms % 8]>().collect::<m![TokenAtoms / 8], m![TokenAtoms % 8]>().to_vrf();
    (rows, weights)
}

/// The fetch of gathered rows `$rows` `[TokenAtoms, $width]` of element `$element`, widened to FP32.
macro_rules! fetch_pool_rows {
    ($device:expr, $rows:expr, $width:ident, bf16) => {
        $device
            .main
            .begin($rows.view())
            .fetch::<m![$width / 16, TokenAtoms], m![$width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![$width / 16, TokenAtoms, $width % 16 / 8], m![$width % 8]>()
    };
    ($device:expr, $rows:expr, $width:ident, f32) => {
        $device
            .main
            .begin($rows.view())
            .fetch::<m![$width / 16, TokenAtoms, $width % 16 / 8], m![$width % 8]>()
            .collect::<m![$width / 16, TokenAtoms, $width % 16 / 8], m![$width % 8]>()
    };
}

/// `Σ_g w_tg · rows_tg` of gathered rows `$rows` of element `$element`, in FP32, up to the vector pass's end. The
/// reducer holds 8 accumulators for the time axes inside the reduced one: keep TokenAtoms innermost.
macro_rules! pool_pass {
    ($device:expr, $rows:expr, $weights:expr, $width:ident, $element:ident) => {
        fetch_pool_rows!($device, $rows, $width, $element)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$width / 16, TokenAtoms, $width % 16 / 8, $width / 4 % 2], m![$width % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), $weights)
            .vector_intra_slice_reduce::<TokenAtoms, m![$width / 16, $width % 16 / 8, $width / 4 % 2], m![$width % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<m![$width / 16, $width % 16 / 8], m![$width % 8]>()
            .vector_final()
    };
}

/// A table element the FP32 pool reads: BF16 rows of the fast encoder, FP32 rows of the faithful one.
pub(crate) trait PoolElement: MaterializableScalar {
    /// `Σ_g w_tg · rows_tg` of each token in FP32, unrounded.
    fn pool_sums<Tok: TokenPlacement, Width: AxisName>(
        device: &mut Device,
        rows: &TokenRows<Tok, Self, m![TokenAtoms, Width]>,
        weights: &VrfTensor<f32, Chip, <Tok as TokenPlacement>::Cluster, <Tok as TokenPlacement>::Slice, m![TokenAtoms]>,
    ) -> TokenRows<Tok, f32, m![Width]>;
}

impl PoolElement for bf16 {
    fn pool_sums<Tok: TokenPlacement, Width: AxisName>(
        device: &mut Device,
        rows: &TokenRows<Tok, bf16, m![TokenAtoms, Width]>,
        weights: &VrfTensor<f32, Chip, <Tok as TokenPlacement>::Cluster, <Tok as TokenPlacement>::Slice, m![TokenAtoms]>,
    ) -> TokenRows<Tok, f32, m![Width]> {
        pool_pass!(device, rows, weights, Width, bf16).commit_trim::<m![Width % 8]>().commit()
    }
}

impl PoolElement for f32 {
    fn pool_sums<Tok: TokenPlacement, Width: AxisName>(
        device: &mut Device,
        rows: &TokenRows<Tok, f32, m![TokenAtoms, Width]>,
        weights: &VrfTensor<f32, Chip, <Tok as TokenPlacement>::Cluster, <Tok as TokenPlacement>::Slice, m![TokenAtoms]>,
    ) -> TokenRows<Tok, f32, m![Width]> {
        pool_pass!(device, rows, weights, Width, f32).commit_trim::<m![Width % 8]>().commit()
    }
}

/// `bf16(Σ_g w_tg · rows[index_tg])` of each token ([`pool_operands`]): weighted and summed in FP32, rounded once.
fn pool<Tok: TokenPlacement, Table: M, Rows: M, Width: AxisName>(
    device: &mut Device,
    table: &HbmTensor<bf16, Chip, Table>,
    index: &HbmTensor<i32, Chip, m![Tok, TokenAtoms]>,
    weights: &HbmTensor<f32, Chip, m![Tok, TokenAtoms]>,
) -> TokenRows<Tok, bf16, m![Width]> {
    let (rows, weights) = pool_operands::<Tok, _, Rows, Width, _>(device, table, index, weights);
    pool_pass!(device, rows, &weights, Width, bf16)
        .cast::<bf16, m![Width % 8 # 16]>()
        .commit_trim::<m![Width % 8]>()
        .commit()
}

/// `Σ_g w_tg · rows[index_tg]` of each token in FP32, as [`pool`] sums it, not rounded: upstream pools
/// `atom_to_token_trans` with autocast disabled.
fn pool_unrounded<Tok: TokenPlacement, Table: M, Rows: M, Width: AxisName, Element: PoolElement>(
    device: &mut Device,
    table: &HbmTensor<Element, Chip, Table>,
    index: &HbmTensor<i32, Chip, m![Tok, TokenAtoms]>,
    weights: &HbmTensor<f32, Chip, m![Tok, TokenAtoms]>,
) -> TokenRows<Tok, f32, m![Width]> {
    let (rows, weights) = pool_operands::<Tok, _, Rows, Width, _>(device, table, index, weights);
    Element::pool_sums::<Tok, Width>(device, &rows, &weights)
}

/// The encoder's `atom_to_token_trans` rows `relu(W · q)` of every atom at precision `P`.
pub(crate) fn atom_to_token_rows<Window: AtomWindows, P: AtomPrecision>(
    device: &mut Device,
    atoms: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
    weights: &P::Weight<AtomToTokenWeights>,
    out: &mut HbmTensor<P::Stored, Chip, m![Window, Query, BridgeChannels]>,
) {
    let rows: AtomRows<Window, f32, m![Channels]> = atoms.to_dm(&mut device.tdma);
    let projected = P::token_rows::<Window>(device, &rows, weights);
    projected.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// The encoder's tokens `a = f32(pool(rows))` `[Tok, 768]`, pooled from the rows an earlier launch wrote.
pub(crate) fn pool_tokens<Tok: TokenPlacement, Table: M, Rows: M>(
    device: &mut Device,
    rows: &HbmTensor<bf16, Chip, Table>,
    pool_index: &HbmTensor<i32, Chip, m![Tok, TokenAtoms]>,
    pool_weights: &HbmTensor<f32, Chip, m![Tok, TokenAtoms]>,
    out: &mut HbmTensor<f32, Chip, m![Tok, BridgeChannels]>,
) {
    let pooled = pool::<Tok, _, Rows, BridgeChannels>(device, rows, pool_index, pool_weights);
    let widened = widen_token(device, &pooled);
    widened.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// The encoder tokens `a = pool(rows)` `[Tok, 768]` in FP32, unrounded ([`pool_unrounded`]), from the rows an earlier
/// launch wrote: the tiled sampler's and the faithful score model's.
pub(crate) fn pool_tokens_unrounded<Tok: TokenPlacement, Table: M, Rows: M, Element: PoolElement>(
    device: &mut Device,
    rows: &HbmTensor<Element, Chip, Table>,
    pool_index: &HbmTensor<i32, Chip, m![Tok, TokenAtoms]>,
    pool_weights: &HbmTensor<f32, Chip, m![Tok, TokenAtoms]>,
    out: &mut HbmTensor<f32, Chip, m![Tok, BridgeChannels]>,
) {
    let pooled = pool_unrounded::<Tok, _, Rows, BridgeChannels, Element>(device, rows, pool_index, pool_weights);
    pooled.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// One chunk's `relu(W · q)` rows at precision `P` into tile `chunk` of the chunk-major table the token means pool.
pub(crate) fn atom_to_token_chunk<Window: AtomWindows, P: AtomPrecision>(
    device: &mut Device,
    atoms: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
    weights: &P::Weight<AtomToTokenWeights>,
    chunk: &HbmScalar<usize>,
    out: &mut HbmTensor<P::Stored, Chip, m![Chunks, Window, Query, BridgeChannels]>,
) {
    atom_to_token_tile::<Window, Chunks, P>(device, atoms, weights, chunk, out)
}

/// One chunk's `relu(W · q)` rows at precision `P` into tile `chunk` of a chunk-major table of `Slots` chunks.
pub(crate) fn atom_to_token_tile<Window: AtomWindows, Slots: AxisName, P: AtomPrecision>(
    device: &mut Device,
    atoms: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
    weights: &P::Weight<AtomToTokenWeights>,
    chunk: &HbmScalar<usize>,
    out: &mut HbmTensor<P::Stored, Chip, m![Slots, Window, Query, BridgeChannels]>,
) {
    let chunk = chunk.to_spm(&mut device.tdma);
    let rows: AtomRows<Window, f32, m![Channels]> = atoms.to_dm(&mut device.tdma);
    let projected = P::token_rows::<Window>(device, &rows, weights);
    projected.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut().tile::<m![Slots], 1, m![1 #{!} ({ m![Slots] }), Window, Query, BridgeChannels]>(chunk),
    );
}

/// `q = q_skip + mask · b[token(atom)]`: each atom's FP32 token row gathered from `b` `[Tok, 128]` at the host's
/// byte offsets of 512-byte rows, zero for atoms without a token.
fn broadcast_to_atoms<Window: AtomWindows, Tok: TokenPlacement>(
    device: &mut Device,
    token_rows: &HbmTensor<f32, Chip, m![Tok, Channels]>,
    atom_token: &HbmTensor<i32, Chip, m![Window, Query]>,
    atom_mask: &HbmTensor<f32, Chip, m![Window, Query]>,
    q_skip: &AtomRows<Window, f32, m![Channels]>,
) -> AtomRows<Window, f32, m![Channels]> {
    let gathered: AtomRows<Window, f32, m![Channels]> = token_rows
        .gather::<m![Tok], m![Channels]>()
        .by_byte_offsets::<m![Window, Query]>(atom_token)
        .to_dm(&mut device.tdma);
    let mask: DmTensor<f32, Chip, RowCluster<Window>, RowSlice<Window>, m![Query % 8]> =
        atom_mask.to_dm(&mut device.tdma);
    let mask: VrfTensor<f32, Chip, RowCluster<Window>, RowSlice<Window>, m![Query % 8]> =
        device.sub.begin(mask.view()).fetch::<m![1], m![Query % 8]>().collect::<m![1], m![Query % 8]>().to_vrf();
    let masked: AtomRows<Window, f32, m![Channels]> = device
        .main
        .begin(gathered.view())
        .fetch::<m![Query % 8, Channels / 8], m![Channels % 8]>()
        .collect::<m![Query % 8, Channels / 8], m![Channels % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Query % 8, Channels / 4], m![Channels % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &mask)
        .vector_widen_concat::<m![Query % 8, Channels / 8], m![Channels % 8]>()
        .vector_final()
        .commit_trim::<m![Channels % 8]>()
        .commit();
    zip(device, q_skip, &masked, FpBinaryOp::AddF)
}

fn token_block_weights<Tok: TokenPlacement>(
    device: &mut Device,
    weights: &DmTensor<bf16, Chip, m![1 # 2], m![Tok / 8 # 256], m![FourBlocks, HalfBlock, BridgeChannels]>,
    block: usize,
) -> TrfTensor<bf16, Chip, m![1 # 2], m![Tok / 8 # 256], m![HalfBlock % 8], m![HalfBlock / 8, BridgeChannels]> {
    device
        .sub
        .begin(weights.view().tile::<m![FourBlocks], 1, m![1 # 4, HalfBlock, BridgeChannels]>(block))
        .fetch::<m![HalfBlock % 8, HalfBlock / 8, BridgeChannels / 16], m![BridgeChannels % 16]>()
        .collect::<m![HalfBlock % 8, HalfBlock / 8, BridgeChannels / 16], m![BridgeChannels % 16]>()
        .to_trf()
}

/// The `a_to_q_trans` contraction of BF16 token blocks `$tokens` against one block's weights, FP32 sums.
macro_rules! token_block_sums_chain {
    ($device:expr, $tokens:expr, $block_weights:expr) => {
        $device
            .main
            .begin($tokens.view())
            .fetch::<m![Tok % 8, BridgeChannels / 16], m![BridgeChannels % 16]>()
            .collect::<m![Tok % 8, BridgeChannels / 16], m![BridgeChannels % 16]>()
            .contract_outer::<m![Tok % 8, BridgeChannels / 32, HalfBlock / 8], m![BridgeChannels % 32], _, _, _>(&$block_weights)
            .contract_packet::<m![1]>()
            .contract_time::<m![Tok % 8, HalfBlock / 8]>()
            .contract_lane::<m![Tok % 8, HalfBlock / 8], m![HalfBlock % 8]>(LaneMode::Interleaved)
    };
}

/// The decoder's `a_to_q_trans` rows `f32(bf16(W · bf16(a)))` `[Tok, 128]` from the tokens `a` `[Tok, 768]`: eight
/// tokens in each slice, so the weights reach `Tok / 8` slices.
pub(crate) fn token_to_atom_rows<Tok: TokenPlacement>(
    device: &mut Device,
    tokens: &HbmTensor<f32, Chip, m![Tok, BridgeChannels]>,
    weights: &TokenToAtomWeights,
    out: &mut HbmTensor<f32, Chip, m![Tok, Channels]>,
) {
    let tokens: TokenBlocks<Tok, f32, m![BridgeChannels]> = tokens.to_dm(&mut device.tdma);
    let tokens: TokenBlocks<Tok, bf16, m![BridgeChannels]> = device
        .main
        .begin(tokens.view())
        .fetch::<m![Tok % 8, BridgeChannels / 8], m![BridgeChannels % 8]>()
        .collect::<m![Tok % 8, BridgeChannels / 8], m![BridgeChannels % 8]>()
        .cast::<bf16, m![BridgeChannels % 8 # 16]>()
        .commit_trim::<m![BridgeChannels % 8]>()
        .commit();
    let weights: DmTensor<bf16, Chip, m![1 # 2], m![Tok / 8 # 256], m![FourBlocks, HalfBlock, BridgeChannels]> =
        weights.to_dm(&mut device.tdma);
    let mut output: DmTensor<bf16, Chip, m![1 # 2], m![Tok / 8 # 256], m![Tok % 8, FourBlocks, HalfBlock]> =
        DmTensor::new();
    #[unroll]
    for block in 0..FourBlocks::SIZE {
        let block_weights = token_block_weights::<Tok>(device, &weights, block);
        token_block_sums_chain!(device, tokens, block_weights)
            .cast::<bf16, m![HalfBlock % 8 # 16]>()
            .commit_trim::<m![HalfBlock % 8]>()
            .commit_view(output.view_mut().tile::<m![FourBlocks], 1, m![Tok % 8, 1 #{!} 4, HalfBlock]>(block));
    }
    // SAFETY: the four blocks of 32 outputs are the 128 channels.
    let output: TokenBlocks<Tok, bf16, m![Channels]> =
        unsafe { output.reshape::<Chip, m![1 # 2], m![Tok / 8 # 256], m![Tok % 8, Channels]>() };
    let output: TokenBlocks<Tok, f32, m![Channels]> = device
        .sub
        .begin(output.view())
        .fetch::<m![Tok % 8, Channels / 16], m![Channels % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tok % 8, Channels / 8], m![Channels % 8]>()
        .commit_trim::<m![Channels % 8]>()
        .commit();
    output.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

fn token_block_sums<Tok: TokenPlacement>(
    device: &mut Device,
    tokens: &TokenBlocks<Tok, bf16, m![BridgeChannels]>,
    weights: &DmTensor<bf16, Chip, m![1 # 2], m![Tok / 8 # 256], m![FourBlocks, HalfBlock, BridgeChannels]>,
) -> TokenBlocks<Tok, f32, m![Channels]> {
    let mut output: DmTensor<f32, Chip, m![1 # 2], m![Tok / 8 # 256], m![Tok % 8, FourBlocks, HalfBlock]> =
        DmTensor::new();
    #[unroll]
    for block in 0..FourBlocks::SIZE {
        let block_weights = token_block_weights::<Tok>(device, weights, block);
        token_block_sums_chain!(device, tokens, block_weights)
            .commit_trim::<m![HalfBlock % 8]>()
            .commit_view(output.view_mut().tile::<m![FourBlocks], 1, m![Tok % 8, 1 #{!} 4, HalfBlock]>(block));
    }
    // SAFETY: the four blocks of 32 outputs are the 128 channels.
    unsafe { output.reshape::<Chip, m![1 # 2], m![Tok / 8 # 256], m![Tok % 8, Channels]>() }
}

fn add_token_blocks<Tok: TokenPlacement>(
    device: &mut Device,
    lhs: &TokenBlocks<Tok, f32, m![Channels]>,
    rhs: &TokenBlocks<Tok, f32, m![Channels]>,
) -> TokenBlocks<Tok, f32, m![Channels]> {
    zip_f32_rows!(device, Tok, Channels, lhs, rhs, FpBinaryOp::AddF, f32)
}

/// [`token_to_atom_rows`] of the faithful score model: `W · a` in FP32 from the halves of `a` and `W`.
pub(crate) fn faithful_token_to_atom_rows<Tok: TokenPlacement>(
    device: &mut Device,
    tokens: &HbmTensor<f32, Chip, m![Tok, BridgeChannels]>,
    weights: &Halves<TokenToAtomWeights>,
    out: &mut HbmTensor<f32, Chip, m![Tok, Channels]>,
) {
    let tokens: TokenBlocks<Tok, f32, m![BridgeChannels]> = tokens.to_dm(&mut device.tdma);
    let (high, low) = halves(device, &tokens);
    let weight: DmTensor<bf16, Chip, m![1 # 2], m![Tok / 8 # 256], m![FourBlocks, HalfBlock, BridgeChannels]> =
        weights.high.to_dm(&mut device.tdma);
    let low_weight: DmTensor<bf16, Chip, m![1 # 2], m![Tok / 8 # 256], m![FourBlocks, HalfBlock, BridgeChannels]> =
        weights.low.to_dm(&mut device.tdma);
    let sums = three_product_sum!(
        device,
        (&high, &low),
        (&weight, &low_weight),
        token_block_sums::<Tok>,
        add_token_blocks::<Tok>
    );
    sums.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// The decoder's atom rows `q = q_skip + mask · rows[token(atom)]`, from the `a_to_q_trans` rows an earlier launch
/// wrote.
pub(crate) fn tokens_to_atoms<Window: AtomWindows, Tok: TokenPlacement>(
    device: &mut Device,
    rows: &HbmTensor<f32, Chip, m![Tok, Channels]>,
    atom_token: &HbmTensor<i32, Chip, m![Window, Query]>,
    atom_mask: &HbmTensor<f32, Chip, m![Window, Query]>,
    q_skip: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
    out: &mut HbmTensor<f32, Chip, m![Window, Query, Channels]>,
) {
    let q_skip: AtomRows<Window, f32, m![Channels]> = q_skip.to_dm(&mut device.tdma);
    let atoms = broadcast_to_atoms::<Window, Tok>(device, rows, atom_token, atom_mask, &q_skip);
    atoms.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

fn load_atom_rows<Window: AtomWindows>(
    device: &mut Device,
    atoms: &HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
    weights: &HbmTensor<bf16, Chip, m![SixBlocks, Block, Channels]>,
) -> (AtomRows<Window, bf16, m![Channels]>, BlockWeights<RowCluster<Window>, RowSlice<Window>, SixBlocks, Channels>) {
    let atoms: AtomRows<Window, bf16, m![Channels]> = atoms.to_dm(&mut device.tdma);
    // SAFETY: the broadcast placement holds the same bytes as the row placement.
    let weights: BlockWeights<RowCluster<Window>, RowSlice<Window>, SixBlocks, Channels> = unsafe {
        weights.to_dm::<LoadCluster<Window>, LoadSlice<Window>, m![SixBlocks, Block, Channels]>(&mut device.tdma).reshape()
    };
    (atoms, weights)
}

/// `bf16(relu(W · q))` `[Query % 8, 384]`, the input embedder's `atom_to_token_trans`.
fn project_atom_rows<Window: AtomWindows>(
    device: &mut Device,
    atoms: &AtomRows<Window, bf16, m![Channels]>,
    weights: &BlockWeights<RowCluster<Window>, RowSlice<Window>, SixBlocks, Channels>,
) -> AtomRows<Window, bf16, m![SingleChannels]> {
    let projected = project_relu(device, atoms, weights);
    // SAFETY: the six blocks of 64 outputs are the 384 channels.
    unsafe { projected.reshape::<Chip, RowCluster<Window>, RowSlice<Window>, m![Query % 8, SingleChannels]>() }
}

/// The input embedder's `atom_to_token_trans` rows of every atom, the table [`embed_tokens`] pools from.
pub(crate) fn embed_atom_rows<Window: AtomWindows>(
    device: &mut Device,
    atoms: &HbmTensor<bf16, Chip, m![Window, Query, Channels]>,
    weights: &HbmTensor<bf16, Chip, m![SixBlocks, Block, Channels]>,
    out: &mut HbmTensor<bf16, Chip, m![Window, Query, SingleChannels]>,
) {
    let (atoms, weights) = load_atom_rows::<Window>(device, atoms, weights);
    let rows = project_atom_rows::<Window>(device, &atoms, &weights);
    rows.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

fn token_features<Tok: TokenPlacement>(
    device: &mut Device,
    features: &HbmTensor<bf16, Chip, m![Two, Tok, TokenLanes]>,
    slot: usize,
) -> TokenRows<Tok, bf16, m![TokenLanes]> {
    features.view().tile::<m![Two], 1, m![1 # 2, Tok, TokenLanes]>(slot).to_dm(&mut device.tdma)
}

fn token_feature_weights<Tok: TokenPlacement>(
    device: &mut Device,
    weights: &HbmTensor<bf16, Chip, m![Two, SixBlocks, Block, TokenLanes]>,
    slot: usize,
) -> BlockWeights<<Tok as TokenPlacement>::Cluster, <Tok as TokenPlacement>::Slice, SixBlocks, TokenLanes> {
    // SAFETY: the broadcast placement holds the same bytes as the token placement.
    unsafe {
        weights
            .view()
            .tile::<m![Two], 1, m![1 # 2, SixBlocks, Block, TokenLanes]>(slot)
            .to_dm::<<Tok as TokenPlacement>::LoadCluster, <Tok as TokenPlacement>::LoadSlice, m![SixBlocks, Block, TokenLanes]>(
                &mut device.tdma,
            )
            .reshape()
    }
}

/// `bf16(x · Wᵀ)` of a token feature row, 64 → 384.
fn project_token_features<Tok: TokenPlacement>(
    device: &mut Device,
    features: &TokenRows<Tok, bf16, m![TokenLanes]>,
    weights: &BlockWeights<<Tok as TokenPlacement>::Cluster, <Tok as TokenPlacement>::Slice, SixBlocks, TokenLanes>,
) -> TokenRows<Tok, bf16, m![SingleChannels]> {
    let projected = project_token(device, features, weights);
    // SAFETY: the six blocks of 64 outputs are the 384 channels.
    unsafe { projected.reshape::<Chip, <Tok as TokenPlacement>::Cluster, <Tok as TokenPlacement>::Slice, m![SingleChannels]>() }
}

/// The input embedder's `s_inputs` `[Tok, 384]` FP32 from a table of its atom rows: `bf16(bf16(pool + W_res · res) +
/// W_prof · prof)` plus the token's embedding rows (method, modified, cyclic, molecule type; row 0 is zero), in FP32.
pub(crate) fn embed_tokens<Tok: TokenPlacement, Table: M, Rows: M>(
    device: &mut Device,
    table: &HbmTensor<bf16, Chip, Table>,
    pool_index: &HbmTensor<i32, Chip, m![Tok, TokenAtoms]>,
    pool_weights: &HbmTensor<f32, Chip, m![Tok, TokenAtoms]>,
    features: &HbmTensor<bf16, Chip, m![Two, Tok, TokenLanes]>,
    weights: &HbmTensor<bf16, Chip, m![Two, SixBlocks, Block, TokenLanes]>,
    embedding: &HbmTensor<f32, Chip, m![EmbeddingRows, SingleChannels]>,
    embedding_index: &HbmTensor<i32, Chip, m![Tok, Embeddings]>,
    out: &mut HbmTensor<f32, Chip, m![Tok, SingleChannels]>,
) {
    let pooled = pool::<Tok, _, Rows, SingleChannels>(device, table, pool_index, pool_weights);
    let (residue_features, residue_weights) =
        (token_features::<Tok>(device, features, 0), token_feature_weights::<Tok>(device, weights, 0));
    let residue = project_token_features::<Tok>(device, &residue_features, &residue_weights);
    let (profile_features, profile_weights) =
        (token_features::<Tok>(device, features, 1), token_feature_weights::<Tok>(device, weights, 1));
    let profile = project_token_features::<Tok>(device, &profile_features, &profile_weights);
    let single = add_tokens_rounded(device, &pooled, &residue);
    let single = add_tokens_rounded(device, &single, &profile);
    let mut terms: TokenRows<Tok, f32, m![Embeddings, SingleChannels]> = embedding
        .gather::<m![EmbeddingRows], m![SingleChannels]>()
        .by_byte_offsets::<m![Tok, Embeddings]>(embedding_index)
        .to_dm(&mut device.tdma);
    device
        .main
        .begin(single.view())
        .fetch::<m![SingleChannels / 16], m![SingleChannels % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![SingleChannels / 8], m![SingleChannels % 8]>()
        .commit_trim::<m![SingleChannels % 8]>()
        .commit_view(terms.view_mut().tile::<m![Embeddings], 1, m![1 #{!} 5, SingleChannels]>(0));
    let single: TokenRows<Tok, f32, m![SingleChannels]> = device
        .main
        .begin(terms.view())
        .fetch::<m![SingleChannels / 8, Embeddings], m![SingleChannels % 8]>()
        .collect::<m![SingleChannels / 8, Embeddings], m![SingleChannels % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![SingleChannels / 8, Embeddings, SingleChannels / 4 % 2], m![SingleChannels % 4]>()
        .vector_intra_slice_reduce::<Embeddings, m![SingleChannels / 8, SingleChannels / 4 % 2], m![SingleChannels % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![SingleChannels / 8], m![SingleChannels % 8]>()
        .vector_final()
        .commit_trim::<m![SingleChannels % 8]>()
        .commit();
    single.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// The sampler's position update `[16384, 8]` of the precision's element `Element` gathered from the chunk-major
/// decoder output at the host's byte offsets (`model::atom::stream_rows`), 32 atoms in each slice.
pub(crate) fn gather_update<Window: AtomWindows, Element: MaterializableScalar>(
    device: &mut Device,
    chunks: &HbmTensor<Element, Chip, m![Chunks, Window, Query, Update]>,
    index: &HbmTensor<i32, Chip, m![ChunkedAtoms]>,
    out: &mut HbmTensor<Element, Chip, m![ChunkedAtoms, Update]>,
) {
    let rows: DmTensor<Element, Chip, m![ChunkedAtoms / 8192], m![ChunkedAtoms / 32 % 256], m![ChunkedAtoms % 32, Update]> = chunks
        .gather::<m![Chunks, Window, Query], m![Update]>()
        .by_byte_offsets::<m![ChunkedAtoms]>(index)
        .to_dm(&mut device.tdma);
    rows.view().to_hbm_view(&mut device.tdma, out.view_mut());
}
