//! The tiled sampler's chunk-major table of the encoder's `atom_to_token_trans` rows (above 512 tokens), and each
//! 256-token tile's tokens pooled from it in FP32 at the host's byte offsets (`model::atom::pool_tables_streamed`).
use super::bridge::{atom_to_token_tile, pool_tokens_unrounded};
use super::ops_atom::w128::n256::Tok;
use super::ops_atom::w128::{Channels, Chip, Query, Window};
use super::ops_atom::{AtomToTokenWeights, BridgeChannels, TokenAtoms};
use fb_prim::nn::precision::{Faithful, Fast, Halves};
use furiosa_opt_std::prelude::*;

axes![TiledChunks = 128];

/// One chunk's `relu(W · bf16(q))` rows into tile `chunk` of the table.
#[device(chip = 1)]
pub fn atom_to_token_chunk(
    device: &mut Device,
    q: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
    weights: &AtomToTokenWeights,
    chunk: &HbmScalar<usize>,
    out: &mut HbmTensor<bf16, Chip, m![TiledChunks, Window, Query, BridgeChannels]>,
) {
    atom_to_token_tile::<Window, TiledChunks, Fast>(device, q, weights, chunk, out)
}

/// [`atom_to_token_chunk`] of the faithful score model: FP32 rows from the halves of the atom rows and the weight.
#[device(chip = 1)]
pub fn faithful_atom_to_token_chunk(
    device: &mut Device,
    rows: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
    weights: &Halves<AtomToTokenWeights>,
    chunk: &HbmScalar<usize>,
    out: &mut HbmTensor<f32, Chip, m![TiledChunks, Window, Query, BridgeChannels]>,
) {
    atom_to_token_tile::<Window, TiledChunks, Faithful>(device, rows, weights, chunk, out)
}

/// The encoder tokens of one 256-token tile pooled from every chunk's rows, in FP32.
#[device(chip = 1)]
pub fn chunks_to_tokens(
    device: &mut Device,
    rows: &HbmTensor<bf16, Chip, m![TiledChunks, Window, Query, BridgeChannels]>,
    pool_index: &HbmTensor<i32, Chip, m![Tok, TokenAtoms]>,
    pool_weights: &HbmTensor<f32, Chip, m![Tok, TokenAtoms]>,
    out: &mut HbmTensor<f32, Chip, m![Tok, BridgeChannels]>,
) {
    pool_tokens_unrounded::<Tok, _, m![TiledChunks, Window, Query], _>(device, rows, pool_index, pool_weights, out)
}

/// [`chunks_to_tokens`] of the faithful score model, from FP32 rows.
#[device(chip = 1)]
pub fn faithful_chunks_to_tokens(
    device: &mut Device,
    rows: &HbmTensor<f32, Chip, m![TiledChunks, Window, Query, BridgeChannels]>,
    pool_index: &HbmTensor<i32, Chip, m![Tok, TokenAtoms]>,
    pool_weights: &HbmTensor<f32, Chip, m![Tok, TokenAtoms]>,
    out: &mut HbmTensor<f32, Chip, m![Tok, BridgeChannels]>,
) {
    pool_tokens_unrounded::<Tok, _, m![TiledChunks, Window, Query], _>(device, rows, pool_index, pool_weights, out)
}
