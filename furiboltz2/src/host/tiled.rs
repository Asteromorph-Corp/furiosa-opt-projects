//! Host-side tiled tensor containers (`TiledSingle`, `TiledPair`) for inputs above 512 tokens (`N = 256 * k`); each
//! tile is a standalone 256-token HBM tensor in the `tokens256` layouts.
#![allow(dead_code)]

use crate::host::values::{upload, zeros_f32};
use crate::pairformer::residual_stream::{pair256, single256};
use eyre::{Result, ensure};
use furiosa_opt_std::prelude::*;

pub const TILE: usize = 256;

pub const SINGLE_CHANNELS: usize = 384;

pub const PAIR_CHANNELS: usize = 128;

pub fn tile_count(logical_tokens: usize) -> usize {
    logical_tokens.div_ceil(TILE).max(1)
}

pub fn padded_tokens(logical_tokens: usize) -> usize {
    tile_count(logical_tokens) * TILE
}

/// Splits a dense `[logical_tokens, 384]` single tensor into `k` zero-padded `[256, 384]` tiles.
pub fn pack_single_tiles(values: &[f32], logical_tokens: usize) -> Result<Vec<Vec<f32>>> {
    ensure!(
        values.len() == logical_tokens * SINGLE_CHANNELS,
        "single tensor length {} does not match [{logical_tokens}, {SINGLE_CHANNELS}]",
        values.len()
    );
    let count = tile_count(logical_tokens);
    let mut tiles = Vec::with_capacity(count);
    for tile_idx in 0..count {
        let mut tile = vec![0.0f32; TILE * SINGLE_CHANNELS];
        let start = tile_idx * TILE;
        let valid = logical_tokens.saturating_sub(start).min(TILE);
        if valid > 0 {
            let src_start = start * SINGLE_CHANNELS;
            let len = valid * SINGLE_CHANNELS;
            tile[..len].copy_from_slice(&values[src_start..src_start + len]);
        }
        tiles.push(tile);
    }
    Ok(tiles)
}

pub fn unpack_single_tiles(tiles: &[Vec<f32>], logical_tokens: usize) -> Result<Vec<f32>> {
    let expected = tile_count(logical_tokens);
    ensure!(
        tiles.len() == expected,
        "expected {expected} single tiles for {logical_tokens} tokens, got {}",
        tiles.len()
    );
    let mut out = vec![0.0f32; logical_tokens * SINGLE_CHANNELS];
    for (tile_idx, tile) in tiles.iter().enumerate() {
        ensure!(
            tile.len() == TILE * SINGLE_CHANNELS,
            "single tile {tile_idx} has {} values, expected {}",
            tile.len(),
            TILE * SINGLE_CHANNELS
        );
        let start = tile_idx * TILE;
        let valid = logical_tokens.saturating_sub(start).min(TILE);
        if valid > 0 {
            let dst_start = start * SINGLE_CHANNELS;
            let len = valid * SINGLE_CHANNELS;
            out[dst_start..dst_start + len].copy_from_slice(&tile[..len]);
        }
    }
    Ok(out)
}

/// Splits a dense `[logical_tokens, logical_tokens, 128]` pair tensor into a `k × k` grid of zero-padded
/// `[256, 256, 128]` tiles.
pub fn pack_pair_tiles(values: &[f32], logical_tokens: usize) -> Result<Vec<Vec<Vec<f32>>>> {
    let expected_len = logical_tokens * logical_tokens * PAIR_CHANNELS;
    ensure!(
        values.len() == expected_len,
        "pair tensor length {} does not match [{logical_tokens}, {logical_tokens}, {PAIR_CHANNELS}]",
        values.len()
    );
    let count = tile_count(logical_tokens);
    let row_stride = logical_tokens * PAIR_CHANNELS;
    let tile_row_stride = TILE * PAIR_CHANNELS;
    let mut grid = Vec::with_capacity(count);
    for row_tile in 0..count {
        let row_start = row_tile * TILE;
        let valid_rows = logical_tokens.saturating_sub(row_start).min(TILE);
        let mut row_vec = Vec::with_capacity(count);
        for col_tile in 0..count {
            let col_start = col_tile * TILE;
            let valid_cols = logical_tokens.saturating_sub(col_start).min(TILE);
            let mut tile = vec![0.0f32; TILE * TILE * PAIR_CHANNELS];
            let copy_len = valid_cols * PAIR_CHANNELS;
            if copy_len > 0 {
                for local_row in 0..valid_rows {
                    let src_offset = (row_start + local_row) * row_stride + col_start * PAIR_CHANNELS;
                    let dst_offset = local_row * tile_row_stride;
                    tile[dst_offset..dst_offset + copy_len]
                        .copy_from_slice(&values[src_offset..src_offset + copy_len]);
                }
            }
            row_vec.push(tile);
        }
        grid.push(row_vec);
    }
    Ok(grid)
}

pub fn unpack_pair_tiles(grid: &[Vec<Vec<f32>>], logical_tokens: usize) -> Result<Vec<f32>> {
    let expected = tile_count(logical_tokens);
    ensure!(
        grid.len() == expected,
        "expected {expected} pair tile rows for {logical_tokens} tokens, got {}",
        grid.len()
    );
    let row_stride = logical_tokens * PAIR_CHANNELS;
    let tile_row_stride = TILE * PAIR_CHANNELS;
    let mut out = vec![0.0f32; logical_tokens * logical_tokens * PAIR_CHANNELS];
    for (row_tile, row_vec) in grid.iter().enumerate() {
        ensure!(
            row_vec.len() == expected,
            "pair tile row {row_tile} has {} columns, expected {expected}",
            row_vec.len()
        );
        let row_start = row_tile * TILE;
        let valid_rows = logical_tokens.saturating_sub(row_start).min(TILE);
        for (col_tile, tile) in row_vec.iter().enumerate() {
            ensure!(
                tile.len() == TILE * TILE * PAIR_CHANNELS,
                "pair tile ({row_tile}, {col_tile}) has {} values, expected {}",
                tile.len(),
                TILE * TILE * PAIR_CHANNELS
            );
            let col_start = col_tile * TILE;
            let valid_cols = logical_tokens.saturating_sub(col_start).min(TILE);
            let copy_len = valid_cols * PAIR_CHANNELS;
            if copy_len > 0 {
                for local_row in 0..valid_rows {
                    let src_offset = local_row * tile_row_stride;
                    let dst_offset = (row_start + local_row) * row_stride + col_start * PAIR_CHANNELS;
                    out[dst_offset..dst_offset + copy_len]
                        .copy_from_slice(&tile[src_offset..src_offset + copy_len]);
                }
            }
        }
    }
    Ok(out)
}

/// Builds `k` per-token binary mask tiles (`1.0` for live tokens `< logical_tokens`, `0.0` for padding).
pub fn build_token_mask_tiles(logical_tokens: usize) -> Vec<Vec<f32>> {
    let count = tile_count(logical_tokens);
    (0..count)
        .map(|tile_idx| {
            let start = tile_idx * TILE;
            let valid = logical_tokens.saturating_sub(start).min(TILE);
            let mut mask = vec![0.0f32; TILE];
            mask[..valid].fill(1.0);
            mask
        })
        .collect()
}

/// Builds a `k × k` grid of `[256, 256]` binary pair mask tiles (`1.0` where both tokens are `< logical_tokens`).
pub fn build_pair_mask_tiles(logical_tokens: usize) -> Vec<Vec<Vec<f32>>> {
    let count = tile_count(logical_tokens);
    (0..count)
        .map(|row_tile| {
            let valid_rows = logical_tokens.saturating_sub(row_tile * TILE).min(TILE);
            (0..count)
                .map(|col_tile| {
                    let valid_cols = logical_tokens.saturating_sub(col_tile * TILE).min(TILE);
                    let mut mask = vec![0.0f32; TILE * TILE];
                    for local_row in 0..valid_rows {
                        let offset = local_row * TILE;
                        mask[offset..offset + valid_cols].fill(1.0);
                    }
                    mask
                })
                .collect()
        })
        .collect()
}

pub fn pack_token_mask_tiles(mask: &[f32], logical_tokens: usize) -> Result<Vec<Vec<f32>>> {
    ensure!(
        mask.len() == logical_tokens,
        "token mask length mismatch: expected {logical_tokens}, got {}",
        mask.len()
    );
    let count = tile_count(logical_tokens);
    Ok((0..count)
        .map(|tile_idx| {
            let start = tile_idx * TILE;
            let valid = logical_tokens.saturating_sub(start).min(TILE);
            let mut tile = vec![0.0f32; TILE];
            if valid > 0 {
                tile[..valid].copy_from_slice(&mask[start..start + valid]);
            }
            tile
        })
        .collect())
}

pub fn pack_pair_mask_tiles(mask: &[f32], logical_tokens: usize) -> Result<Vec<Vec<Vec<f32>>>> {
    let expected = logical_tokens * logical_tokens;
    ensure!(
        mask.len() == expected,
        "pair mask length mismatch: expected {expected}, got {}",
        mask.len()
    );
    let count = tile_count(logical_tokens);
    Ok((0..count)
        .map(|row_tile| {
            let row_start = row_tile * TILE;
            let valid_rows = logical_tokens.saturating_sub(row_start).min(TILE);
            (0..count)
                .map(|col_tile| {
                    let col_start = col_tile * TILE;
                    let valid_cols = logical_tokens.saturating_sub(col_start).min(TILE);
                    let mut tile = vec![0.0f32; TILE * TILE];
                    if valid_cols > 0 {
                        for local_row in 0..valid_rows {
                            let src_offset = (row_start + local_row) * logical_tokens + col_start;
                            let dst_offset = local_row * TILE;
                            tile[dst_offset..dst_offset + valid_cols]
                                .copy_from_slice(&mask[src_offset..src_offset + valid_cols]);
                        }
                    }
                    tile
                })
                .collect()
        })
        .collect())
}

pub struct TiledSingle {
    pub logical_tokens: usize,
    pub tiles: Vec<single256::State>,
}

impl TiledSingle {
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    pub fn padded_tokens(&self) -> usize {
        self.tiles.len() * TILE
    }

    pub async fn upload_from_host(
        device: &mut Device,
        values: &[f32],
        logical_tokens: usize,
    ) -> Result<Self> {
        let host_tiles = pack_single_tiles(values, logical_tokens)?;
        let mut tiles = Vec::with_capacity(host_tiles.len());
        for host_tile in host_tiles {
            tiles.push(upload(device, host_tile).await?);
        }
        Ok(Self {
            logical_tokens,
            tiles,
        })
    }

    pub async fn zeros(device: &mut Device, logical_tokens: usize) -> Result<Self> {
        let count = tile_count(logical_tokens);
        let mut tiles = Vec::with_capacity(count);
        for _ in 0..count {
            tiles.push(zeros_f32(device).await?);
        }
        Ok(Self {
            logical_tokens,
            tiles,
        })
    }

    pub async fn download_to_host(&self, device: &mut Device) -> Result<Vec<f32>> {
        use single256::Values;
        let mut host_tiles = Vec::with_capacity(self.tiles.len());
        for tile in &self.tiles {
            host_tiles.push(tile.to_host::<m![Values]>(&mut device.pdma).await?.into_vec());
        }
        unpack_single_tiles(&host_tiles, self.logical_tokens)
    }
}

pub struct TiledPair {
    pub logical_tokens: usize,
    pub tiles: Vec<Vec<pair256::State>>,
}

impl TiledPair {
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    pub fn padded_tokens(&self) -> usize {
        self.tiles.len() * TILE
    }

    pub fn tile(&self, row_tile: usize, col_tile: usize) -> &pair256::State {
        &self.tiles[row_tile][col_tile]
    }

    pub fn tile_mut(&mut self, row_tile: usize, col_tile: usize) -> &mut pair256::State {
        &mut self.tiles[row_tile][col_tile]
    }

    pub async fn upload_from_host(
        device: &mut Device,
        values: &[f32],
        logical_tokens: usize,
    ) -> Result<Self> {
        let host_grid = pack_pair_tiles(values, logical_tokens)?;
        let mut tiles = Vec::with_capacity(host_grid.len());
        for host_row in host_grid {
            let mut row = Vec::with_capacity(host_row.len());
            for host_tile in host_row {
                row.push(upload(device, host_tile).await?);
            }
            tiles.push(row);
        }
        Ok(Self {
            logical_tokens,
            tiles,
        })
    }

    pub async fn zeros(device: &mut Device, logical_tokens: usize) -> Result<Self> {
        let count = tile_count(logical_tokens);
        let mut tiles = Vec::with_capacity(count);
        for _ in 0..count {
            let mut row = Vec::with_capacity(count);
            for _ in 0..count {
                row.push(zeros_f32(device).await?);
            }
            tiles.push(row);
        }
        Ok(Self {
            logical_tokens,
            tiles,
        })
    }

    pub async fn download_to_host(&self, device: &mut Device) -> Result<Vec<f32>> {
        use pair256::Values;
        let mut host_grid = Vec::with_capacity(self.tiles.len());
        for row in &self.tiles {
            let mut host_row = Vec::with_capacity(row.len());
            for tile in row {
                host_row.push(tile.to_host::<m![Values]>(&mut device.pdma).await?.into_vec());
            }
            host_grid.push(host_row);
        }
        unpack_pair_tiles(&host_grid, self.logical_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_tiles_round_trip_and_zero_pad() {
        let logical = 513;
        assert_eq!(tile_count(logical), 3);
        assert_eq!(padded_tokens(logical), 768);
        let input: Vec<f32> = (0..logical * SINGLE_CHANNELS)
            .map(|idx| (idx % 97) as f32 * 0.25)
            .collect();
        let tiles = pack_single_tiles(&input, logical).unwrap();
        assert_eq!(tiles.len(), 3);
        assert!(tiles[2][SINGLE_CHANNELS..].iter().all(|&v| v == 0.0));
        let restored = unpack_single_tiles(&tiles, logical).unwrap();
        assert_eq!(restored, input);
    }

    #[test]
    fn pair_tiles_round_trip_and_zero_pad() {
        let logical = 300;
        assert_eq!(tile_count(logical), 2);
        let input: Vec<f32> = (0..logical * logical * PAIR_CHANNELS)
            .map(|idx| (idx % 131) as f32 * 0.125)
            .collect();
        let grid = pack_pair_tiles(&input, logical).unwrap();
        assert_eq!(grid.len(), 2);
        assert_eq!(grid[0].len(), 2);
        let pad_row_offset = 44 * TILE * PAIR_CHANNELS;
        assert!(grid[1][1][pad_row_offset..].iter().all(|&v| v == 0.0));
        let restored = unpack_pair_tiles(&grid, logical).unwrap();
        assert_eq!(restored, input);
    }

    #[test]
    fn mask_tiles_match_logical_bounds() {
        let logical = 600;
        let token_masks = build_token_mask_tiles(logical);
        assert_eq!(token_masks.len(), 3);
        assert_eq!(token_masks[0].iter().sum::<f32>() as usize, 256);
        assert_eq!(token_masks[1].iter().sum::<f32>() as usize, 256);
        assert_eq!(token_masks[2].iter().sum::<f32>() as usize, 88);

        let pair_masks = build_pair_mask_tiles(logical);
        assert_eq!(pair_masks[0][0].iter().sum::<f32>() as usize, 256 * 256);
        assert_eq!(pair_masks[2][2].iter().sum::<f32>() as usize, 88 * 88);
        assert_eq!(pair_masks[0][2].iter().sum::<f32>() as usize, 256 * 88);
    }
}
