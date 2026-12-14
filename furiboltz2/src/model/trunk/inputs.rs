//! The trunk's per-input features computed on the host: categorical geometry, no learned arithmetic.
use super::TrunkBucket;
use crate::model::features::FeatureBundle;
use eyre::{Result, ensure};

/// The relative position encoder's input features (`RelativePositionEncoder`, `r_max = 32`, `s_max = 2`,
/// `fix_sym_check`, `cyclic_pos_enc`): per pair the one-hots of the clipped residue (66), token (66) and chain (6)
/// offsets and the same-entity flag, 139 features padded to 160, the pairs padded to the bucket.
pub fn relative_features<B: TrunkBucket>(features: &FeatureBundle) -> Result<Vec<f32>> {
    let n = features.lengths.tokens;
    ensure!(n <= B::TOKENS, "relative feature capacity");
    let residue = feature(features, "residue_index")?;
    let token = feature(features, "token_index")?;
    let chain = feature(features, "asym_id")?;
    let entity = feature(features, "entity_id")?;
    let symmetry = feature(features, "sym_id")?;
    let cyclic = feature(features, "cyclic_period")?;
    let mut out = vec![0.; B::TOKENS * B::TOKENS * 160];
    for i in 0..n {
        for j in 0..n {
            let same_chain = chain[i] == chain[j];
            let same_residue = residue[i] == residue[j];
            let same_entity = entity[i] == entity[j];
            let period = if cyclic[j] > 0. { cyclic[j] } else { 10000. };
            let offset = residue[i] - residue[j];
            let offset = offset - period * (offset / period).round_ties_even();
            let residue_bin = if same_chain {
                (offset + 32.).clamp(0., 64.) as usize
            } else {
                65
            };
            let token_bin = if same_chain && same_residue {
                (token[i] - token[j] + 32.).clamp(0., 64.) as usize
            } else {
                65
            };
            let chain_bin = if same_entity {
                (symmetry[i] - symmetry[j] + 2.).clamp(0., 4.) as usize
            } else {
                5
            };
            let row = (i * B::TOKENS + j) * 160;
            out[row + residue_bin] = 1.;
            out[row + 66 + token_bin] = 1.;
            out[row + 132] = f32::from(same_entity);
            out[row + 133 + chain_bin] = 1.;
        }
    }
    Ok(out)
}

/// Each pair's byte offsets into the bond table (`token_bonds`, 128 BF16 channels a row) and the bond-type table
/// (`token_bonds_type`, 128 FP32 channels a row), the pairs padded to `tokens`.
pub(super) fn bond_offsets(
    features: &FeatureBundle,
    n: usize,
    tokens: usize,
) -> Result<(Vec<i32>, Vec<i32>)> {
    let bonds = feature(features, "token_bonds")?;
    let types = feature(features, "type_bonds")?;
    ensure!(
        bonds.len() == n * n && types.len() == n * n,
        "bond feature shape"
    );
    ensure!(
        bonds.iter().all(|x| *x == 0. || *x == 1.)
            && types
                .iter()
                .all(|x| *x >= 0. && *x <= 6. && x.fract() == 0.),
        "native binary/type bond domain"
    );
    let mut bond_offsets = vec![0i32; tokens * tokens];
    let mut type_offsets = bond_offsets.clone();
    for i in 0..n {
        for j in 0..n {
            bond_offsets[i * tokens + j] = bonds[i * n + j] as i32 * 128 * 2;
            type_offsets[i * tokens + j] = types[i * n + j] as i32 * 128 * 4;
        }
    }
    Ok((bond_offsets, type_offsets))
}

pub(super) fn feature(features: &FeatureBundle, name: &str) -> Result<Vec<f32>> {
    crate::model::input_embedding::floats(features, name)
}
