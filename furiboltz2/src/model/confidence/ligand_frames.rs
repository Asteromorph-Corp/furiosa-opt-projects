//! Static packing for upstream predicted-frame geometry; nearest-neighbor selection belongs on device.
use crate::model::pipeline::{NotYetOnDevice, StageId};
use eyre::{Result, ensure};

pub struct LigandChain {
    pub asym_id: i64,
    pub token_indices: Vec<usize>,
    pub original_atom_start: usize,
    pub atom_byte_offsets: Vec<i32>,
}
pub struct FrameFeatures {
    pub logical_n: usize,
    /// Original three frame indices plus one padding entry, as atom byte offsets; dynamic ligand rows are replaced on
    /// device.
    pub static_frame_offsets: Vec<[i32; 4]>,
    pub dynamic_chains: Vec<LigandChain>,
}

fn missing(detail: &str) -> eyre::Report {
    NotYetOnDevice::new(StageId::Confidence, detail).into()
}

impl FrameFeatures {
    pub fn from_features(
        asym: &[i64],
        mol_type: &[i64],
        token_pad: &[f32],
        atom_pad: &[f32],
        atom_to_token: &[f32],
        frame_indices: &[i64],
    ) -> Result<Self> {
        let n = asym.len();
        let atoms = atom_pad.len();
        ensure!(
            (1..=512).contains(&n)
                && (1..=16384).contains(&atoms)
                && mol_type.len() == n
                && token_pad.len() == n
                && atom_to_token.len() == atoms * n
                && frame_indices.len() == n * 3,
            "confidence frame feature shapes"
        );
        ensure!(
            token_pad
                .iter()
                .chain(atom_pad)
                .chain(atom_to_token)
                .all(|v| *v == 0. || *v == 1.),
            "confidence frame binary features"
        );
        ensure!(
            mol_type.iter().all(|v| (0..=3).contains(v)),
            "confidence molecule type"
        );
        if asym.iter().any(|id| !(0..=256).contains(id)) {
            return Err(missing(
                "confidence frame CPU-AMP chain-id rounding above256 is not qualified",
            ));
        }
        let mut atom_tokens = Vec::with_capacity(atoms);
        for (index, row) in atom_to_token.chunks_exact(n).enumerate() {
            let mut selected = row.iter().enumerate().filter(|(_, value)| **value == 1.);
            let token = selected.next().map(|(token, _)| token);
            ensure!(
                selected.next().is_none() && (atom_pad[index] == 0. || token.is_some()),
                "confidence frame atom-to-token must be one-hot"
            );
            atom_tokens.push(token);
        }
        let mut static_frame_offsets = Vec::with_capacity(n);
        for frame in frame_indices.chunks_exact(3) {
            ensure!(
                frame.iter().all(|id| *id >= 0 && (*id as usize) < atoms),
                "confidence frame atom index outside original buffer"
            );
            static_frame_offsets.push([
                (frame[0] * 32) as i32,
                (frame[1] * 32) as i32,
                (frame[2] * 32) as i32,
                0,
            ]);
        }
        let mut ids = asym.to_vec();
        ids.sort_unstable();
        ids.dedup();
        let mut token_cursor = 0;
        let mut atom_cursor = 0;
        let mut dynamic_chains = Vec::new();
        for id in ids {
            let tokens = (0..n)
                .filter(|i| token_pad[*i] == 1. && asym[*i] == id)
                .collect::<Vec<_>>();
            let chain_atoms = (0..atoms)
                .filter(|i| {
                    atom_pad[*i] == 1. && atom_tokens[*i].is_some_and(|token| asym[token] == id)
                })
                .collect::<Vec<_>>();
            // Reject layouts whose semantics are not qualified rather than reordering the model's atom/token buffers
            // (compute_frame_pred walks sorted IDs with contiguous cursors).
            if tokens
                .iter()
                .copied()
                .ne(token_cursor..token_cursor + tokens.len())
                || chain_atoms
                    .iter()
                    .copied()
                    .ne(atom_cursor..atom_cursor + chain_atoms.len())
            {
                return Err(missing(
                    "confidence predicted frames require native contiguous chain/atom offsets",
                ));
            }
            if let Some(&first) = tokens.first() {
                ensure!(
                    tokens.iter().all(|i| mol_type[*i] == mol_type[first]),
                    "confidence chain has mixed molecule types"
                );
                if mol_type[first] == 3 && chain_atoms.len() >= 3 {
                    if tokens.len() != chain_atoms.len()
                        || chain_atoms
                            .iter()
                            .zip(&tokens)
                            .any(|(a, t)| atom_tokens[*a] != Some(*t))
                    {
                        return Err(missing(
                            "confidence dynamic ligand frames require native one-atom-per-token mapping",
                        ));
                    }
                    if chain_atoms.len() > 128 {
                        return Err(missing(
                            "confidence dynamic ligand frame bucket above128 is not implemented",
                        ));
                    }
                    dynamic_chains.push(LigandChain {
                        asym_id: id,
                        token_indices: tokens.clone(),
                        original_atom_start: atom_cursor,
                        atom_byte_offsets: chain_atoms.iter().map(|i| (*i * 32) as i32).collect(),
                    });
                }
            }
            token_cursor += tokens.len();
            atom_cursor += chain_atoms.len();
        }
        Ok(Self {
            logical_n: n,
            static_frame_offsets,
            dynamic_chains,
        })
    }
}
