//! The confidence scores of one sample (`boltz/model/modules/confidence_utils.py`): pLDDT, PDE, pTM and ipTM, each a
//! masked mean or maximum of the heads' maps, with masks from the input's token features alone ([`ScoreFeatures`]).
use super::bucket::{ConfidenceBucket, PartnerAxis, TokenAxis};
use super::heads::Maps;
use crate::host::values::{HbmValues, upload};
use eyre::{Result, ensure};
use fb_k_confidence::heads::BinValues;
use fb_k_confidence::samples::{self, Score};
use fb_k_confidence::scores::{PairMap, Rows};
use furiosa_opt_std::prelude::*;
use std::collections::BTreeMap;

type Pairs<B> = PairMap<TokenAxis<B>, PartnerAxis<B>>;

type Tokens<B> = Rows<TokenAxis<B>>;

pub struct ScoreFeatures<B: ConfidenceBucket> {
    /// Each PAE bin's TM-score term `1/(1 + (midpoint/d₀)²)`, `d₀ = 1.24·∛(max(n, 19) − 15) − 1.8`.
    pub tm_weights: BinValues,
    tm_masks: [Pairs<B>; 4],
    chains: BTreeMap<i64, Tokens<B>>,
    pub token_pad: Tokens<B>,
    pde_masks: [Pairs<B>; 2],
    interface_search: Pairs<B>,
    /// The interface pLDDT weight of a token without contacts: 20 for a ligand token, 1 otherwise.
    interface_base: Tokens<B>,
    /// The `ε` of the ratios: 0, and 10⁻⁵ for the interface PDE.
    epsilon: [Score; 2],
}

impl<B: ConfidenceBucket> ScoreFeatures<B> {
    pub async fn upload(device: &mut Device, pad: &[f32], asym: &[i64], mol_type: &[i64]) -> Result<Self> {
        let (n, tokens) = (pad.len(), B::TOKENS);
        ensure!(
            (1..=tokens).contains(&n) && asym.len() == n && mol_type.len() == n,
            "confidence global feature shapes"
        );
        ensure!(
            pad.iter().all(|v| *v == 0. || *v == 1.) && pad.iter().sum::<f32>() > 0.,
            "confidence binary nonempty token mask"
        );
        ensure!(
            mol_type.iter().all(|v| (0..=3).contains(v)),
            "confidence molecule type"
        );
        let (protein, ligand) = (0, 3);
        let valid = pad.iter().sum::<f32>();
        let d0 = 1.24f32 * (valid.max(19.) - 15.).powf(1. / 3.) - 1.8;
        let tm_weights = (0..64)
            .map(|bin| {
                let x = ((bin as f32 + 0.5) * 0.5) / d0;
                1. / (1. + x * x)
            })
            .collect();
        let tm_weights = upload(device, tm_weights).await?;
        let pairs = || vec![0.; tokens * tokens];
        let (mut all, mut inter, mut ligand_protein, mut protein_protein) = (pairs(), pairs(), pairs(), pairs());
        let (mut pde_all, mut pde_inter, mut interface_search) = (pairs(), pairs(), pairs());
        let flag = |x: bool| f32::from(u8::from(x));
        for i in 0..n {
            for j in 0..n {
                let (at, m, across) = (i * tokens + j, pad[i] * pad[j], flag(asym[i] != asym[j]));
                let (a, b) = (mol_type[i], mol_type[j]);
                all[at] = m;
                inter[at] = m * across;
                ligand_protein[at] = m * across * flag((a == ligand && b == protein) || (a == protein && b == ligand));
                protein_protein[at] = m * across * flag(a == protein && b == protein);
                pde_all[at] = m * flag(i != j);
                pde_inter[at] = pde_all[at] * across;
                // Upstream's interface search includes logical padded columns; the bucket's padding is excluded.
                interface_search[at] = across * flag(a != ligand);
            }
        }
        let tm_masks = [
            upload(device, all).await?,
            upload(device, inter).await?,
            upload(device, ligand_protein).await?,
            upload(device, protein_protein).await?,
        ];
        let mut chains = BTreeMap::new();
        // Every chain id of the input, entirely padded chains included, as `torch.unique(asym_id)` lists them.
        for &id in asym {
            if chains.contains_key(&id) {
                continue;
            }
            let mut members = vec![0.; tokens];
            for i in 0..n {
                members[i] = pad[i] * flag(asym[i] == id);
            }
            chains.insert(id, upload(device, members).await?);
        }
        let mut token_pad = vec![0.; tokens];
        token_pad[..n].copy_from_slice(pad);
        let token_pad = upload(device, token_pad).await?;
        let pde_masks = [upload(device, pde_all).await?, upload(device, pde_inter).await?];
        let interface_search = upload(device, interface_search).await?;
        let mut base = vec![0.; tokens];
        for i in 0..n {
            base[i] = if mol_type[i] == ligand { 20. } else { 1. };
        }
        let interface_base = upload(device, base).await?;
        let epsilon = [upload(device, vec![0.; 2]).await?, upload(device, vec![1e-5; 2]).await?];
        Ok(Self {
            tm_weights,
            tm_masks,
            chains,
            token_pad,
            pde_masks,
            interface_search,
            interface_base,
            epsilon,
        })
    }
}

pub struct TmScores {
    pub ptm: Score,
    pub iptm: Score,
    pub ligand_iptm: Score,
    pub protein_iptm: Score,
    pub pair_chains_iptm: BTreeMap<i64, BTreeMap<i64, Score>>,
}

pub struct Scores {
    pub tm: TmScores,
    pub complex_plddt: Score,
    pub complex_iplddt: Score,
    pub complex_pde: Score,
    pub complex_ipde: Score,
}

/// The scores of one sample from its maps, its token distances and the validity of its predicted frames.
pub async fn scores<B: ConfidenceBucket>(
    device: &mut Device,
    features: &ScoreFeatures<B>,
    maps: Maps<B>,
    distances: &Pairs<B>,
    frames: &Tokens<B>,
) -> Result<(Maps<B>, Scores)> {
    let (pad, [zero, epsilon]) = (&features.token_pad, &features.epsilon);
    let weighted = B::weighted_values(device, &maps.plddt, pad).await?;
    let complex_plddt = B::ratio(device, &weighted, pad, zero).await?;
    let (search, base) = (&features.interface_search, &features.interface_base);
    let interface = B::interface_plddt_weights(device, distances, search, base, pad).await?;
    let weighted = B::weighted_values(device, &maps.plddt, &interface).await?;
    let complex_iplddt = B::ratio(device, &weighted, &interface, zero).await?;
    let pde: Pairs<B> = maps.pde.relabel();
    let contact: Pairs<B> = maps.prob_contact.relabel();
    let (sum, weight) = B::pde_row_sums(device, &pde, &contact, &features.pde_masks[0]).await?;
    let complex_pde = B::ratio(device, &sum, &weight, zero).await?;
    let (sum, weight) = B::pde_row_sums(device, &pde, &contact, &features.pde_masks[1]).await?;
    let complex_ipde = B::ratio(device, &sum, &weight, epsilon).await?;
    let expected: Pairs<B> = maps.tm_expected.relabel();
    let tm = tm_scores(device, features, &expected, frames).await?;
    let maps = Maps {
        pde: pde.relabel(),
        prob_contact: contact.relabel(),
        tm_expected: expected.relabel(),
        ..maps
    };
    let scores = Scores {
        tm,
        complex_plddt,
        complex_iplddt,
        complex_pde,
        complex_ipde,
    };
    Ok((maps, scores))
}

async fn tm_scores<B: ConfidenceBucket>(
    device: &mut Device,
    features: &ScoreFeatures<B>,
    expected: &Pairs<B>,
    frames: &Tokens<B>,
) -> Result<TmScores> {
    let [all, inter, ligand_protein, protein_protein] = &features.tm_masks;
    let ptm = tm_score::<B>(device, expected, all, frames).await?;
    let iptm = tm_score::<B>(device, expected, inter, frames).await?;
    let ligand_iptm = tm_score::<B>(device, expected, ligand_protein, frames).await?;
    let protein_iptm = tm_score::<B>(device, expected, protein_protein, frames).await?;
    let mut pair_chains_iptm = BTreeMap::new();
    for (&column_id, column) in &features.chains {
        let mut rows = BTreeMap::new();
        for (&row_id, row) in &features.chains {
            let mask = B::chain_pair_mask(device, row, column).await?;
            rows.insert(row_id, tm_score::<B>(device, expected, &mask, frames).await?);
        }
        pair_chains_iptm.insert(column_id, rows);
    }
    Ok(TmScores {
        ptm,
        iptm,
        ligand_iptm,
        protein_iptm,
        pair_chains_iptm,
    })
}

/// `max_i Σ_j e_ij·m_ij / (Σ_j m_ij + 1e-5)` over the rows with a valid frame.
async fn tm_score<B: ConfidenceBucket>(
    device: &mut Device,
    expected: &Pairs<B>,
    mask: &Pairs<B>,
    frames: &Tokens<B>,
) -> Result<Score> {
    let rows = B::tm_rows(device, expected, mask, frames).await?;
    B::max_rows(device, &rows).await
}

/// Boltz-2's ranking score of every sample slot, by ipTM unless every sample's ipTM is zero.
pub async fn ranking(
    device: &mut Device,
    complex_plddt: &samples::Scores,
    ptm: &samples::Scores,
    iptm: &samples::Scores,
    sample_mask: &samples::Scores,
) -> Result<samples::Scores> {
    let by_iptm = launch(samples::rank_by_iptm, (&mut *device, iptm, sample_mask)).await?;
    Ok(launch(samples::ranking_score, (&mut *device, complex_plddt, ptm, iptm, &by_iptm)).await?)
}
