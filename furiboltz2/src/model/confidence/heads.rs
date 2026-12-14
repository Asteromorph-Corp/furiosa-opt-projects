//! The confidence heads (`boltz/model/modules/confidencev2.py`, `ConfidenceHeads.forward`) and the expectations of
//! their logits; `same` is `1` for a pair within one chain.
use super::bucket::{ConfidenceBucket, PairAxis, TokenAxis};
use super::weights::HeadWeights;
use crate::host::pairformer::{PairState, SingleState};
use crate::host::values::HbmValues;
use crate::kernel::ops_trunk::PairChannels;
use crate::model::trunk::Rows;
use eyre::Result;
use fb_k_confidence::heads::{BinLogits, BinValues, Bins, ChainMask, TokenLogits, Values};
use furiosa_opt_std::prelude::*;

pub struct Logits<B: ConfidenceBucket> {
    pub pae_logits: BinLogits<f32, PairAxis<B>>,
    pub pde_logits: BinLogits<f32, PairAxis<B>>,
    /// 50 bins, then 14 of padding.
    pub plddt_logits: TokenLogits<TokenAxis<B>>,
    /// 2 bins, then 62 of padding.
    pub resolved_logits: TokenLogits<TokenAxis<B>>,
}

pub struct Maps<B: ConfidenceBucket> {
    pub pae: Values<PairAxis<B>>,
    pub pde: Values<PairAxis<B>>,
    pub plddt: Values<TokenAxis<B>>,
    pub tm_expected: Values<PairAxis<B>>,
    pub prob_contact: Values<PairAxis<B>>,
}

pub struct Chains<B: ConfidenceBucket> {
    pub same: ChainMask<PairAxis<B>>,
    pub different: ChainMask<PairAxis<B>>,
}

type PairBins<P> = m![P, Bins];

pub async fn logits<B: ConfidenceBucket>(
    device: &mut Device,
    w: &HeadWeights<'_>,
    s: SingleState<B>,
    z: PairState<B>,
    chains: &Chains<B>,
) -> Result<Logits<B>> {
    let s = s.relabel();
    let plddt_logits = B::token_logits(device, &s, w.to_plddt_logits).await?;
    let resolved_logits = B::token_logits(device, &s, w.to_resolved_logits).await?;
    let z: Rows<B::Pairs, PairChannels> = z.relabel();
    let intra = B::distogram(device, &z, w.to_pae_intra_logits, w.zero_bias).await?;
    let inter = B::distogram(device, &z, w.to_pae_inter_logits, w.zero_bias).await?;
    let (same, different) = (&chains.same, &chains.different);
    let pae_logits =
        B::chain_selected_logits(device, &intra.relabel(), &inter.relabel(), same, different).await?;
    let symmetric: Rows<B::Pairs, PairChannels> = B::symmetrize(device, &z.relabel()).await?.relabel();
    let intra = B::distogram(device, &symmetric, w.to_pde_intra_logits, w.zero_bias).await?;
    let inter = B::distogram(device, &symmetric, w.to_pde_inter_logits, w.zero_bias).await?;
    let pde_logits =
        B::chain_selected_logits(device, &intra.relabel(), &inter.relabel(), same, different).await?;
    Ok(Logits {
        pae_logits,
        pde_logits,
        plddt_logits,
        resolved_logits,
    })
}

/// The expectations of `logits` and of the trunk's distogram. `tm_weights` holds each PAE bin's TM-score term
/// `1/(1 + (midpoint/d₀)²)` for the input's token count.
pub async fn expectations<B: ConfidenceBucket>(
    device: &mut Device,
    w: &HeadWeights<'_>,
    logits: &Logits<B>,
    distogram: HbmTensorView<'_, bf16, m![1], PairBins<PairAxis<B>>>,
    tm_weights: &BinValues,
) -> Result<Maps<B>> {
    let distogram = B::copy_distogram(device, distogram).await?;
    let pae = B::pair_expectation(device, &logits.pae_logits, w.zeros, w.pair_midpoints).await?;
    let tm_expected = B::pair_expectation(device, &logits.pae_logits, w.zeros, tm_weights).await?;
    let pde = B::pair_expectation(device, &logits.pde_logits, w.zeros, w.pair_midpoints).await?;
    let plddt =
        B::token_expectation(device, &logits.plddt_logits, w.plddt_offset, w.plddt_midpoints).await?;
    let contact = B::contact_expectation(device, &distogram, w.zeros, w.contact_bins).await?;
    let prob_contact = B::round_contact(device, &contact.relabel()).await?.relabel();
    Ok(Maps {
        pae,
        pde,
        plddt,
        tm_expected,
        prob_contact,
    })
}
