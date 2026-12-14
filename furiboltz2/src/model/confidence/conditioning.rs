//! The conditioning of the confidence module's inputs (`boltz/model/modules/confidencev2.py`,
//! `ConfidenceModule.forward` up to the Pairformer stack), in the order the device adds the terms; `x` is each token's
//! representative atom, rounded to BF16.
use super::TrunkInputs;
use super::bucket::{ConfidenceBucket, PairAxis, PartnerAxis, TokenAxis};
use super::feature_contract::ConditioningFeatures;
use super::weights::ConfidenceWeights;
use crate::host::pairformer::{PairState, SingleState};
use crate::host::values::{HbmValues, upload};
use crate::kernel::ops_trunk::{PairChannels, relative};
use crate::model::contact::{self, Contacts};
use crate::model::trunk::{Indices, PairRows, Rows};
use eyre::{Result, ensure};
use fb_k_confidence::geometry::{BinOffsets, Distances, Points};
use furiosa_opt_std::prelude::*;

type RowMapping<R, C> = m![R, C];

pub struct ConditioningInputs<B: ConfidenceBucket> {
    n: usize,
    relative: Rows<B::Pairs, relative::Inputs>,
    bonds: Rows<B::Pairs, PairChannels>,
    bond_types: BinOffsets<PairAxis<B>>,
    contacts: ContactInputs<B>,
}

enum ContactInputs<B: ConfidenceBucket> {
    Inactive(BinOffsets<PairAxis<B>>),
    /// Some pair with a pocket, binder or contact constraint: the request's encoded table and each pair's row of it.
    Active(Contacts, Indices<B::Pairs>),
}

impl<B: ConfidenceBucket> ConditioningInputs<B> {
    pub async fn upload(
        device: &mut Device,
        features: &ConditioningFeatures,
        relative: Vec<f32>,
    ) -> Result<Self> {
        let (n, tokens) = (features.n, B::TOKENS);
        ensure!(
            (1..=tokens).contains(&n),
            "confidence preparation exceeds physical bucket"
        );
        let mut bonds = vec![0.; tokens * tokens * 128];
        let mut bond_types = vec![0i32; tokens * tokens];
        let mut contact_kinds = bond_types.clone();
        for i in 0..n {
            for j in 0..n {
                let (from, to) = (i * n + j, i * tokens + j);
                bonds[to * 128] = features.bonds[from];
                bond_types[to] = (features.bond_types[from] * 512) as i32;
                contact_kinds[to] = (features.contact_kinds[from] * 512) as i32;
            }
        }
        let bonds = upload(device, bonds).await?;
        let bond_types = upload(device, bond_types).await?;
        let contacts = match &features.active {
            None => ContactInputs::Inactive(upload(device, contact_kinds).await?),
            Some(active) => {
                ContactInputs::Active(active.clone(), upload(device, active.offsets(tokens)).await?)
            }
        };
        Ok(Self {
            n,
            relative: upload(device, relative).await?,
            bonds,
            bond_types,
            contacts,
        })
    }
}

pub struct Conditioned<B: ConfidenceBucket> {
    pub s: SingleState<B>,
    pub z: PairState<B>,
    pub distances: Distances<TokenAxis<B>, PartnerAxis<B>>,
}

pub async fn condition<B: ConfidenceBucket>(
    device: &mut Device,
    w: &ConfidenceWeights<'_>,
    trunk: &TrunkInputs<'_, B>,
    inputs: &ConditioningInputs<B>,
    representatives: &Points<TokenAxis<B>>,
) -> Result<Conditioned<B>> {
    let (weight, bias) = (w.s_inputs_norm.weight, w.s_inputs_norm.bias);
    let s_inputs = B::normalize_single(device, &trunk.s_inputs, weight, bias).await?;
    let s = B::normalize_single(device, &trunk.s, w.s_norm.weight, w.s_norm.bias).await?;
    let z = B::normalize_pair(device, &trunk.z, w.z_norm.weight, w.z_norm.bias).await?;
    let update = B::single_projection(device, &s_inputs, w.s_input_to_s).await?;
    let s = B::add_single_update(device, s, update).await?;

    let relative = B::relative(device, &inputs.relative, w.rel_pos).await?;
    let z = B::add_pair_update(device, &HbmValues::relabeled(z), relative.relabel()).await?;
    let bonds = B::pair_recycling(device, &inputs.bonds, w.token_bonds).await?;
    let z = B::add_pair_update(device, &z, bonds).await?;
    let bond_types = B::embed_bins(device, w.token_bonds_type, &inputs.bond_types).await?;
    let z = B::add_pairs(device, &z.relabel(), &bond_types.relabel()).await?;
    let contacts = contact_conditioning(device, w, inputs).await?;
    let z = B::add_pairs(device, &z, &contacts).await?;

    let a = B::pair_projection(device, &s_inputs, w.s_to_z).await?;
    let b = B::pair_projection(device, &s_inputs, w.s_to_z_transpose).await?;
    let left = B::pair_projection(device, &s_inputs, w.s_to_z_prod_in1).await?;
    let right = B::pair_projection(device, &s_inputs, w.s_to_z_prod_in2).await?;
    let a = B::broadcast_rows(device, &a.relabel()).await?;
    let b = B::broadcast_columns(device, &b.relabel()).await?;
    let z = B::add_pair_update(device, &HbmValues::relabeled(z), a.relabel()).await?;
    let z = B::add_pair_update(device, &z, b.relabel()).await?;
    let product = B::outer_product(device, &left.relabel(), &right.relabel()).await?;
    let product = B::pair_recycling(device, &product.relabel(), w.s_to_z_prod_out).await?;
    let z = B::add_pair_update(device, &z, product).await?;

    let points = B::round_representatives(device, representatives).await?;
    let distances = B::token_distances(device, &points).await?.relabel();
    let bins = B::distance_bins(device, &distances, w.boundaries).await?;
    let embedding = B::embed_bins(device, w.dist_bin_pairwise_embed, &bins).await?;
    let z = B::add_pairs(device, &z.relabel(), &embedding.relabel()).await?;
    Ok(Conditioned {
        s,
        z: HbmValues::relabeled(z),
        distances: distances.relabel(),
    })
}

/// The contact conditioning of every pair: its inactive kind's row, or its row of the request's encoded table.
async fn contact_conditioning<B: ConfidenceBucket>(
    device: &mut Device,
    w: &ConfidenceWeights<'_>,
    inputs: &ConditioningInputs<B>,
) -> Result<PairRows<B>> {
    match &inputs.contacts {
        ContactInputs::Inactive(kinds) => {
            Ok(B::embed_bins(device, w.inactive_contacts, kinds).await?.relabel())
        }
        ContactInputs::Active(contacts, offsets) => {
            let table = contacts.table(device, w.contacts).await?;
            let rows = B::gather_contacts(device, &table, offsets).await?;
            if contact::dumping() {
                let host = rows
                    .to_host::<RowMapping<B::Pairs, PairChannels>>(&mut device.pdma)
                    .await?
                    .into_vec();
                contact::dump("confidence", inputs.n, B::TOKENS, &host)?;
            }
            Ok(rows.relabel())
        }
    }
}
