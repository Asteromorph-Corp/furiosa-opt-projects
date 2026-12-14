//! The confidence module's parameters: registered once in the parameter cache under the checkpoint's names
//! (`confidence.initial.<name>` for the conditioning, `confidence.heads.<name>` for the heads) and borrowed as
//! [`ConfidenceWeights`].
use crate::kernel::ops_trunk::distogram::Outputs as LogitBins;
use crate::kernel::ops_trunk::recycle_z::Outputs as PairUpdates;
use crate::kernel::ops_trunk::relative::Inputs as RelativeFeatures;
use crate::kernel::ops_trunk::{PairChannels, Projected, SingleChannels};
use crate::model::contact;
use crate::model::runtime::{LoadContext, PackSpec, ParameterCache, WeightSource};
use crate::model::trunk::{Vector, Weight};
use crate::model::weights::WeightFormat;
use eyre::Result;
use fb_k_confidence::geometry::{Bins as DistanceBins, Boundaries, Channels as DistanceChannels, Table};
use fb_k_confidence::heads::{BinValues, Bins, LogitWeight, SingleChannels as HeadChannels};
use furiosa_opt_std::prelude::*;

const CONDITIONING: &str = "confidence.initial";

const HEADS: &str = "confidence.heads";

pub struct Norm<'c, Channels: AxisName> {
    pub weight: &'c Vector<Channels>,
    pub bias: &'c Vector<Channels>,
}

type PairHeadWeight = Weight<LogitBins, PairChannels>;

pub struct ConfidenceWeights<'c> {
    pub s_inputs_norm: Norm<'c, SingleChannels>,
    pub s_norm: Norm<'c, SingleChannels>,
    pub z_norm: Norm<'c, PairChannels>,
    pub s_input_to_s: &'c Weight<Projected, SingleChannels>,
    pub s_to_z: &'c Weight<PairChannels, SingleChannels>,
    pub s_to_z_transpose: &'c Weight<PairChannels, SingleChannels>,
    pub s_to_z_prod_in1: &'c Weight<PairChannels, SingleChannels>,
    pub s_to_z_prod_in2: &'c Weight<PairChannels, SingleChannels>,
    pub s_to_z_prod_out: &'c Weight<PairUpdates, PairChannels>,
    /// `rel_pos.linear_layer`, its 139 inputs zero-padded to 160.
    pub rel_pos: &'c Weight<PairChannels, RelativeFeatures>,
    /// `token_bonds`, the one input channel padded to 128 with zeros.
    pub token_bonds: &'c Weight<PairUpdates, PairChannels>,
    /// `token_bonds_type`, 7 rows padded to 64.
    pub token_bonds_type: &'c Table,
    /// `contact_conditioning`'s UNSPECIFIED and UNSELECTED rows, padded to 64.
    pub inactive_contacts: &'c Table,
    pub contacts: &'c contact::Weights,
    pub dist_bin_pairwise_embed: &'c Table,
    /// The 63 boundaries plus `+∞`.
    pub boundaries: &'c Boundaries,
    pub heads: HeadWeights<'c>,
}

pub struct HeadWeights<'c> {
    pub to_pae_intra_logits: &'c PairHeadWeight,
    pub to_pae_inter_logits: &'c PairHeadWeight,
    pub to_pde_intra_logits: &'c PairHeadWeight,
    pub to_pde_inter_logits: &'c PairHeadWeight,
    /// `to_plddt_logits`, 50 bins padded to 64.
    pub to_plddt_logits: &'c LogitWeight,
    /// `to_resolved_logits`, 2 bins padded to 64.
    pub to_resolved_logits: &'c LogitWeight,
    /// The pair heads have no bias: zeros.
    pub zero_bias: &'c Vector<LogitBins>,
    pub pair_midpoints: &'c BinValues,
    pub zeros: &'c BinValues,
    pub plddt_midpoints: &'c BinValues,
    /// `−10²⁹` on the 14 padding bins of the pLDDT logits.
    pub plddt_offset: &'c BinValues,
    /// `1` on the distogram's first 20 bins, below 8 Å.
    pub contact_bins: &'c BinValues,
}

impl<'c> ConfidenceWeights<'c> {
    pub fn from_cache(cache: &'c ParameterCache) -> Result<Self> {
        let conditioning = |name: &str| format!("{CONDITIONING}.{name}");
        let head = |name: &str| format!("{HEADS}.{name}");
        let norm_single = |name: &str| -> Result<Norm<'c, SingleChannels>> {
            Ok(Norm {
                weight: cache.get(&conditioning(&format!("{name}.weight")))?,
                bias: cache.get(&conditioning(&format!("{name}.bias")))?,
            })
        };
        Ok(Self {
            s_inputs_norm: norm_single("s_inputs_norm")?,
            s_norm: norm_single("s_norm")?,
            z_norm: Norm {
                weight: cache.get(&conditioning("z_norm.weight"))?,
                bias: cache.get(&conditioning("z_norm.bias"))?,
            },
            s_input_to_s: cache.get(&conditioning("s_input_to_s"))?,
            s_to_z: cache.get(&conditioning("s_to_z"))?,
            s_to_z_transpose: cache.get(&conditioning("s_to_z_transpose"))?,
            s_to_z_prod_in1: cache.get(&conditioning("s_to_z_prod_in1"))?,
            s_to_z_prod_in2: cache.get(&conditioning("s_to_z_prod_in2"))?,
            s_to_z_prod_out: cache.get(&conditioning("s_to_z_prod_out"))?,
            rel_pos: cache.get(&conditioning("relative"))?,
            token_bonds: cache.get(&conditioning("bonds"))?,
            token_bonds_type: cache.get(&conditioning("bond_types"))?,
            inactive_contacts: cache.get(&conditioning("contacts"))?,
            contacts: cache.get(&contact::slot("confidence_module."))?,
            dist_bin_pairwise_embed: cache.get(&conditioning("distance_table"))?,
            boundaries: cache.get(&conditioning("boundaries"))?,
            heads: HeadWeights {
                to_pae_intra_logits: cache.get(&head("to_pae_intra_logits"))?,
                to_pae_inter_logits: cache.get(&head("to_pae_inter_logits"))?,
                to_pde_intra_logits: cache.get(&head("to_pde_intra_logits"))?,
                to_pde_inter_logits: cache.get(&head("to_pde_inter_logits"))?,
                to_plddt_logits: cache.get(&head("to_plddt_logits"))?,
                to_resolved_logits: cache.get(&head("to_resolved_logits"))?,
                zero_bias: cache.get(&head("zero_bias"))?,
                pair_midpoints: cache.get(&head("pair_midpoints"))?,
                zeros: cache.get(&head("zeros64"))?,
                plddt_midpoints: cache.get(&head("single_midpoints"))?,
                plddt_offset: cache.get(&head("single_offset"))?,
                contact_bins: cache.get(&head("contact_midpoints"))?,
            },
        })
    }
}

fn source(name: &str) -> String {
    format!("confidence_module.{name}")
}

pub async fn register(ctx: &mut LoadContext, tokens: usize) -> Result<()> {
    register_conditioning(ctx, tokens).await?;
    register_heads(ctx).await
}

fn spec(region: &str, packing: impl Into<String>, sources: &[&str], format: WeightFormat) -> PackSpec {
    PackSpec {
        region: region.into(),
        packing: packing.into(),
        sources: sources.iter().map(|name| WeightSource::new(*name, format)).collect(),
    }
}

async fn register_conditioning(ctx: &mut LoadContext, tokens: usize) -> Result<()> {
    let slot = |name: &str| format!("{CONDITIONING}.{name}");
    for norm in ["s_inputs_norm", "s_norm"] {
        for part in ["weight", "bias"] {
            let name = format!("{norm}.{part}");
            ctx.stage_f32::<m![SingleChannels]>(&slot(&name), CONDITIONING, &source(&name), &[384])
                .await?;
        }
    }
    for part in ["weight", "bias"] {
        let name = format!("z_norm.{part}");
        ctx.stage_f32::<m![PairChannels]>(&slot(&name), CONDITIONING, &source(&name), &[128])
            .await?;
    }
    ctx.stage_bf16::<m![Projected, SingleChannels]>(
        &slot("s_input_to_s"),
        CONDITIONING,
        &source("s_input_to_s.weight"),
        WeightFormat::Bf16,
        &[384, 384],
    )
    .await?;
    for name in ["s_to_z", "s_to_z_transpose", "s_to_z_prod_in1", "s_to_z_prod_in2"] {
        ctx.stage_bf16::<m![PairChannels, SingleChannels]>(
            &slot(name),
            CONDITIONING,
            &source(&format!("{name}.weight")),
            WeightFormat::Bf16,
            &[128, 384],
        )
        .await?;
    }
    ctx.stage_bf16::<m![PairUpdates, PairChannels]>(
        &slot("s_to_z_prod_out"),
        CONDITIONING,
        &source("s_to_z_prod_out.weight"),
        WeightFormat::Bf16,
        &[128, 128],
    )
    .await?;
    let rel_pos = source("rel_pos.linear_layer.weight");
    let packing = "confidence-relpos-128x139-to160-bf16-zero-pad-v1";
    ctx.stage::<bf16, m![PairChannels, RelativeFeatures]>(
        &slot("relative"),
        spec(CONDITIONING, packing, &[rel_pos.as_str()], WeightFormat::Bf16),
        |archive| {
            let bits = archive.bf16_bits(&rel_pos, WeightFormat::Bf16, &[128, 139])?;
            let mut padded = vec![bf16::from_f32(0.); 128 * 160];
            for (row, values) in bits.chunks_exact(139).enumerate() {
                for (to, bits) in padded[row * 160..].iter_mut().zip(values) {
                    *to = bf16::from_bits(*bits);
                }
            }
            Ok(HostTensor::from_vec(padded))
        },
    )
    .await?;
    let token_bonds = source("token_bonds.weight");
    let packing = format!("confidence-bond-128x1-pad{tokens}-bf16-v1");
    ctx.stage::<bf16, m![PairUpdates, PairChannels]>(
        &slot("bonds"),
        spec(CONDITIONING, packing, &[token_bonds.as_str()], WeightFormat::Bf16),
        |archive| {
            let column = archive.bf16_bits(&token_bonds, WeightFormat::Bf16, &[128, 1])?;
            let mut padded = vec![bf16::from_f32(0.); 128 * 128];
            for (output, bits) in column.into_iter().enumerate() {
                padded[output * 128] = bf16::from_bits(bits);
            }
            Ok(HostTensor::from_vec(padded))
        },
    )
    .await?;
    let token_bonds_type = source("token_bonds_type.weight");
    let packing = "confidence-native-bond7-pad64-f32-v1";
    ctx.stage::<f32, m![DistanceBins, DistanceChannels]>(
        &slot("bond_types"),
        spec(CONDITIONING, packing, &[token_bonds_type.as_str()], WeightFormat::Native),
        |archive| {
            let mut padded = vec![0.; 64 * 128];
            padded[..7 * 128].copy_from_slice(&archive.f32(&token_bonds_type, &[7, 128])?);
            Ok(HostTensor::from_vec(padded))
        },
    )
    .await?;
    let inactive = [
        source("contact_conditioning.encoding_unspecified"),
        source("contact_conditioning.encoding_unselected"),
    ];
    let packing = "confidence-inactive-contact2-pad64-f32-v1";
    let names = [inactive[0].as_str(), inactive[1].as_str()];
    ctx.stage::<f32, m![DistanceBins, DistanceChannels]>(
        &slot("contacts"),
        spec(CONDITIONING, packing, &names, WeightFormat::Native),
        |archive| {
            let mut padded = vec![0.; 64 * 128];
            for (row, name) in inactive.iter().enumerate() {
                padded[row * 128..(row + 1) * 128].copy_from_slice(&archive.f32(name, &[128])?);
            }
            Ok(HostTensor::from_vec(padded))
        },
    )
    .await?;
    ctx.stage_f32::<m![DistanceBins, DistanceChannels]>(
        &slot("distance_table"),
        CONDITIONING,
        &source("dist_bin_pairwise_embed.weight"),
        &[64, 128],
    )
    .await?;
    let boundaries = source("boundaries");
    let packing = "confidence-63-native-boundaries-plus-infinity-f32-v1";
    ctx.stage::<f32, m![DistanceBins]>(
        &slot("boundaries"),
        spec(CONDITIONING, packing, &[boundaries.as_str()], WeightFormat::Native),
        |archive| {
            let mut values = archive.f32(&boundaries, &[63])?;
            values.push(f32::INFINITY);
            Ok(HostTensor::from_vec(values))
        },
    )
    .await?;
    contact::initialize(ctx, CONDITIONING, "confidence_module.").await
}

async fn register_heads(ctx: &mut LoadContext) -> Result<()> {
    let slot = |name: &str| format!("{HEADS}.{name}");
    let head = |name: &str| source(&format!("confidence_heads.{name}.weight"));
    for name in ["to_pae_intra_logits", "to_pae_inter_logits", "to_pde_intra_logits", "to_pde_inter_logits"] {
        ctx.stage_bf16::<m![LogitBins, PairChannels]>(
            &slot(name),
            HEADS,
            &head(name),
            WeightFormat::Bf16,
            &[64, 128],
        )
        .await?;
    }
    for (name, bins) in [("to_plddt_logits", 50), ("to_resolved_logits", 2)] {
        let checkpoint = head(name);
        let packing = format!("confidence-single-64x384-bf16-zero-pad-{bins}-v1");
        ctx.stage::<bf16, m![Bins, HeadChannels]>(
            &slot(name),
            spec(HEADS, packing, &[checkpoint.as_str()], WeightFormat::Bf16),
            |archive| {
                let bits = archive.bf16_bits(&checkpoint, WeightFormat::Bf16, &[bins, 384])?;
                let mut padded = vec![bf16::from_f32(0.); 64 * 384];
                for (to, bits) in padded.iter_mut().zip(bits) {
                    *to = bf16::from_bits(bits);
                }
                Ok(HostTensor::from_vec(padded))
            },
        )
        .await?;
    }
    // The fixed vectors name a head tensor as their source, as every cache slot needs one.
    let anchor = head("to_pae_intra_logits");
    ctx.stage::<f32, m![LogitBins]>(
        &slot("zero_bias"),
        spec(HEADS, "confidence-no-bias-f32-zero64-v1", &[anchor.as_str()], WeightFormat::Native),
        |_| Ok(HostTensor::from_vec(vec![0.; 64])),
    )
    .await?;
    // `plddt_*` and `contact_bins` repeat `single_*` and `contact_midpoints`; the cache keeps all nine.
    let plddt_midpoints = || (0..64).map(|b| if b < 50 { (b as f32 + 0.5) / 50. } else { 0. }).collect();
    let plddt_offset = || (0..64).map(|b| if b < 50 { 0. } else { -1e29 }).collect();
    let first_20 = || (0..64).map(|b| if b < 20 { 1. } else { 0. }).collect();
    let fixed: [(&str, Vec<f32>); 9] = [
        ("pair_midpoints", (0..64).map(|b| (b as f32 + 0.5) * 0.5).collect()),
        ("zeros64", vec![0.; 64]),
        ("plddt_midpoints", plddt_midpoints()),
        ("plddt_offset", plddt_offset()),
        ("contact_bins", first_20()),
        ("single_midpoints", plddt_midpoints()),
        ("single_offset", plddt_offset()),
        ("contact_zero", vec![0.; 64]),
        ("contact_midpoints", first_20()),
    ];
    for (name, values) in fixed {
        let packing = format!("confidence-fixed-{name}-64-f32-v1");
        ctx.stage::<f32, m![Bins]>(
            &slot(name),
            spec(HEADS, packing, &[anchor.as_str()], WeightFormat::Native),
            |_| Ok(HostTensor::from_vec(values)),
        )
        .await?;
    }
    Ok(())
}
