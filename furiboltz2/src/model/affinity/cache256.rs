//! The affinity module's parameters in the immutable load-phase ParameterCache.
use crate::model::{
    affinity::module256::{Affinity256, HEAD_LAYERS, HeadParameters},
    runtime::{CacheStats, LoadContext, PackSpec, ParameterCache, WeightSource},
    weights::WeightFormat,
};
use eyre::{Result, ensure};
use std::{collections::BTreeMap, future::Future, pin::Pin};

struct CachedHead {
    checkpoint: String,
    parameters: HeadParameters,
}
fn shapes(blocks: usize) -> Result<BTreeMap<String, Vec<usize>>> {
    let parts: BTreeMap<String, BTreeMap<String, Vec<usize>>> =
        serde_json::from_str(include_str!("parameter_shapes.json"))?;
    let mut out = parts["preparation"].clone();
    for i in 0..blocks {
        for (name, shape) in &parts["pair"] {
            out.insert(format!("pairformer_stack.layers.{i}.{name}"), shape.clone());
        }
    }
    for (name, shape) in &parts["head"] {
        out.insert(format!("affinity_heads.{name}"), shape.clone());
    }
    Ok(out)
}
impl Affinity256 {
    pub fn cache_slot(head: usize) -> Result<String> {
        ensure!(matches!(head, 1 | 2), "affinity head must be 1 or 2");
        Ok(format!("affinity256/v1/affinity_module{head}"))
    }
    /// Registers both modules once, before inference; source identity, dtype/shape and precision are checked first.
    pub fn initialize(ctx: &mut LoadContext) -> Pin<Box<dyn Future<Output = Result<()>> + '_>> {
        Box::pin(async move {
            ensure!(
                ctx.archive().checkpoint_kind() == "aff",
                "affinity initializer requires the separate affinity checkpoint"
            );
            for (head, blocks) in [(1, HEAD_LAYERS[0]), (2, HEAD_LAYERS[1])] {
                let prefix = format!("affinity_module{head}");
                let expected = shapes(blocks)?;
                let actual = ctx
                    .archive()
                    .tensor_names()
                    .into_iter()
                    .filter_map(|n| n.strip_prefix(&format!("{prefix}.")).map(str::to_owned))
                    .collect::<std::collections::BTreeSet<_>>();
                ensure!(
                    actual == expected.keys().cloned().collect(),
                    "affinity native parameter coverage mismatch: {prefix}"
                );
                for (name, shape) in expected {
                    let full = format!("{prefix}.{name}");
                    ensure!(
                        ctx.archive().shape(&full)? == shape,
                        "affinity parameter shape mismatch: {full}"
                    );
                    // f32 checks the native dtype; no derived AMP pack may stand in for the checkpoint parameter.
                    ctx.archive().f32(&full, &shape)?;
                }
            }
            for (head, blocks) in [(1, HEAD_LAYERS[0]), (2, HEAD_LAYERS[1])] {
                let prefix = format!("affinity_module{head}");
                let slot = Self::cache_slot(head)?;
                let spec=PackSpec {region:prefix.clone(),packing:"affinity256-v1:native-f32-norm,bf16-ce,head512-native-and-vamp-bias,hidden256-pad512".into(),sources:shapes(blocks)?.into_keys().map(|n|WeightSource::new(format!("{prefix}.{n}"),WeightFormat::Native)).collect()};
                ctx.stage_group(&slot, spec, move |d, a| {
                    Box::pin(async move {
                        let parameters = HeadParameters::load(d, a, &prefix, blocks).await?;
                        let (uploads, packed_bytes) = parameters.stats();
                        Ok((
                            CachedHead {
                                checkpoint: a.checkpoint_sha256().to_owned(),
                                parameters,
                            },
                            CacheStats {
                                uploads,
                                packed_bytes,
                            },
                        ))
                    })
                })
                .await?;
            }
            Ok(())
        })
    }
    pub fn from_cache(cache: &ParameterCache) -> Result<Self> {
        let one = cache.get::<CachedHead>(&Self::cache_slot(1)?)?;
        let two = cache.get::<CachedHead>(&Self::cache_slot(2)?)?;
        ensure!(
            one.checkpoint == cache.checkpoint_sha256() && two.checkpoint == one.checkpoint,
            "affinity cache checkpoint mismatch"
        );
        Self::from_parameters(cache.checkpoint_sha256(), &one.parameters, &two.parameters)
    }
}
