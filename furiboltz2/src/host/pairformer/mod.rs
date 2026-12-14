//! Boltz-2's Pairformer layer on the device at any token bucket, and the stacks every block runs (trunk, confidence,
//! and, without the single track, the MSA, template and affinity modules). A [`Bucket`] names the per-bucket weight
//! packing and kernels; masks upload once per input ([`Masks`]), parameters once per layer (`Layer::register`).
mod sublayers;
pub(crate) mod tiled_apb;
pub(crate) mod tiled_att;
pub(crate) mod tiled_layer;
pub(crate) mod tiled_tri;
mod tokens128;
mod tokens256;
mod tokens512;

pub use tokens128::Tokens128;
pub use tokens256::Tokens256;
pub use tokens512::Tokens512;

/// The FP32 single state of bucket `B`.
pub type SingleState<B> = <B as Bucket>::SingleState;

/// The FP32 pair state of bucket `B`.
pub type PairState<B> = <B as Bucket>::PairState;

use super::fixtures::{Fixture, Tensor};
use super::values::HbmValues;
use crate::model::runtime::{CacheStats, LoadContext, PackSpec, ParameterCache, WeightSource};
use crate::model::weights::{WeightArchive, WeightFormat};
use eyre::{Result, ensure};
use furiosa_opt_std::prelude::*;
use std::sync::Arc;

/// The checkpoint tensors of one layer by their names relative to the layer, such as `tri_mul_out.norm_in.weight`.
pub trait NamedWeights {
    fn weight(&self, name: &str) -> Result<Tensor>;
}

impl NamedWeights for Fixture {
    fn weight(&self, name: &str) -> Result<Tensor> {
        Fixture::weight(self, name)
    }
}

/// A layer of a checkpoint archive: the tensors under `prefix`.
pub struct ArchiveLayer<'a> {
    pub archive: &'a WeightArchive,
    pub prefix: &'a str,
}

impl NamedWeights for ArchiveLayer<'_> {
    fn weight(&self, name: &str) -> Result<Tensor> {
        let name = format!("{}.{name}", self.prefix);
        let shape = self.archive.shape(&name)?;
        let values = self.archive.f32(&name, &shape)?;
        Ok(Tensor { shape, values })
    }
}

pub fn parameter_bytes<D: Scalar, Mapping: M>(_: &HbmTensor<D, m![1], Mapping>) -> usize {
    HbmTensor::<D, m![1], Mapping>::size()
}

pub(super) async fn upload_f32<E: M>(
    device: &mut Device,
    values: Vec<f32>,
) -> Result<HbmTensor<f32, m![1], E>> {
    super::values::upload(device, values).await
}

pub(super) async fn upload_bf16_raw<E: M>(
    device: &mut Device,
    values: Vec<bf16>,
) -> Result<HbmTensor<bf16, m![1], E>> {
    super::values::upload(device, values).await
}

pub(super) async fn upload_bf16<E: M>(
    device: &mut Device,
    values: Vec<f32>,
) -> Result<HbmTensor<bf16, m![1], E>> {
    super::values::upload_bf16(device, values).await
}

pub(super) use super::values::{zeros_bf16, zeros_f32};

pub(super) async fn load_f32<E: M>(
    device: &mut Device,
    weights: &impl NamedWeights,
    prefix: &str,
    key: &str,
) -> Result<HbmTensor<f32, m![1], E>> {
    upload_f32(device, weights.weight(&format!("{prefix}.{key}"))?.values).await
}

pub(super) async fn load_bf16<E: M>(
    device: &mut Device,
    weights: &impl NamedWeights,
    prefix: &str,
    key: &str,
) -> Result<HbmTensor<bf16, m![1], E>> {
    upload_bf16(device, weights.weight(&format!("{prefix}.{key}"))?.values).await
}

/// Expands a binary pair mask `[tokens, tokens]` across 8 lanes, `[i, k]` outgoing and `[k, i]` incoming.
pub(super) fn expand_triangle_masks(pairs: &[f32], tokens: usize) -> (Vec<f32>, Vec<f32>) {
    let mut outgoing = vec![0.; pairs.len() * 8];
    for (index, value) in pairs.iter().enumerate() {
        outgoing[index * 8..(index + 1) * 8].fill(*value);
    }
    let mut incoming = vec![0.; pairs.len() * 8];
    for i in 0..tokens {
        for j in 0..tokens {
            incoming[(j * tokens + i) * 8..(j * tokens + i + 1) * 8].fill(pairs[i * tokens + j]);
        }
    }
    (outgoing, incoming)
}

pub(super) fn pack_triangle_attention_projections(projections: &[&[f32]]) -> Vec<f32> {
    let mut packed = Vec::with_capacity(4 * projections.len() * 32 * 128);
    for h in 0..4 {
        for proj in projections {
            for d in 0..32 {
                packed.extend_from_slice(&proj[(h * 32 + d) * 128..(h * 32 + d + 1) * 128]);
            }
        }
    }
    packed
}

pub(super) fn pack_triangle_attention_output(proj_out: &[f32]) -> Vec<f32> {
    let mut packed = Vec::with_capacity(4 * 128 * 32);
    for h in 0..4 {
        for c in 0..128 {
            packed.extend_from_slice(&proj_out[c * 128 + h * 32..c * 128 + (h + 1) * 32]);
        }
    }
    packed
}

pub(super) fn pack_single_qkvg(weights: &impl NamedWeights) -> Result<Vec<bf16>> {
    let mut packed = vec![bf16::from_f32(0.); 2048 * 384];
    for (proj, name) in ["q", "k", "v", "g"].iter().enumerate() {
        let src = weights.weight(&format!("attention.proj_{name}.weight"))?.values;
        for h in 0..16 {
            for d in 0..24 {
                for c in 0..384 {
                    packed[((h * 4 + proj) * 32 + d) * 384 + c] =
                        bf16::from_f32(src[(h * 24 + d) * 384 + c]);
                }
            }
        }
    }
    Ok(packed)
}

pub(super) fn pack_single_q_bias(weights: &impl NamedWeights) -> Result<Vec<f32>> {
    let mut packed = vec![0f32; 2048];
    let src = weights.weight("attention.proj_q.bias")?.values;
    for h in 0..16 {
        for d in 0..24 {
            packed[h * 128 + d] = bf16::from_f32(src[h * 24 + d]).to_f32();
        }
    }
    Ok(packed)
}

pub(super) fn pack_single_out_proj(weights: &impl NamedWeights) -> Result<Vec<bf16>> {
    let src = weights.weight("attention.proj_o.weight")?.values;
    let mut packed = vec![bf16::from_f32(0.); 384 * 512];
    for o in 0..384 {
        for h in 0..16 {
            for d in 0..24 {
                packed[o * 512 + h * 32 + d] = bf16::from_f32(src[o * 384 + h * 24 + d]);
            }
        }
    }
    Ok(packed)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Outgoing,
    Incoming,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Node {
    Starting,
    Ending,
}

#[allow(async_fn_in_trait)]
pub trait Bucket: Sized + 'static {
    const TOKENS: usize;
    /// The cache slot family of a layer's parameters, such as `layer128`.
    const SLOT: &'static str;
    /// The packing a layer's cache slot records.
    const PACKING: &'static str;
    /// The HBM uploads of one layer's parameters.
    const UPLOADS: usize;
    type SingleState: HbmValues<Element = f32> + Send + 'static;
    type PairState: HbmValues<Element = f32> + Send + 'static;
    /// The triangle attention mask `[i, k]`, `0` or `1` inside the logical tokens and `−10²⁹` outside.
    type AttentionMask;
    /// The single-track key mask `[k]`.
    type TokenMask;
    type OutgoingMask;
    type IncomingMask;
    type PairParameters: Send + Sync + 'static;
    type Parameters: Send + Sync + 'static;
    type Workspace: Send;

    async fn load_pair(
        device: &mut Device,
        source: &impl NamedWeights,
    ) -> Result<Self::PairParameters>;
    async fn load(device: &mut Device, source: &impl NamedWeights) -> Result<Self::Parameters>;
    fn pair(parameters: &Self::Parameters) -> &Arc<Self::PairParameters>;
    fn pair_packed_bytes(parameters: &Self::PairParameters) -> usize;
    fn packed_bytes(parameters: &Self::Parameters) -> usize;
    async fn workspace(
        device: &mut Device,
        parameters: &Self::PairParameters,
    ) -> Result<Self::Workspace>;
    fn bind(workspace: &mut Self::Workspace, parameters: &Self::PairParameters);
    async fn upload(
        device: &mut Device,
        single: &[f32],
        pair: &[f32],
    ) -> Result<(Self::SingleState, Self::PairState)>;
    async fn upload_masks(
        device: &mut Device,
        tokens: &[f32],
        pairs: &[f32],
        attention: &[f32],
        logical: usize,
    ) -> Result<Masks<Self>>;
    /// `z + tri_mul(z)`: the input `z` and the sum, the sum in the workspace's output buffer.
    async fn triangle_multiplication(
        device: &mut Device,
        workspace: &mut Self::Workspace,
        z: Self::PairState,
        masks: &Masks<Self>,
        direction: Direction,
    ) -> Result<(Self::PairState, Self::PairState)>;
    /// Returns a consumed pair state's buffer to the triangle multiplication of `direction` as its next output.
    fn recycle(workspace: &mut Self::Workspace, direction: Direction, buffer: Self::PairState);
    /// `z + tri_att(z)`: the input `z` and the sum.
    async fn triangle_attention(
        device: &mut Device,
        parameters: &Self::PairParameters,
        z: Self::PairState,
        masks: &Masks<Self>,
        node: Node,
    ) -> Result<(Self::PairState, Self::PairState)>;
    async fn pair_transition(
        device: &mut Device,
        workspace: &Self::Workspace,
        z: Self::PairState,
    ) -> Result<Self::PairState>;
    async fn attention_pair_bias(
        device: &mut Device,
        parameters: &Self::Parameters,
        s: Self::SingleState,
        z: Self::PairState,
        masks: &Masks<Self>,
    ) -> Result<(Self::SingleState, Self::PairState)>;
    async fn single_transition(
        device: &mut Device,
        parameters: &Self::Parameters,
        s: Self::SingleState,
    ) -> Result<Self::SingleState>;
}

/// The masks of one input in HBM, shared by every layer.
pub struct Masks<B: Bucket> {
    pub logical: usize,
    attention: Arc<B::AttentionMask>,
    attention_transposed: Arc<B::AttentionMask>,
    /// The single-track key mask; masks built for a pair-only stack have none.
    tokens: Option<Arc<B::TokenMask>>,
    outgoing: Arc<B::OutgoingMask>,
    incoming: Arc<B::IncomingMask>,
}

impl<B: Bucket> Masks<B> {
    pub async fn upload(
        device: &mut Device,
        tokens: &[f32],
        pairs: &[f32],
        logical: usize,
    ) -> Result<Self> {
        let n = B::TOKENS;
        ensure!(
            (1..=n).contains(&logical),
            "logical token count must be 1..{n}"
        );
        ensure!(
            tokens.len() == logical && pairs.len() == logical * logical,
            "logical mask shape mismatch"
        );
        ensure!(
            tokens.iter().chain(pairs).all(|x| *x == 0. || *x == 1.),
            "invalid logical mask"
        );
        let mut padded_tokens = vec![-1e29; n];
        padded_tokens[..logical].copy_from_slice(tokens);
        let mut binary = vec![0.; n * n];
        let mut attention = vec![-1e29; n * n];
        for i in 0..logical {
            binary[i * n..i * n + logical].copy_from_slice(&pairs[i * logical..(i + 1) * logical]);
            attention[i * n..i * n + logical]
                .copy_from_slice(&pairs[i * logical..(i + 1) * logical]);
        }
        B::upload_masks(device, &padded_tokens, &binary, &attention, logical).await
    }
}

impl<B: Bucket> Clone for Masks<B> {
    fn clone(&self) -> Self {
        Self {
            logical: self.logical,
            attention: self.attention.clone(),
            attention_transposed: self.attention_transposed.clone(),
            tokens: self.tokens.clone(),
            outgoing: self.outgoing.clone(),
            incoming: self.incoming.clone(),
        }
    }
}

/// The padded, uploaded single and pair states of `logical` tokens: `s` `[n, 384]`, `z` `[n, n, 128]`.
pub async fn upload_states<B: Bucket>(
    device: &mut Device,
    single: &[f32],
    pair: &[f32],
    logical: usize,
) -> Result<(B::SingleState, B::PairState)> {
    let n = B::TOKENS;
    ensure!(
        (1..=n).contains(&logical),
        "logical token count must be 1..{n}"
    );
    ensure!(
        single.len() == logical * 384 && pair.len() == logical * logical * 128,
        "logical state shape mismatch"
    );
    ensure!(
        single.iter().chain(pair).all(|x| x.is_finite()),
        "nonfinite input"
    );
    let mut padded_single = vec![0.; n * 384];
    padded_single[..single.len()].copy_from_slice(single);
    let mut padded_pair = vec![0.; n * n * 128];
    for i in 0..logical {
        padded_pair[i * n * 128..i * n * 128 + logical * 128]
            .copy_from_slice(&pair[i * logical * 128..(i + 1) * logical * 128]);
    }
    B::upload(device, &padded_single, &padded_pair).await
}

/// The checkpoint tensors of one layer and their shapes; a load rejects any other shape before it uploads.
fn layer_parameter_shapes() -> Vec<(String, Vec<usize>)> {
    let mut specs = Vec::new();
    for op in ["tri_mul_out", "tri_mul_in"] {
        for norm in ["norm_in", "norm_out"] {
            for part in ["weight", "bias"] {
                specs.push((format!("{op}.{norm}.{part}"), vec![128]));
            }
        }
        for part in ["p_in", "g_in"] {
            specs.push((format!("{op}.{part}.weight"), vec![256, 128]));
        }
        for part in ["p_out", "g_out"] {
            specs.push((format!("{op}.{part}.weight"), vec![128, 128]));
        }
    }
    for op in ["tri_att_start", "tri_att_end"] {
        for part in ["weight", "bias"] {
            specs.push((format!("{op}.layer_norm.{part}"), vec![128]));
        }
        specs.push((format!("{op}.linear.weight"), vec![4, 128]));
        for part in ["q", "k", "v", "g", "o"] {
            specs.push((format!("{op}.mha.linear_{part}.weight"), vec![128, 128]));
        }
    }
    for (op, channels) in [("transition_z", 128), ("transition_s", 384)] {
        for part in ["weight", "bias"] {
            specs.push((format!("{op}.norm.{part}"), vec![channels]));
        }
        for part in ["fc1", "fc2"] {
            specs.push((format!("{op}.{part}.weight"), vec![channels * 4, channels]));
        }
        specs.push((format!("{op}.fc3.weight"), vec![channels, channels * 4]));
    }
    for part in ["weight", "bias"] {
        specs.push((format!("pre_norm_s.{part}"), vec![384]));
        specs.push((format!("attention.proj_z.0.{part}"), vec![128]));
    }
    for part in ["q", "k", "v", "g", "o"] {
        specs.push((format!("attention.proj_{part}.weight"), vec![384, 384]));
    }
    specs.push(("attention.proj_q.bias".into(), vec![384]));
    specs.push(("attention.proj_z.1.weight".into(), vec![16, 128]));
    specs.sort_by(|a, b| a.0.cmp(&b.0));
    specs
}

struct Cached<B: Bucket>(Arc<B::Parameters>);

/// A Pairformer layer: the parameters of one checkpoint layer and the scratch its sublayers write.
pub struct Layer<B: Bucket> {
    parameters: Arc<B::Parameters>,
    workspace: B::Workspace,
}

impl<B: Bucket> Layer<B> {
    pub fn cache_slot(prefix: &str) -> String {
        format!("{}/v1/{prefix}", B::SLOT)
    }

    /// Registers the parameters of the layer under `prefix` in the load phase: validated by shape, packed and
    /// uploaded once. Registering again checks identity and uploads nothing.
    pub async fn register(ctx: &mut LoadContext, prefix: &str) -> Result<()> {
        ensure!(
            !prefix.is_empty() && !prefix.starts_with('.') && !prefix.ends_with('.'),
            "invalid layer prefix"
        );
        let spec = PackSpec {
            region: prefix.into(),
            packing: B::PACKING.into(),
            sources: layer_parameter_shapes()
                .into_iter()
                .map(|(name, _)| {
                    WeightSource::new(format!("{prefix}.{name}"), WeightFormat::Native)
                })
                .collect(),
        };
        let owned = prefix.to_string();
        ctx.stage_group(&Self::cache_slot(prefix), spec, move |device, archive| {
            Box::pin(async move {
                let source = ArchiveLayer {
                    archive,
                    prefix: &owned,
                };
                ensure!(
                    source.weight("s_post_norm.weight").is_err(),
                    "unsupported post normalization"
                );
                for (name, shape) in layer_parameter_shapes() {
                    let tensor = source.weight(&name)?;
                    ensure!(
                        tensor.shape == shape
                            && tensor.values.len() == shape.iter().product::<usize>(),
                        "Pairformer parameter shape mismatch: {name}: {:?}, expected {shape:?}",
                        tensor.shape
                    );
                }
                let parameters = B::load(device, &source).await?;
                let stats = CacheStats {
                    uploads: B::UPLOADS,
                    packed_bytes: B::packed_bytes(&parameters),
                };
                Ok((Cached::<B>(Arc::new(parameters)), stats))
            })
        })
        .await
    }

    pub(super) async fn from_parameters(
        device: &mut Device,
        parameters: Arc<B::Parameters>,
    ) -> Result<Self> {
        let workspace = B::workspace(device, B::pair(&parameters)).await?;
        Ok(Self {
            parameters,
            workspace,
        })
    }

    pub async fn from_cache(
        device: &mut Device,
        cache: &ParameterCache,
        prefix: &str,
    ) -> Result<Self> {
        let parameters = cache.get::<Cached<B>>(&Self::cache_slot(prefix))?.0.clone();
        let workspace = B::workspace(device, B::pair(&parameters)).await?;
        Ok(Self {
            parameters,
            workspace,
        })
    }

    pub fn bind(&mut self, cache: &ParameterCache, prefix: &str) -> Result<()> {
        self.parameters = cache.get::<Cached<B>>(&Self::cache_slot(prefix))?.0.clone();
        B::bind(&mut self.workspace, B::pair(&self.parameters));
        Ok(())
    }

    pub async fn forward(
        &mut self,
        device: &mut Device,
        s: B::SingleState,
        z: B::PairState,
        masks: &Masks<B>,
    ) -> Result<(B::SingleState, B::PairState)> {
        let z = pair_layer::<B>(
            device,
            B::pair(&self.parameters),
            &mut self.workspace,
            z,
            masks,
        )
        .await?;
        let (s, z) = B::attention_pair_bias(device, &self.parameters, s, z, masks).await?;
        let s = B::single_transition(device, &self.parameters, s).await?;
        Ok((s, z))
    }
}

/// `z` through one layer's five pair sublayers; later triangle multiplication inputs become the next output buffers.
async fn pair_layer<B: Bucket>(
    device: &mut Device,
    parameters: &B::PairParameters,
    workspace: &mut B::Workspace,
    z: B::PairState,
    masks: &Masks<B>,
) -> Result<B::PairState> {
    let (input, z) =
        B::triangle_multiplication(device, workspace, z, masks, Direction::Outgoing).await?;
    drop(input);
    let (input, z) =
        B::triangle_multiplication(device, workspace, z, masks, Direction::Incoming).await?;
    B::recycle(workspace, Direction::Outgoing, input);
    let (input, z) = B::triangle_attention(device, parameters, z, masks, Node::Starting).await?;
    B::recycle(workspace, Direction::Incoming, input);
    let (_, z) = B::triangle_attention(device, parameters, z, masks, Node::Ending).await?;
    B::pair_transition(device, workspace, z).await
}

/// How a [`PairStack`] runs a layer's pair track: in particular which triangle multiplication kernels it launches.
#[allow(async_fn_in_trait)]
pub trait Triangles<B: Bucket>: Sized + Send {
    type Weights: Send + Sync;
    type Masks;

    async fn new(device: &mut Device) -> Result<Self>;

    async fn load(device: &mut Device, source: &impl NamedWeights) -> Result<Self::Weights>;

    async fn masks(device: &mut Device, tokens: &[f32], pairs: &[f32], logical: usize) -> Result<Self::Masks>;

    async fn layer(
        &mut self,
        device: &mut Device,
        weights: &Self::Weights,
        parameters: &B::PairParameters,
        workspace: &mut B::Workspace,
        z: B::PairState,
        masks: &Self::Masks,
    ) -> Result<B::PairState>;
}

pub struct Staged;

impl<B: Bucket> Triangles<B> for Staged {
    type Weights = ();
    type Masks = Masks<B>;

    async fn new(_: &mut Device) -> Result<Self> {
        Ok(Staged)
    }

    async fn load(_: &mut Device, _: &impl NamedWeights) -> Result<()> {
        Ok(())
    }

    async fn masks(device: &mut Device, tokens: &[f32], pairs: &[f32], logical: usize) -> Result<Masks<B>> {
        Masks::upload(device, tokens, pairs, logical).await
    }

    async fn layer(
        &mut self,
        device: &mut Device,
        _: &(),
        parameters: &B::PairParameters,
        workspace: &mut B::Workspace,
        z: B::PairState,
        masks: &Masks<B>,
    ) -> Result<B::PairState> {
        pair_layer::<B>(device, parameters, workspace, z, masks).await
    }
}

/// A stack of pair-track Pairformer layers, without the single track: the layers of the MSA, template and affinity
/// modules, their triangle multiplications as `T` runs them. Each layer's parameters load from a source by name,
/// outside the parameter cache.
pub struct PairStack<B: Bucket, T: Triangles<B> = Staged> {
    /// The layers' parameters, in order, and the plan's weights of each.
    layers: Vec<(Arc<B::PairParameters>, T::Weights)>,
    triangles: T,
    workspace: B::Workspace,
}

impl<B: Bucket, T: Triangles<B>> PairStack<B, T> {
    /// Uploads the plan's weights, then the pair-track parameters, of each layer, one source a layer.
    pub async fn load(device: &mut Device, sources: &[impl NamedWeights]) -> Result<Self> {
        ensure!(!sources.is_empty(), "a pair stack needs at least one layer");
        let mut layers = Vec::with_capacity(sources.len());
        for source in sources {
            let weights = T::load(device, source).await?;
            layers.push((Arc::new(B::load_pair(device, source).await?), weights));
        }
        let workspace = B::workspace(device, &layers[0].0).await?;
        let triangles = T::new(device).await?;
        Ok(Self {
            layers,
            triangles,
            workspace,
        })
    }

    /// The masks of `logical` tokens: the token mask `[n]` and the pair mask `[n, n]`, `0` or `1`.
    pub async fn masks(device: &mut Device, tokens: &[f32], pairs: &[f32], logical: usize) -> Result<T::Masks> {
        T::masks(device, tokens, pairs, logical).await
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn packed_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|(layer, _)| B::pair_packed_bytes(layer))
            .sum()
    }

    pub async fn forward_layer(
        &mut self,
        device: &mut Device,
        index: usize,
        z: B::PairState,
        masks: &T::Masks,
    ) -> Result<B::PairState> {
        let (parameters, weights) = &self.layers[index];
        B::bind(&mut self.workspace, parameters);
        self.triangles
            .layer(device, weights, parameters, &mut self.workspace, z, masks)
            .await
    }

    pub async fn forward(
        &mut self,
        device: &mut Device,
        mut z: B::PairState,
        masks: &T::Masks,
    ) -> Result<B::PairState> {
        for index in 0..self.layers.len() {
            z = self.forward_layer(device, index, z, masks).await?;
        }
        Ok(z)
    }
}

impl<B: Bucket> PairStack<B> {
    /// The stack of layers already uploaded, such as a module's cached parameters, with scratch of its own.
    pub async fn from_layers(device: &mut Device, layers: Vec<Arc<B::PairParameters>>) -> Result<Self> {
        ensure!(!layers.is_empty(), "a pair stack needs at least one layer");
        let workspace = B::workspace(device, &layers[0]).await?;
        Ok(Self {
            layers: layers.into_iter().map(|layer| (layer, ())).collect(),
            triangles: Staged,
            workspace,
        })
    }
}

/// A stack of Pairformer layers under `{prefix}.{index}`, run by one [`Layer`] rebound to each.
pub struct PairformerStack<B: Bucket> {
    prefixes: Vec<String>,
    layer: Layer<B>,
}

impl<B: Bucket> PairformerStack<B> {
    /// Registers the `count` layers under `{prefix}.{index}` in the load phase.
    pub async fn register(ctx: &mut LoadContext, prefix: &str, count: usize) -> Result<()> {
        for index in 0..count {
            Layer::<B>::register(ctx, &format!("{prefix}.{index}")).await?;
        }
        Ok(())
    }

    /// The stack of the `count` cached layers under `{prefix}.{index}`; every layer's slot must exist.
    pub async fn from_cache(
        device: &mut Device,
        cache: &ParameterCache,
        prefix: &str,
        count: usize,
    ) -> Result<Self> {
        let prefixes: Vec<String> = (0..count)
            .map(|index| format!("{prefix}.{index}"))
            .collect();
        let mut layer = Layer::from_cache(device, cache, &prefixes[0]).await?;
        for prefix in &prefixes {
            layer.bind(cache, prefix)?;
        }
        layer.bind(cache, &prefixes[0])?;
        Ok(Self { prefixes, layer })
    }

    pub async fn forward(
        &mut self,
        device: &mut Device,
        cache: &ParameterCache,
        mut s: B::SingleState,
        mut z: B::PairState,
        masks: &Masks<B>,
    ) -> Result<(B::SingleState, B::PairState)> {
        for prefix in &self.prefixes {
            self.layer.bind(cache, prefix)?;
            (s, z) = self.layer.forward(device, s, z, masks).await?;
        }
        Ok((s, z))
    }
}
