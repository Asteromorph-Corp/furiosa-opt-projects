//! What the MSA and template modules' hosts share: the module's checkpoint tensors by name ([`ModuleWeights`]),
//! staged once at load, and one request's input features by name ([`RequestFeatures`]). Both decode to FP32 values:
//! FP32 as stored, BF16 widened exactly, integers and booleans as their values.
pub mod shapes;
pub mod tiled;

use crate::host::fixtures::Tensor;
use crate::host::pairformer::NamedWeights;
use crate::model::features::FeatureBundle;
use crate::model::weights::{WeightArchive, WeightFormat};
use eyre::{Result, bail};
use safetensors::Dtype;
use safetensors::tensor::TensorView;
use std::collections::BTreeMap;

fn decode(view: &TensorView<'_>, name: &str) -> Result<Tensor> {
    let data = view.data();
    let values = match view.dtype() {
        Dtype::F32 => data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        // BF16 bits are the high half of the same FP32 value.
        Dtype::BF16 => data
            .chunks_exact(2)
            .map(|b| f32::from_bits((u16::from_le_bytes(b.try_into().unwrap()) as u32) << 16))
            .collect(),
        Dtype::I64 => data
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()) as f32)
            .collect(),
        Dtype::BOOL => data.iter().map(|x| f32::from(*x != 0)).collect(),
        other => bail!("unsupported dtype {other:?} of {name}"),
    };
    Ok(Tensor {
        shape: view.shape().to_vec(),
        values,
    })
}

pub struct ModuleWeights {
    tensors: BTreeMap<String, Tensor>,
}

impl ModuleWeights {
    pub fn from_archive(archive: &WeightArchive, prefix: &str) -> Result<Self> {
        let mut tensors = BTreeMap::new();
        for name in archive.tensor_names() {
            if let Some(relative) = name.strip_prefix(prefix) {
                let view = archive.tensor(name, WeightFormat::Native)?;
                tensors.insert(relative.to_owned(), decode(&view, name)?);
            }
        }
        Ok(Self { tensors })
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| eyre::eyre!("missing weight {name}"))
    }

    pub fn weight(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.tensor(name)?.values.clone())
    }

    pub fn layer(&self, prefix: String) -> Layer<'_> {
        Layer {
            weights: self,
            prefix,
        }
    }
}

pub struct Layer<'a> {
    weights: &'a ModuleWeights,
    prefix: String,
}

impl NamedWeights for Layer<'_> {
    fn weight(&self, name: &str) -> Result<Tensor> {
        let tensor = self.weights.tensor(&format!("{}.{name}", self.prefix))?;
        Ok(Tensor {
            shape: tensor.shape.clone(),
            values: tensor.values.clone(),
        })
    }
}

pub struct RequestFeatures<'a> {
    bundle: &'a FeatureBundle,
}

impl<'a> RequestFeatures<'a> {
    pub fn new(bundle: &'a FeatureBundle) -> Self {
        Self { bundle }
    }

    pub fn tokens(&self) -> usize {
        self.bundle.lengths.tokens
    }

    pub fn tensor(&self, name: &str) -> Result<Tensor> {
        decode(&self.bundle.tensor(name)?, name)
    }

    pub fn feature(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.tensor(name)?.values)
    }
}

use crate::host::pairformer::PairState;
use crate::model::trunk::TrunkBucket;
use crate::host::pairformer::{PairStack, Triangles};
use crate::host::values::bf16_values;
use eyre::ensure;
use furiosa_opt_std::prelude::*;

const LAYERS: usize = 4;

/// The 33 residue and gap classes of an MSA token, one-hot in the first features.
const RESIDUE_CLASSES: usize = 33;

pub async fn upload_f32<Mapping: M>(
    device: &mut Device,
    values: Vec<f32>,
) -> Result<HbmTensor<f32, m![1], Mapping>> {
    Ok(HostTensor::<f32, Mapping>::from_vec(values)
        .to_hbm(&mut device.pdma)
        .await?)
}

pub async fn upload_bf16<Mapping: M>(
    device: &mut Device,
    values: Vec<f32>,
) -> Result<HbmTensor<bf16, m![1], Mapping>> {
    Ok(HostTensor::<bf16, Mapping>::from_vec(bf16_values(values))
        .to_hbm(&mut device.pdma)
        .await?)
}

pub struct Norm<Features: M> {
    pub weight: HbmTensor<f32, m![1], Features>,
    pub bias: HbmTensor<f32, m![1], Features>,
}

impl<Features: M> Norm<Features> {
    pub async fn load(device: &mut Device, weights: &ModuleWeights, name: &str) -> Result<Self> {
        Ok(Self {
            weight: upload_f32(device, weights.weight(&format!("{name}.weight"))?).await?,
            bias: upload_f32(device, weights.weight(&format!("{name}.bias"))?).await?,
        })
    }
}

fn pad_columns(source: &[f32], rows: usize, source_columns: usize, columns: usize) -> Vec<f32> {
    let mut padded = vec![0.; rows * columns];
    for row in 0..rows {
        padded[row * columns..row * columns + source_columns]
            .copy_from_slice(&source[row * source_columns..(row + 1) * source_columns]);
    }
    padded
}

fn pad_rows(source: &[f32], rows: usize, columns: usize) -> Vec<f32> {
    let mut padded = vec![0.; rows * columns];
    padded[..source.len()].copy_from_slice(source);
    padded
}

/// One MSA shape: its padded token and MSA-row counts, the mappings its kernels name, and the kernels of each
/// sublayer. The trunk picks a shape by token bucket and MSA depth.
#[allow(async_fn_in_trait)]
pub trait Shape: Sized + 'static {
    const TOKENS: usize;
    const DEPTH: usize;
    type Bucket: TrunkBucket;
    type Triangles: Triangles<Self::Bucket, Weights: Send, Masks: Send> + Send;
    type Channels: M + Send;
    type PairChannels: M + Send;
    type Features: M + Send;
    type Single: M + Send;
    type Pairs: M + Send;
    type SoftmaxMask: M + Send;
    type SequenceMask: M + Send;
    /// The weights `[64, 64]` of `msa_proj`, its 36 inputs padded.
    type FeatureWeight: M + Send;
    /// The weights `[64, 384]` of `s_proj`.
    type SingleWeight: M + Send;
    /// A projection `[256, 64]` from the MSA channels.
    type UpWeight: M + Send;
    /// A projection `[64, 256]` back to them.
    type DownWeight: M + Send;
    /// The pair-bias projection `[128, 128]`, its 8 head rows padded.
    type BiasWeight: M + Send;
    /// The outer-product operand projection `[128, 64]`, `proj_a` and `proj_b` stacked.
    type OperandWeight: M + Send;
    /// The outer-product output projection `[128, 1024]`.
    type ProductWeight: M + Send;
    /// Its bias `[128]`.
    type ProductBias: M + Send;
    type Sequences;

    async fn embed(
        device: &mut Device,
        input: &Input<Self>,
        features: &HbmTensor<f32, m![1], Self::Features>,
        single: HbmTensorView<'_, f32, m![1], Self::Single>,
    ) -> Result<Self::Sequences>;

    async fn pair_weighted_averaging(
        device: &mut Device,
        layer: &LayerWeights<Self>,
        m: Self::Sequences,
        z: &HbmTensor<f32, m![1], Self::Pairs>,
        mask: &HbmTensor<f32, m![1], Self::SoftmaxMask>,
        tokens: usize,
    ) -> Result<Self::Sequences>;

    async fn transition(
        device: &mut Device,
        layer: &LayerWeights<Self>,
        m: Self::Sequences,
        tokens: usize,
    ) -> Result<Self::Sequences>;

    async fn outer_product_mean(
        device: &mut Device,
        layer: &LayerWeights<Self>,
        m: &Self::Sequences,
        z: &HbmTensor<f32, m![1], Self::Pairs>,
        mask: &HbmTensor<f32, m![1], Self::SequenceMask>,
        tokens: usize,
    ) -> Result<HbmTensor<f32, m![1], Self::Pairs>>;

    fn into_stack(z: HbmTensor<f32, m![1], Self::Pairs>) -> PairState<Self::Bucket>;

    fn from_stack(z: PairState<Self::Bucket>) -> HbmTensor<f32, m![1], Self::Pairs>;
}

pub struct Input<S: Shape> {
    /// `msa_proj`, its 36 inputs padded to 64.
    pub features: HbmTensor<bf16, m![1], S::FeatureWeight>,
    pub single: HbmTensor<bf16, m![1], S::SingleWeight>,
}

/// The MSA input features: 33 residue classes, then `has_deletion`, `deletion_value` and `msa_paired`.
const FEATURES: usize = RESIDUE_CLASSES + 3;

impl<S: Shape> Input<S> {
    async fn load(device: &mut Device, weights: &ModuleWeights) -> Result<Self> {
        let features = pad_columns(&weights.weight("msa_proj.weight")?, 64, FEATURES, 64);
        Ok(Self {
            features: upload_bf16(device, features).await?,
            single: upload_bf16(device, weights.weight("s_proj.weight")?).await?,
        })
    }
}

/// One MSA layer's weights, but its Pairformer layer, by the checkpoint's names under `layers.{index}`.
pub struct LayerWeights<S: Shape> {
    pub averaging_norm: Norm<S::Channels>,
    pub pair_norm: Norm<S::PairChannels>,
    pub values: HbmTensor<bf16, m![1], S::UpWeight>,
    pub gate: HbmTensor<bf16, m![1], S::UpWeight>,
    /// `pair_weighted_averaging.proj_z`: the 8 heads' biases, padded to 128 outputs.
    pub bias: HbmTensor<bf16, m![1], S::BiasWeight>,
    pub averaging_output: HbmTensor<bf16, m![1], S::DownWeight>,
    pub transition_norm: Norm<S::Channels>,
    pub transition_gate: HbmTensor<bf16, m![1], S::UpWeight>,
    pub transition_up: HbmTensor<bf16, m![1], S::UpWeight>,
    pub transition_down: HbmTensor<bf16, m![1], S::DownWeight>,
    pub product_norm: Norm<S::Channels>,
    /// `outer_product_mean.proj_a` then `proj_b`, 32 rows each, padded to 128.
    pub operands: HbmTensor<bf16, m![1], S::OperandWeight>,
    pub product: HbmTensor<bf16, m![1], S::ProductWeight>,
    /// `outer_product_mean.proj_o.bias` in BF16.
    pub product_bias: HbmTensor<bf16, m![1], S::ProductBias>,
    /// The same bias in FP32, for the 512-token shape's chunked residual.
    pub product_bias_f32: HbmTensor<f32, m![1], S::PairChannels>,
}

impl<S: Shape> LayerWeights<S> {
    async fn load(device: &mut Device, weights: &ModuleWeights, index: usize) -> Result<Self> {
        let averaging = format!("layers.{index}.pair_weighted_averaging");
        let transition = format!("layers.{index}.msa_transition");
        let product = format!("layers.{index}.outer_product_mean");
        let name = |prefix: &str, name: &str| format!("{prefix}.{name}");
        let bias = pad_rows(
            &weights.weight(&name(&averaging, "proj_z.weight"))?,
            128,
            128,
        );
        let mut operands = weights.weight(&name(&product, "proj_a.weight"))?;
        operands.extend(weights.weight(&name(&product, "proj_b.weight"))?);
        let operands = pad_rows(&operands, 128, 64);
        Ok(Self {
            averaging_norm: Norm::load(device, weights, &name(&averaging, "norm_m")).await?,
            pair_norm: Norm::load(device, weights, &name(&averaging, "norm_z")).await?,
            transition_norm: Norm::load(device, weights, &name(&transition, "norm")).await?,
            product_norm: Norm::load(device, weights, &name(&product, "norm")).await?,
            values: upload_bf16(device, weights.weight(&name(&averaging, "proj_m.weight"))?)
                .await?,
            gate: upload_bf16(device, weights.weight(&name(&averaging, "proj_g.weight"))?).await?,
            bias: upload_bf16(device, bias).await?,
            averaging_output: upload_bf16(
                device,
                weights.weight(&name(&averaging, "proj_o.weight"))?,
            )
            .await?,
            transition_gate: upload_bf16(device, weights.weight(&name(&transition, "fc1.weight"))?)
                .await?,
            transition_up: upload_bf16(device, weights.weight(&name(&transition, "fc2.weight"))?)
                .await?,
            transition_down: upload_bf16(device, weights.weight(&name(&transition, "fc3.weight"))?)
                .await?,
            operands: upload_bf16(device, operands).await?,
            product: upload_bf16(device, weights.weight(&name(&product, "proj_o.weight"))?).await?,
            product_bias: upload_bf16(device, weights.weight(&name(&product, "proj_o.bias"))?)
                .await?,
            product_bias_f32: upload_f32(device, weights.weight(&name(&product, "proj_o.bias"))?)
                .await?,
        })
    }
}

pub struct Request<S: Shape> {
    pub tokens: usize,
    /// The MSA features `[msa, token, 64]`: one-hot residue class, `has_deletion`, `deletion_value`, `msa_paired`.
    features: HbmTensor<f32, m![1], S::Features>,
    /// `0` for a pair of real tokens and `−10⁶` for a pair with padding, `−10²⁹` outside the logical tokens.
    softmax_mask: HbmTensor<f32, m![1], S::SoftmaxMask>,
    sequence_mask: HbmTensor<f32, m![1], S::SequenceMask>,
    pairs: <S::Triangles as Triangles<S::Bucket>>::Masks,
}

impl<S: Shape> Request<S> {
    pub async fn prepare(device: &mut Device, request: &RequestFeatures<'_>) -> Result<Self> {
        let (n, cap) = (request.tokens(), S::TOKENS);
        let msa = request.feature("msa")?;
        let depth = msa.len() / n;
        ensure!(
            n <= cap && depth <= S::DEPTH,
            "MSA shape of {cap} tokens and {} rows; received {n} tokens and {depth} rows",
            S::DEPTH
        );
        let deletion = request.feature("has_deletion")?;
        let deletion_value = request.feature("deletion_value")?;
        let paired = request.feature("msa_paired")?;
        let msa_mask = request.feature("msa_mask")?;
        let tokens = request.feature("token_pad_mask")?;
        ensure!(
            msa_mask.iter().chain(&tokens).all(|v| *v == 0. || *v == 1.),
            "binary masks required"
        );
        let mut features = vec![0.; S::DEPTH * cap * 64];
        let mut sequence_mask = vec![0.; S::DEPTH * cap * 8];
        for m in 0..depth {
            for i in 0..n {
                let source = m * n + i;
                let row = (m * cap + i) * 64;
                let class = msa[source] as usize;
                ensure!(class < RESIDUE_CLASSES, "MSA token {class}");
                features[row + class] = 1.;
                features[row + RESIDUE_CLASSES] = deletion[source];
                features[row + RESIDUE_CLASSES + 1] = deletion_value[source];
                features[row + RESIDUE_CLASSES + 2] = paired[source];
                sequence_mask[(m * cap + i) * 8..(m * cap + i + 1) * 8].fill(msa_mask[source]);
            }
        }
        let mut softmax_mask = vec![-1e29; cap * cap];
        let mut pairs = vec![0.; n * n];
        for i in 0..n {
            for j in 0..n {
                let both = tokens[i] * tokens[j];
                softmax_mask[i * cap + j] = (1. - both) * -1e6;
                pairs[i * n + j] = both;
            }
        }
        Ok(Self {
            tokens: n,
            features: upload_f32(device, features).await?,
            softmax_mask: upload_f32(device, softmax_mask).await?,
            sequence_mask: upload_f32(device, sequence_mask).await?,
            pairs: PairStack::<S::Bucket, S::Triangles>::masks(device, &tokens, &pairs, n).await?,
        })
    }
}

pub struct Msa<S: Shape> {
    input: Input<S>,
    layers: Vec<LayerWeights<S>>,
    pairs: PairStack<S::Bucket, S::Triangles>,
}

impl<S: Shape> Msa<S> {
    pub async fn load(device: &mut Device, weights: &ModuleWeights) -> Result<Self> {
        let input = Input::load(device, weights).await?;
        let mut layers = Vec::with_capacity(LAYERS);
        for index in 0..LAYERS {
            layers.push(LayerWeights::load(device, weights, index).await?);
        }
        let sources: Vec<_> = (0..LAYERS)
            .map(|index| weights.layer(format!("layers.{index}.pairformer_layer")))
            .collect();
        let pairs = PairStack::load(device, &sources).await?;
        Ok(Self {
            input,
            layers,
            pairs,
        })
    }

    pub async fn forward(
        &mut self,
        device: &mut Device,
        request: &Request<S>,
        z: &HbmTensor<f32, m![1], S::Pairs>,
        single: HbmTensorView<'_, f32, m![1], S::Single>,
    ) -> Result<HbmTensor<f32, m![1], S::Pairs>> {
        let tokens = request.tokens;
        let mut m = S::embed(device, &self.input, &request.features, single).await?;
        let mut updated: Option<HbmTensor<f32, m![1], S::Pairs>> = None;
        for (index, layer) in self.layers.iter().enumerate() {
            let pairs = updated.as_ref().unwrap_or(z);
            m = S::pair_weighted_averaging(device, layer, m, pairs, &request.softmax_mask, tokens)
                .await?;
            m = S::transition(device, layer, m, tokens).await?;
            let pairs =
                S::outer_product_mean(device, layer, &m, pairs, &request.sequence_mask, tokens)
                    .await?;
            let pairs = self
                .pairs
                .forward_layer(device, index, S::into_stack(pairs), &request.pairs)
                .await?;
            updated = Some(S::from_stack(pairs));
        }
        Ok(updated.expect("the MSA module has layers"))
    }
}
