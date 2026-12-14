//! Boltz-2's template module (`TemplateV2Module` in `boltz/model/modules/trunkv2.py`) on the device:
//! `u_proj(relu(mean_t v_norm(z_t)))`, with `z_t = z' + pairformer(z')` and `z' = z_proj(z_norm(z)) +
//! a_proj(geometry_t)`. The 64-channel pair features are computed as 128 channels, each twice, with the Pairformer
//! weights widened ([`Widened`]) so the 128-channel pair kernels serve unchanged.
use crate::host::fixtures::Tensor;
use crate::host::pairformer::{Bucket, Staged, NamedWeights, PairStack, PairState, Tokens256, Tokens512, Triangles};
use crate::host::values::HbmValues;
use crate::model::msa::{ModuleWeights, Norm, RequestFeatures, upload_bf16, upload_f32};
use crate::model::pair_stack::Streamed;
use eyre::{Result, bail, ensure};
use fb_k_template::template::{Channels, Copies, Feature, FeatureInputs, PairFeatures};
use fb_k_template::{PairChannels, tokens256, tokens512};
use furiosa_opt_std::prelude::*;
// `m![]` takes no paths: the axes the per-bucket kernels name, under their own names here.
use crate::tokens512_msa128::linear_128_to_128::{K as MsaPairInputs512, O as MsaPairOutputs512, R as MsaPairRows512};
use crate::tokens512_msa128::Z as MsaPairChannels512;
use crate::tokens256_msa128::linear_128_to_128::{K as MsaPairInputs256, O as MsaPairOutputs256, R as MsaPairRows256};
use crate::tokens256_msa128::Z as MsaPairChannels256;
use fb_k_template::tokens256::Pairs as Pairs256;
use fb_k_template::tokens512::Pairs as Pairs512;

const CHANNELS: usize = 64;

const WIDE: usize = 2 * CHANNELS;

/// One Pairformer layer of the template module, its 64-channel weights widened to the 128 channels the pair kernels
/// compute.
pub struct Widened<'a> {
    weights: &'a ModuleWeights,
    prefix: String,
}

impl<'a> Widened<'a> {
    pub fn new(weights: &'a ModuleWeights, prefix: String) -> Self {
        Self { weights, prefix }
    }
}

fn repeat_rows(
    source: &[f32],
    rows: usize,
    columns: usize,
    wide_rows: usize,
    wide_columns: usize,
) -> Vec<f32> {
    let mut wide = vec![0.; wide_rows * wide_columns];
    for row in 0..wide_rows {
        let from = (row % rows) * columns;
        wide[row * wide_columns..row * wide_columns + columns]
            .copy_from_slice(&source[from..from + columns]);
    }
    wide
}

impl NamedWeights for Widened<'_> {
    fn weight(&self, name: &str) -> Result<Tensor> {
        let values = self.weights.weight(&format!("{}.{name}", self.prefix))?;
        if name.contains("norm_")
            || name.contains(".layer_norm.")
            || name.starts_with("transition_z.norm.")
        {
            ensure!(values.len() == CHANNELS, "norm width {CHANNELS}");
            let mut wide = values.clone();
            wide.extend(values);
            return Ok(Tensor {
                shape: vec![WIDE],
                values: wide,
            });
        }
        if name.ends_with(".p_in.weight") || name.ends_with(".g_in.weight") {
            ensure!(
                values.len() == WIDE * CHANNELS,
                "triangle input weight {name}"
            );
            let mut wide = vec![0.; 2 * WIDE * WIDE];
            for row in 0..2 * WIDE {
                let from = (row / WIDE) * CHANNELS + row % CHANNELS;
                wide[row * WIDE..row * WIDE + CHANNELS]
                    .copy_from_slice(&values[from * CHANNELS..(from + 1) * CHANNELS]);
            }
            return Ok(Tensor {
                shape: vec![2 * WIDE, WIDE],
                values: wide,
            });
        }
        let (rows, columns, wide_rows, wide_columns) =
            if name.ends_with(".p_out.weight") || name.ends_with(".g_out.weight") {
                (CHANNELS, CHANNELS, WIDE, WIDE)
            } else if name.ends_with(".mha.linear_o.weight") {
                (CHANNELS, WIDE, WIDE, WIDE)
            } else if name.contains(".mha.linear_") {
                (WIDE, CHANNELS, WIDE, WIDE)
            } else if name.ends_with(".linear.weight") {
                (4, CHANNELS, 4, WIDE)
            } else if name.ends_with(".fc1.weight") || name.ends_with(".fc2.weight") {
                (4 * CHANNELS, CHANNELS, 4 * WIDE, WIDE)
            } else if name.ends_with(".fc3.weight") {
                (CHANNELS, 4 * CHANNELS, WIDE, 4 * WIDE)
            } else {
                bail!("unmapped template pair weight {name}")
            };
        ensure!(values.len() == rows * columns, "weight shape {name}");
        Ok(Tensor {
            shape: vec![wide_rows, wide_columns],
            values: repeat_rows(&values, rows, columns, wide_rows, wide_columns),
        })
    }
}

const RESIDUE_CLASSES: usize = 33;

const LAYERS: usize = 2;

const GEOMETRY_FEATURES: usize = 109;

type Weight<Mapping> = HbmTensor<bf16, m![1], Mapping>;

/// A flag or count `[1 # 8]`: one FP32 value, eight copies.
type Scalar = HbmTensor<f32, m![1], m![1 # 8]>;

/// A token bucket that runs the template module: its kernels and the Pairformer stack of its two layers.
#[allow(async_fn_in_trait)]
pub trait TemplateBucket: Bucket {
    type Triangles: Triangles<Self, Weights: Send, Masks: Send> + Send;
    type Geometry: Send;
    type Update: Send;
    type Template: Send;
    type PairNorm: M + Send;
    type PairWeight: M + Send;

    async fn upload_geometry(device: &mut Device, values: Vec<f32>) -> Result<Self::Geometry>;

    async fn zero_template(device: &mut Device) -> Result<Self::Template>;

    async fn zeros(device: &mut Device, z: PairState<Self>) -> Result<(Self::Update, PairState<Self>)>;

    async fn project_pairs(
        device: &mut Device,
        z: PairState<Self>,
        norm: &Norm<Self::PairNorm>,
        weight: &Weight<Self::PairWeight>,
    ) -> Result<(Self::Update, PairState<Self>)>;

    async fn project_geometry(
        device: &mut Device,
        geometry: &Self::Geometry,
        weight: &Weight<m![PairChannels, FeatureInputs]>,
    ) -> Result<Self::Update>;

    async fn add_projections(
        device: &mut Device,
        pairs: &Self::Update,
        geometry: &Self::Update,
    ) -> Result<PairState<Self>>;

    async fn copy_pairs(device: &mut Device, z: PairState<Self>) -> Result<(PairState<Self>, PairState<Self>)>;

    async fn normalized_template(
        device: &mut Device,
        original: PairState<Self>,
        updated: PairState<Self>,
        norm: &Norm<m![Channels]>,
    ) -> Result<Self::Template>;

    async fn accumulate(
        device: &mut Device,
        sum: &Self::Template,
        value: &Self::Template,
        valid: &Scalar,
    ) -> Result<Self::Template>;

    async fn output(
        device: &mut Device,
        sum: &Self::Template,
        count: &Scalar,
        weight: &Weight<m![PairChannels, Channels]>,
    ) -> Result<Self::Update>;

    async fn add_update(device: &mut Device, z: PairState<Self>, update: Self::Update) -> Result<PairState<Self>>;
}

pub struct Request<B: TemplateBucket> {
    active: bool,
    geometry: Vec<B::Geometry>,
    valid: Vec<Scalar>,
    count: Scalar,
    zero: B::Template,
    pairs: <B::Triangles as Triangles<B>>::Masks,
}

impl<B: TemplateBucket> Request<B> {
    pub async fn prepare(device: &mut Device, request: &RequestFeatures<'_>, tokens: &[f32]) -> Result<Self> {
        let (n, cap) = (request.tokens(), B::TOKENS);
        ensure!(n <= cap, "template module of {cap} tokens; received {n}");
        let classes = request.tensor("template_restype")?;
        let templates = classes.shape[1];
        ensure!(templates > 0, "the template axis holds the upstream dummy or active entries");
        let rotation = request.feature("template_frame_rot")?;
        let translation = request.feature("template_frame_t")?;
        let ca = request.feature("template_ca")?;
        let cb = request.feature("template_cb")?;
        let cb_mask = request.feature("template_mask_cb")?;
        let frame_mask = request.feature("template_mask_frame")?;
        let chains = request.feature("visibility_ids")?;
        let mask = request.feature("template_mask")?;
        let mut geometry = vec![];
        let mut valid = vec![];
        let mut count = 0.;
        for template in 0..templates {
            let active = mask[template * n..(template + 1) * n].iter().any(|x| *x != 0.);
            count += f32::from(active);
            valid.push(upload_f32(device, vec![f32::from(active); 8]).await?);
            let mut packed = vec![0.; cap * cap * Feature::SIZE];
            for i in 0..n {
                for j in 0..n {
                    let row = &mut packed[(i * cap + j) * Feature::SIZE..(i * cap + j + 1) * Feature::SIZE];
                    let (ii, jj) = (template * n + i, template * n + j);
                    row[0..3].copy_from_slice(&cb[ii * 3..(ii + 1) * 3]);
                    row[3..6].copy_from_slice(&cb[jj * 3..(jj + 1) * 3]);
                    row[6..9].copy_from_slice(&ca[ii * 3..(ii + 1) * 3]);
                    row[9..12].copy_from_slice(&translation[jj * 3..(jj + 1) * 3]);
                    row[12..21].copy_from_slice(&rotation[jj * 9..(jj + 1) * 9]);
                    row[21] = cb_mask[ii];
                    row[22] = cb_mask[jj];
                    row[23] = frame_mask[ii];
                    row[24] = frame_mask[jj];
                    row[25] = chains[ii];
                    row[26] = chains[jj];
                    let classes_of =
                        |token: usize| &classes.values[token * RESIDUE_CLASSES..(token + 1) * RESIDUE_CLASSES];
                    row[27..60].copy_from_slice(classes_of(ii));
                    row[60..93].copy_from_slice(classes_of(jj));
                }
            }
            let packed = packed.into_iter().flat_map(|v| [v; Copies::SIZE]).collect();
            geometry.push(B::upload_geometry(device, packed).await?);
        }
        let pairs: Vec<f32> = tokens.iter().flat_map(|a| tokens.iter().map(move |b| a * b)).collect();
        Ok(Self {
            active: count > 0.,
            geometry,
            valid,
            count: upload_f32(device, vec![f32::max(count, 1.); 8]).await?,
            zero: B::zero_template(device).await?,
            pairs: PairStack::<B, B::Triangles>::masks(device, tokens, &pairs, n).await?,
        })
    }
}

pub struct Template<B: TemplateBucket> {
    pair_norm: Norm<B::PairNorm>,
    template_norm: Norm<m![Channels]>,
    pair_projection: Weight<B::PairWeight>,
    /// `a_proj`, its 64 output rows repeated to 128 and its 109 inputs at the even columns of 256.
    geometry_projection: Weight<m![PairChannels, FeatureInputs]>,
    output: Weight<m![PairChannels, Channels]>,
    pairs: PairStack<B, B::Triangles>,
}

impl<B: TemplateBucket> Template<B> {
    pub async fn load(device: &mut Device, weights: &ModuleWeights) -> Result<Self> {
        let pair = weights.weight("z_proj.weight")?;
        let geometry = weights.weight("a_proj.weight")?;
        ensure!(
            pair.len() == CHANNELS * WIDE && geometry.len() == CHANNELS * GEOMETRY_FEATURES,
            "TemplateV2 projection shapes"
        );
        let pair = repeat_rows(&pair, CHANNELS, WIDE, WIDE, WIDE);
        let mut wide_geometry = vec![0.; WIDE * FeatureInputs::SIZE];
        for row in 0..WIDE {
            for feature in 0..GEOMETRY_FEATURES {
                wide_geometry[row * FeatureInputs::SIZE + feature * Copies::SIZE] =
                    geometry[(row % CHANNELS) * GEOMETRY_FEATURES + feature];
            }
        }
        let sources: Vec<_> = (0..LAYERS)
            .map(|index| Widened::new(weights, format!("pairformer.layers.{index}")))
            .collect();
        let pairs = PairStack::load(device, &sources).await?;
        Ok(Self {
            pair_norm: Norm::load(device, weights, "z_norm").await?,
            template_norm: Norm::load(device, weights, "v_norm").await?,
            pair_projection: upload_bf16(device, pair).await?,
            geometry_projection: upload_bf16(device, wide_geometry).await?,
            output: upload_bf16(device, weights.weight("u_proj.weight")?).await?,
            pairs,
        })
    }

    pub async fn forward(
        &mut self,
        device: &mut Device,
        request: &Request<B>,
        z: PairState<B>,
    ) -> Result<(B::Update, PairState<B>)> {
        if !request.active {
            return B::zeros(device, z).await;
        }
        let (projected, z) = B::project_pairs(device, z, &self.pair_norm, &self.pair_projection).await?;
        let mut sum: Option<B::Template> = None;
        for (geometry, valid) in request.geometry.iter().zip(&request.valid) {
            let features = B::project_geometry(device, geometry, &self.geometry_projection).await?;
            let original = B::add_projections(device, &projected, &features).await?;
            let (copy, original) = B::copy_pairs(device, original).await?;
            let updated = self.pairs.forward(device, copy, &request.pairs).await?;
            let normalized = B::normalized_template(device, original, updated, &self.template_norm).await?;
            let total = sum.as_ref().unwrap_or(&request.zero);
            sum = Some(B::accumulate(device, total, &normalized, valid).await?);
        }
        let total = sum.as_ref().unwrap_or(&request.zero);
        let update = B::output(device, total, &request.count, &self.output).await?;
        Ok((update, z))
    }
}

/// 256 tokens: the trunk's triangle multiplications, and the MSA kernels of 256 tokens of at most 128 rows.
impl TemplateBucket for Tokens256 {
    type Triangles = Staged;
    type Geometry = PairFeatures<tokens256::Pairs>;
    type Update = tokens256::PairUpdate;
    type Template = tokens256::TemplateState;
    type PairNorm = m![MsaPairChannels256];
    type PairWeight = m![MsaPairOutputs256, MsaPairInputs256];

    async fn upload_geometry(device: &mut Device, values: Vec<f32>) -> Result<Self::Geometry> {
        upload_f32(device, values).await
    }

    async fn zero_template(device: &mut Device) -> Result<Self::Template> {
        upload_f32(device, vec![0.; Self::TOKENS * Self::TOKENS * Channels::SIZE]).await
    }

    async fn zeros(device: &mut Device, z: PairState<Self>) -> Result<(Self::Update, PairState<Self>)> {
        let z: tokens256::PairState = z.relabel();
        let update = launch(tokens256::zeros, (&mut *device, &z)).await?;
        Ok((update, z.relabel()))
    }

    async fn project_pairs(
        device: &mut Device,
        z: PairState<Self>,
        norm: &Norm<Self::PairNorm>,
        weight: &Weight<Self::PairWeight>,
    ) -> Result<(Self::Update, PairState<Self>)> {
        use crate::tokens256_msa128::{self as pairs, linear_128_to_128 as projection};
        let z: pairs::PairState = z.relabel();
        let normalized = launch(pairs::norm_pairs, (&mut *device, &z, &norm.weight, &norm.bias)).await?;
        let normalized: Weight<m![MsaPairRows256, MsaPairInputs256]> = normalized.relabel();
        let projected = launch(projection::forward, (&mut *device, &normalized, weight)).await?;
        Ok((projected.relabel(), z.relabel()))
    }

    async fn project_geometry(
        device: &mut Device,
        geometry: &Self::Geometry,
        weight: &Weight<m![PairChannels, FeatureInputs]>,
    ) -> Result<Self::Update> {
        use tokens256 as kernels;
        let features = launch(kernels::distance_bins, (&mut *device, geometry)).await?;
        let features = launch(kernels::frame_features, (&mut *device, geometry, &features)).await?;
        let features = launch(kernels::residue_features, (&mut *device, geometry, &features)).await?;
        let features: Weight<m![Pairs256, FeatureInputs]> = features.relabel();
        let projected = launch(kernels::project_features, (&mut *device, &features, weight)).await?;
        Ok(projected.relabel())
    }

    async fn add_projections(
        device: &mut Device,
        pairs: &Self::Update,
        geometry: &Self::Update,
    ) -> Result<PairState<Self>> {
        let sum = launch(tokens256::add_projections, (&mut *device, pairs, geometry)).await?;
        Ok(sum.relabel())
    }

    async fn copy_pairs(device: &mut Device, z: PairState<Self>) -> Result<(PairState<Self>, PairState<Self>)> {
        let z: tokens256::PairState = z.relabel();
        let copy = launch(tokens256::copy_pairs, (&mut *device, &z)).await?;
        Ok((copy.relabel(), z.relabel()))
    }

    async fn normalized_template(
        device: &mut Device,
        original: PairState<Self>,
        updated: PairState<Self>,
        norm: &Norm<m![Channels]>,
    ) -> Result<Self::Template> {
        use tokens256 as kernels;
        let (original, updated): (kernels::PairState, kernels::PairState) = (original.relabel(), updated.relabel());
        let sum = launch(kernels::add_pairs, (&mut *device, &original, &updated)).await?;
        let first = launch(kernels::first_channels, (&mut *device, &sum)).await?;
        Ok(launch(kernels::normalize, (&mut *device, &first, &norm.weight, &norm.bias)).await?)
    }

    async fn accumulate(
        device: &mut Device,
        sum: &Self::Template,
        value: &Self::Template,
        valid: &Scalar,
    ) -> Result<Self::Template> {
        Ok(launch(tokens256::accumulate, (&mut *device, sum, value, valid)).await?)
    }

    async fn output(
        device: &mut Device,
        sum: &Self::Template,
        count: &Scalar,
        weight: &Weight<m![PairChannels, Channels]>,
    ) -> Result<Self::Update> {
        use tokens256 as kernels;
        let mean = launch(kernels::mean_relu, (&mut *device, sum, count)).await?;
        let mean: Weight<m![Pairs256, Channels]> = mean.relabel();
        let output = launch(kernels::project_output, (&mut *device, &mean, weight)).await?;
        Ok(output.relabel())
    }

    async fn add_update(device: &mut Device, z: PairState<Self>, update: Self::Update) -> Result<PairState<Self>> {
        use crate::pairformer::residual_stream::pair256 as residual;
        let update: residual::Update = update.relabel();
        Ok(launch(residual::add, (&mut *device, &z, &update)).await?)
    }
}

/// 512 tokens: the streamed triangle multiplications ([`Streamed`]), and the MSA kernels of 512 tokens.
impl TemplateBucket for Tokens512 {
    type Triangles = Streamed;
    type Geometry = PairFeatures<tokens512::Pairs>;
    type Update = tokens512::PairUpdate;
    type Template = tokens512::TemplateState;
    type PairNorm = m![MsaPairChannels512];
    type PairWeight = m![MsaPairOutputs512, MsaPairInputs512];

    async fn upload_geometry(device: &mut Device, values: Vec<f32>) -> Result<Self::Geometry> {
        upload_f32(device, values).await
    }

    async fn zero_template(device: &mut Device) -> Result<Self::Template> {
        upload_f32(device, vec![0.; Self::TOKENS * Self::TOKENS * Channels::SIZE]).await
    }

    async fn zeros(device: &mut Device, z: PairState<Self>) -> Result<(Self::Update, PairState<Self>)> {
        let z: tokens512::PairState = z.relabel();
        let update = launch(tokens512::zeros, (&mut *device, &z)).await?;
        Ok((update, z.relabel()))
    }

    async fn project_pairs(
        device: &mut Device,
        z: PairState<Self>,
        norm: &Norm<Self::PairNorm>,
        weight: &Weight<Self::PairWeight>,
    ) -> Result<(Self::Update, PairState<Self>)> {
        use crate::tokens512_msa128::{self as pairs, linear_128_to_128 as projection};
        let z: pairs::PairState = z.relabel();
        let normalized = launch(pairs::norm_pairs, (&mut *device, &z, &norm.weight, &norm.bias)).await?;
        let normalized: Weight<m![MsaPairRows512, MsaPairInputs512]> = normalized.relabel();
        let projected = launch(projection::forward, (&mut *device, &normalized, weight)).await?;
        Ok((projected.relabel(), z.relabel()))
    }

    async fn project_geometry(
        device: &mut Device,
        geometry: &Self::Geometry,
        weight: &Weight<m![PairChannels, FeatureInputs]>,
    ) -> Result<Self::Update> {
        use tokens512 as kernels;
        let features = launch(kernels::distance_bins, (&mut *device, geometry)).await?;
        let features = launch(kernels::frame_features, (&mut *device, geometry, &features)).await?;
        let features = launch(kernels::residue_features, (&mut *device, geometry, &features)).await?;
        let features: Weight<m![Pairs512, FeatureInputs]> = features.relabel();
        let projected = launch(kernels::project_features, (&mut *device, &features, weight)).await?;
        Ok(projected.relabel())
    }

    async fn add_projections(
        device: &mut Device,
        pairs: &Self::Update,
        geometry: &Self::Update,
    ) -> Result<PairState<Self>> {
        let sum = launch(tokens512::add_projections, (&mut *device, pairs, geometry)).await?;
        Ok(sum.relabel())
    }

    async fn copy_pairs(device: &mut Device, z: PairState<Self>) -> Result<(PairState<Self>, PairState<Self>)> {
        let z: tokens512::PairState = z.relabel();
        let copy = launch(tokens512::copy_pairs, (&mut *device, &z)).await?;
        Ok((copy.relabel(), z.relabel()))
    }

    async fn normalized_template(
        device: &mut Device,
        original: PairState<Self>,
        updated: PairState<Self>,
        norm: &Norm<m![Channels]>,
    ) -> Result<Self::Template> {
        use tokens512 as kernels;
        let (original, updated): (kernels::PairState, kernels::PairState) = (original.relabel(), updated.relabel());
        let sum = launch(kernels::add_pairs, (&mut *device, &original, &updated)).await?;
        let first = launch(kernels::first_channels, (&mut *device, &sum)).await?;
        Ok(launch(kernels::normalize, (&mut *device, &first, &norm.weight, &norm.bias)).await?)
    }

    async fn accumulate(
        device: &mut Device,
        sum: &Self::Template,
        value: &Self::Template,
        valid: &Scalar,
    ) -> Result<Self::Template> {
        Ok(launch(tokens512::accumulate, (&mut *device, sum, value, valid)).await?)
    }

    async fn output(
        device: &mut Device,
        sum: &Self::Template,
        count: &Scalar,
        weight: &Weight<m![PairChannels, Channels]>,
    ) -> Result<Self::Update> {
        use tokens512 as kernels;
        let mean = launch(kernels::mean_relu, (&mut *device, sum, count)).await?;
        let mean: Weight<m![Pairs512, Channels]> = mean.relabel();
        let output = launch(kernels::project_output, (&mut *device, &mean, weight)).await?;
        Ok(output.relabel())
    }

    async fn add_update(device: &mut Device, z: PairState<Self>, update: Self::Update) -> Result<PairState<Self>> {
        use crate::pairformer::residual_stream::pair512 as residual;
        let update: residual::Update = update.relabel();
        Ok(launch(residual::add, (&mut *device, &z, &update)).await?)
    }
}
