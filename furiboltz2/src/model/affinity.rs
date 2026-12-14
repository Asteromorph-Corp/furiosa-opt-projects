//! Boltz-2's affinity module at 256 tokens on the device: two heads and their ensemble. Forward passes only launch
//! kernels.
use fb_k_affinity::head::{dense as l, pad as pool_to_head, pool as p};
use eyre::{Result, ensure};
use furiosa_opt_std::prelude::*;
use l::{K, O};
use crate::host::pairformer::NamedWeights;
use crate::host::values::HbmValues;
struct Linear {
    weight: l::Weight,
    /// The checkpoint's FP32 bias; uploaded only so the load record keeps the release's counts.
    bias: l::Bias,
    vamp_bias: l::Bias,
    floor: l::Bias,
}
impl Linear {
    fn packed_bytes(&self) -> usize {
        use crate::host::pairformer::parameter_bytes;
        parameter_bytes(&self.weight) + parameter_bytes(&self.bias) + parameter_bytes(&self.vamp_bias) + parameter_bytes(&self.floor)
    }
}
/// Load-once correctness adapter; forward performs no parameter upload or host neural arithmetic.
pub struct Heads512 {
    layers: Vec<Linear>,
}
pub struct HeadOutput {
    pub value: l::Output,
    pub binary_logits: l::Output,
}
impl Heads512 {
    pub async fn from_source_prefixed_on(
        device: &mut Device,
        weights: &impl NamedWeights,
        prefix: &str,
    ) -> Result<Self> {
        let names = [
            "affinity_out_mlp.0",
            "affinity_out_mlp.2",
            "to_affinity_pred_value.0",
            "to_affinity_pred_value.2",
            "to_affinity_pred_value.4",
            "to_affinity_pred_score.0",
            "to_affinity_pred_score.2",
            "to_affinity_pred_score.4",
            "to_affinity_logits_binary",
        ];
        let mut layers = Vec::new();
        for (index, name) in names.iter().enumerate() {
            let weight = weights.weight(&format!("{prefix}{name}.weight"))?;
            let raw_bias = weights.weight(&format!("{prefix}{name}.bias"))?;
            ensure!(
                weight.shape.len() == 2
                    && weight.shape[0] <= 512
                    && weight.shape[1] <= 512
                    && raw_bias.shape == [weight.shape[0]],
                "affinity linear dimensions"
            );
            let mut packed = vec![0.; 512 * 512];
            for row in 0..weight.shape[0] {
                packed[row * 512..row * 512 + weight.shape[1]].copy_from_slice(
                    &weight.values[row * weight.shape[1]..(row + 1) * weight.shape[1]],
                );
            }
            let mut bias = vec![0.; 512];
            bias[..raw_bias.values.len()].copy_from_slice(&raw_bias.values);
            let vamp_bias = bias
                .iter()
                .map(|value| bf16::from_f32(*value).to_f32())
                .collect::<Vec<_>>();
            let floor = vec![
                if [0, 1, 2, 3, 5, 6].contains(&index) {
                    0.
                } else {
                    -f32::MAX
                };
                512
            ];
            layers.push(Linear {
                weight: HostTensor::<f32, m![O, K]>::from_vec(packed)
                    .to_hbm(&mut device.pdma)
                    .await?,
                bias: HostTensor::<f32, m![O]>::from_vec(bias)
                    .to_hbm(&mut device.pdma)
                    .await?,
                vamp_bias: HostTensor::<f32, m![O]>::from_vec(vamp_bias)
                    .to_hbm(&mut device.pdma)
                    .await?,
                floor: HostTensor::<f32, m![O]>::from_vec(floor)
                    .to_hbm(&mut device.pdma)
                    .await?,
            });
        }
        Ok(Self { layers })
    }
    pub(crate) fn packed_bytes(&self) -> usize {
        self.layers.iter().map(Linear::packed_bytes).sum()
    }
    pub(crate) fn uploads(&self) -> usize {
        self.layers.len() * 4
    }
    async fn linear(
        &self,
        device: &mut Device,
        index: usize,
        input: &l::Input,
    ) -> Result<l::Input> {
        let layer = &self.layers[index];
        let output = launch(
            l::forward,
            (
                &mut *device,
                input,
                &layer.weight,
                &layer.vamp_bias,
                &layer.floor,
            ),
        )
        .await?;
        Ok(output.relabel())
    }
    pub async fn forward_pooled_on(
        &self,
        device: &mut Device,
        input: &l::Input,
    ) -> Result<HeadOutput> {
        let hidden = self.linear(device, 0, input).await?;
        let shared = self.linear(device, 1, &hidden).await?;
        let value = self.linear(device, 2, &shared).await?;
        let value = self.linear(device, 3, &value).await?;
        let value = self.linear(device, 4, &value).await?;
        let binary_logits = self.linear(device, 5, &shared).await?;
        let binary_logits = self.linear(device, 6, &binary_logits).await?;
        let binary_logits = self.linear(device, 7, &binary_logits).await?;
        let binary_logits = self.linear(device, 8, &binary_logits).await?;
        Ok(HeadOutput {
            value: value.relabel(),
            binary_logits: binary_logits.relabel(),
        })
    }
    pub async fn forward_on(
        &self,
        device: &mut Device,
        pair: &p::State,
        mask: &p::Mask,
    ) -> Result<HeadOutput> {
        let pooled = launch(p::forward, (&mut *device, pair, mask)).await?;
        let padded = launch(pool_to_head::forward, (&mut *device, &pooled)).await?;
        self.forward_pooled_on(device, &padded).await
    }
}

pub struct EnsembleFactors {
    model_coef: l::Bias,
    mw_term: l::Bias,
    bias: l::Bias,
}
pub struct EnsembleOutput {
    pub value: l::Output,
    pub probability: l::Output,
    pub probability1: l::Output,
    pub probability2: l::Output,
}
impl EnsembleFactors {
    /// MW correction applies only to the averaged predicted value.
    pub async fn new_on(
        device: &mut Device,
        molecular_weight: f64,
        enabled: bool,
    ) -> Result<Self> {
        ensure!(
            molecular_weight.is_finite() && molecular_weight >= 0.,
            "invalid affinity molecular weight"
        );
        let (model_coef, mw_term, bias) = if enabled {
            (
                1.035_259_4_f32,
                (-0.59992683 * molecular_weight.powf(0.3)) as f32,
                2.832_884_8_f32,
            )
        } else {
            (1., 0., 0.)
        };
        Ok(Self {
            model_coef: HostTensor::<f32, m![O]>::from_vec(vec![model_coef; 512])
                .to_hbm(&mut device.pdma)
                .await?,
            mw_term: HostTensor::<f32, m![O]>::from_vec(vec![mw_term; 512])
                .to_hbm(&mut device.pdma)
                .await?,
            bias: HostTensor::<f32, m![O]>::from_vec(vec![bias; 512])
                .to_hbm(&mut device.pdma)
                .await?,
        })
    }
    pub async fn forward_on(
        &self,
        device: &mut Device,
        head1: &HeadOutput,
        head2: &HeadOutput,
    ) -> Result<EnsembleOutput> {
        use fb_k_affinity::head::ensemble as e;
        let args = (
            &mut *device,
            &head1.value,
            &head1.binary_logits,
            &head2.value,
            &head2.binary_logits,
            &self.model_coef,
            &self.mw_term,
            &self.bias,
        );
        let (value, probability, probability1, probability2) = launch(e::forward, args).await?;
        Ok(EnsembleOutput {
            value,
            probability,
            probability1,
            probability2,
        })
    }
}

#[path = "affinity/preparation256.rs"]
pub mod preparation256;

#[path = "affinity/module256.rs"]
pub mod module256;

#[path = "affinity/cache256.rs"]
pub mod cache256;

#[path = "affinity/stage256.rs"]
pub mod stage256;
