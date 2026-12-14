//! Generic HBM parameter containers and scratch buffers shared across the Pairformer token buckets.
use super::{
    NamedWeights, load_bf16, load_f32, pack_single_out_proj, pack_single_q_bias, pack_single_qkvg,
    pack_triangle_attention_output, pack_triangle_attention_projections, parameter_bytes,
    upload_bf16, upload_bf16_raw, upload_f32, zeros_bf16, zeros_f32,
};
use eyre::Result;
use fb_prim::nn::attention_pair_bias::{
    Channels, Concatenated, Outputs, PairChannels, PairHeads, Projected,
};
use furiosa_opt_std::prelude::*;
use std::sync::Arc;

/// Packed HBM weights for the single-track `AttentionPairBias` sublayer, shared across all buckets.
pub(crate) struct SingleAttentionWeights {
    pub(super) single_norm_weight: HbmTensor<f32, m![1], m![Channels]>,
    pub(super) single_norm_bias: HbmTensor<f32, m![1], m![Channels]>,
    pub(super) pair_norm_weight: HbmTensor<f32, m![1], m![PairChannels]>,
    pub(super) pair_norm_bias: HbmTensor<f32, m![1], m![PairChannels]>,
    pub(super) proj_qkvg: HbmTensor<bf16, m![1], m![Projected, Channels]>,
    pub(super) proj_q_bias: HbmTensor<f32, m![1], m![Projected]>,
    pub(super) proj_pair_bias: HbmTensor<bf16, m![1], m![PairHeads, PairChannels]>,
    pub(super) proj_out: HbmTensor<bf16, m![1], m![Outputs, Concatenated]>,
}

impl SingleAttentionWeights {
    pub(super) async fn new(device: &mut Device, source: &impl NamedWeights) -> Result<Self> {
        let single_norm_weight = load_f32(device, source, "pre_norm_s", "weight").await?;
        let single_norm_bias = load_f32(device, source, "pre_norm_s", "bias").await?;
        let pair_norm_weight = load_f32(device, source, "attention.proj_z.0", "weight").await?;
        let pair_norm_bias = load_f32(device, source, "attention.proj_z.0", "bias").await?;
        let proj_qkvg = upload_bf16_raw(device, pack_single_qkvg(source)?).await?;
        let proj_q_bias = upload_f32(device, pack_single_q_bias(source)?).await?;
        let proj_pair_bias = load_bf16(device, source, "attention.proj_z.1", "weight").await?;
        let proj_out = upload_bf16_raw(device, pack_single_out_proj(source)?).await?;
        Ok(Self {
            single_norm_weight,
            single_norm_bias,
            pair_norm_weight,
            pair_norm_bias,
            proj_qkvg,
            proj_q_bias,
            proj_pair_bias,
            proj_out,
        })
    }

    pub(super) fn packed_bytes(&self) -> usize {
        parameter_bytes(&self.single_norm_weight)
            + parameter_bytes(&self.single_norm_bias)
            + parameter_bytes(&self.pair_norm_weight)
            + parameter_bytes(&self.pair_norm_bias)
            + parameter_bytes(&self.proj_qkvg)
            + parameter_bytes(&self.proj_q_bias)
            + parameter_bytes(&self.proj_pair_bias)
            + parameter_bytes(&self.proj_out)
    }
}

/// Packed HBM weights for the single-track `Transition` sublayer (`transition_s`).
pub(crate) struct SingleTransitionWeights<C: AxisName, H: AxisName> {
    pub(super) norm_weight: HbmTensor<f32, m![1], m![C]>,
    pub(super) norm_bias: HbmTensor<f32, m![1], m![C]>,
    pub(super) fc1: HbmTensor<bf16, m![1], m![H, C]>,
    pub(super) fc2: HbmTensor<bf16, m![1], m![H, C]>,
    pub(super) fc3: HbmTensor<bf16, m![1], m![C, H]>,
}

impl<C: AxisName, H: AxisName> SingleTransitionWeights<C, H> {
    pub(super) async fn new(device: &mut Device, source: &impl NamedWeights) -> Result<Self> {
        let norm_weight = load_f32(device, source, "transition_s", "norm.weight").await?;
        let norm_bias = load_f32(device, source, "transition_s", "norm.bias").await?;
        let fc1 = load_bf16(device, source, "transition_s", "fc1.weight").await?;
        let fc2 = load_bf16(device, source, "transition_s", "fc2.weight").await?;
        let fc3 = load_bf16(device, source, "transition_s", "fc3.weight").await?;
        Ok(Self {
            norm_weight,
            norm_bias,
            fc1,
            fc2,
            fc3,
        })
    }

    pub(super) fn packed_bytes(&self) -> usize {
        parameter_bytes(&self.norm_weight)
            + parameter_bytes(&self.norm_bias)
            + parameter_bytes(&self.fc1)
            + parameter_bytes(&self.fc2)
            + parameter_bytes(&self.fc3)
    }
}

/// Packed HBM weights for the pair-track `Transition` sublayer (`transition_z`).
pub(crate) struct PairTransitionWeights<P: AxisName, C: AxisName, H: AxisName> {
    pub(super) norm: HbmTensor<f32, m![1], m![P, C]>,
    pub(super) fc1: HbmTensor<bf16, m![1], m![H, C]>,
    pub(super) fc2: HbmTensor<bf16, m![1], m![H, C]>,
    pub(super) fc3: HbmTensor<bf16, m![1], m![C, H]>,
}

impl<P: AxisName, C: AxisName, H: AxisName> PairTransitionWeights<P, C, H> {
    pub(super) async fn new(device: &mut Device, source: &impl NamedWeights) -> Result<Self> {
        let mut norm = source.weight("transition_z.norm.weight")?.values;
        norm.extend(source.weight("transition_z.norm.bias")?.values);
        let norm = upload_f32(device, norm).await?;
        let fc1 = load_bf16(device, source, "transition_z", "fc1.weight").await?;
        let fc2 = load_bf16(device, source, "transition_z", "fc2.weight").await?;
        let fc3 = load_bf16(device, source, "transition_z", "fc3.weight").await?;
        Ok(Self { norm, fc1, fc2, fc3 })
    }

    pub(super) fn packed_bytes(&self) -> usize {
        parameter_bytes(&self.norm)
            + parameter_bytes(&self.fc1)
            + parameter_bytes(&self.fc2)
            + parameter_bytes(&self.fc3)
    }
}

/// Packed HBM weights for single-launch triangle multiplication kernels (`Tokens128` and `Tokens256`).
pub(crate) struct SingleLaunchTriangleParams<F: AxisName, T: AxisName, C: AxisName> {
    pub(super) norm_in_weight: HbmTensor<f32, m![1], m![F]>,
    pub(super) norm_in_bias: HbmTensor<f32, m![1], m![F]>,
    pub(super) norm_out_weight: HbmTensor<f32, m![1], m![F]>,
    pub(super) norm_out_bias: HbmTensor<f32, m![1], m![F]>,
    pub(super) front: HbmTensor<bf16, m![1], m![T, C, F]>,
    pub(super) gate_out: HbmTensor<bf16, m![1], m![C, F]>,
    pub(super) proj_out: HbmTensor<bf16, m![1], m![C, F]>,
}

impl<F: AxisName, T: AxisName, C: AxisName> SingleLaunchTriangleParams<F, T, C> {
    pub(super) async fn new(
        device: &mut Device,
        source: &impl NamedWeights,
        name: &str,
    ) -> Result<Self> {
        let norm_in_weight = load_f32(device, source, name, "norm_in.weight").await?;
        let norm_in_bias = load_f32(device, source, name, "norm_in.bias").await?;
        let norm_out_weight = load_f32(device, source, name, "norm_out.weight").await?;
        let norm_out_bias = load_f32(device, source, name, "norm_out.bias").await?;
        let mut packed = source.weight(&format!("{name}.p_in.weight"))?.values;
        packed.extend(source.weight(&format!("{name}.g_in.weight"))?.values);
        let front = upload_bf16(device, packed).await?;
        let gate_out = load_bf16(device, source, name, "g_out.weight").await?;
        let proj_out = load_bf16(device, source, name, "p_out.weight").await?;
        Ok(Self {
            norm_in_weight,
            norm_in_bias,
            norm_out_weight,
            norm_out_bias,
            front,
            gate_out,
            proj_out,
        })
    }

    pub(super) fn packed_bytes(&self) -> usize {
        parameter_bytes(&self.norm_in_weight)
            + parameter_bytes(&self.norm_in_bias)
            + parameter_bytes(&self.norm_out_weight)
            + parameter_bytes(&self.norm_out_bias)
            + parameter_bytes(&self.front)
            + parameter_bytes(&self.gate_out)
            + parameter_bytes(&self.proj_out)
    }
}

/// Reusable HBM scratch buffers bound to a [`SingleLaunchTriangleParams`] instance.
pub(super) struct SingleLaunchTriangleScratch<
    I: AxisName,
    J: AxisName,
    K: AxisName,
    C: AxisName,
    F: AxisName,
    T: AxisName,
> {
    pub(super) parameters: Arc<SingleLaunchTriangleParams<F, T, C>>,
    pub(super) a: Option<HbmTensor<bf16, m![1], m![C, I, K]>>,
    pub(super) b: Option<HbmTensor<bf16, m![1], m![C, I, K]>>,
    pub(super) output: Option<HbmTensor<f32, m![1], m![I, J, C]>>,
    pub(super) gate: HbmTensor<bf16, m![1], m![I, K, C]>,
}

impl<
    I: AxisName,
    J: AxisName,
    K: AxisName,
    C: AxisName,
    F: AxisName,
    T: AxisName,
> SingleLaunchTriangleScratch<I, J, K, C, F, T>
{
    pub(super) fn bind_parameters(&mut self, parameters: Arc<SingleLaunchTriangleParams<F, T, C>>) {
        self.parameters = parameters;
    }

    pub(super) async fn from_parameters_on(
        device: &mut Device,
        parameters: Arc<SingleLaunchTriangleParams<F, T, C>>,
    ) -> Result<Self> {
        let a = Some(zeros_bf16(device).await?);
        let b = Some(zeros_bf16(device).await?);
        let gate = zeros_bf16(device).await?;
        let output = Some(zeros_f32(device).await?);
        Ok(Self {
            parameters,
            a,
            b,
            gate,
            output,
        })
    }

    /// Return a completed consumer's input to this producer's reusable output slot.
    pub(super) fn recycle<S: M>(&mut self, z: HbmTensor<f32, m![1], S>) {
        assert!(self.output.is_none(), "triangle output recycled twice");
        self.output = Some(unsafe { z.reshape() });
    }
}

/// Packed HBM weights for wave-tiled triangle attention kernels (`Tokens256` and `Tokens512`).
pub(crate) struct WaveTriangleAttentionWeights<
    C: AxisName,
    H: AxisName,
    P4: AxisName,
    D: AxisName,
    BiasMap: M,
    O: AxisName,
> {
    pub(super) norm_weight: HbmTensor<f32, m![1], m![C]>,
    pub(super) norm_bias: HbmTensor<f32, m![1], m![C]>,
    pub(super) proj_qkgv: HbmTensor<bf16, m![1], m![H, P4, D, C]>,
    pub(super) proj_bias: HbmTensor<bf16, m![1], BiasMap>,
    pub(super) proj_out: HbmTensor<bf16, m![1], m![H, O, D]>,
}

impl<
    C: AxisName,
    H: AxisName,
    P4: AxisName,
    D: AxisName,
    BiasMap: M,
    O: AxisName,
> WaveTriangleAttentionWeights<C, H, P4, D, BiasMap, O>
{
    pub(super) async fn new_with_bias_pad(
        device: &mut Device,
        source: &impl NamedWeights,
        end: bool,
        pad_bias: impl FnOnce(&[f32]) -> Vec<f32>,
    ) -> Result<Self> {
        let prefix = if end {
            "tri_att_end"
        } else {
            "tri_att_start"
        };
        let weight = |name: &str| -> Result<Vec<f32>> {
            Ok(source.weight(&format!("{prefix}.{name}"))?.values)
        };
        let (q, k, g, o) = (
            weight("mha.linear_q.weight")?,
            weight("mha.linear_k.weight")?,
            weight("mha.linear_g.weight")?,
            weight("mha.linear_o.weight")?,
        );
        let v = weight("mha.linear_v.weight")?;
        let qkgv = pack_triangle_attention_projections(&[&q, &k, &g, &v]);
        let output = pack_triangle_attention_output(&o);
        let norm_weight = load_f32(device, source, prefix, "layer_norm.weight").await?;
        let norm_bias = load_f32(device, source, prefix, "layer_norm.bias").await?;
        let proj_qkgv = upload_bf16(device, qkgv).await?;
        let original_bias = weight("linear.weight")?;
        let proj_bias = upload_bf16(device, pad_bias(&original_bias)).await?;
        let proj_out = upload_bf16(device, output).await?;
        Ok(Self {
            norm_weight,
            norm_bias,
            proj_qkgv,
            proj_bias,
            proj_out,
        })
    }

    pub(super) fn packed_bytes(&self) -> usize {
        parameter_bytes(&self.norm_weight)
            + parameter_bytes(&self.norm_bias)
            + parameter_bytes(&self.proj_qkgv)
            + parameter_bytes(&self.proj_bias)
            + parameter_bytes(&self.proj_out)
    }

    /// The arguments of a triangle attention launch over the pair rows `rows`: the device, the rows, the mask
    /// and this layer's packed weights, borrowed in the order the kernels take them.
    #[allow(clippy::type_complexity)]
    pub(super) fn arguments<'a, Rows, Mask>(
        &'a self,
        device: &'a mut Device,
        rows: &'a Rows,
        mask: &'a Mask,
    ) -> (
        &'a mut Device,
        &'a Rows,
        &'a Mask,
        &'a HbmTensor<f32, m![1], m![C]>,
        &'a HbmTensor<f32, m![1], m![C]>,
        &'a HbmTensor<bf16, m![1], m![H, P4, D, C]>,
        &'a HbmTensor<bf16, m![1], BiasMap>,
        &'a HbmTensor<bf16, m![1], m![H, O, D]>,
    ) {
        (
            device,
            rows,
            mask,
            &self.norm_weight,
            &self.norm_bias,
            &self.proj_qkgv,
            &self.proj_bias,
            &self.proj_out,
        )
    }
}
