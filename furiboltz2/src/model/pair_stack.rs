//! The streamed triangle multiplications of the MSA and template modules' 512-token pair stack ([`Streamed`]): the
//! trunk's 512-token fronts stage their weights in DM while these stream them (`streamed512`), and the two round
//! differently.
use crate::host::fixtures::Tensor;
use crate::host::pairformer::{Bucket, Masks, NamedWeights, Node, PairState, Tokens512, Triangles};
use crate::host::values::HbmValues;
use crate::model::msa::{upload_bf16, upload_f32};
use eyre::Result;
use furiosa_opt_std::prelude::*;

use crate::tokens512_msa128 as msa;
use crate::pairformer::triangle_multiplication::planar_contraction::{
    C as PlanarChannels, I as PlanarRows, J as PlanarColumns, K as PlanarEdges, contraction,
};
use crate::pairformer::triangle_multiplication::streamed512 as streamed;
use streamed::{C, F, I, J, K, T};

const TOKENS: usize = 512;

struct TriangleWeights {
    input_weight: HbmTensor<f32, m![1], m![F]>,
    input_bias: HbmTensor<f32, m![1], m![F]>,
    output_weight: HbmTensor<f32, m![1], m![F]>,
    output_bias: HbmTensor<f32, m![1], m![F]>,
    projections: HbmTensor<bf16, m![1], m![T, C, F]>,
    output_gate: HbmTensor<bf16, m![1], m![C, F]>,
    output: HbmTensor<bf16, m![1], m![C, F]>,
}

impl TriangleWeights {
    async fn load(device: &mut Device, source: &impl NamedWeights, name: &str) -> Result<Self> {
        let weight = |part: &str| -> Result<Vec<f32>> {
            let Tensor { values, .. } = source.weight(&format!("{name}.{part}"))?;
            Ok(values)
        };
        let mut projections = weight("p_in.weight")?;
        projections.extend(weight("g_in.weight")?);
        Ok(Self {
            input_weight: upload_f32(device, weight("norm_in.weight")?).await?,
            input_bias: upload_f32(device, weight("norm_in.bias")?).await?,
            output_weight: upload_f32(device, weight("norm_out.weight")?).await?,
            output_bias: upload_f32(device, weight("norm_out.bias")?).await?,
            projections: upload_bf16(device, projections).await?,
            output_gate: upload_bf16(device, weight("g_out.weight")?).await?,
            output: upload_bf16(device, weight("p_out.weight")?).await?,
        })
    }
}

struct Scratch {
    a: Option<HbmTensor<bf16, m![1], m![C, I, K]>>,
    b: Option<HbmTensor<bf16, m![1], m![C, I, K]>>,
    products: Option<HbmTensor<bf16, m![1], m![C, J / 128, I, J % 128]>>,
    update: Option<HbmTensor<bf16, m![1], m![I, J, C]>>,
    gate: HbmTensor<bf16, m![1], m![I, K, C]>,
}

impl Scratch {
    async fn new(device: &mut Device) -> Result<Self> {
        let zeros = || vec![0.; TOKENS * TOKENS * 128];
        Ok(Self {
            a: Some(upload_bf16(device, zeros()).await?),
            b: Some(upload_bf16(device, zeros()).await?),
            products: Some(upload_bf16(device, zeros()).await?),
            update: Some(upload_bf16(device, zeros()).await?),
            gate: upload_bf16(device, zeros()).await?,
        })
    }
}

pub struct StreamedWeights {
    outgoing: TriangleWeights,
    incoming: TriangleWeights,
}

pub struct StreamedMasks {
    pairs: Masks<Tokens512>,
    outgoing: HbmTensor<f32, m![1], m![I, K, 1 # 8]>,
    incoming: HbmTensor<f32, m![1], m![K, I, 1 # 8]>,
}

pub struct Streamed {
    scratch: Scratch,
}

impl Streamed {
    /// `z + tri_mul(z)` with the streamed kernels, the update added in FP32.
    async fn triangle(
        &mut self,
        device: &mut Device,
        weights: Which,
        layer: &StreamedWeights,
        z: PairState<Tokens512>,
        masks: &StreamedMasks,
    ) -> Result<PairState<Tokens512>> {
        let w = match weights {
            Which::Outgoing => &layer.outgoing,
            Which::Incoming => &layer.incoming,
        };
        let s = &mut self.scratch;
        let z: HbmTensor<f32, m![1], m![I, K, F]> = z.relabel();
        let mut a = s.a.take().expect("scratch a");
        let mut b = s.b.take().expect("scratch b");
        let arguments = (
            &w.input_weight,
            &w.input_bias,
            &w.projections,
            &w.output_gate,
        );
        match weights {
            Which::Incoming => {
                let mut incoming_a: HbmTensor<bf16, m![1], m![C, K, I]> = a.relabel();
                let mut incoming_b: HbmTensor<bf16, m![1], m![C, K, I]> = b.relabel();
                launch(
                    streamed::incoming_front,
                    (
                        &mut *device,
                        &z,
                        arguments.0,
                        arguments.1,
                        arguments.2,
                        arguments.3,
                        &masks.incoming,
                        &mut incoming_a,
                        &mut incoming_b,
                        &mut s.gate,
                    ),
                )
                .await?;
                a = incoming_a.relabel();
                b = incoming_b.relabel();
            }
            Which::Outgoing => {
                launch(
                    streamed::outgoing_front,
                    (
                        &mut *device,
                        &z,
                        arguments.0,
                        arguments.1,
                        arguments.2,
                        arguments.3,
                        &masks.outgoing,
                        &mut a,
                        &mut b,
                        &mut s.gate,
                    ),
                )
                .await?;
            }
        }
        let planar_a: HbmTensor<bf16, m![1], m![PlanarChannels, PlanarRows, PlanarEdges]> =
            a.relabel();
        let planar_b: HbmTensor<bf16, m![1], m![PlanarChannels, PlanarRows, PlanarEdges]> =
            b.relabel();
        let mut products: HbmTensor<
            bf16,
            m![1],
            m![
                PlanarChannels,
                PlanarColumns / 128,
                PlanarRows,
                PlanarColumns % 128
            ],
        > = s.products.take().expect("scratch products").relabel();
        launch(
            contraction,
            (&mut *device, &planar_a, &planar_b, &mut products),
        )
        .await?;
        let a = planar_a.relabel();
        let b = planar_b.relabel();
        let products: HbmTensor<bf16, m![1], m![C, J / 128, I, J % 128]> =
            products.relabel();
        let mut update = s.update.take().expect("scratch update");
        launch(
            streamed::epilogue,
            (
                &mut *device,
                &products,
                &s.gate,
                &w.output_weight,
                &w.output_bias,
                &w.output,
                &mut update,
            ),
        )
        .await?;
        let update: msa::PairUpdate = update.relabel();
        let z: msa::PairState = z.relabel();
        let output = launch(msa::add_to_pairs, (&mut *device, &z, &update)).await?;
        s.a = Some(a);
        s.b = Some(b);
        s.products = Some(products);
        s.update = Some(update.relabel());
        Ok(output.relabel())
    }
}

#[derive(Clone, Copy)]
enum Which {
    Outgoing,
    Incoming,
}

impl Triangles<Tokens512> for Streamed {
    type Weights = StreamedWeights;
    type Masks = StreamedMasks;

    async fn new(device: &mut Device) -> Result<Self> {
        Ok(Self {
            scratch: Scratch::new(device).await?,
        })
    }

    async fn load(device: &mut Device, source: &impl NamedWeights) -> Result<StreamedWeights> {
        Ok(StreamedWeights {
            outgoing: TriangleWeights::load(device, source, "tri_mul_out").await?,
            incoming: TriangleWeights::load(device, source, "tri_mul_in").await?,
        })
    }

    async fn masks(
        device: &mut Device,
        tokens: &[f32],
        pairs: &[f32],
        logical: usize,
    ) -> Result<StreamedMasks> {
        let mut outgoing = vec![0.; TOKENS * TOKENS * 8];
        let mut incoming = outgoing.clone();
        for i in 0..logical {
            for j in 0..logical {
                let both = pairs[i * logical + j];
                outgoing[(i * TOKENS + j) * 8..(i * TOKENS + j + 1) * 8].fill(both);
                incoming[(j * TOKENS + i) * 8..(j * TOKENS + i + 1) * 8].fill(both);
            }
        }
        Ok(StreamedMasks {
            pairs: Masks::upload(device, tokens, pairs, logical).await?,
            outgoing: upload_f32(device, outgoing).await?,
            incoming: upload_f32(device, incoming).await?,
        })
    }

    async fn layer(
        &mut self,
        device: &mut Device,
        weights: &StreamedWeights,
        parameters: &<Tokens512 as Bucket>::PairParameters,
        workspace: &mut <Tokens512 as Bucket>::Workspace,
        z: PairState<Tokens512>,
        masks: &StreamedMasks,
    ) -> Result<PairState<Tokens512>> {
        let z = self.triangle(device, Which::Outgoing, weights, z, masks).await?;
        let z = self.triangle(device, Which::Incoming, weights, z, masks).await?;
        let (_, z) =
            Tokens512::triangle_attention(device, parameters, z, &masks.pairs, Node::Starting).await?;
        let (_, z) =
            Tokens512::triangle_attention(device, parameters, z, &masks.pairs, Node::Ending).await?;
        Tokens512::pair_transition(device, workspace, z).await
    }
}
