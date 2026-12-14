//! Boltz-2's `ContactConditioning` (`boltz/model/modules/trunkv2.py`, under CPU autocast) for the trunk and the
//! confidence module, on the device. The host groups pairs into the rows of a table (UNSPECIFIED, UNSELECTED, then one
//! per distinct active (type, threshold)); the device computes each row and gathers it per pair.
use super::{
    pipeline::{NotYetOnDevice, StageId},
    runtime::{CacheStats, LoadContext, PackSpec, WeightSource},
    weights::{WeightArchive, WeightFormat},
};
use crate::host::values::bf16_values;
use crate::kernel::ops_trunk::contact as kernels;
use eyre::{Result, ensure};
use furiosa_opt_std::prelude::*;
use kernels::encoder::{K as EncoderInputs, O as EncoderOutputs, R as EncoderRows};
use kernels::features::{K as FeatureWidth, R as FeatureRows};
use kernels::rand::{K as FourierInputs, O as FourierOutputs, R as FourierRows};
use kernels::table::{C as Channels, R as TableRows};
use std::{collections::HashMap, path::Path};

pub use kernels::table::Table;

use fb_prim::nn::Chip;

const CUTOFF_MIN: f32 = 4.0;
const CUTOFF_MAX: f32 = 20.0;
const FOURIER: usize = 128;
const ENCODER_INPUTS: usize = 132;
const TENSORS: [&str; 6] = [
    "fourier_embedding.proj.weight",
    "fourier_embedding.proj.bias",
    "encoder.weight",
    "encoder.bias",
    "encoding_unspecified",
    "encoding_unselected",
];

#[derive(Clone)]
pub struct Contacts {
    n: usize,
    rows: Vec<u8>,
    active: Vec<(usize, f32)>,
}

impl Contacts {
    /// The table rows of the `n`×`n` one-hot `conditioning` and its `threshold`s, or `None` when every pair is
    /// UNSPECIFIED. More than 126 distinct active rows is reported for `stage` as not on the device.
    pub fn from_features(n: usize, conditioning: &[f32], threshold: &[f32], stage: StageId) -> Result<Option<Self>> {
        ensure!(conditioning.len() == n * n * 5 && threshold.len() == n * n, "contact feature shape");
        if conditioning.chunks_exact(5).all(|x| x == [1., 0., 0., 0., 0.]) {
            return Ok(None);
        }
        let mut rows = Vec::with_capacity(n * n);
        let mut active = vec![];
        let mut seen = HashMap::new();
        for (c, t) in conditioning.chunks_exact(5).zip(threshold) {
            let kind = c.iter().position(|x| *x == 1.);
            ensure!(kind.is_some() && c.iter().filter(|x| **x == 0.).count() == 4, "contact conditioning must be one-hot");
            let kind = kind.unwrap_or_default();
            if kind < 2 {
                rows.push(kind as u8);
                continue;
            }
            let t = (t - CUTOFF_MIN) / (CUTOFF_MAX - CUTOFF_MIN);
            ensure!(t.is_finite(), "nonfinite contact threshold");
            let row = *seen.entry((kind, t.to_bits())).or_insert_with(|| {
                active.push((kind - 2, t));
                active.len() + 1
            });
            if row >= TableRows::SIZE {
                return Err(NotYetOnDevice::new(stage, "more than 126 distinct (contact type, threshold) rows").into());
            }
            rows.push(row as u8);
        }
        Ok(Some(Self { n, rows, active }))
    }

    pub fn offsets(&self, cap: usize) -> Vec<i32> {
        let mut out = vec![0; cap * cap];
        for i in 0..self.n {
            for j in 0..self.n {
                out[i * cap + j] = i32::from(self.rows[i * self.n + j]) * (Channels::SIZE * 4) as i32;
            }
        }
        out
    }

    pub async fn table(&self, d: &mut Device, w: &Weights) -> Result<Table> {
        let mut thresholds = vec![0.; FourierRows::SIZE * FourierInputs::SIZE];
        let mut mask = vec![0.; FeatureRows::SIZE * FeatureWidth::SIZE];
        let mut head = mask.clone();
        for (row, &(kind, t)) in self.active.iter().enumerate() {
            let row = row + 2;
            thresholds[row * FourierInputs::SIZE] = t;
            mask[row * FeatureWidth::SIZE..][..FOURIER].fill(1.);
            let h = &mut head[row * FeatureWidth::SIZE + FOURIER..][..5];
            h[kind] = 1.;
            h[3] = t;
            h[4] = 1.;
        }
        let thresholds = HostTensor::<f32, m![FourierRows, FourierInputs]>::from_vec(thresholds).to_hbm(&mut d.pdma).await?;
        let mask = HostTensor::<f32, m![FeatureRows, FeatureWidth]>::from_vec(mask).to_hbm(&mut d.pdma).await?;
        let head = HostTensor::<f32, m![FeatureRows, FeatureWidth]>::from_vec(head).to_hbm(&mut d.pdma).await?;
        let projected = launch(kernels::rand::forward, (&mut *d, &thresholds, &w.fourier, &w.fourier_bias)).await?;
        // SAFETY: the projection's rows are the feature kernel's rows: the same contiguous FP32 [128, 160].
        let projected = unsafe { projected.reshape::<Chip, m![FeatureRows, FeatureWidth]>() };
        let features = launch(kernels::features::forward, (&mut *d, &projected, &mask, &head)).await?;
        // SAFETY: the same contiguous [128, 160] rows under the encoder's axis names.
        let features = unsafe { features.reshape::<Chip, m![EncoderRows, EncoderInputs]>() };
        let encoded = launch(kernels::encoder::forward, (&mut *d, &features, &w.encoder)).await?;
        // SAFETY: the same contiguous [128, 128] rows under the table's axis names.
        let encoded = unsafe { encoded.reshape::<Chip, m![TableRows, Channels]>() };
        Ok(launch(kernels::table::forward, (&mut *d, &encoded, &w.fixed_rows)).await?)
    }
}

pub struct Weights {
    /// The Fourier projection, one weight per feature in input column 0, rounded to BF16.
    fourier: HbmTensor<bf16, Chip, m![FourierOutputs, FourierInputs]>,
    /// The Fourier projection's bias, rounded to BF16 and kept in FP32.
    fourier_bias: HbmTensor<f32, Chip, m![FourierOutputs]>,
    encoder: HbmTensor<bf16, Chip, m![EncoderOutputs, EncoderInputs]>,
    fixed_rows: Table,
}

/// The parameter cache slot of one module's weights: `prefix` is "" for the trunk, "confidence_module." otherwise.
pub fn slot(prefix: &str) -> String {
    format!("{prefix}contact_conditioning")
}

pub async fn initialize(ctx: &mut LoadContext, region: &str, prefix: &'static str) -> Result<()> {
    let spec = PackSpec {
        region: region.into(),
        packing: "contact-conditioning:fourier-bf16-rounded-bias;encoder-bias-folded-bf16;fixed-rows-f32".into(),
        sources: TENSORS
            .iter()
            .map(|n| WeightSource::new(format!("{prefix}contact_conditioning.{n}"), WeightFormat::Native))
            .collect(),
    };
    ctx.stage_group(&slot(prefix), spec, move |d, a| Box::pin(pack(d, a, prefix))).await
}

pub(crate) async fn pack(d: &mut Device, a: &WeightArchive, prefix: &str) -> Result<(Weights, CacheStats)> {
    let read = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
        let name = format!("{prefix}contact_conditioning.{name}");
        ensure!(a.shape(&name)? == shape, "contact conditioning architecture: {name}");
        a.f32(&name, shape)
    };
    let projection = read(TENSORS[0], &[FOURIER, 1])?;
    let projection_bias = read(TENSORS[1], &[FOURIER])?;
    let encoder_weight = read(TENSORS[2], &[Channels::SIZE, ENCODER_INPUTS])?;
    let encoder_bias = read(TENSORS[3], &[Channels::SIZE])?;
    let mut fourier = vec![0.; FourierOutputs::SIZE * FourierInputs::SIZE];
    let mut fourier_bias = vec![0.; FourierOutputs::SIZE];
    for o in 0..FOURIER {
        fourier[o * FourierInputs::SIZE] = projection[o];
        fourier_bias[o] = bf16::from_f32(projection_bias[o]).to_f32();
    }
    // Upstream's encoder input order is [one-hot 3, threshold, Fourier 128]; the device rows are
    // [Fourier, one-hot, threshold, 1, 0…], the 1 picking up the bias.
    let mut encoder = vec![0.; EncoderOutputs::SIZE * EncoderInputs::SIZE];
    for o in 0..EncoderOutputs::SIZE {
        let (source, row) = (&encoder_weight[o * ENCODER_INPUTS..][..ENCODER_INPUTS], &mut encoder[o * EncoderInputs::SIZE..][..EncoderInputs::SIZE]);
        row[..FOURIER].copy_from_slice(&source[4..]);
        row[FOURIER..FOURIER + 4].copy_from_slice(&source[..4]);
        row[FOURIER + 4] = encoder_bias[o];
    }
    let mut fixed_rows = vec![0.; TableRows::SIZE * Channels::SIZE];
    fixed_rows[..Channels::SIZE].copy_from_slice(&read(TENSORS[4], &[Channels::SIZE])?);
    fixed_rows[Channels::SIZE..2 * Channels::SIZE].copy_from_slice(&read(TENSORS[5], &[Channels::SIZE])?);
    let weights = Weights {
        fourier: HostTensor::<bf16, m![FourierOutputs, FourierInputs]>::from_vec(bf16_values(fourier)).to_hbm(&mut d.pdma).await?,
        fourier_bias: HostTensor::<f32, m![FourierOutputs]>::from_vec(fourier_bias).to_hbm(&mut d.pdma).await?,
        encoder: HostTensor::<bf16, m![EncoderOutputs, EncoderInputs]>::from_vec(bf16_values(encoder)).to_hbm(&mut d.pdma).await?,
        fixed_rows: HostTensor::<f32, m![TableRows, Channels]>::from_vec(fixed_rows).to_hbm(&mut d.pdma).await?,
    };
    let packed_bytes = (FourierOutputs::SIZE * FourierInputs::SIZE + EncoderOutputs::SIZE * EncoderInputs::SIZE) * 2
        + (FourierOutputs::SIZE + TableRows::SIZE * Channels::SIZE) * 4;
    Ok((weights, CacheStats { uploads: 4, packed_bytes }))
}

/// With `FURIBOLTZ_CONTACT_DUMP=<dir>`, writes the module's logical `n`×`n`×128 output as raw little-endian FP32
/// `<dir>/<name>.n<n>.f32`, for comparison with upstream.
pub fn dump(name: &str, n: usize, cap: usize, pairs: &[f32]) -> Result<()> {
    let Some(dir) = std::env::var_os("FURIBOLTZ_CONTACT_DUMP") else {
        return Ok(());
    };
    let mut out = Vec::with_capacity(n * n * Channels::SIZE * 4);
    for i in 0..n {
        for x in &pairs[i * cap * Channels::SIZE..][..n * Channels::SIZE] {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    std::fs::create_dir_all(&dir)?;
    std::fs::write(Path::new(&dir).join(format!("{name}.n{n}.f32")), out)?;
    Ok(())
}

pub fn dumping() -> bool {
    std::env::var_os("FURIBOLTZ_CONTACT_DUMP").is_some()
}
