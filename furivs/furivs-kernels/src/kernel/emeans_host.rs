//! Host-side e-means training driver shared across all compiled shapes.
//! Host work is routing/control; floating-point vector aggregation, EMA and
//! division are performed by the `update` device entry.
use super::{
    B, C, CentersMap, Chip, CountsMap, EncodingMap, IdsMap, KeysMap, Offsets, PatternMap, R,
    Rates, ReviveIdxMap, ReviveSignMap, Routes, StateMap, T, TrainingShape, U, W, Z,
    augment_training, encode, route_into,
};
use crate::host::huge_buf;
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;
use std::time::Instant;

pub(super) async fn upload<D: MaterializableScalar, E: M>(
    dev: &mut Device,
    slot: &mut Option<HbmTensor<D, Chip, E>>,
    bytes: Vec<u8>,
) -> eyre::Result<Vec<u8>> {
    let host = HostTensor::<D, E>::from_buf(bytes);
    if let Some(dst) = slot.as_mut() {
        host.to_hbm(&mut dev.pdma).output(dst).await?;
    } else {
        *slot = Some(host.to_hbm(&mut dev.pdma).await?);
    }
    Ok(host.into_inner().into_buf())
}

/// Transfer only the prefix read by this update; the static device shape retains
/// capacity for the worst-case routing. Bytes beyond the live tile count are never read.
async fn upload_prefix<D: MaterializableScalar, E: M>(
    dev: &mut Device,
    slot: &mut Option<HbmTensor<D, Chip, E>>,
    bytes: &[u8],
) -> eyre::Result<()> {
    let mut buffer = match slot.take() {
        Some(tensor) => tensor.into_buffer(),
        None => HbmBuffer::alloc(dev, D::size_in_bytes_from_length(E::SIZE))?,
    };
    dev.pdma.to_hbm([(bytes, buffer.slice_mut(.., ..bytes.len())?)]).await?;
    *slot = Some(HbmTensor::try_from(buffer)?);
    Ok(())
}

/// SDK 0.10 combines the four independent prefix copies into one runtime write.
#[allow(clippy::too_many_arguments)]
pub(super) async fn upload_routes(
    dev: &mut Device,
    routes: &mut Option<Routes>, offsets: &mut Option<Offsets>,
    gammas: &mut Option<Rates>, alphas: &mut Option<Rates>,
    rows: &[u8], indices: &[u8], gamma: &[u8], alpha: &[u8],
) -> eyre::Result<()> {
    fn buffer<D: MaterializableScalar, E: M>(dev: &Device, slot: &mut Option<HbmTensor<D, Chip, E>>) -> eyre::Result<HbmBuffer> {
        Ok(match slot.take() {
            Some(tensor) => tensor.into_buffer(),
            None => HbmBuffer::alloc(dev, D::size_in_bytes_from_length(E::SIZE))?,
        })
    }
    let mut r = buffer(dev, routes)?;
    let mut i = buffer(dev, offsets)?;
    let mut g = buffer(dev, gammas)?;
    let mut a = buffer(dev, alphas)?;
    dev.pdma.to_hbm([
        (rows, r.slice_mut(.., ..rows.len())?),
        (indices, i.slice_mut(.., ..indices.len())?),
        (gamma, g.slice_mut(.., ..gamma.len())?),
        (alpha, a.slice_mut(.., ..alpha.len())?),
    ]).await?;
    *routes = Some(HbmTensor::try_from(r)?);
    *offsets = Some(HbmTensor::try_from(i)?);
    *gammas = Some(HbmTensor::try_from(g)?);
    *alphas = Some(HbmTensor::try_from(a)?);
    Ok(())
}

pub(super) async fn read<E: M>(
    dev: &mut Device,
    tensor: &HbmTensor<f32, Chip, E>,
    bytes: Vec<u8>,
) -> eyre::Result<Vec<u8>> {
    let mut host = HostTensor::<f32, E>::from_buf(bytes);
    tensor.to_host::<E>(&mut dev.pdma).output(&mut host).await?;
    Ok(host.into_inner().into_buf())
}

fn unpack<N: AxisName, S: AxisName>(bytes: &[u8], dim: usize) -> Vec<f32> {
    let values: &[f32] = bytemuck::cast_slice(bytes);
    let mut c = vec![0.; N::SIZE * dim];
    c.par_chunks_mut(dim)
        .enumerate()
        .for_each(|(j, row)| row.copy_from_slice(&values[j * S::SIZE..j * S::SIZE + dim]));
    c
}

pub(super) fn normalize(c: &mut [f32], dim: usize, spherical: bool) {
    if spherical {
        c.par_chunks_mut(dim).for_each(|row| {
            let norm = row
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt()
                .max(f32::MIN_POSITIVE);
            row.iter_mut().for_each(|x| *x /= norm);
        });
    }
}

/// Main e-means trainer. Integer grouping, BF16 input preparation, spherical direction
/// normalization and the infrequent donor decisions remain host work. FP32 sums/counts,
/// EMA state, last-epoch sums and centroid division are computed on the NPU.
pub(super) async fn train<Tr: TrainingShape>(
    dev: &mut Device,
    metric: furivs_core::metric::Metric,
    data: &[f32],
    dim: usize,
    mut c: Vec<f32>,
    params: &crate::ivf::Params,
    rng: &mut rand::rngs::SmallRng,
) -> eyre::Result<Vec<f32>> {
    use furivs_core::emeans::{cosine_step, schedule};
    use rand::{Rng, seq::SliceRandom};
    eyre::ensure!(
        dim > 0 && data.len() % dim == 0 && c.len() == Tr::N::SIZE * dim,
        "invalid training dimension or slice length"
    );
    let n = data.len() / dim;
    eyre::ensure!(
        n > 0 && params.emeans_epochs > 0,
        "e-means requires a nonempty sample and positive epochs"
    );
    eyre::ensure!(
        dim <= Tr::S::SIZE - Z::SIZE && dim + 4 <= Tr::K::SIZE,
        "training dimension exceeds compiled shape"
    );
    let (batch, peak) = schedule(n, Tr::N::SIZE, params.emeans_epochs, params.emeans_batch);
    let steps = n
        .div_ceil(batch)
        .checked_mul(params.emeans_epochs)
        .ok_or_else(|| eyre::eyre!("too many e-means updates"))?;
    let spherical = metric == furivs_core::metric::Metric::InnerProduct;
    normalize(&mut c, dim, spherical);
    let mut initial = huge_buf(C::SIZE * Tr::S::SIZE * 4);
    let init: &mut [f32] = bytemuck::cast_slice_mut(&mut initial);
    for j in 0..Tr::N::SIZE {
        for d in 0..dim {
            init[j * Tr::S::SIZE + d] = c[j * dim + d] * 1e-10;
        }
        init[j * Tr::S::SIZE + Tr::S::SIZE - 8..(j + 1) * Tr::S::SIZE].fill(1e-10);
    }
    let mut state = HostTensor::<f32, StateMap<Tr::S>>::from_buf(initial)
        .to_hbm(&mut dev.pdma)
        .await?;
    let mut last = HostTensor::<f32, StateMap<Tr::S>>::from_buf(huge_buf(C::SIZE * Tr::S::SIZE * 4))
        .to_hbm(&mut dev.pdma)
        .await?;
    let ids = HostTensor::<i32, IdsMap<Tr::N>>::from_vec(0..Tr::N::SIZE as i32)
        .to_hbm(&mut dev.pdma)
        .await?;
    let ones = HostTensor::<f32, m![U, Z]>::from_vec(vec![1.; U::SIZE * Z::SIZE])
        .to_hbm(&mut dev.pdma)
        .await?;
    let mut valid = HbmScalar::<i32>::from_host(0, &mut dev.pdma).await?;
    let mut tiles = HbmScalar::<i32>::from_host(0, &mut dev.pdma).await?;
    let mut record = HbmScalar::<bool>::from_host(false, &mut dev.pdma).await?;
    let (mut qs, mut cs, mut raw, mut routes, mut offsets, mut gammas, mut alphas) =
        (None, None, None, None, None, None, None);
    let mut qb = huge_buf(B::SIZE * Tr::K::SIZE * 2);
    let mut cb = huge_buf(Tr::N::SIZE * Tr::K::SIZE * 2);
    let mut rb = huge_buf(R::SIZE * Tr::S::SIZE * 4);
    let mut ri = huge_buf(T::SIZE * U::SIZE * W::SIZE * 4);
    let mut ci = huge_buf(T::SIZE * U::SIZE * 4);
    let mut gb = huge_buf(T::SIZE * U::SIZE * Z::SIZE * 4);
    let mut ab = huge_buf(T::SIZE * U::SIZE * Z::SIZE * 4);
    let mut out = huge_buf(Tr::N::SIZE * Tr::S::SIZE * 4);
    let mut counts = huge_buf(Tr::N::SIZE * Z::SIZE * 4);
    let mut initial_centers = huge_buf(Tr::N::SIZE * Tr::S::SIZE * 4);
    for (j, row) in bytemuck::cast_slice_mut::<u8, f32>(&mut initial_centers)
        .chunks_mut(Tr::S::SIZE)
        .enumerate()
    {
        row[..dim].copy_from_slice(&c[j * dim..(j + 1) * dim]);
    }
    let mut next = HostTensor::<f32, CentersMap<Tr::N, Tr::S>>::from_buf(initial_centers)
        .to_hbm(&mut dev.pdma)
        .await?;
    let mut nc = HostTensor::<f32, CountsMap<Tr::N>>::from_buf(huge_buf(Tr::N::SIZE * Z::SIZE * 4))
        .to_hbm(&mut dev.pdma)
        .await?;
    let mut kb = huge_buf(B::SIZE * 4);
    let mut pattern = vec![0f32; Tr::S::SIZE];
    for d in 0..dim {
        pattern[d] = if d % 2 == 0 { 1. / 128. } else { -1. / 128. };
    }
    let pattern = HostTensor::<f32, PatternMap<Tr::S>>::from_vec(pattern)
        .to_hbm(&mut dev.pdma)
        .await?;
    let (mut rev_src, mut rev_dst, mut rev_sign) = (None, None, None);
    let mut rev_sb = huge_buf(Tr::N::SIZE * 4);
    let mut rev_db = huge_buf(Tr::N::SIZE * 4);
    let mut rev_fb = huge_buf(Tr::N::SIZE * Z::SIZE * 4);
    let mut rev_tiles = HbmScalar::<i32>::from_host(0, &mut dev.pdma).await?;
    let mut order: Vec<usize> = (0..n).collect();
    let (mut step, mut launches) = (0, 0);
    // Diagnostic baseline for same-binary A/B comparisons; the numerical recipe is identical.
    let full_routes = std::env::var("EMEANS_FULL_ROUTES").is_ok_and(|v| v == "1");
    let resident = !std::env::var("EMEANS_HOST_CENTROIDS").is_ok_and(|v| v == "1");
    let batch_dma = !std::env::var("EMEANS_BATCH_DMA").is_ok_and(|v| v == "0");
    let encoding = HostTensor::<f32, EncodingMap<Tr::K>>::from_vec(
        encode::encoding_templates::<Tr::K>(dim, metric),
    )
    .to_hbm(&mut dev.pdma)
    .await?;
    let spherical_flag = HbmScalar::from_host(spherical, &mut dev.pdma).await?;
    let mut refresh = HbmScalar::from_host(true, &mut dev.pdma).await?;
    let mut cached_keys = encode::Keys::<Tr::Q>::alloc(dev)?;
    if resident {
        cs = Some(encode::PackedCenters::<Tr::N, Tr::K>::alloc(dev)?);
    }
    let (mut centroid_uploads, mut centroid_reads) = (0usize, 0usize);
    let mut timings = [0f64; 5]; // encode/upload, assignment, route/upload, update/read, revival
    for epoch in 0..params.emeans_epochs {
        HbmScalar::from_host(epoch + 1 == params.emeans_epochs, &mut dev.pdma)
            .output(&mut record)
            .await?;
        order.shuffle(rng);
        for logical in order.chunks(batch) {
            let alpha = cosine_step(peak, step, steps) as f32;
            // All pieces use the same fixed centroids. Decay is applied exactly once per logical
            // mini-batch, so user batches larger than the compiled launch do not change the recipe.
            let t = Instant::now();
            if !resident {
                let words: &mut [u16] = bytemuck::cast_slice_mut(&mut cb);
                words.par_chunks_mut(Tr::K::SIZE).enumerate().for_each(|(j, o)| {
                    augment_training(o, Some(&c[j * dim..(j + 1) * dim]), dim, true, metric)
                });
                cb = upload(dev, &mut cs, cb).await?;
                centroid_uploads += 1;
            }
            timings[0] += t.elapsed().as_secs_f64();
            for (piece, ids_in_batch) in logical.chunks(B::SIZE).enumerate() {
                let t = Instant::now();
                let qwords: &mut [u16] = bytemuck::cast_slice_mut(&mut qb);
                qwords
                    .par_chunks_mut(Tr::K::SIZE)
                    .enumerate()
                    .for_each(|(i, o)| {
                        let row = ids_in_batch.get(i).map(|&j| &data[j * dim..(j + 1) * dim]);
                        augment_training(o, row, dim, false, metric);
                    });
                qb = upload(dev, &mut qs, qb).await?;
                HbmScalar::from_host(ids_in_batch.len() as i32, &mut dev.pdma)
                    .output(&mut valid)
                    .await?;
                timings[0] += t.elapsed().as_secs_f64();
                let t = Instant::now();
                let direct_keys;
                let keys = if resident {
                    HbmScalar::from_host(piece == 0, &mut dev.pdma)
                        .output(&mut refresh)
                        .await?;
                    Tr::launch_assign_cached(
                        &mut *dev,
                        qs.as_ref().unwrap(),
                        &next,
                        cs.as_mut().unwrap(),
                        &encoding,
                        &ids,
                        &valid,
                        &refresh,
                        &spherical_flag,
                        &mut cached_keys,
                    )
                    .await?;
                    &cached_keys
                } else {
                    direct_keys = Tr::launch_assign(
                        &mut *dev,
                        qs.as_ref().unwrap(),
                        cs.as_ref().unwrap(),
                        &ids,
                        &valid,
                    )
                    .await?;
                    &direct_keys
                };
                launches += 1;
                let mut host = HostTensor::<i32, KeysMap<Tr::Q>>::from_buf(kb);
                keys.to_host::<KeysMap<Tr::Q>>(&mut dev.pdma)
                    .output(&mut host)
                    .await?;
                kb = host.into_inner().into_buf();
                let labels: Vec<u32> = bytemuck::cast_slice::<u8, i32>(&kb)[..ids_in_batch.len()]
                    .iter()
                    .map(|&key| (-key & (Tr::N::SIZE as i32 - 1)) as u32)
                    .collect();
                timings[1] += t.elapsed().as_secs_f64();
                let t = Instant::now();
                let num_tiles = route_into::<Tr::N, Tr::S>(
                    &labels,
                    if piece == 0 { 1. - alpha } else { 1. },
                    alpha,
                    bytemuck::cast_slice_mut(&mut ri),
                    bytemuck::cast_slice_mut(&mut ci),
                    bytemuck::cast_slice_mut(&mut gb),
                    bytemuck::cast_slice_mut(&mut ab),
                );
                // `rb` is zero-initialized by `huge_buf`; row `B::SIZE` (the padding row)
                // and columns `dim..Tr::S::SIZE - Z::SIZE` stay zero across all pieces.
                let floats: &mut [f32] = bytemuck::cast_slice_mut(&mut rb);
                floats[..ids_in_batch.len() * Tr::S::SIZE]
                    .par_chunks_mut(Tr::S::SIZE)
                    .zip(ids_in_batch.par_iter())
                    .for_each(|(o, &j)| {
                        o[..dim].copy_from_slice(&data[j * dim..(j + 1) * dim]);
                        o[Tr::S::SIZE - Z::SIZE..].fill(1.);
                    });
                let live = if full_routes { T::SIZE } else { num_tiles };
                let row_bytes = live * U::SIZE * W::SIZE * 4;
                let offset_bytes = live * U::SIZE * 4;
                let rate_bytes = live * U::SIZE * Z::SIZE * 4;
                rb = upload(dev, &mut raw, rb).await?;
                if batch_dma {
                    upload_routes(
                        dev,
                        &mut routes,
                        &mut offsets,
                        &mut gammas,
                        &mut alphas,
                        &ri[..row_bytes],
                        &ci[..offset_bytes],
                        &gb[..rate_bytes],
                        &ab[..rate_bytes],
                    )
                    .await?;
                } else {
                    upload_prefix(dev, &mut routes, &ri[..row_bytes]).await?;
                    upload_prefix(dev, &mut offsets, &ci[..offset_bytes]).await?;
                    upload_prefix(dev, &mut gammas, &gb[..rate_bytes]).await?;
                    upload_prefix(dev, &mut alphas, &ab[..rate_bytes]).await?;
                }
                HbmScalar::from_host(num_tiles as i32, &mut dev.pdma)
                    .output(&mut tiles)
                    .await?;
                timings[2] += t.elapsed().as_secs_f64();
                let t = Instant::now();
                Tr::launch_update(
                    &mut *dev,
                    raw.as_ref().unwrap(),
                    &mut state,
                    &mut last,
                    routes.as_ref().unwrap(),
                    offsets.as_ref().unwrap(),
                    gammas.as_ref().unwrap(),
                    alphas.as_ref().unwrap(),
                    &ones,
                    &tiles,
                    &record,
                    &mut next,
                    &mut nc,
                )
                .await?;
                launches += 1;
                if !resident {
                    out = read(dev, &next, out).await?;
                    counts = read(dev, &nc, counts).await?;
                    c = unpack::<Tr::N, Tr::S>(&out, dim);
                    centroid_reads += 1;
                }
                timings[3] += t.elapsed().as_secs_f64();
            }
            step += 1;
            if step % 5 == 0 {
                let t = Instant::now();
                if resident {
                    counts = read(dev, &nc, counts).await?;
                }
                let ns = bytemuck::cast_slice::<u8, f32>(&counts);
                let mass: Vec<f32> = (0..Tr::N::SIZE).map(|j| ns[j * Z::SIZE]).collect();
                let threshold = 0.1 * mass.iter().sum::<f32>() / Tr::N::SIZE as f32;
                let dead: Vec<usize> = (0..Tr::N::SIZE).filter(|&j| mass[j] < threshold).collect();
                let mut weights: Vec<f32> = mass
                    .iter()
                    .map(|&n| if n >= threshold { n } else { 0. })
                    .collect();
                let src: &mut [i32] = bytemuck::cast_slice_mut(&mut rev_sb);
                let dst: &mut [i32] = bytemuck::cast_slice_mut(&mut rev_db);
                let signs: &mut [f32] = bytemuck::cast_slice_mut(&mut rev_fb);
                for i in 0..Tr::N::SIZE {
                    src[i] = ((Tr::N::SIZE + i % U::SIZE) * Tr::S::SIZE * 4) as i32;
                    dst[i] = src[i];
                }
                signs.fill(0.);
                let mut total: f64 = weights.iter().map(|&w| w as f64).sum();
                let mut used = 0;
                for j in dead {
                    if total <= 0. {
                        break;
                    }
                    let mut target = rng.random::<f32>() * total as f32;
                    let Some(donor) = weights
                        .iter()
                        .position(|&w| {
                            target -= w;
                            target < 0.
                        })
                        .or_else(|| weights.iter().rposition(|&w| w > 0.))
                    else {
                        break;
                    };
                    total = (total - weights[donor] as f64).max(0.);
                    weights[donor] = 0.;
                    for (child, sign) in [(j, 1.), (donor, -1.)] {
                        src[used] = (donor * Tr::S::SIZE * 4) as i32;
                        dst[used] = (child * Tr::S::SIZE * 4) as i32;
                        signs[used * Z::SIZE..(used + 1) * Z::SIZE].fill(sign);
                        used += 1;
                    }
                }
                if used > 0 {
                    rev_sb = upload::<i32, ReviveIdxMap<Tr::N>>(dev, &mut rev_src, rev_sb).await?;
                    rev_db = upload::<i32, ReviveIdxMap<Tr::N>>(dev, &mut rev_dst, rev_db).await?;
                    rev_fb =
                        upload::<f32, ReviveSignMap<Tr::N>>(dev, &mut rev_sign, rev_fb).await?;
                    HbmScalar::from_host(used.div_ceil(U::SIZE) as i32, &mut dev.pdma)
                        .output(&mut rev_tiles)
                        .await?;
                    Tr::launch_revive(
                        &mut *dev,
                        &mut state,
                        rev_src.as_ref().unwrap(),
                        rev_dst.as_ref().unwrap(),
                        rev_sign.as_ref().unwrap(),
                        &pattern,
                        &rev_tiles,
                        &mut next,
                        &mut nc,
                    )
                    .await?;
                    launches += 1;
                    if !resident {
                        out = read(dev, &next, out).await?;
                        counts = read(dev, &nc, counts).await?;
                        c = unpack::<Tr::N, Tr::S>(&out, dim);
                        centroid_reads += 1;
                    }
                }
                timings[4] += t.elapsed().as_secs_f64();
            }
            if !resident {
                normalize(&mut c, dim, spherical);
            }
        }
    }
    if resident {
        // Final empty-cluster fallback uses the latest EMA means, including any donor splits.
        out = read(dev, &next, out).await?;
        c = unpack::<Tr::N, Tr::S>(&out, dim);
        centroid_reads += 1;
    }
    let (mean, nc) = Tr::launch_finish(&mut *dev, &last).await?;
    launches += 1;
    out = read(dev, &mean, out).await?;
    counts = read(dev, &nc, counts).await?;
    let means = unpack::<Tr::N, Tr::S>(&out, dim);
    let ns: &[f32] = bytemuck::cast_slice(&counts);
    for j in 0..Tr::N::SIZE {
        if ns[j * Z::SIZE] > 0. {
            c[j * dim..(j + 1) * dim].copy_from_slice(&means[j * dim..(j + 1) * dim]);
        }
    }
    normalize(&mut c, dim, spherical);
    if std::env::var_os("EMEANS_LOG").is_some() || std::env::var_os("LAUNCHES").is_some() {
        eprintln!(
            "e-means RNGD: {steps} updates, batch {batch}, {launches} host launches; encode/upload {:.3}s, assign {:.3}s, route/upload {:.3}s, sums/EMA/read {:.3}s, revival {:.3}s",
            timings[0], timings[1], timings[2], timings[3], timings[4]
        );
        eprintln!(
            "e-means residency: centroid uploads {centroid_uploads}, centroid reads {centroid_reads}, batched routing DMA {batch_dma}"
        );
    }
    Ok(c)
}
