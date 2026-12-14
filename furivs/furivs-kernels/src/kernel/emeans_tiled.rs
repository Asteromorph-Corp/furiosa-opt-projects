//! Tiled e-means trainer for arbitrary logical cluster counts (`nlist != N::SIZE`).
//! Reuses the same persistent FP32 update tile; only integer routing and donor
//! selection run on the host.
use super::host::{normalize, read, upload, upload_routes};
use super::{
    B, C, Centers, CentersMap, Counts, CountsMap, PatternMap, R, ReviveIdxMap, ReviveSignMap,
    State, StateMap, T, TrainingShape, U, W, Z, route_into,
};
use crate::host::huge_buf;
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;

pub type Assign = for<'a> fn(
    &'a mut Device,
    furivs_core::metric::Metric,
    &'a [f32],
    usize,
    &'a [f32],
) -> std::pin::Pin<
    Box<dyn std::future::Future<Output = eyre::Result<Vec<u32>>> + 'a>,
>;

struct TileState<Tr: TrainingShape> {
    state: State<Tr::S>,
    backing: HbmBuffer,
    last: State<Tr::S>,
    centers: Centers<Tr::N, Tr::S>,
    counts: Counts<Tr::N>,
    valid: usize,
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn train_tiled<Tr: TrainingShape>(
    dev: &mut Device,
    metric: furivs_core::metric::Metric,
    data: &[f32],
    dim: usize,
    mut c: Vec<f32>,
    params: &crate::ivf::Params,
    rng: &mut rand::rngs::SmallRng,
    assign_all: Assign,
) -> eyre::Result<Vec<f32>> {
    use furivs_core::emeans::{cosine_step, schedule};
    use rand::seq::SliceRandom;
    eyre::ensure!(
        dim > 0 && dim <= Tr::S::SIZE - Z::SIZE && data.len() % dim == 0 && c.len() % dim == 0,
        "invalid training dimension or slice length"
    );
    let (n, nlist) = (data.len() / dim, c.len() / dim);
    eyre::ensure!(
        n > 0 && nlist > 0 && params.emeans_epochs > 0,
        "e-means requires rows, clusters and epochs"
    );
    let spherical = metric == furivs_core::metric::Metric::InnerProduct;
    normalize(&mut c, dim, spherical);
    let (batch, peak) = schedule(n, nlist, params.emeans_epochs, params.emeans_batch);
    let steps = n
        .div_ceil(batch)
        .checked_mul(params.emeans_epochs)
        .ok_or_else(|| eyre::eyre!("too many e-means updates"))?;
    let mut states = Vec::new();
    for tile in c.chunks(Tr::N::SIZE * dim) {
        let valid = tile.len() / dim;
        let mut initial = huge_buf(C::SIZE * Tr::S::SIZE * 4);
        let values: &mut [f32] = bytemuck::cast_slice_mut(&mut initial);
        for j in 0..valid {
            for d in 0..dim {
                values[j * Tr::S::SIZE + d] = tile[j * dim + d] * 1e-10;
            }
            values[j * Tr::S::SIZE + Tr::S::SIZE - 8..(j + 1) * Tr::S::SIZE].fill(1e-10);
        }
        let initial: State<Tr::S> = HostTensor::<f32, StateMap<Tr::S>>::from_buf(initial)
            .to_hbm(&mut dev.pdma)
            .await?;
        let backing = initial.into_buffer();
        let state = State::<Tr::S>::try_from(backing.alias(..)?)?;
        let last =
            HostTensor::<f32, StateMap<Tr::S>>::from_buf(huge_buf(C::SIZE * Tr::S::SIZE * 4))
                .to_hbm(&mut dev.pdma)
                .await?;
        let mut centers = huge_buf(Tr::N::SIZE * Tr::S::SIZE * 4);
        for (row, center) in bytemuck::cast_slice_mut::<u8, f32>(&mut centers)
            .chunks_mut(Tr::S::SIZE)
            .zip(tile.chunks(dim))
        {
            row[..dim].copy_from_slice(center);
        }
        let centers = HostTensor::<f32, CentersMap<Tr::N, Tr::S>>::from_buf(centers)
            .to_hbm(&mut dev.pdma)
            .await?;
        let counts =
            HostTensor::<f32, CountsMap<Tr::N>>::from_buf(huge_buf(Tr::N::SIZE * Z::SIZE * 4))
                .to_hbm(&mut dev.pdma)
                .await?;
        states.push(TileState::<Tr> {
            state,
            backing,
            last,
            centers,
            counts,
            valid,
        });
    }
    let ones = HostTensor::<f32, m![U, Z]>::from_vec(vec![1.; U::SIZE * Z::SIZE])
        .to_hbm(&mut dev.pdma)
        .await?;
    let mut tiles = HbmScalar::from_host(0i32, &mut dev.pdma).await?;
    let mut record = HbmScalar::from_host(false, &mut dev.pdma).await?;
    let (mut raw, mut routes, mut offsets, mut gammas, mut alphas) =
        (None, None, None, None, None);
    let mut raw_bytes = huge_buf(R::SIZE * Tr::S::SIZE * 4);
    let mut ri = huge_buf(T::SIZE * U::SIZE * W::SIZE * 4);
    let mut ci = huge_buf(T::SIZE * U::SIZE * 4);
    let mut gb = huge_buf(T::SIZE * U::SIZE * Z::SIZE * 4);
    let mut ab = huge_buf(T::SIZE * U::SIZE * Z::SIZE * 4);
    let mut centers_bytes = huge_buf(Tr::N::SIZE * Tr::S::SIZE * 4);
    let mut counts_bytes = huge_buf(Tr::N::SIZE * Z::SIZE * 4);
    let mut rows_buf = vec![0f32; batch * dim];
    let mut mass = vec![0f32; nlist];
    let mut order: Vec<usize> = (0..n).collect();
    let mut step = 0;
    for epoch in 0..params.emeans_epochs {
        HbmScalar::from_host(epoch + 1 == params.emeans_epochs, &mut dev.pdma)
            .output(&mut record)
            .await?;
        order.shuffle(rng);
        for logical in order.chunks(batch) {
            let rows = &mut rows_buf[..logical.len() * dim];
            rows.par_chunks_mut(dim)
                .zip(logical.par_iter())
                .for_each(|(dst, &i)| dst.copy_from_slice(&data[i * dim..(i + 1) * dim]));
            // Freeze all centroid tiles until every piece of this logical update is assigned.
            let labels = assign_all(dev, metric, rows, dim, &c).await?;
            let alpha = cosine_step(peak, step, steps) as f32;
            let mut by_tile = vec![Vec::new(); states.len()];
            for (i, &label) in labels.iter().enumerate() {
                by_tile[label as usize / Tr::N::SIZE].push(i);
            }
            for (tile, (state, members)) in states.iter_mut().zip(&by_tile).enumerate() {
                // Even an empty tile receives its once-per-logical-batch decay.
                for piece in 0..members.len().div_ceil(B::SIZE).max(1) {
                    let selected = &members
                        [(piece * B::SIZE).min(members.len())..((piece + 1) * B::SIZE).min(members.len())];
                    let local: Vec<u32> = selected
                        .iter()
                        .map(|&i| labels[i] % Tr::N::SIZE as u32)
                        .collect();
                    let num_tiles = route_into::<Tr::N, Tr::S>(
                        &local,
                        if piece == 0 { 1. - alpha } else { 1. },
                        alpha,
                        bytemuck::cast_slice_mut(&mut ri),
                        bytemuck::cast_slice_mut(&mut ci),
                        bytemuck::cast_slice_mut(&mut gb),
                        bytemuck::cast_slice_mut(&mut ab),
                    );
                    // `raw_bytes` is zero-initialized by `huge_buf`; row `B::SIZE` (the padding row)
                    // and columns `dim..Tr::S::SIZE - Z::SIZE` stay zero across all tiles and pieces.
                    let values: &mut [f32] = bytemuck::cast_slice_mut(&mut raw_bytes);
                    values[..selected.len() * Tr::S::SIZE]
                        .par_chunks_mut(Tr::S::SIZE)
                        .zip(selected.par_iter())
                        .for_each(|(dst, &i)| {
                            dst[..dim].copy_from_slice(&rows[i * dim..(i + 1) * dim]);
                            dst[Tr::S::SIZE - Z::SIZE..].fill(1.);
                        });
                    raw_bytes = upload(dev, &mut raw, raw_bytes).await?;
                    upload_routes(
                        dev,
                        &mut routes,
                        &mut offsets,
                        &mut gammas,
                        &mut alphas,
                        &ri[..num_tiles * U::SIZE * W::SIZE * 4],
                        &ci[..num_tiles * U::SIZE * 4],
                        &gb[..num_tiles * U::SIZE * Z::SIZE * 4],
                        &ab[..num_tiles * U::SIZE * Z::SIZE * 4],
                    )
                    .await?;
                    HbmScalar::from_host(num_tiles as i32, &mut dev.pdma)
                        .output(&mut tiles)
                        .await?;
                    Tr::launch_update(
                        &mut *dev,
                        raw.as_ref().unwrap(),
                        &mut state.state,
                        &mut state.last,
                        routes.as_ref().unwrap(),
                        offsets.as_ref().unwrap(),
                        gammas.as_ref().unwrap(),
                        alphas.as_ref().unwrap(),
                        &ones,
                        &tiles,
                        &record,
                        &mut state.centers,
                        &mut state.counts,
                    )
                    .await?;
                }
                centers_bytes = read(dev, &state.centers, centers_bytes).await?;
                let values: &[f32] = bytemuck::cast_slice(&centers_bytes);
                for j in 0..state.valid {
                    c[(tile * Tr::N::SIZE + j) * dim..(tile * Tr::N::SIZE + j + 1) * dim]
                        .copy_from_slice(&values[j * Tr::S::SIZE..j * Tr::S::SIZE + dim]);
                }
                counts_bytes = read(dev, &state.counts, counts_bytes).await?;
                let values: &[f32] = bytemuck::cast_slice(&counts_bytes);
                for j in 0..state.valid {
                    mass[tile * Tr::N::SIZE + j] = values[j * Z::SIZE];
                }
            }
            step += 1;
            if step % 5 == 0 {
                revive_tiled::<Tr>(dev, &mut states, &mass, dim, rng).await?;
                for (tile, state) in states.iter().enumerate() {
                    centers_bytes = read(dev, &state.centers, centers_bytes).await?;
                    let values: &[f32] = bytemuck::cast_slice(&centers_bytes);
                    for j in 0..state.valid {
                        c[(tile * Tr::N::SIZE + j) * dim..(tile * Tr::N::SIZE + j + 1) * dim]
                            .copy_from_slice(&values[j * Tr::S::SIZE..j * Tr::S::SIZE + dim]);
                    }
                }
            }
            normalize(&mut c, dim, spherical);
        }
    }
    for (tile, state) in states.iter().enumerate() {
        let (mean, counts) = Tr::launch_finish(&mut *dev, &state.last).await?;
        centers_bytes = read(dev, &mean, centers_bytes).await?;
        counts_bytes = read(dev, &counts, counts_bytes).await?;
        let values: &[f32] = bytemuck::cast_slice(&centers_bytes);
        let counts: &[f32] = bytemuck::cast_slice(&counts_bytes);
        for j in 0..state.valid {
            if counts[j * Z::SIZE] > 0. {
                c[(tile * Tr::N::SIZE + j) * dim..(tile * Tr::N::SIZE + j + 1) * dim]
                    .copy_from_slice(&values[j * Tr::S::SIZE..j * Tr::S::SIZE + dim]);
            }
        }
    }
    normalize(&mut c, dim, spherical);
    Ok(c)
}

async fn revive_tiled<Tr: TrainingShape>(
    dev: &mut Device,
    states: &mut [TileState<Tr>],
    mass: &[f32],
    dim: usize,
    rng: &mut rand::rngs::SmallRng,
) -> eyre::Result<()> {
    use rand::Rng;
    let threshold = 0.1 * mass.iter().sum::<f32>() / mass.len() as f32;
    let mut weights: Vec<f32> = mass
        .iter()
        .map(|&m| if m >= threshold { m } else { 0. })
        .collect();
    let mut actions: Vec<Vec<(usize, u32, f32)>> = vec![Vec::new(); states.len()];
    let mut total: f64 = weights.iter().map(|&w| w as f64).sum();
    for child in (0..mass.len()).filter(|&i| mass[i] < threshold) {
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
        for (id, sign) in [(child, 1.), (donor, -1.)] {
            actions[id / Tr::N::SIZE].push((donor, (id % Tr::N::SIZE) as u32, sign));
        }
    }
    if actions.iter().all(Vec::is_empty) {
        return Ok(());
    }
    // Copy donor bytes from a common snapshot. Splitting/perturbation still executes on the NPU.
    let mut snapshots = Vec::new();
    for state in states.iter() {
        snapshots.push(read(dev, &state.state, huge_buf(C::SIZE * Tr::S::SIZE * 4)).await?);
    }
    let mut pattern = vec![0f32; Tr::S::SIZE];
    for d in 0..dim {
        pattern[d] = if d % 2 == 0 { 1. / 128. } else { -1. / 128. };
    }
    let pattern = HostTensor::<f32, PatternMap<Tr::S>>::from_vec(pattern)
        .to_hbm(&mut dev.pdma)
        .await?;
    let one = HbmScalar::from_host(1i32, &mut dev.pdma).await?;
    let (mut sources, mut targets, mut signs) = (None, None, None);
    for (state, actions) in states.iter_mut().zip(actions) {
        for group in actions.chunks(U::SIZE) {
            let mut scratch = vec![0u8; U::SIZE * Tr::S::SIZE * 4];
            let mut src = vec![0i32; Tr::N::SIZE];
            let mut dst = vec![0i32; Tr::N::SIZE];
            let mut sign = vec![0f32; Tr::N::SIZE * Z::SIZE];
            for i in 0..U::SIZE {
                src[i] = ((Tr::N::SIZE + i) * Tr::S::SIZE * 4) as i32;
                dst[i] = src[i];
                if let Some(&(donor, child, factor)) = group.get(i) {
                    let bytes = &snapshots[donor / Tr::N::SIZE]
                        [(donor % Tr::N::SIZE) * Tr::S::SIZE * 4
                            ..(donor % Tr::N::SIZE + 1) * Tr::S::SIZE * 4];
                    scratch[i * Tr::S::SIZE * 4..(i + 1) * Tr::S::SIZE * 4].copy_from_slice(bytes);
                    dst[i] = child as i32 * Tr::S::SIZE as i32 * 4;
                    sign[i * Z::SIZE..(i + 1) * Z::SIZE].fill(factor);
                }
            }
            dev.pdma
                .to_hbm([(
                    &scratch[..],
                    state
                        .backing
                        .slice_mut(.., Tr::N::SIZE * Tr::S::SIZE * 4..C::SIZE * Tr::S::SIZE * 4)?,
                )])
                .await?;
            upload::<i32, ReviveIdxMap<Tr::N>>(
                dev,
                &mut sources,
                bytemuck::cast_slice(&src).to_vec(),
            )
            .await?;
            upload::<i32, ReviveIdxMap<Tr::N>>(
                dev,
                &mut targets,
                bytemuck::cast_slice(&dst).to_vec(),
            )
            .await?;
            upload::<f32, ReviveSignMap<Tr::N>>(
                dev,
                &mut signs,
                bytemuck::cast_slice(&sign).to_vec(),
            )
            .await?;
            Tr::launch_revive(
                &mut *dev,
                &mut state.state,
                sources.as_ref().unwrap(),
                targets.as_ref().unwrap(),
                signs.as_ref().unwrap(),
                &pattern,
                &one,
                &mut state.centers,
                &mut state.counts,
            )
            .await?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tiled_tests {
    use super::*;
    use crate::kernel::emeans::k160;
    use furivs_core::{
        emeans::{EMeans, cosine_step, schedule},
        metric::Metric,
    };
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng, seq::SliceRandom};

    fn fixed_assignment<'a>(
        _: &'a mut Device,
        _: Metric,
        rows: &'a [f32],
        dim: usize,
        centers: &'a [f32],
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = eyre::Result<Vec<u32>>> + 'a>> {
        Box::pin(async move {
            let last = (centers.len() / dim - 1) as u32;
            Ok(rows
                .chunks(dim)
                .map(|r| if r[0] < 0. { 0 } else { last })
                .collect())
        })
    }

    #[tokio::test(flavor = "current_thread")]
    #[ignore = "requires RNGD"]
    async fn tiled_ema_revival_and_final_means_match_reference() -> eyre::Result<()> {
        let mut device = Device::new(k160::update.topology())?;
        let dim = 2;
        let nlist = k160::N::SIZE + 5;
        let rows: Vec<f32> = (-32..=32)
            .flat_map(|i| [i as f32 * 0.25 + 0.125, i as f32 * 0.125 + 1.])
            .collect();
        let params = crate::ivf::Params {
            nlist,
            emeans_epochs: 2,
            emeans_batch: 16,
            ..Default::default()
        };
        for metric in [Metric::L2, Metric::InnerProduct] {
            let spherical = metric == Metric::InnerProduct;
            let initial = vec![1.; nlist * dim];
            let mut expected_initial = initial.clone();
            normalize(&mut expected_initial, dim, spherical);
            let mut reference = EMeans::new(&expected_initial, dim);
            let mut rng = SmallRng::seed_from_u64(71);
            let n = rows.len() / dim;
            let (batch, peak) = schedule(n, nlist, params.emeans_epochs, params.emeans_batch);
            let steps = n.div_ceil(batch) * params.emeans_epochs;
            let mut order: Vec<usize> = (0..n).collect();
            let mut step = 0;
            for epoch in 0..params.emeans_epochs {
                order.shuffle(&mut rng);
                for ids in order.chunks(batch) {
                    let data: Vec<f32> = ids
                        .iter()
                        .flat_map(|&i| rows[i * dim..(i + 1) * dim].iter().copied())
                        .collect();
                    let labels: Vec<u32> = data
                        .chunks(dim)
                        .map(|r| if r[0] < 0. { 0 } else { nlist as u32 - 1 })
                        .collect();
                    reference.update(
                        &data,
                        &labels,
                        cosine_step(peak, step, steps) as f32 as f64,
                        epoch + 1 == params.emeans_epochs,
                    );
                    step += 1;
                    if step % 5 == 0 {
                        reference.revive(|| rng.random::<f32>() as f64);
                    }
                }
            }
            let expected = reference.centroids(true, spherical);
            let actual = train_tiled::<k160::Shape>(
                &mut device,
                metric,
                &rows,
                dim,
                initial,
                &params,
                &mut SmallRng::seed_from_u64(71),
                fixed_assignment,
            )
            .await?;
            assert_eq!(actual.len(), nlist * dim);
            for (i, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (actual - expected).abs() < 0.002,
                    "centroid component {i}: device={actual}, reference={expected}, metric={metric:?}"
                );
            }
        }
        Ok(())
    }
}
