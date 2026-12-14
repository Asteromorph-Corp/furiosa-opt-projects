//! Measure SDK host/HBM transfer paths for a caller-selected tensor shape.
use crate::host::HugeBuf;
use furiosa_opt_std::prelude::*;
use std::time::Instant;

/// Total elapsed seconds for each transfer path across all repetitions.
#[derive(Default)]
pub struct TransferTimes {
    pub is_pinned: bool,
    pub download_fresh: f64,
    pub download_reused: f64,
    pub download_huge: f64,
    pub download_pinned: f64,
    pub upload_reused: f64,
    pub upload_huge: f64,
    pub upload_pinned: f64,
}

pub async fn measure_transfers<X: M>(
    device: &mut Device,
    repetitions: usize,
) -> eyre::Result<TransferTimes> {
    eyre::ensure!(repetitions > 0, "at least one transfer is required");
    let src = HostTensor::<f32, X>::from_vec((0..X::SIZE).map(|v| v as f32));
    let hbm: HbmTensor<f32, m![1], X> = src.to_hbm(&mut device.pdma).await?;
    let mut hbm_bytes = hbm.into_buffer();
    let mut hbm = HbmTensor::<f32, m![1], X>::try_from(hbm_bytes.alias(..)?)?;
    let mut small = HostTensor::<f32, X>::zero();
    let bytes = X::SIZE * std::mem::size_of::<f32>();
    let mut huge = HugeBuf::new(bytes);
    let pinned_bytes = HostBuffer::zero(bytes);
    let is_pinned = pinned_bytes.is_pinned();
    let mut pinned = HostTensor::<f32, X>::try_from(pinned_bytes)?;

    let mut times = TransferTimes {
        is_pinned,
        ..Default::default()
    };
    for _ in 0..repetitions {
        let s = Instant::now();
        let _fresh = hbm.to_host::<X>(&mut device.pdma).await?;
        times.download_fresh += s.elapsed().as_secs_f64();
        let s = Instant::now();
        hbm.to_host::<X>(&mut device.pdma)
            .output(&mut small)
            .await?;
        times.download_reused += s.elapsed().as_secs_f64();
        let s = Instant::now();
        hbm_bytes
            .to_host(&mut device.pdma)
            .output(&mut huge[..])
            .await?;
        times.download_huge += s.elapsed().as_secs_f64();
        let s = Instant::now();
        hbm.to_host::<X>(&mut device.pdma)
            .output(&mut pinned)
            .await?;
        times.download_pinned += s.elapsed().as_secs_f64();
        let s = Instant::now();
        src.to_hbm(&mut device.pdma).output(&mut hbm).await?;
        times.upload_reused += s.elapsed().as_secs_f64();
        let s = Instant::now();
        HostBufferSlice::from(&huge[..])
            .to_hbm(&mut device.pdma)
            .output(&mut hbm_bytes)
            .await?;
        times.upload_huge += s.elapsed().as_secs_f64();
        let s = Instant::now();
        pinned.to_hbm(&mut device.pdma).output(&mut hbm).await?;
        times.upload_pinned += s.elapsed().as_secs_f64();
    }
    let expected: Vec<f32> = (0..X::SIZE).map(|v| v as f32).collect();
    eyre::ensure!(
        bytemuck::cast_slice::<u8, f32>(&huge) == expected.as_slice(),
        "huge buffer readback mismatch"
    );
    eyre::ensure!(
        pinned.into_vec() == expected,
        "pinned buffer readback mismatch"
    );
    Ok(times)
}
