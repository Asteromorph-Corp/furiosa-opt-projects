//! Host <-> HBM transfer time vs size and host buffer kind.

use furiosa_opt_std::prelude::*;
use furivs_kernels::transfer::measure_transfers;

const REPS: usize = 10;
axes![
    Rows64K = 65536,
    Rows256K = 262144,
    Rows1M = 1048576,
    Rows4M = 4194304
];

async fn transfer_benchmark<X: M>(device: &mut Device) -> eyre::Result<()> {
    let times = measure_transfers::<X>(device, REPS).await?;
    let is_pinned = times.is_pinned;
    let mb = (X::SIZE * 4) as f64 / 1e6;
    let r = |s: f64| {
        let gbps = if s > 0.0 { mb * REPS as f64 / s / 1e3 } else { 0.0 };
        format!("{:7.3} ms {:5.2} GB/s", s * 1e3 / REPS as f64, gbps)
    };
    println!(
        "{:7.3} MB | D2H fresh {} | reused Vec {} | THP {} | SDK pinned={} {}",
        mb,
        r(times.download_fresh),
        r(times.download_reused),
        r(times.download_huge),
        is_pinned,
        r(times.download_pinned)
    );
    println!(
        "           | H2D Vec {} | THP {} | SDK pinned={} {}",
        r(times.upload_reused),
        r(times.upload_huge),
        is_pinned,
        r(times.upload_pinned)
    );
    Ok(())
}

#[tokio::main]
async fn main() -> eyre::Result<()> {
    let mut device = Device::new(Topology { chips: 1, pes: 8 })?;
    let _ballast: Vec<u8> = vec![1; 1 << 30];
    transfer_benchmark::<m![Rows64K]>(&mut device).await?;
    transfer_benchmark::<m![Rows256K]>(&mut device).await?;
    transfer_benchmark::<m![Rows1M]>(&mut device).await?;
    transfer_benchmark::<m![Rows4M]>(&mut device).await?;
    Ok(())
}
