//! Standalone NPU parity check for the 256-token tiled Pairformer.
use eyre::Result;

#[allow(unused_imports)]
use fb_prim as _;
#[allow(unused_imports)]
use fb_k_trunk as _;

#[tokio::main]
async fn main() -> Result<()> {
    furiboltz2::host::run_tiled_pairformer_parity_check().await
}
