//! The layout table of the confidence kernels: where a bucket's tokens and token pairs sit on the chip. Each bucket
//! implements [`TokenLayout`] once; it is the only place a bucket size appears. A kernel body is generic over it.
use fb_prim::shape::{Bucket, tokens128, tokens256, tokens512};
use furiosa_opt_std::prelude::*;

pub trait TokenLayout: Bucket {
    type Cluster: M;
    type PairedSlice: M;
    type TokenSlice: M;
    type Pairs: AxisName;
}

pub mod pairs128 {
    use furiosa_opt_std::prelude::*;
    axes![Pairs = 16384];
}

pub mod pairs256 {
    use furiosa_opt_std::prelude::*;
    axes![Pairs = 65536];
}

pub mod pairs512 {
    use furiosa_opt_std::prelude::*;
    axes![Pairs = 262144];
}

impl TokenLayout for tokens128::Tokens {
    type Pairs = pairs128::Pairs;
    type Cluster = m![Self / 64];
    type PairedSlice = m![Self / 2 % 32, 1 # 8];
    type TokenSlice = m![Self % 64, 1 # 4];
}

impl TokenLayout for tokens256::Tokens {
    type Pairs = pairs256::Pairs;
    type Cluster = m![Self / 128];
    type PairedSlice = m![Self / 2 % 64, 1 # 4];
    type TokenSlice = m![Self % 128, 1 # 2];
}

impl TokenLayout for tokens512::Tokens {
    type Pairs = pairs512::Pairs;
    type Cluster = m![Self / 256];
    type PairedSlice = m![Self / 2 % 128, 1 # 2];
    type TokenSlice = m![Self % 256, 1 # 1];
}
