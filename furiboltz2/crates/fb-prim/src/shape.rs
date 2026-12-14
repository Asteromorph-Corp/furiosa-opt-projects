//! The tensors that cross block boundaries, for each token bucket: the trunk's FP32 single and pair states and the
//! masks that go with them. A bucket module fixes its axes; [`Bucket`] names them for code generic over the bucket.
use furiosa_opt_std::prelude::*;

axes![SingleChannels = 384, PairChannels = 128];

use crate::nn::Chip;

/// A token bucket: the padded token count every kernel of the bucket compiles for.
pub trait Bucket: AxisName {
    type Partners: AxisName;
}

pub type SingleState<Tokens> = HbmTensor<f32, Chip, m![Tokens, SingleChannels]>;

pub type PairState<Tokens, Partners> = HbmTensor<f32, Chip, m![Tokens, Partners, PairChannels]>;

pub type TokenMask<Tokens> = HbmTensor<f32, Chip, m![Tokens]>;

pub type PairMask<Tokens, Partners> = HbmTensor<f32, Chip, m![Tokens, Partners]>;

pub mod tokens128 {
    use super::*;
    axes![Tokens = 128, Partners = 128];
    impl Bucket for Tokens {
        type Partners = Partners;
    }
}

pub mod tokens256 {
    use super::*;
    axes![Tokens = 256, Partners = 256];
    impl Bucket for Tokens {
        type Partners = Partners;
    }
}

pub mod tokens512 {
    use super::*;
    axes![Tokens = 512, Partners = 512];
    impl Bucket for Tokens {
        type Partners = Partners;
    }
}
