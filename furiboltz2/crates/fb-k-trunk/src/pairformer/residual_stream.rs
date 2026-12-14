//! The residual add `x + f32(u)` of the single and pair tracks ([`fb_prim::nn::residual_stream`]) at 128, 256 and 512
//! tokens.
use core::marker::PhantomData;
use fb_prim::nn::Module;
use fb_prim::nn::residual_stream::{self, Chunks, Stream, Tiles, Whole};
use furiosa_opt_std::prelude::*;

/// One bucket's track: its axes, `State`, BF16 `Update` and the entry `add`, `x + f32(u)` rounded once to FP32. A macro
/// because 0.10.0 needs a concrete `#[device]` entry in each bucket's module.
macro_rules! track {
    ($bucket:ident, $doc:literal, [$($axis:ident = $size:literal),+], $residual:expr) => {
        #[doc = $doc]
        pub mod $bucket {
            use super::*;
            axes![$($axis = $size),+];
            pub type State = Stream<Values>;
            pub type Update = residual_stream::Update<Values>;

            #[device(chip = 1)]
            pub fn add(device: &mut Device, stream: &State, update: &Update) -> State {
                let residual = $residual;
                residual.forward(device, (stream, update))
            }
        }
    };
}

track!(
    single128,
    "The single track of 128 tokens, `128 × 384` values: 96 values a slice over 512 slices.",
    [Values = 49152, Run = 96],
    Whole::<m![Values / 8192 % 2], m![Values / 32 % 256], m![Values / 16384, Values % 32], Run>(PhantomData)
);

track!(
    single256,
    "The single track of 256 tokens, `256 × 384` values: 192 values a slice over 512 slices.",
    [Values = 98304, Run = 192],
    Whole::<m![Values / 8192 % 2], m![Values / 32 % 256], m![Values / 16384, Values % 32], Run>(PhantomData)
);

track!(
    single512,
    "The single track of 512 tokens, `512 × 384` values: 384 values a slice over 512 slices.",
    [Values = 196608, Run = 384],
    Whole::<m![Values / 8192 % 2], m![Values / 32 % 256], m![Values / 16384, Values % 32], Run>(PhantomData)
);

track!(
    pair128,
    "The pair track of 128 tokens, `128² × 128` values: 256-value runs over 512 slices, added 256 values at a time.",
    [Values = 2097152, Run = 4096],
    Chunks::<
        m![Values / 65536 % 2],
        m![Values / 256 % 256],
        m![Values / 131072, Values % 256],
        Run,
        m![Run / 256],
        m![Run % 256],
    >(PhantomData)
);

track!(
    pair256,
    "The pair track of 256 tokens, `256² × 128` values: 256-value runs over 512 slices, added 256 values at a time.",
    [Values = 8388608, Run = 16384],
    Chunks::<
        m![Values / 65536 % 2],
        m![Values / 256 % 256],
        m![Values / 131072, Values % 256],
        Run,
        m![Run / 256],
        m![Run % 256],
    >(PhantomData)
);

track!(
    pair512,
    "The pair track of 512 tokens, larger than DM: 256 tiles of 131072 values, 256 values of a tile a slice.",
    [Values = 33554432],
    Tiles::<
        m![Values / 65536 % 2],
        m![Values / 256 % 256],
        m![Values / 131072],
        m![Values % 131072],
        m![Values % 256],
    >(PhantomData)
);
