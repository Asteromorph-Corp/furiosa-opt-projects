//! The trunk's kernels around the Pairformer stack, at 128 tokens (this module), 256 ([`n256`]) and 512 ([`n512`]):
//! the input projections, the pair initialization, the recycling norms and projections and the distogram head, plus the
//! contact conditioning table ([`contact`]). The short re-exported names are the names the host imports.
pub use super::kernels::TrunkKernels;
use fb_prim::nn::layout::{Place, TokenSlices};
use fb_prim::nn::pair_init::{ConstantBonds, GatheredBonds, PairInit};
use fb_prim::nn::track_sum::{PairSum, Resident, SingleSum, Streamed, Symmetrize};
use fb_prim::nn::ops::DividedFirst;
use fb_prim::nn::rows::{
    InTiles, OneTile, ProjectionLayout, RowLayout, RowNorm, RowProjection, Whole,
};
use fb_prim::nn::{Chip, Module};
pub use fb_prim::shape::{PairChannels, SingleChannels};
use furiosa_opt_std::prelude::*;

axes![Projected = 384];

axes![Tokens = 128, Partners = 128, Pairs = 16384];

axes![Binary = 2, Types = 8];

impl TokenSlices for Tokens {
    type Cluster = m![Self / 64];
    type Slice = m![Self % 64, 1 # 4];
    type Chunk = m![8];
}

impl RowLayout<SingleChannels, Whole> for Tokens {
    type Place = Place<m![Self / 64 % 2], m![Self % 64, 1 # 4], m![Self / 128]>;
}

impl RowLayout<PairChannels, Whole> for Pairs {
    type Place = Place<m![Self / 256 % 2], m![Self % 256, 1 # 1], m![Self / 512]>;
}

impl ProjectionLayout for Tokens {
    type Walk = OneTile<m![128]>;
}

impl<Features: AxisName> RowLayout<Features, OneTile<m![128]>> for Tokens {
    type Place = Place<m![Self % 128 / 64], m![Self % 128 / 2 % 32, 1 # 8], m![Self % 128 % 2]>;
}

impl ProjectionLayout for Pairs {
    type Walk = InTiles<m![1024]>;
}

impl<Features: AxisName> RowLayout<Features, InTiles<m![1024]>> for Pairs {
    type Place =
        Place<m![Self % 1024 / 512], m![Self % 1024 / 2 % 256, 1 # 1], m![Self % 1024 % 2]>;
}

macro_rules! trunk_projection_mod {
    ($(#[$meta:meta])* $mod_name:ident, $rows:ident, { $($defs:item)* }) => {
        $(#[$meta])*
        pub mod $mod_name {
            use super::*;
            $($defs)*
            pub use self::{Inputs as K, Outputs as O};
            pub use super::$rows as R;

            #[device(chip = 1)]
            pub fn forward(
                device: &mut Device,
                input: &HbmTensor<f32, Chip, m![$rows, Inputs]>,
                weight: &HbmTensor<bf16, Chip, m![Outputs, Inputs]>,
            ) -> HbmTensor<bf16, Chip, m![$rows, Outputs]> {
                RowProjection::<$rows, Inputs, _>::stage(device, weight).forward(device, input)
            }
        }
    };
    (biased $(#[$meta:meta])* $mod_name:ident, $rows:ident, { $($defs:item)* }) => {
        $(#[$meta])*
        pub mod $mod_name {
            use super::*;
            $($defs)*
            pub use self::{Inputs as K, Outputs as O};
            pub use super::$rows as R;

            #[device(chip = 1)]
            pub fn forward(
                device: &mut Device,
                input: &HbmTensor<f32, Chip, m![$rows, Inputs]>,
                weight: &HbmTensor<bf16, Chip, m![Outputs, Inputs]>,
                bias: &HbmTensor<f32, Chip, m![Outputs]>,
            ) -> HbmTensor<bf16, Chip, m![$rows, Outputs]> {
                RowProjection::<$rows, Inputs, _>::stage_biased(device, weight, bias)
                    .forward(device, input)
            }
        }
    };
}

macro_rules! trunk_common_kernels {
    ($norm_z_walk:ty, $pair_strategy:ty, $($projected:ident)::+) => {
        pub mod norm_s {
            use super::*;
            pub use super::Tokens as Rows;
            pub use fb_prim::shape::SingleChannels as C;

            #[device(chip = 1)]
            pub fn norm_amp(
                device: &mut Device,
                input: &HbmTensor<f32, Chip, m![Tokens, SingleChannels]>,
                gamma: &HbmTensor<f32, Chip, m![SingleChannels]>,
                beta: &HbmTensor<f32, Chip, m![SingleChannels]>,
            ) -> HbmTensor<f32, Chip, m![Tokens, SingleChannels]> {
                RowNorm::<Tokens, _, Whole, DividedFirst>::new(gamma, beta).forward(device, input)
            }
        }

        pub mod norm_z {
            use super::*;
            pub use super::Pairs as Rows;
            pub use fb_prim::shape::PairChannels as C;

            #[device(chip = 1)]
            pub fn norm_amp(
                device: &mut Device,
                input: &HbmTensor<f32, Chip, m![Pairs, PairChannels]>,
                gamma: &HbmTensor<f32, Chip, m![PairChannels]>,
                beta: &HbmTensor<f32, Chip, m![PairChannels]>,
            ) -> HbmTensor<f32, Chip, m![Pairs, PairChannels]> {
                RowNorm::<Pairs, _, $norm_z_walk, DividedFirst>::new(gamma, beta)
                    .forward(device, input)
            }
        }

        pub mod single_recycle_add {
            use super::*;
            pub use super::Tokens as R;
            pub use $($projected)::+ as C;

            #[device(chip = 1)]
            pub fn forward(
                device: &mut Device,
                initial: &HbmTensor<bf16, Chip, m![Tokens, Projected]>,
                update: &HbmTensor<bf16, Chip, m![Tokens, Projected]>,
            ) -> HbmTensor<f32, Chip, m![Tokens, Projected]> {
                SingleSum::<Tokens>::new().forward(device, (initial, update))
            }
        }

        pub mod symmetric_pair {
            use super::*;
            pub use super::{Partners as J, Tokens as I};
            pub use fb_prim::shape::PairChannels as C;

            #[device(chip = 1)]
            pub fn forward(
                device: &mut Device,
                z: &HbmTensor<f32, Chip, m![Tokens, Partners, PairChannels]>,
            ) -> HbmTensor<f32, Chip, m![Tokens, Partners, PairChannels]> {
                Symmetrize::<Tokens, $pair_strategy>::new().forward(device, z)
            }
        }

        pub mod pair_add {
            use super::*;
            pub use super::{Partners as J, Tokens as I};
            pub use fb_prim::shape::PairChannels as C;

            #[device(chip = 1)]
            pub fn forward(
                device: &mut Device,
                x: &HbmTensor<f32, Chip, m![Tokens, Partners, PairChannels]>,
                delta: &HbmTensor<f32, Chip, m![Tokens, Partners, PairChannels]>,
            ) -> HbmTensor<f32, Chip, m![Tokens, Partners, PairChannels]> {
                PairSum::<Tokens, $pair_strategy>::new().forward(device, (x, delta))
            }
        }
    };
}

macro_rules! trunk_subbucket_projections {
    () => {
        trunk_projection_mod!(
            /// `s_init` and `s_recycle`: a projection of the single track (one image, so one kernel serves both).
            init_s, Tokens, {
                pub use super::super::init_s::{Inputs, Outputs};
            }
        );

        trunk_projection_mod!(
            init_z, Tokens, {
                pub use super::super::init_z::{Inputs, Outputs};
            }
        );

        trunk_projection_mod!(
            relative, Pairs, {
                pub use super::super::relative::{Inputs, Outputs};
            }
        );

        trunk_projection_mod!(
            recycle_z, Pairs, {
                pub use super::super::recycle_z::{Inputs, Outputs};
            }
        );

        trunk_projection_mod!(
            biased
            distogram, Pairs, {
                pub use super::super::distogram::{Inputs, Outputs};
            }
        );
    };
}

macro_rules! init_pair_bonds_mod {
    ($n:tt, $div:tt $(, $repeat:tt)?) => {
        pub mod init_pair_bonds {
            use super::*;
            // `i` and `j` name the axes: 0.10.0 lowers the gathers to another image if the token axis is renamed.
            axes![I = $n, J = $n];
            pub use super::super::{Binary, Types};
            pub use fb_prim::shape::PairChannels as C;

            impl TokenSlices for I {
                type Cluster = m![Self / $div];
                type Slice = m![Self % $div $(, 1 # $repeat)?];
                type Chunk = m![8];
            }

            #[device(chip = 1)]
            #[allow(clippy::too_many_arguments)]
            pub fn forward(
                device: &mut Device,
                a: &HbmTensor<bf16, Chip, m![I, PairChannels]>,
                b: &HbmTensor<bf16, Chip, m![J, PairChannels]>,
                relative: &HbmTensor<bf16, Chip, m![I, J, PairChannels]>,
                bond_values: &HbmTensor<bf16, Chip, m![Binary, PairChannels]>,
                bond_index: &HbmTensor<i32, Chip, m![I, J]>,
                types: &HbmTensor<f32, Chip, m![Types, PairChannels]>,
                type_index: &HbmTensor<i32, Chip, m![I, J]>,
                contact: &HbmTensor<f32, Chip, m![PairChannels]>,
            ) -> HbmTensor<f32, Chip, m![I, J, PairChannels]> {
                PairInit::<I, GatheredBonds>::new().forward(
                    device,
                    (
                        a,
                        b,
                        relative,
                        bond_values,
                        bond_index,
                        types,
                        type_index,
                        contact,
                    ),
                )
            }
        }
    };
}

trunk_common_kernels!(Whole, Resident, super::Projected);

trunk_projection_mod!(
    /// `s_init` and `s_recycle`: a projection of the single track (one image, so one kernel serves both).
    init_s, Tokens, {
        pub use super::Projected as Outputs;
        pub use fb_prim::shape::SingleChannels as Inputs;
    }
);

trunk_projection_mod!(
    init_z, Tokens, {
        pub use fb_prim::shape::{PairChannels as Outputs, SingleChannels as Inputs};
    }
);

trunk_projection_mod!(
    relative, Pairs, {
        axes![Inputs = 160];
        pub use fb_prim::shape::PairChannels as Outputs;
    }
);

trunk_projection_mod!(
    recycle_z, Pairs, {
        axes![Outputs = 128];
        pub use fb_prim::shape::PairChannels as Inputs;
    }
);

/// `z_init` when no pair is bonded and every pair's contact conditioning is `UNSPECIFIED` (the host checks both).
pub mod init_pair {
    use super::*;
    pub use super::{Partners as J, Tokens as I};
    pub use fb_prim::shape::PairChannels as C;

    #[device(chip = 1)]
    pub fn forward(
        device: &mut Device,
        a: &HbmTensor<bf16, Chip, m![Tokens, PairChannels]>,
        b: &HbmTensor<bf16, Chip, m![Partners, PairChannels]>,
        relative: &HbmTensor<bf16, Chip, m![Tokens, Partners, PairChannels]>,
        bond: &HbmTensor<f32, Chip, m![PairChannels]>,
        contact: &HbmTensor<f32, Chip, m![PairChannels]>,
    ) -> HbmTensor<f32, Chip, m![Tokens, Partners, PairChannels]> {
        PairInit::<Tokens, ConstantBonds>::new().forward(device, (a, b, relative, bond, contact))
    }
}

trunk_projection_mod!(
    biased
    distogram, Pairs, {
        axes![Outputs = 64];
        pub use fb_prim::shape::PairChannels as Inputs;
    }
);

pub mod n128 {
    pub struct Kernels;
}

pub mod n256 {
    use super::*;
    axes![Tokens = 256, Partners = 256, Pairs = 65536];

    pub struct Kernels;

    impl TokenSlices for Tokens {
        type Cluster = m![Self / 128];
        type Slice = m![Self % 128, 1 # 2];
        type Chunk = m![8];
    }

    impl RowLayout<SingleChannels, Whole> for Tokens {
        type Place = Place<m![Self / 128 % 2], m![Self % 128, 1 # 2], m![Self / 256]>;
    }

    impl RowLayout<PairChannels, Whole> for Pairs {
        type Place = Place<m![Self / 256 % 2], m![Self % 256, 1 # 1], m![Self / 512]>;
    }

    impl RowLayout<PairChannels, InTiles<m![8192]>> for Pairs {
        type Place = Place<m![Self / 256 % 2], m![Self % 256, 1 # 1], m![Self / 512 % 16]>;
    }

    impl ProjectionLayout for Tokens {
        type Walk = InTiles<m![128]>;
    }

    impl<Features: AxisName> RowLayout<Features, InTiles<m![128]>> for Tokens {
        type Place = Place<m![Self % 128 / 64], m![Self % 128 / 2 % 32, 1 # 8], m![Self % 128 % 2]>;
    }

    impl ProjectionLayout for Pairs {
        type Walk = InTiles<m![1024]>;
    }

    impl<Features: AxisName> RowLayout<Features, InTiles<m![1024]>> for Pairs {
        type Place =
            Place<m![Self % 1024 / 512], m![Self % 1024 / 2 % 256, 1 # 1], m![Self % 1024 % 2]>;
    }

    trunk_common_kernels!(Whole, Streamed, super::super::Projected);
    trunk_subbucket_projections!();
    init_pair_bonds_mod!(256, 128, 2);
}

pub mod n512 {
    use super::*;
    axes![Tokens = 512, Partners = 512, Pairs = 262144];

    pub struct Kernels;

    impl TokenSlices for Tokens {
        type Cluster = m![Self / 256];
        type Slice = m![Self % 256];
        type Chunk = m![8];
    }

    impl RowLayout<SingleChannels, Whole> for Tokens {
        type Place = Place<m![Self / 256 % 2], m![Self % 256, 1 # 1], m![Self / 512]>;
    }

    impl RowLayout<PairChannels, InTiles<m![32768]>> for Pairs {
        type Place = Place<m![Self / 256 % 2], m![Self % 256], m![Self / 512 % 64]>;
    }

    impl ProjectionLayout for Tokens {
        type Walk = InTiles<m![128]>;
    }

    impl<Features: AxisName> RowLayout<Features, InTiles<m![128]>> for Tokens {
        type Place = Place<m![Self % 128 / 64], m![Self % 128 / 2 % 32, 1 # 8], m![Self % 128 % 2]>;
    }

    impl ProjectionLayout for Pairs {
        type Walk = InTiles<m![1024]>;
    }

    impl<Features: AxisName> RowLayout<Features, InTiles<m![1024]>> for Pairs {
        type Place =
            Place<m![Self % 1024 / 512], m![Self % 1024 / 2 % 256, 1 # 1], m![Self % 1024 % 2]>;
    }

    trunk_common_kernels!(InTiles<m![32768]>, Streamed, super::super::Projected);
    trunk_subbucket_projections!();
    init_pair_bonds_mod!(512, 256);
}

pub mod contact {
    use super::*;
    use fb_prim::nn::contact_conditioning::{Features, Gather, Table as EncodingTable};

    type EntryRows = Place<m![Entries / 64], m![Entries % 64 / 2, 1 # 8], m![Entries % 2]>;

    type PairRows<Pairs> =
        Place<m![Pairs / 512 % 2], m![Pairs / 2 % 256], m![Pairs / 1024, Pairs % 2]>;

    pub mod rand {
        use super::*;
        axes![Inputs = 32, Outputs = 160];
        pub use self::{Inputs as K, Outputs as O};
        pub use super::Entries as R;

        #[device(chip = 1)]
        pub fn forward(
            device: &mut Device,
            input: &HbmTensor<f32, Chip, m![Entries, Inputs]>,
            weight: &HbmTensor<bf16, Chip, m![Outputs, Inputs]>,
            bias: &HbmTensor<f32, Chip, m![Outputs]>,
        ) -> HbmTensor<bf16, Chip, m![Entries, Outputs]> {
            RowProjection::<Entries, Inputs, _>::stage_biased(device, weight, bias)
                .forward(device, input)
        }
    }

    axes![Entries = 128];

    impl ProjectionLayout for Entries {
        type Walk = OneTile<m![128]>;
    }

    impl<Features: AxisName> RowLayout<Features, OneTile<m![128]>> for Entries {
        type Place = Place<m![Self % 128 / 64], m![Self % 128 / 2 % 32, 1 # 8], m![Self % 128 % 2]>;
    }

    pub mod encoder {
        use super::*;
        axes![Inputs = 160, Outputs = 128];
        pub use self::{Inputs as K, Outputs as O};
        pub use super::Entries as R;

        #[device(chip = 1)]
        pub fn forward(
            device: &mut Device,
            input: &HbmTensor<f32, Chip, m![Entries, Inputs]>,
            weight: &HbmTensor<bf16, Chip, m![Outputs, Inputs]>,
        ) -> HbmTensor<bf16, Chip, m![Entries, Outputs]> {
            RowProjection::<Entries, Inputs, _>::stage(device, weight)
                .forward(device, input)
        }
    }

    pub mod features {
        use super::*;
        axes![Inputs = 160];
        pub use self::Inputs as K;
        pub use super::Entries as R;
        pub type Input = HbmTensor<f32, Chip, m![Entries, Inputs]>;

        #[device(chip = 1)]
        pub fn forward(
            device: &mut Device,
            rand: &HbmTensor<bf16, Chip, m![Entries, Inputs]>,
            mask: &Input,
            head: &Input,
        ) -> Input {
            Features::<EntryRows>::new().forward(device, (rand, mask, head))
        }
    }

    pub mod table {
        use super::*;
        pub use super::Entries as R;
        pub use fb_prim::shape::PairChannels as C;
        pub type Table = HbmTensor<f32, Chip, m![Entries, PairChannels]>;

        #[device(chip = 1)]
        pub fn forward(
            device: &mut Device,
            encoded: &HbmTensor<bf16, Chip, m![Entries, PairChannels]>,
            rows: &Table,
        ) -> Table {
            EncodingTable::<EntryRows>::new().forward(device, (encoded, rows))
        }
    }

    macro_rules! contact_gather_mod {
        ($mod_name:ident, $tokens:tt, $($pairs:ident)::+) => {
            #[doc = concat!("Each pair's row of the table at ", stringify!($tokens), " tokens.")]
            pub mod $mod_name {
                use super::*;
                pub use $($pairs)::+ as R;
                pub use super::Entries as B;
                pub use fb_prim::shape::PairChannels as C;
                pub type Table = HbmTensor<f32, Chip, m![Entries, PairChannels]>;
                pub type Indices = HbmTensor<i32, Chip, m![R]>;
                pub type Output = HbmTensor<f32, Chip, m![R, PairChannels]>;

                #[device(chip = 1)]
                pub fn forward(device: &mut Device, table: &Table, offsets: &Indices) -> Output {
                    Gather::<PairRows<R>>::new().forward(device, (table, offsets))
                }
            }
        };
    }

    contact_gather_mod!(gather128, 128, super::super::Pairs);
    contact_gather_mod!(gather256, 256, super::super::n256::Pairs);
    contact_gather_mod!(gather512, 512, super::super::n512::Pairs);
}
