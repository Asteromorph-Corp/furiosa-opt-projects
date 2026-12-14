//! The per-step coordinate updates of Boltz-2's EDM sampler (`AtomDiffusion.sample`, `preconditioned_network_forward`
//! in `boltz/model/modules/diffusionv2.py`), in FP32 and in upstream's operation order. Coordinates hold one atom per
//! packet of eight FP32 lanes (`x, y, z`, then zeros); every per-step scalar comes from a [`Schedule`] table.
use crate::kernel::ops_diffusion_step_layout::Chip;
use fb_prim::nn::precision::{Faithful, Fast, Precision};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceFn;

axes![Lanes = 8, LaneGroups = 4, Columns = 8, Steps = 256, Operands = 2, Dims = 8, Slices = 256];

pub mod column {
    pub const NOISE_STD: usize = 0;
    pub const C_IN: usize = 1;
    pub const C_SKIP: usize = 2;
    pub const C_OUT: usize = 3;
    pub const T_HAT: usize = 4;
    pub const EULER: usize = 5;
    pub const INIT_SIGMA: usize = 6;
}

pub trait Placement: AxisName {
    type Cluster: M;
    type Slice: M;
    type Rows: M;
    type MeanSlice: M;
    type MeanRows: M;
    type Blocks: M + Count;
}

pub type Coordinates<A> = HbmTensor<f32, Chip, m![A, Lanes]>;
pub type PositionUpdate<A, P> = HbmTensor<<P as Precision>::Stored, Chip, m![A, Lanes]>;
pub type EncoderCoordinates<A> = HbmTensor<f32, Chip, m![A, LaneGroups, Lanes]>;
pub type NoiseTape<A> = HbmTensor<f32, Chip, m![Steps, A, Lanes]>;
pub type Schedule = HbmTensor<f32, Chip, m![Steps, Columns, Lanes]>;
pub type Rotations = HbmTensor<f32, Chip, m![Steps, Dims, Lanes]>;
pub type Translations = HbmTensor<f32, Chip, m![Steps, Lanes]>;
pub type Samples<A> = HbmTensor<f32, Chip, m![{ <A as Placement>::Blocks }, A, Lanes]>;

/// What the score model's precision changes in the sampler: the encoder rows it writes and the update it reads.
pub trait SamplerPrecision: Precision {
    fn encoder_rows<A: Placement>(device: &mut Device, scaled: &Spread<A>, rows: &mut EncoderRows<A>);
    fn update<A: Placement>(device: &mut Device, update: &PositionUpdate<A, Self>) -> Spread<A>;
}

impl SamplerPrecision for Fast {
    fn encoder_rows<A: Placement>(device: &mut Device, scaled: &Spread<A>, rows: &mut EncoderRows<A>) {
        scaled.view().to_dm_view(&mut device.tdma, lane_group::<A>(rows, 0));
    }

    fn update<A: Placement>(device: &mut Device, update: &PositionUpdate<A, Self>) -> Spread<A> {
        let update: DmTensor<bf16, Chip, A::Cluster, A::Slice, m![{ A::Rows }, Lanes]> =
            update.to_dm(&mut device.tdma);
        widened::<A>(device, &update)
    }
}

impl SamplerPrecision for Faithful {
    /// `r = c_in · noisy` in lanes 0 to 7 and 8 to 15, and `r − bf16(r)` in lanes 16 to 23: rounded to BF16 by the
    /// encoder they are `[r_hi, r_hi, r_lo]`, which one contraction against `[W_hi | W_lo | W_hi]` turns into `W · r`
    /// in FP32 precision.
    fn encoder_rows<A: Placement>(device: &mut Device, scaled: &Spread<A>, rows: &mut EncoderRows<A>) {
        let remainder = remainder::<A>(device, scaled);
        scaled.view().to_dm_view(&mut device.tdma, lane_group::<A>(rows, 0));
        scaled.view().to_dm_view(&mut device.tdma, lane_group::<A>(rows, 1));
        remainder.view().to_dm_view(&mut device.tdma, lane_group::<A>(rows, 2));
    }

    fn update<A: Placement>(device: &mut Device, update: &PositionUpdate<A, Self>) -> Spread<A> {
        update.to_dm(&mut device.tdma)
    }
}

pub type PreconditionArguments<'a, A> = (
    &'a mut Device,
    &'a Coordinates<A>,
    &'a NoiseTape<A>,
    &'a Schedule,
    &'a HbmScalar<usize>,
    &'a mut EncoderCoordinates<A>,
);
pub type DenoiseArguments<'a, A, P> =
    (&'a mut Device, &'a Coordinates<A>, &'a PositionUpdate<A, P>, &'a Schedule, &'a HbmScalar<usize>);

pub trait PrecisionKernels<P: SamplerPrecision>: Placement {
    fn precondition() -> impl for<'a> DeviceFn<PreconditionArguments<'a, Self>, Output = Coordinates<Self>>;
    fn denoise() -> impl for<'a> DeviceFn<DenoiseArguments<'a, Self, P>, Output = Coordinates<Self>>;
}

type Spread<A> = DmTensor<
    f32,
    Chip,
    <A as Placement>::Cluster,
    <A as Placement>::Slice,
    m![{ <A as Placement>::Rows }, Lanes],
>;

type EncoderRows<A> =
    DmTensor<f32, Chip, <A as Placement>::Cluster, <A as Placement>::Slice, m![{ <A as Placement>::Rows }, LaneGroups, Lanes]>;

fn lane_group<'r, A: Placement>(
    rows: &'r mut EncoderRows<A>,
    group: usize,
) -> DmTensorViewMut<'r, f32, Chip, A::Cluster, A::Slice, m![{ A::Rows }, 1 #{!} 4, Lanes]> {
    rows.view_mut().tile::<m![LaneGroups], 1, m![{ A::Rows }, 1 #{!} 4, Lanes]>(group)
}

fn widened<A: Placement>(
    device: &mut Device,
    coordinates: &DmTensor<bf16, Chip, A::Cluster, A::Slice, m![{ A::Rows }, Lanes]>,
) -> Spread<A> {
    device
        .sub
        .begin(coordinates.view())
        .fetch::<m![{ A::Rows }], m![Lanes]>()
        .fetch_cast::<f32>()
        .collect::<m![{ A::Rows }], m![Lanes]>()
        .commit_trim::<m![Lanes]>()
        .commit()
}

/// `x − f32(bf16(x))`, exact in FP32: what the coordinates' BF16 rounding drops.
fn remainder<A: Placement>(device: &mut Device, coordinates: &Spread<A>) -> Spread<A> {
    let high: DmTensor<bf16, Chip, A::Cluster, A::Slice, m![{ A::Rows }, Lanes]> = device
        .main
        .begin(coordinates.view())
        .fetch::<m![{ A::Rows }], m![Lanes]>()
        .collect::<m![{ A::Rows }], m![Lanes]>()
        .cast::<bf16, m![Lanes # 16]>()
        .commit_trim::<m![Lanes]>()
        .commit();
    let high = widened::<A>(device, &high);
    zip::<A>(device, coordinates, &high, FpBinaryOp::SubF)
}

type Gathered<A> = DmTensor<
    f32,
    Chip,
    m![1 # 2],
    <A as Placement>::MeanSlice,
    m![{ <A as Placement>::MeanRows }, Lanes],
>;

type ScheduleRow<A> =
    DmTensor<f32, Chip, <A as Placement>::Cluster, <A as Placement>::Slice, m![Columns, Lanes]>;

type Scalar<A> =
    VrfTensor<f32, Chip, <A as Placement>::Cluster, <A as Placement>::Slice, m![Lanes]>;

fn schedule_row<A: Placement>(device: &mut Device, schedule: &Schedule, step: usize) -> ScheduleRow<A> {
    schedule
        .view()
        .tile::<m![Steps], 1, m![1 # 256, Columns, Lanes]>(step)
        .to_dm(&mut device.tdma)
}

fn scalar<A: Placement>(device: &mut Device, row: &ScheduleRow<A>, column: usize) -> Scalar<A> {
    device
        .sub
        .begin(row.view().tile::<m![Columns], 1, m![1 # 8, Lanes]>(column))
        .fetch::<m![1], m![Lanes]>()
        .collect::<m![1], m![Lanes]>()
        .to_vrf()
}

fn scale<A: Placement>(device: &mut Device, x: &Spread<A>, v: &Scalar<A>) -> Spread<A> {
    device
        .main
        .begin(x.view())
        .fetch::<m![{ A::Rows }], m![Lanes]>()
        .collect::<m![{ A::Rows }], m![Lanes]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ A::Rows }, Lanes / 4], m![Lanes % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), v)
        .vector_widen_concat::<m![{ A::Rows }], m![Lanes]>()
        .vector_final()
        .commit_trim::<m![Lanes]>()
        .commit()
}

fn zip<A: Placement>(device: &mut Device, x: &Spread<A>, y: &Spread<A>, op: FpBinaryOp) -> Spread<A> {
    device
        .main
        .begin_interleaved::<Operands, _, _, _, _, _>(x.view(), y.view())
        .fetch::<m![{ A::Rows }, Operands], m![Lanes]>()
        .collect::<m![{ A::Rows }, Operands], m![Lanes]>()
        .vector_init()
        .vector_intra_slice_unzip::<Operands, m![{ A::Rows }]>()
        .vector_narrow_split::<m![{ A::Rows }, Lanes / 4], m![Lanes % 4]>()
        .vector_fp_zip(op)
        .vector_widen_concat::<m![{ A::Rows }], m![Lanes]>()
        .vector_final()
        .commit_trim::<m![Lanes]>()
        .commit()
}

fn initialize<A: Placement>(
    device: &mut Device,
    noise: &Coordinates<A>,
    schedule: &Schedule,
    first: &HbmScalar<usize>,
) -> Coordinates<A> {
    let step = first.to_spm(&mut device.tdma);
    let row = schedule_row::<A>(device, schedule, step);
    let sigma = scalar::<A>(device, &row, column::INIT_SIGMA);
    let x: Spread<A> = noise.to_dm(&mut device.tdma);
    scale::<A>(device, &x, &sigma).to_hbm(&mut device.tdma)
}

/// `x = (x − Σ_a w_a x_a) · R_k + t_k`, the random augmentation that opens each step; `w` is `1 / M` on the `M` atoms
/// upstream holds and 0 on padding.
fn augment<A: Placement>(
    device: &mut Device,
    x: &Coordinates<A>,
    weights: &Coordinates<A>,
    rotations: &Rotations,
    translations: &Translations,
    step: &HbmScalar<usize>,
) -> Coordinates<A> {
    let step = step.to_spm(&mut device.tdma);
    let x: Gathered<A> = x.to_dm(&mut device.tdma);
    let weights: Gathered<A> = weights.to_dm(&mut device.tdma);
    let weights: VrfTensor<f32, Chip, m![1 # 2], A::MeanSlice, m![{ A::MeanRows }, Lanes]> = device
        .sub
        .begin(weights.view())
        .fetch::<m![{ A::MeanRows }], m![Lanes]>()
        .collect::<m![{ A::MeanRows }], m![Lanes]>()
        .to_vrf();
    let mean: DmTensor<f32, Chip, m![1 # 2], m![Slices], m![Lanes]> = device
        .main
        .begin(x.view())
        .fetch::<m![{ A::MeanRows }], m![Lanes]>()
        .collect::<m![{ A::MeanRows }], m![Lanes]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ A::MeanRows }, Lanes / 4], m![Lanes % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &weights)
        .vector_intra_slice_reduce::<A, m![Lanes / 4], m![Lanes % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![1], m![Lanes]>()
        .vector_inter_slice_reduce::<m![Slices], m![1]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Lanes]>()
        .commit();
    let mean: VrfTensor<f32, Chip, m![1 # 2], A::MeanSlice, m![Lanes]> = device
        .sub
        // SAFETY: every slice holds the same mean; the relabel names the slices as the atoms' slices.
        .begin(unsafe { mean.view().reshape::<Chip, m![1 # 2], A::MeanSlice, m![Lanes]>() })
        .fetch::<m![1], m![Lanes]>()
        .collect::<m![1], m![Lanes]>()
        .to_vrf();
    let centred: Gathered<A> = device
        .main
        .begin(x.view())
        .fetch::<m![{ A::MeanRows }], m![Lanes]>()
        .collect::<m![{ A::MeanRows }], m![Lanes]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ A::MeanRows }, Lanes / 4], m![Lanes % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &mean)
        .vector_widen_concat::<m![{ A::MeanRows }], m![Lanes]>()
        .vector_final()
        .commit_trim::<m![Lanes]>()
        .commit();
    let centred: VrfTensor<f32, Chip, m![1 # 2], A::MeanSlice, m![{ A::MeanRows }, Dims]> = device
        .sub
        // SAFETY: an atom's eight lanes are its eight `d` entries.
        .begin(unsafe {
            centred
                .view()
                .reshape::<Chip, m![1 # 2], A::MeanSlice, m![{ A::MeanRows }, Dims]>()
        })
        .fetch::<m![{ A::MeanRows }], m![Dims]>()
        .collect::<m![{ A::MeanRows }], m![Dims]>()
        .to_vrf();
    let rotation: DmTensor<f32, Chip, m![1 # 2], A::MeanSlice, m![Dims, Lanes]> = rotations
        .view()
        .tile::<m![Steps], 1, m![1 # 256, Dims, Lanes]>(step)
        .to_dm(&mut device.tdma);
    let translation: DmTensor<f32, Chip, m![1 # 2], A::MeanSlice, m![Lanes]> = translations
        .view()
        .tile::<m![Steps], 1, m![1 # 256, Lanes]>(step)
        .to_dm(&mut device.tdma);
    let translation: VrfTensor<f32, Chip, m![1 # 2], A::MeanSlice, m![Lanes]> = device
        .sub
        .begin(translation.view())
        .fetch::<m![1], m![Lanes]>()
        .collect::<m![1], m![Lanes]>()
        .to_vrf();
    let rotated: Gathered<A> = device
        .main
        .begin(rotation.view())
        .fetch::<m![{ A::MeanRows }, Dims], m![Lanes]>()
        .collect::<m![{ A::MeanRows }, Dims], m![Lanes]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ A::MeanRows }, Dims, Lanes / 4], m![Lanes % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &centred)
        .vector_intra_slice_reduce::<Dims, m![{ A::MeanRows }, Lanes / 4], m![Lanes % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![{ A::MeanRows }], m![Lanes]>()
        .vector_clip(ClipBinaryOpF32::Add, &translation)
        .vector_final()
        .commit_trim::<m![Lanes]>()
        .commit();
    rotated.to_hbm(&mut device.tdma)
}

fn precondition<A: Placement, P: SamplerPrecision>(
    device: &mut Device,
    x: &Coordinates<A>,
    noise: &NoiseTape<A>,
    schedule: &Schedule,
    step: &HbmScalar<usize>,
    encoder: &mut EncoderCoordinates<A>,
) -> Coordinates<A> {
    let step = step.to_spm(&mut device.tdma);
    let row = schedule_row::<A>(device, schedule, step);
    let noise_std = scalar::<A>(device, &row, column::NOISE_STD);
    let c_in = scalar::<A>(device, &row, column::C_IN);
    let x: Spread<A> = x.to_dm(&mut device.tdma);
    let noise: Spread<A> = noise
        .view()
        .tile::<m![Steps], 1, m![1 # 256, A, Lanes]>(step)
        .to_dm(&mut device.tdma);
    let noise = scale::<A>(device, &noise, &noise_std);
    let noisy = zip::<A>(device, &x, &noise, FpBinaryOp::AddF);
    let scaled = scale::<A>(device, &noisy, &c_in);
    // The encoder rows are stored whole: a tile write into their middle `LaneGroups` axis in HBM makes compile time
    // quadratic in the atom count.
    let mut rows: EncoderRows<A> = encoder.to_dm(&mut device.tdma);
    P::encoder_rows::<A>(device, &scaled, &mut rows);
    rows.view().to_hbm_view(&mut device.tdma, encoder.view_mut());
    noisy.to_hbm(&mut device.tdma)
}

fn denoise<A: Placement, P: SamplerPrecision>(
    device: &mut Device,
    noisy: &Coordinates<A>,
    update: &PositionUpdate<A, P>,
    schedule: &Schedule,
    step: &HbmScalar<usize>,
) -> Coordinates<A> {
    let step = step.to_spm(&mut device.tdma);
    let row = schedule_row::<A>(device, schedule, step);
    let c_skip = scalar::<A>(device, &row, column::C_SKIP);
    let c_out = scalar::<A>(device, &row, column::C_OUT);
    let noisy: Spread<A> = noisy.to_dm(&mut device.tdma);
    let update = P::update::<A>(device, update);
    let skip = scale::<A>(device, &noisy, &c_skip);
    let output = scale::<A>(device, &update, &c_out);
    zip::<A>(device, &skip, &output, FpBinaryOp::AddF).to_hbm(&mut device.tdma)
}

fn euler_step<A: Placement>(
    device: &mut Device,
    noisy: &Coordinates<A>,
    denoised: &Coordinates<A>,
    schedule: &Schedule,
    step: &HbmScalar<usize>,
) -> Coordinates<A> {
    let step = step.to_spm(&mut device.tdma);
    let row = schedule_row::<A>(device, schedule, step);
    let t_hat = scalar::<A>(device, &row, column::T_HAT);
    let factor = scalar::<A>(device, &row, column::EULER);
    let noisy: Spread<A> = noisy.to_dm(&mut device.tdma);
    let denoised: Spread<A> = denoised.to_dm(&mut device.tdma);
    let slope: Spread<A> = device
        .main
        .begin_interleaved::<Operands, _, _, _, _, _>(noisy.view(), denoised.view())
        .fetch::<m![{ A::Rows }, Operands], m![Lanes]>()
        .collect::<m![{ A::Rows }, Operands], m![Lanes]>()
        .vector_init()
        .vector_intra_slice_unzip::<Operands, m![{ A::Rows }]>()
        .vector_narrow_split::<m![{ A::Rows }, Lanes / 4], m![Lanes % 4]>()
        .vector_fp_zip(FpBinaryOp::SubF)
        .vector_fp_div(&t_hat)
        .vector_widen_concat::<m![{ A::Rows }], m![Lanes]>()
        .vector_final()
        .commit_trim::<m![Lanes]>()
        .commit();
    let increment = scale::<A>(device, &slope, &factor);
    zip::<A>(device, &noisy, &increment, FpBinaryOp::AddF).to_hbm(&mut device.tdma)
}

fn store_sample<A: Placement>(
    device: &mut Device,
    x: &Coordinates<A>,
    samples: &mut Samples<A>,
    block: &HbmScalar<usize>,
) {
    let block = block.to_spm(&mut device.tdma);
    let x: Spread<A> = x.to_dm(&mut device.tdma);
    x.view().to_hbm_view(
        &mut device.tdma,
        samples
            .view_mut()
            .tile::<m![{ A::Blocks }], 1, m![1 #{!} ({ A::Blocks }), A, Lanes]>(block),
    );
}

fn widen<A: Placement>(
    device: &mut Device,
    x: &HbmTensor<bf16, Chip, m![A, Channels]>,
) -> HbmTensor<f32, Chip, m![A, Channels]> {
    let x: DmTensor<bf16, Chip, A::Cluster, A::Slice, m![{ A::Rows }, Channels]> =
        x.to_dm(&mut device.tdma);
    let wide: DmTensor<f32, Chip, A::Cluster, A::Slice, m![{ A::Rows }, Channels]> = device
        .sub
        .begin(x.view())
        .fetch::<m![{ A::Rows }, Channels / 16], m![Channels % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ A::Rows }, Channels / 8], m![Channels % 8]>()
        .commit_trim::<m![Channels % 8]>()
        .commit();
    wide.to_hbm(&mut device.tdma)
}

axes![Channels = 128];

macro_rules! entries {
    () => {
        #[device(chip = 1)]
        pub fn initialize(
            device: &mut Device,
            noise: &Coordinates<Atoms>,
            schedule: &Schedule,
            first: &HbmScalar<usize>,
        ) -> Coordinates<Atoms> {
            super::initialize::<Atoms>(device, noise, schedule, first)
        }

        #[device(chip = 1)]
        pub fn augment(
            device: &mut Device,
            x: &Coordinates<Atoms>,
            weights: &Coordinates<Atoms>,
            rotations: &Rotations,
            translations: &Translations,
            step: &HbmScalar<usize>,
        ) -> Coordinates<Atoms> {
            super::augment::<Atoms>(device, x, weights, rotations, translations, step)
        }

        #[device(chip = 1)]
        pub fn precondition(
            device: &mut Device,
            x: &Coordinates<Atoms>,
            noise: &NoiseTape<Atoms>,
            schedule: &Schedule,
            step: &HbmScalar<usize>,
            encoder: &mut EncoderCoordinates<Atoms>,
        ) -> Coordinates<Atoms> {
            super::precondition::<Atoms, Fast>(device, x, noise, schedule, step, encoder)
        }

        #[device(chip = 1)]
        pub fn faithful_precondition(
            device: &mut Device,
            x: &Coordinates<Atoms>,
            noise: &NoiseTape<Atoms>,
            schedule: &Schedule,
            step: &HbmScalar<usize>,
            encoder: &mut EncoderCoordinates<Atoms>,
        ) -> Coordinates<Atoms> {
            super::precondition::<Atoms, Faithful>(device, x, noise, schedule, step, encoder)
        }

        #[device(chip = 1)]
        pub fn denoise(
            device: &mut Device,
            noisy: &Coordinates<Atoms>,
            update: &PositionUpdate<Atoms, Fast>,
            schedule: &Schedule,
            step: &HbmScalar<usize>,
        ) -> Coordinates<Atoms> {
            super::denoise::<Atoms, Fast>(device, noisy, update, schedule, step)
        }

        #[device(chip = 1)]
        pub fn faithful_denoise(
            device: &mut Device,
            noisy: &Coordinates<Atoms>,
            update: &PositionUpdate<Atoms, Faithful>,
            schedule: &Schedule,
            step: &HbmScalar<usize>,
        ) -> Coordinates<Atoms> {
            super::denoise::<Atoms, Faithful>(device, noisy, update, schedule, step)
        }

        #[device(chip = 1)]
        pub fn euler_step(
            device: &mut Device,
            noisy: &Coordinates<Atoms>,
            denoised: &Coordinates<Atoms>,
            schedule: &Schedule,
            step: &HbmScalar<usize>,
        ) -> Coordinates<Atoms> {
            super::euler_step::<Atoms>(device, noisy, denoised, schedule, step)
        }

        impl PrecisionKernels<Fast> for Atoms {
            fn precondition() -> impl for<'a> DeviceFn<PreconditionArguments<'a, Self>, Output = Coordinates<Self>> {
                precondition
            }
            fn denoise() -> impl for<'a> DeviceFn<DenoiseArguments<'a, Self, Fast>, Output = Coordinates<Self>> {
                denoise
            }
        }

        impl PrecisionKernels<Faithful> for Atoms {
            fn precondition() -> impl for<'a> DeviceFn<PreconditionArguments<'a, Self>, Output = Coordinates<Self>> {
                faithful_precondition
            }
            fn denoise() -> impl for<'a> DeviceFn<DenoiseArguments<'a, Self, Faithful>, Output = Coordinates<Self>> {
                faithful_denoise
            }
        }

        #[device(chip = 1)]
        pub fn store_sample(
            device: &mut Device,
            x: &Coordinates<Atoms>,
            samples: &mut Samples<Atoms>,
            block: &HbmScalar<usize>,
        ) {
            super::store_sample::<Atoms>(device, x, samples, block)
        }
    };
}

pub mod atoms256 {
    use super::*;
    axes![Atoms = 256, Blocks = 1024];

    impl Placement for Atoms {
        type Cluster = m![Atoms / 128];
        type Slice = m![Atoms % 128 # 256];
        type Rows = m![1];
        type MeanSlice = m![Atoms / 1];
        type MeanRows = m![Atoms % 1];
        type Blocks = m![Blocks];
    }

    entries!();

    #[device(chip = 1)]
    pub fn widen(
        device: &mut Device,
        x: &HbmTensor<bf16, Chip, m![Atoms, Channels]>,
    ) -> HbmTensor<f32, Chip, m![Atoms, Channels]> {
        super::widen::<Atoms>(device, x)
    }
}

pub mod atoms4096 {
    use super::*;
    axes![Atoms = 4096, Blocks = 64];

    impl Placement for Atoms {
        type Cluster = m![Atoms / 2048];
        type Slice = m![Atoms / 8 % 256];
        type Rows = m![Atoms % 8];
        type MeanSlice = m![Atoms / 16];
        type MeanRows = m![Atoms % 16];
        type Blocks = m![Blocks];
    }

    entries!();

    #[device(chip = 1)]
    pub fn widen(
        device: &mut Device,
        x: &HbmTensor<bf16, Chip, m![Atoms, Channels]>,
    ) -> HbmTensor<f32, Chip, m![Atoms, Channels]> {
        super::widen::<Atoms>(device, x)
    }
}

pub mod atoms16384 {
    use super::*;
    axes![Atoms = 16384, Blocks = 16];

    impl Placement for Atoms {
        type Cluster = m![Atoms / 8192];
        type Slice = m![Atoms / 32 % 256];
        type Rows = m![Atoms % 32];
        type MeanSlice = m![Atoms / 64];
        type MeanRows = m![Atoms % 64];
        type Blocks = m![Blocks];
    }

    entries!();
}

pub mod chunks {
    use super::atoms16384::Atoms;
    use super::{Chip, LaneGroups, Lanes};
    use fb_prim::nn::precision::{Faithful, Fast, Precision};
    use furiosa_opt_std::prelude::*;

    axes![
        Window = 128,
        Query = 32,
        Chunks = 5,
        Channels = 128,
        Update = 8,
        ChunkRows = 20480,
        TiledChunks = 128,
        TiledChunkRows = 524288
    ];
    type Cluster = m![Window / 64];
    type Slice = m![Window % 64, Query / 8];

    #[device(chip = 1)]
    pub fn gather_coordinates(
        device: &mut Device,
        rows: &HbmTensor<f32, Chip, m![Atoms, LaneGroups, Lanes]>,
        index: &HbmTensor<i32, Chip, m![Window, Query]>,
    ) -> HbmTensor<f32, Chip, m![Window, Query, LaneGroups, Lanes]> {
        let chunk: DmTensor<f32, Chip, Cluster, Slice, m![Query % 8, LaneGroups, Lanes]> = rows
            .gather::<m![Atoms], m![LaneGroups, Lanes]>()
            .by_byte_offsets::<m![Window, Query]>(index)
            .to_dm(&mut device.tdma);
        chunk.to_hbm(&mut device.tdma)
    }

    /// A launch of its own: a tiled `&mut` output next to an untiled one lost writes on the NPU.
    #[device(chip = 1)]
    pub fn store_rows(
        device: &mut Device,
        rows: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
        k: &HbmScalar<usize>,
        table: &mut HbmTensor<f32, Chip, m![Chunks, Window, Query, Channels]>,
    ) {
        store_tile::<Chunks>(device, rows, k, table)
    }

    fn store_tile<Slots: AxisName>(
        device: &mut Device,
        rows: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
        k: &HbmScalar<usize>,
        table: &mut HbmTensor<f32, Chip, m![Slots, Window, Query, Channels]>,
    ) {
        let k = k.to_spm(&mut device.tdma);
        let rows: DmTensor<f32, Chip, Cluster, Slice, m![Query % 8, Channels]> =
            rows.to_dm(&mut device.tdma);
        rows.view().to_hbm_view(
            &mut device.tdma,
            table
                .view_mut()
                .tile::<m![Slots], 1, m![1 #{!} ({ m![Slots] }), Window, Query, Channels]>(k),
        );
    }

    #[device(chip = 1)]
    pub fn gather_skip_rows(
        device: &mut Device,
        table: &HbmTensor<f32, Chip, m![ChunkRows, Channels]>,
        index: &HbmTensor<i32, Chip, m![Window, Query]>,
    ) -> HbmTensor<f32, Chip, m![Window, Query, Channels]> {
        gather_rows::<ChunkRows>(device, table, index)
    }

    fn gather_rows<Rows: AxisName>(
        device: &mut Device,
        table: &HbmTensor<f32, Chip, m![Rows, Channels]>,
        index: &HbmTensor<i32, Chip, m![Window, Query]>,
    ) -> HbmTensor<f32, Chip, m![Window, Query, Channels]> {
        let rows: DmTensor<f32, Chip, Cluster, Slice, m![Query % 8, Channels]> = table
            .gather::<m![Rows], m![Channels]>()
            .by_byte_offsets::<m![Window, Query]>(index)
            .to_dm(&mut device.tdma);
        rows.to_hbm(&mut device.tdma)
    }

    #[device(chip = 1)]
    pub fn store_tiled_rows(
        device: &mut Device,
        rows: &HbmTensor<f32, Chip, m![Window, Query, Channels]>,
        k: &HbmScalar<usize>,
        table: &mut HbmTensor<f32, Chip, m![TiledChunks, Window, Query, Channels]>,
    ) {
        store_tile::<TiledChunks>(device, rows, k, table)
    }

    #[device(chip = 1)]
    pub fn gather_tiled_skip_rows(
        device: &mut Device,
        table: &HbmTensor<f32, Chip, m![TiledChunkRows, Channels]>,
        index: &HbmTensor<i32, Chip, m![Window, Query]>,
    ) -> HbmTensor<f32, Chip, m![Window, Query, Channels]> {
        gather_rows::<TiledChunkRows>(device, table, index)
    }

    #[device(chip = 1)]
    pub fn store_update(
        device: &mut Device,
        update: &HbmTensor<bf16, Chip, m![Window, Query, Update]>,
        k: &HbmScalar<usize>,
        table: &mut HbmTensor<bf16, Chip, m![Chunks, Window, Query, Update]>,
    ) {
        store_update_tile::<Fast>(device, update, k, table)
    }

    #[device(chip = 1)]
    pub fn faithful_store_update(
        device: &mut Device,
        update: &HbmTensor<f32, Chip, m![Window, Query, Update]>,
        k: &HbmScalar<usize>,
        table: &mut HbmTensor<f32, Chip, m![Chunks, Window, Query, Update]>,
    ) {
        store_update_tile::<Faithful>(device, update, k, table)
    }

    fn store_update_tile<P: Precision>(
        device: &mut Device,
        update: &HbmTensor<P::Stored, Chip, m![Window, Query, Update]>,
        k: &HbmScalar<usize>,
        table: &mut HbmTensor<P::Stored, Chip, m![Chunks, Window, Query, Update]>,
    ) {
        let k = k.to_spm(&mut device.tdma);
        let update: DmTensor<P::Stored, Chip, Cluster, Slice, m![Query % 8, Update]> =
            update.to_dm(&mut device.tdma);
        update.view().to_hbm_view(
            &mut device.tdma,
            table
                .view_mut()
                .tile::<m![Chunks], 1, m![1 #{!} { Chunks::SIZE }, Window, Query, Update]>(k),
        );
    }
}
