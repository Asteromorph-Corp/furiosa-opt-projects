//! The sums of two track tensors in the trunk: the recycled single track `s_init + s_recycle(s_norm(s))` in BF16, and
//! the FP32 sum of a pair tensor with another (`z + u`) or with its transpose (`z + zᵀ`). A pair sum walks each token's
//! row `Chunk` partners at a time, with both operands resident in DM ([`Resident`]) or streamed ([`Streamed`]).
use crate::nn::layout::{
    ChunkIndex, PairChunk, PairRow, ReadPairs, ReadTransposed, TokenRow, TokenSlices, WritePairs,
};
use crate::nn::ops::{AddBf16, AddFp32, AddFp32InChunks, ToFp32};
use crate::nn::{Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// `f32(bf16(a + b))` of two BF16 single tensors `[Tokens, Features]`.
pub struct SingleSum<Tokens>(PhantomData<Tokens>);

impl<Tokens> SingleSum<Tokens> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'x, Tokens, Features>
    Module<(
        &'x HbmTensor<bf16, Chip, m![Tokens, Features]>,
        &'x HbmTensor<bf16, Chip, m![Tokens, Features]>,
    )> for SingleSum<Tokens>
where
    Tokens: TokenSlices,
    Features: AxisName,
{
    type Output = HbmTensor<f32, Chip, m![Tokens, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        (initial, update): (
            &'x HbmTensor<bf16, Chip, m![Tokens, Features]>,
            &'x HbmTensor<bf16, Chip, m![Tokens, Features]>,
        ),
    ) -> Self::Output {
        let initial: TokenRow<bf16, Tokens, Features> = initial.to_dm(&mut device.tdma);
        let update: TokenRow<bf16, Tokens, Features> = update.to_dm(&mut device.tdma);
        // Locals, not temporaries: a borrowed constant temporary is promoted, and 0.10.0 has no MIR for it.
        let (add, widen) = (AddBf16, ToFp32);
        let sum = add.forward(device, (&initial, &update));
        let sum = widen.forward(device, &sum);
        sum.to_hbm(&mut device.tdma)
    }
}

/// Both operands whole in DM; each chunk's sum lands in a DM copy of the result, stored once at the end.
pub struct Resident;

/// Each chunk of both operands loads from HBM, and its sum stores into its place in a fresh tensor.
pub struct Streamed;

/// `x + y` in FP32 of two pair tensors `[Tokens, Partners, Features]`, walked as `Schedule` says.
pub struct PairSum<Tokens, Schedule>(PhantomData<(Tokens, Schedule)>);

impl<Tokens, Schedule> PairSum<Tokens, Schedule> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

type Operands<'x, Tokens, Partners, Features> = (
    &'x HbmTensor<f32, Chip, m![Tokens, Partners, Features]>,
    &'x HbmTensor<f32, Chip, m![Tokens, Partners, Features]>,
);

impl<'x, Tokens, Partners, Features> Module<Operands<'x, Tokens, Partners, Features>>
    for PairSum<Tokens, Resident>
where
    Tokens: TokenSlices,
    Partners: AxisName,
    Features: AxisName,
{
    type Output = HbmTensor<f32, Chip, m![Tokens, Partners, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        (x, y): Operands<'x, Tokens, Partners, Features>,
    ) -> Self::Output {
        let x: PairRow<f32, Tokens, Partners, Features> = x.to_dm(&mut device.tdma);
        let y: PairRow<f32, Tokens, Partners, Features> = y.to_dm(&mut device.tdma);
        let add = AddFp32InChunks::<Tokens::Chunk>::new();
        add.forward(device, (&x, &y)).to_hbm(&mut device.tdma)
    }
}

impl<'x, Tokens, Partners, Features> Module<Operands<'x, Tokens, Partners, Features>>
    for PairSum<Tokens, Streamed>
where
    Tokens: TokenSlices,
    Partners: AxisName,
    Features: AxisName,
{
    type Output = HbmTensor<f32, Chip, m![Tokens, Partners, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        (x, y): Operands<'x, Tokens, Partners, Features>,
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        // A local, not a temporary: a borrowed constant temporary is promoted, and 0.10.0 has no MIR for it.
        let add = AddFp32;
        for chunk in 0..Partners::SIZE / <Tokens::Chunk as M>::SIZE {
            let x: PairChunk<f32, Tokens, Partners, Features> = x
                .view()
                .tile::<ChunkIndex<Tokens, Partners>, 1, ReadPairs<Tokens, Partners, Features>>(
                    chunk,
                )
                .to_dm(&mut device.tdma);
            let y: PairChunk<f32, Tokens, Partners, Features> = y
                .view()
                .tile::<ChunkIndex<Tokens, Partners>, 1, ReadPairs<Tokens, Partners, Features>>(
                    chunk,
                )
                .to_dm(&mut device.tdma);
            let sum = add.forward(device, (&x, &y));
            sum.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<ChunkIndex<Tokens, Partners>, 1, WritePairs<Tokens, Partners, Features>>(chunk),
            );
        }
        output
    }
}

/// `z + zᵀ` in FP32 of a pair tensor `[Tokens, Partners, Features]`, walked as `Schedule` says.
pub struct Symmetrize<Tokens, Schedule>(PhantomData<(Tokens, Schedule)>);

impl<Tokens, Schedule> Symmetrize<Tokens, Schedule> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'x, Tokens, Partners, Features>
    Module<&'x HbmTensor<f32, Chip, m![Tokens, Partners, Features]>>
    for Symmetrize<Tokens, Resident>
where
    Tokens: TokenSlices,
    Partners: AxisName,
    Features: AxisName,
{
    type Output = HbmTensor<f32, Chip, m![Tokens, Partners, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        z: &'x HbmTensor<f32, Chip, m![Tokens, Partners, Features]>,
    ) -> Self::Output {
        let rows: PairRow<f32, Tokens, Partners, Features> = z.to_dm(&mut device.tdma);
        // SAFETY: `Tokens` and `Partners` have the same size, so `[Partners, Tokens]` names `z[j, i]` at `(i, j)`.
        let transposed: PairRow<f32, Tokens, Partners, Features> =
            unsafe { z.view().reshape::<Chip, m![Partners, Tokens, Features]>() }
                .to_dm(&mut device.tdma);
        let add = AddFp32InChunks::<Tokens::Chunk>::new();
        add.forward(device, (&rows, &transposed))
            .to_hbm(&mut device.tdma)
    }
}

impl<'x, Tokens, Partners, Features>
    Module<&'x HbmTensor<f32, Chip, m![Tokens, Partners, Features]>>
    for Symmetrize<Tokens, Streamed>
where
    Tokens: TokenSlices,
    Partners: AxisName,
    Features: AxisName,
{
    type Output = HbmTensor<f32, Chip, m![Tokens, Partners, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        z: &'x HbmTensor<f32, Chip, m![Tokens, Partners, Features]>,
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        // SAFETY: `Tokens` and `Partners` have the same size, so `[Partners, Tokens]` names `z[j, i]` at `(i, j)`.
        let transposed = unsafe { z.view().reshape::<Chip, m![Partners, Tokens, Features]>() };
        // A local, not a temporary: a borrowed constant temporary is promoted, and 0.10.0 has no MIR for it.
        let add = AddFp32;
        for chunk in 0..Partners::SIZE / <Tokens::Chunk as M>::SIZE {
            let rows: PairChunk<f32, Tokens, Partners, Features> = z
                .view()
                .tile::<ChunkIndex<Tokens, Partners>, 1, ReadPairs<Tokens, Partners, Features>>(
                    chunk,
                )
                .to_dm(&mut device.tdma);
            let columns: PairChunk<f32, Tokens, Partners, Features> = transposed
                .tile::<ChunkIndex<Tokens, Partners>, 1, ReadTransposed<Tokens, Partners, Features>>(chunk)
                .to_dm(&mut device.tdma);
            let sum = add.forward(device, (&rows, &columns));
            sum.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<ChunkIndex<Tokens, Partners>, 1, WritePairs<Tokens, Partners, Features>>(chunk),
            );
        }
        output
    }
}
