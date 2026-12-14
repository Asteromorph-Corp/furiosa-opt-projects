//! One-pass ops on each value: precision changes and the adds of the trunk's input and recycling, with the rounding
//! torch's autocast gives them.
use super::{Lanes, Spread, Time, registers};
use crate::nn::{Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

pub mod fp32;

axes![Operands = 2];

/// `bf16(x)` of FP32 rows, rounded to nearest even between the fetch and the commit, with no vector pass.
pub struct ToBf16;

impl<'x, Cluster: M, Slice: M, Rows: M, Features: AxisName>
    Module<&'x Spread<f32, Cluster, Slice, Rows, m![Features]>> for ToBf16
{
    type Output = Spread<bf16, Cluster, Slice, Rows, m![Features]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'x Spread<f32, Cluster, Slice, Rows, m![Features]>,
    ) -> Self::Output {
        device
            .main
            .begin(rows.view())
            .fetch::<Time<Rows, Features>, Lanes<Features>>()
            .collect::<Time<Rows, Features>, Lanes<Features>>()
            .cast::<bf16, m![Features % 8 # 16]>()
            .commit_trim::<Lanes<Features>>()
            .commit()
    }
}

/// `f32(x)` of the one BF16 row `[Features]` each slice holds: exact, no vector pass.
pub struct ToFp32;

macro_rules! impl_to_fp32 {
    ([ $( $gen:ident : $bound:ident ),+ ] => $elem:ty, $ft:ty, $fp:ty, $ct:ty, $cp:ty) => {
        impl<'x, Cluster: M, Slice: M, $( $gen : $bound ),+>
            Module<&'x DmTensor<bf16, Chip, Cluster, Slice, $elem>> for ToFp32
        {
            type Output = DmTensor<f32, Chip, Cluster, Slice, $elem>;

            fn forward(
                &self,
                device: &mut Device,
                rows: &'x DmTensor<bf16, Chip, Cluster, Slice, $elem>,
            ) -> Self::Output {
                device
                    .main
                    .begin(rows.view())
                    .fetch::<$ft, $fp>()
                    .fetch_cast::<f32>()
                    .collect::<$ct, $cp>()
                    .commit_trim::<$cp>()
                    .commit()
            }
        }
    };
}

impl_to_fp32!(
    [Features: AxisName] => m![Features],
    m![Features / 16],
    m![Features % 16],
    m![Features / 8],
    m![Features % 8]
);

/// [`ToFp32`] of BF16 rows `[Rows, Columns]`, `Columns` an axis or a slice's block of one.
impl_to_fp32!(
    [Rows: M, Columns: M] => m![{ Rows }, { Columns }],
    m![{ Rows }, { Columns } / 16],
    m![{ Columns } % 16],
    m![{ Rows }, { Columns } / 8],
    m![{ Columns } % 8]
);

/// `bf16(f32(a) + f32(b))` of two BF16 rows `[Features]`: both widen as one interleaved stream and add in FP32.
pub struct AddBf16;

macro_rules! impl_add_bf16 {
    (
        [ $( $gen:ident : $bound:ident ),+ ] => $elem:ty;
        fetch($ft:ty, $fp:ty), collect($ct:ty, $cp:ty),
        unzip($ut:ty), narrow($nt:ty, $np:ty), cast($cast:ty)
    ) => {
        impl<'x, Cluster: M, Slice: M, $( $gen : $bound ),+>
            Module<(
                &'x DmTensor<bf16, Chip, Cluster, Slice, $elem>,
                &'x DmTensor<bf16, Chip, Cluster, Slice, $elem>,
            )> for AddBf16
        {
            type Output = DmTensor<bf16, Chip, Cluster, Slice, $elem>;

            fn forward(
                &self,
                device: &mut Device,
                (a, b): (
                    &'x DmTensor<bf16, Chip, Cluster, Slice, $elem>,
                    &'x DmTensor<bf16, Chip, Cluster, Slice, $elem>,
                ),
            ) -> Self::Output {
                device
                    .main
                    .begin_interleaved::<Operands, _, _, _, _, _>(a.view(), b.view())
                    .fetch::<$ft, $fp>()
                    .fetch_cast::<f32>()
                    .collect::<$ct, $cp>()
                    .vector_init()
                    .vector_intra_slice_unzip::<Operands, $ut>()
                    .vector_narrow_split::<$nt, $np>()
                    .vector_fp_zip(FpBinaryOp::AddF)
                    .vector_widen_concat::<$ut, $cp>()
                    .vector_final()
                    .cast::<bf16, $cast>()
                    .commit_trim::<$cp>()
                    .commit()
            }
        }
    };
}

impl_add_bf16!(
    [Features: AxisName] => m![Features];
    fetch(m![Features / 16, Operands], m![Features % 16]),
    collect(m![Features / 16, Operands, Features / 8 % 2], m![Features % 8]),
    unzip(m![Features / 8]),
    narrow(m![Features / 4], m![Features % 4]),
    cast(m![Features % 8 # 16])
);

/// [`AddBf16`] of two BF16 tensors `[Rows, Columns]`, `Rows` rows a slice.
impl_add_bf16!(
    [Rows: M, Columns: M] => m![{ Rows }, { Columns }];
    fetch(m![{ Rows }, { Columns } / 16, Operands], m![{ Columns } % 16]),
    collect(m![{ Rows }, { Columns } / 16, Operands, { Columns } % 16 / 8], m![{ Columns } % 8]),
    unzip(m![{ Rows }, { Columns } / 8]),
    narrow(m![{ Rows }, { Columns } / 4], m![{ Columns } % 4]),
    cast(m![{ Columns } % 8 # 16])
);

/// `f32(bf16(f32(a) + f32(b)))` of two BF16 tensors `[Rows, Columns]`: [`AddBf16`], then [`ToFp32`] of the sum, which
/// is exact.
pub struct RoundedSum;

impl<'x, Cluster: M, Slice: M, Rows: M, Columns: M>
    Module<(
        &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Columns }]>,
        &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Columns }]>,
    )> for RoundedSum
{
    type Output = DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, { Columns }]>;

    fn forward(
        &self,
        device: &mut Device,
        operands: (
            &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Columns }]>,
            &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Columns }]>,
        ),
    ) -> Self::Output {
        let (add, widen) = (AddBf16, ToFp32);
        let sum = add.forward(device, operands);
        widen.forward(device, &sum)
    }
}

/// `x + y` of two `[Rows, Features]` FP32 tensors in DM: `y` loads into the vector registers.
pub struct AddFp32;

impl<'x, Cluster: M, Slice: M, Rows: M, Features: AxisName>
    Module<(
        &'x Spread<f32, Cluster, Slice, Rows, m![Features]>,
        &'x Spread<f32, Cluster, Slice, Rows, m![Features]>,
    )> for AddFp32
{
    type Output = Spread<f32, Cluster, Slice, Rows, m![Features]>;

    fn forward(
        &self,
        device: &mut Device,
        (x, y): (
            &'x Spread<f32, Cluster, Slice, Rows, m![Features]>,
            &'x Spread<f32, Cluster, Slice, Rows, m![Features]>,
        ),
    ) -> Self::Output {
        let y: VrfTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]> =
            registers::<Time<Rows, Features>, Lanes<Features>, _, _, _, _>(device, y.view());
        add_registered::<Rows, Features, _, _, _>(device, x.view(), &y)
    }
}

/// [`AddFp32`] in chunks of `Chunk` rows so a chunk of `y` fits the vector registers.
pub struct AddFp32InChunks<Chunk>(PhantomData<Chunk>);

impl<Chunk> AddFp32InChunks<Chunk> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

type ChunkIndex<Rows, Chunk> = m![Rows / ({ Chunk })];

type Part<Rows, Chunk> = m![Rows % ({ Chunk })];

impl<'x, Cluster: M, Slice: M, Rows: AxisName, Features: AxisName, Chunk: Count>
    Module<(
        &'x DmTensor<f32, Chip, Cluster, Slice, m![Rows, Features]>,
        &'x DmTensor<f32, Chip, Cluster, Slice, m![Rows, Features]>,
    )> for AddFp32InChunks<Chunk>
{
    type Output = DmTensor<f32, Chip, Cluster, Slice, m![Rows, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        (x, y): (
            &'x DmTensor<f32, Chip, Cluster, Slice, m![Rows, Features]>,
            &'x DmTensor<f32, Chip, Cluster, Slice, m![Rows, Features]>,
        ),
    ) -> Self::Output {
        let mut output: Self::Output = DmTensor::new();
        for chunk in 0..Rows::SIZE / Chunk::SIZE {
            let part: VrfTensor<f32, Chip, Cluster, Slice, m![{ Part<Rows, Chunk> }, Features]> =
                registers::<Time<Part<Rows, Chunk>, Features>, Lanes<Features>, _, _, _, _>(
                    device,
                    y.view().tile::<
                        ChunkIndex<Rows, Chunk>,
                        1,
                        m![1 # ({ ChunkIndex<Rows, Chunk> }), { Part<Rows, Chunk> }, Features],
                    >(chunk),
                );
            let sum = add_registered::<Part<Rows, Chunk>, Features, _, _, _>(
                device,
                x.view().tile::<
                    ChunkIndex<Rows, Chunk>,
                    1,
                    m![1 # ({ ChunkIndex<Rows, Chunk> }), { Part<Rows, Chunk> }, Features],
                >(chunk),
                &part,
            );
            sum.view().to_dm_view(
                &mut device.tdma,
                output.view_mut().tile::<
                    ChunkIndex<Rows, Chunk>,
                    1,
                    m![1 #{!} ({ ChunkIndex<Rows, Chunk> }), { Part<Rows, Chunk> }, Features],
                >(chunk),
            );
        }
        output
    }
}

/// `x + y` of `[Rows, Features]` FP32 rows read from a view and `y` already in the vector registers.
fn add_registered<Rows: M, Features: AxisName, Cluster: M, Slice: M, Element: M>(
    device: &mut Device,
    x: DmTensorView<'_, f32, Chip, Cluster, Slice, Element>,
    y: &VrfTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]>,
) -> DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]> {
    device
        .main
        .begin(x)
        .fetch::<Time<Rows, Features>, Lanes<Features>>()
        .collect::<Time<Rows, Features>, Lanes<Features>>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Rows }, Features / 4], m![Features % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, y)
        .vector_widen_concat::<Time<Rows, Features>, Lanes<Features>>()
        .vector_final()
        .commit_trim::<Lanes<Features>>()
        .commit()
}

pub(crate) fn widened_registers<Rows: M, Features: AxisName, Cluster: M, Slice: M, Element: M>(
    device: &mut Device,
    view: DmTensorView<'_, bf16, Chip, Cluster, Slice, Element>,
) -> VrfTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]> {
    device
        .sub
        .begin(view)
        .fetch::<m![{ Rows }, Features / 16], m![Features % 16]>()
        .fetch_cast::<f32>()
        .collect::<Time<Rows, Features>, Lanes<Features>>()
        .to_vrf()
}

pub(crate) fn widened_feature_registers<Features: AxisName, Cluster: M, Slice: M>(
    device: &mut Device,
    row: &DmTensor<bf16, Chip, Cluster, Slice, m![Features]>,
) -> VrfTensor<f32, Chip, Cluster, Slice, m![Features]> {
    device
        .sub
        .begin(row.view())
        .fetch::<m![Features / 16], m![Features % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Features / 8], m![Features % 8]>()
        .to_vrf()
}

/// `f32(x) + r` of BF16 rows read from a view and an FP32 term `r` in the vector registers, rounded to `Output`: `bf16`
/// for the sum of two BF16 tensors under autocast, `f32` when the term is FP32 and promotes the sum.
pub struct AddWidened<Output>(PhantomData<Output>);

impl<Output> AddWidened<Output> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

macro_rules! add_widened_pass {
    ($device:expr, $x:expr, $first:expr $( ; clip $second:expr )? $( ; cast $cast:ty )?) => {
        $device
            .main
            .begin($x.view())
            .fetch::<m![{ Rows }, Features / 16], m![Features % 16]>()
            .fetch_cast::<f32>()
            .collect::<Time<Rows, Features>, Lanes<Features>>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Rows }, Features / 4], m![Features % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, $first)
            .vector_widen_concat::<Time<Rows, Features>, Lanes<Features>>()
            $( .vector_clip(ClipBinaryOpF32::Add, $second) )?
            .vector_final()
            $( .cast::<bf16, $cast>() )?
            .commit_trim::<Lanes<Features>>()
            .commit()
    };
}

macro_rules! impl_add_widened {
    ($out_scalar:ty, $out_ty:ty $( ; cast $cast:ty )?) => {
        impl<'x, 'r, Cluster: M, Slice: M, Rows: M, Features: AxisName, Term: M>
            Module<(
                &'x Spread<bf16, Cluster, Slice, Rows, m![Features]>,
                &'r VrfTensor<f32, Chip, Cluster, Slice, Term>,
            )> for AddWidened<$out_scalar>
        {
            type Output = $out_ty;

            fn forward(
                &self,
                device: &mut Device,
                (x, term): (
                    &'x Spread<bf16, Cluster, Slice, Rows, m![Features]>,
                    &'r VrfTensor<f32, Chip, Cluster, Slice, Term>,
                ),
            ) -> Self::Output {
                add_widened_pass!(device, x, term $( ; cast $cast )?)
            }
        }
    };
}

impl_add_widened!(bf16, DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Features]>; cast m![Features % 8 # 16]);
impl_add_widened!(f32, Spread<f32, Cluster, Slice, Rows, m![Features]>);

/// `(f32(x) + r) + s` in FP32 of BF16 `[Rows, Features]` rows read from a view and two FP32 terms in the vector
/// registers: two promoting adds of FP32 terms, `r` on the FP unit and `s` on the clip unit of one pass.
pub struct AddWidenedTwice;

impl<'x, 'r, Cluster: M, Slice: M, Rows: M, Features: AxisName, First: M, Second: M>
    Module<(
        &'x Spread<bf16, Cluster, Slice, Rows, m![Features]>,
        &'r VrfTensor<f32, Chip, Cluster, Slice, First>,
        &'r VrfTensor<f32, Chip, Cluster, Slice, Second>,
    )> for AddWidenedTwice
{
    type Output = DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        (x, first, second): (
            &'x Spread<bf16, Cluster, Slice, Rows, m![Features]>,
            &'r VrfTensor<f32, Chip, Cluster, Slice, First>,
            &'r VrfTensor<f32, Chip, Cluster, Slice, Second>,
        ),
    ) -> Self::Output {
        add_widened_pass!(device, x, first; clip second)
    }
}
