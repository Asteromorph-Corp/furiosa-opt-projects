//! `x + f32(y)` per element: an FP32 residual stream plus a BF16 branch output, the FP32 sum rounded once.
use super::pointwise::AddWidened;
use super::{Half, Lanes, Narrow, Spread, Time, registers};
use crate::nn::{Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

macro_rules! add_vrf_pass {
    ($device:expr, $src:expr, $vrf:expr, ($time:ty, $lanes:ty), ($narrow:ty, $half:ty)) => {
        $device
            .main
            .begin($src)
            .fetch::<$time, $lanes>()
            .collect::<$time, $lanes>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<$narrow, $half>()
            .vector_fp_binary(FpBinaryOp::AddF, $vrf)
            .vector_widen_concat::<$time, $lanes>()
            .vector_final()
            .commit_trim::<$lanes>()
            .commit()
    };
    ($device:expr, $src:expr, $vrf:expr, ($time:ty, $lanes:ty), ($narrow:ty, $half:ty) => $dst:expr) => {
        $device
            .main
            .begin($src)
            .fetch::<$time, $lanes>()
            .collect::<$time, $lanes>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<$narrow, $half>()
            .vector_fp_binary(FpBinaryOp::AddF, $vrf)
            .vector_widen_concat::<$time, $lanes>()
            .vector_final()
            .commit_trim::<$lanes>()
            .commit_view($dst)
    };
}

/// The residual add of a stream in HBM: the stream loads into the layout of the branch output.
pub struct Add;

impl<'x, Tokens: AxisName, Features: AxisName, Cluster: M, Slice: M, Rows: M>
    Module<(
        &'x HbmTensor<f32, Chip, m![Tokens, Features]>,
        Spread<bf16, Cluster, Slice, Rows, m![Features]>,
    )> for Add
{
    type Output = Spread<f32, Cluster, Slice, Rows, m![Features]>;

    fn forward(
        &self,
        device: &mut Device,
        (stream, branch): (
            &'x HbmTensor<f32, Chip, m![Tokens, Features]>,
            Spread<bf16, Cluster, Slice, Rows, m![Features]>,
        ),
    ) -> Self::Output {
        let stream: Spread<f32, Cluster, Slice, Rows, m![Features]> =
            stream.to_dm(&mut device.tdma);
        let branch = branch_registers::<Rows, Features, _, _, _>(device, branch.view());
        add_vrf_pass!(
            device,
            stream.view(),
            &branch,
            (Time<Rows, Features>, Lanes<Features>),
            (Narrow<Rows, Features>, Half<Features>)
        )
    }
}

type ChunkIndex<Rows, Chunk> = m![{ Rows } / ({ Chunk })];

type Part<Rows, Chunk> = m![{ Rows } % ({ Chunk })];

type ReadChunk<Rows, Chunk, Features> =
    m![1 # ({ ChunkIndex<Rows, Chunk> }), { Part<Rows, Chunk> }, Features];

type WriteChunk<Rows, Chunk, Features> =
    m![1 #{!} ({ ChunkIndex<Rows, Chunk> }), { Part<Rows, Chunk> }, Features];

/// The residual add of a stream already in DM, `Chunk` rows of each slice at a time.
pub(crate) struct AddInChunks<Chunk>(pub(crate) PhantomData<Chunk>);

impl<'x, Chunk: Count, Features: AxisName, Cluster: M, Slice: M, Rows: M>
    Module<(
        &'x Spread<f32, Cluster, Slice, Rows, m![Features]>,
        Spread<bf16, Cluster, Slice, Rows, m![Features]>,
    )> for AddInChunks<Chunk>
{
    type Output = Spread<f32, Cluster, Slice, Rows, m![Features]>;

    fn forward(
        &self,
        device: &mut Device,
        (stream, branch): (
            &'x Spread<f32, Cluster, Slice, Rows, m![Features]>,
            Spread<bf16, Cluster, Slice, Rows, m![Features]>,
        ),
    ) -> Self::Output {
        let mut sum: Spread<f32, Cluster, Slice, Rows, m![Features]> = DmTensor::new();
        for chunk in 0..Rows::SIZE / Chunk::SIZE {
            let part = branch
                .view()
                .tile::<ChunkIndex<Rows, Chunk>, 1, ReadChunk<Rows, Chunk, Features>>(chunk);
            let branch = branch_registers::<Part<Rows, Chunk>, Features, _, _, _>(device, part);
            let stream = stream
                .view()
                .tile::<ChunkIndex<Rows, Chunk>, 1, ReadChunk<Rows, Chunk, Features>>(chunk);
            let sum = sum
                .view_mut()
                .tile::<ChunkIndex<Rows, Chunk>, 1, WriteChunk<Rows, Chunk, Features>>(chunk);
            add_vrf_pass!(
                device,
                stream,
                &branch,
                (Time<Part<Rows, Chunk>, Features>, Lanes<Features>),
                (Narrow<Part<Rows, Chunk>, Features>, Half<Features>) => sum
            );
        }
        sum
    }
}

fn branch_registers<Rows: M, Features: AxisName, Cluster: M, Slice: M, Element: M>(
    device: &mut Device,
    branch: DmTensorView<'_, bf16, Chip, Cluster, Slice, Element>,
) -> VrfTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]> {
    device
        .sub
        .begin(branch)
        .fetch::<m![{ Rows }, Features / 16], m![Features % 16]>()
        .fetch_cast::<f32>()
        .collect::<Time<Rows, Features>, Lanes<Features>>()
        .to_vrf()
}

axes![Operands = 2];

/// `x + f32(u)` of an FP32 stream and a BF16 update in the same placement: the update widens by a fetch cast in the sub
/// context, then both are added as one interleaved stream, one FP32 rounding. Same values as [`Add`], another image.
pub struct AddZipped;

macro_rules! impl_add_zipped {
    ($($row:ident : M,)? => $elem:ty, $wfetch:ty, $wcollect:ty, $ifetch:ty, $icollect:ty, $unzip:ty) => {
        impl<'x, Cluster: M, Slice: M, $($row: M,)? Features: AxisName>
            Module<(
                &'x DmTensor<f32, Chip, Cluster, Slice, $elem>,
                &'x DmTensor<bf16, Chip, Cluster, Slice, $elem>,
            )> for AddZipped
        {
            type Output = DmTensor<f32, Chip, Cluster, Slice, $elem>;

            fn forward(
                &self,
                device: &mut Device,
                (stream, update): (
                    &'x DmTensor<f32, Chip, Cluster, Slice, $elem>,
                    &'x DmTensor<bf16, Chip, Cluster, Slice, $elem>,
                ),
            ) -> Self::Output {
                let update: DmTensor<f32, Chip, Cluster, Slice, $elem> = device
                    .sub
                    .begin(update.view())
                    .fetch::<$wfetch, m![Features % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<$wcollect, m![Features % 8]>()
                    .commit_trim::<m![Features % 8]>()
                    .commit();
                device
                    .main
                    .begin_interleaved::<Operands, _, _, _, _, _>(stream.view(), update.view())
                    .fetch::<$ifetch, m![Features % 32]>()
                    .collect::<$icollect, m![Features % 8]>()
                    .vector_init()
                    .vector_intra_slice_unzip::<Operands, $unzip>()
                    .vector_clip_zip(ClipBinaryOpF32::Add)
                    .vector_final()
                    .commit_trim::<m![Features % 8]>()
                    .commit()
            }
        }
    };
}

impl_add_zipped!(
    => m![Features],
    m![Features / 16],
    m![Features / 8],
    m![Features / 32, Operands],
    m![Features / 32, Operands, Features % 32 / 8],
    m![Features / 32, Features % 32 / 8]
);

impl_add_zipped!(
    Rows: M, => m![{ Rows }, Features],
    m![{ Rows }, Features / 16],
    m![{ Rows }, Features / 8],
    m![{ Rows }, Features / 32, Operands],
    m![{ Rows }, Features / 32, Operands, Features % 32 / 8],
    m![{ Rows }, Features / 32, Features % 32 / 8]
);

/// `x + f32(u)` of the `Values` FP32 values of each slice and their BF16 update, widened into the vector registers
/// first.
pub(crate) fn add_update<Values: M, Lanes: AxisName, Cluster: M, Slice: M, Stream: M, Update: M>(
    device: &mut Device,
    stream: DmTensorView<'_, f32, Chip, Cluster, Slice, Stream>,
    update: DmTensorView<'_, bf16, Chip, Cluster, Slice, Update>,
) -> DmTensor<f32, Chip, Cluster, Slice, Values> {
    let update = update_registers::<Values, Lanes, _, _, _>(device, update);
    add_vrf_pass!(
        device,
        stream,
        &update,
        (m![{ Values } / 8], m![Lanes % 8]),
        (m![{ Values } / 4], m![Lanes % 4])
    )
}

/// [`add_update`] of a slice's values `[Run]` in chunks `Chunk` that fit the vector registers.
pub(crate) fn add_update_in_chunks<
    Index: M + Count,
    Chunk: M,
    Lanes: AxisName,
    Cluster: M,
    Slice: M,
>(
    device: &mut Device,
    stream: &DmTensor<f32, Chip, Cluster, Slice, m![Lanes]>,
    update: &DmTensor<bf16, Chip, Cluster, Slice, m![Lanes]>,
) -> DmTensor<f32, Chip, Cluster, Slice, m![Lanes]> {
    let mut sum: DmTensor<f32, Chip, Cluster, Slice, m![Lanes]> = DmTensor::new();
    for chunk in 0..<Index as M>::SIZE {
        let part = update_registers::<Chunk, Lanes, _, _, _>(
            device,
            update
                .view()
                .tile::<Index, 1, m![1 # ({ Index }), { Chunk }]>(chunk),
        );
        add_vrf_pass!(
            device,
            stream
                .view()
                .tile::<Index, 1, m![1 # ({ Index }), { Chunk }]>(chunk),
            &part,
            (m![{ Chunk } / 8], m![Lanes % 8]),
            (m![{ Chunk } / 4], m![Lanes % 4]) => sum
                .view_mut()
                .tile::<Index, 1, m![1 #{!} ({ Index }), { Chunk }]>(chunk)
        );
    }
    sum
}

fn update_registers<Values: M, Lanes: AxisName, Cluster: M, Slice: M, Element: M>(
    device: &mut Device,
    update: DmTensorView<'_, bf16, Chip, Cluster, Slice, Element>,
) -> VrfTensor<f32, Chip, Cluster, Slice, Values> {
    device
        .sub
        .begin(update)
        .fetch::<m![{ Values } / 16], m![Lanes % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Values } / 8], m![Lanes % 8]>()
        .to_vrf()
}

/// `x + f32(u)` of an FP32 stream and a BF16 update, `Rows` rows of `Features` a slice: the update widens to FP32 in
/// DM, then both add by the FP ALU in four-lane halves, one FP32 rounding. Same values as [`Add`], another image.
pub struct AddHalves;

impl<'x, Cluster: M, Slice: M, Rows: M, Features: AxisName>
    Module<(
        &'x DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]>,
        &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Features]>,
    )> for AddHalves
{
    type Output = DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        (stream, update): (
            &'x DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]>,
            &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Features]>,
        ),
    ) -> Self::Output {
        let update: DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]> = device
            .sub
            .begin(update.view())
            .fetch::<m![{ Rows }, Features / 16], m![Features % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Rows }, Features / 8], m![Features % 8]>()
            .commit_trim::<m![Features % 8]>()
            .commit();
        add_halves::<Rows, m![Features], _, _>(device, stream, &update)
    }
}

/// `x + y` of two FP32 tensors `[Rows, Columns]` in the same placement, added by the FP ALU in four-lane halves.
impl<'x, Cluster: M, Slice: M, Rows: M, Columns: M>
    Module<(
        &'x DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, { Columns }]>,
        &'x DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, { Columns }]>,
    )> for AddHalves
{
    type Output = DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, { Columns }]>;

    fn forward(
        &self,
        device: &mut Device,
        (x, y): (
            &'x DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, { Columns }]>,
            &'x DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, { Columns }]>,
        ),
    ) -> Self::Output {
        add_halves::<Rows, Columns, _, _>(device, x, y)
    }
}

/// `x + y` of two FP32 tensors, read as one interleaved stream and added by the FP ALU in four-lane halves.
fn add_halves<Rows: M, Columns: M, Cluster: M, Slice: M>(
    device: &mut Device,
    x: &DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, { Columns }]>,
    y: &DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, { Columns }]>,
) -> DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, { Columns }]> {
    device
        .main
        .begin_interleaved::<Operands, _, _, _, _, _>(x.view(), y.view())
        .fetch::<m![{ Rows }, { Columns } / 8, Operands], m![{ Columns } % 8]>()
        .collect::<m![{ Rows }, { Columns } / 8, Operands], m![{ Columns } % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Operands, m![{ Rows }, { Columns } / 8]>()
        .vector_narrow_split::<m![{ Rows }, { Columns } / 4], m![{ Columns } % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![{ Rows }, { Columns } / 8], m![{ Columns } % 8]>()
        .vector_final()
        .commit_trim::<m![{ Columns } % 8]>()
        .commit()
}

/// `x + (f32(u) + b)` of an FP32 stream, a BF16 update and an FP32 bias `[Features]` held in HBM: torch's FP32 `z + (u
/// + b)` for a projection whose bias the kernel adds after the BF16 product. Two FP32 roundings.
pub struct AddBiasedUpdate<'b, Features: AxisName> {
    bias: &'b HbmTensor<f32, Chip, m![Features]>,
}

impl<'b, Features: AxisName> AddBiasedUpdate<'b, Features> {
    pub fn new(bias: &'b HbmTensor<f32, Chip, m![Features]>) -> Self {
        Self { bias }
    }
}

impl<'x, Cluster: M, Slice: M, Rows: M, Features: AxisName>
    Module<(
        &'x DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]>,
        &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Features]>,
    )> for AddBiasedUpdate<'_, Features>
{
    type Output = DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        (stream, update): (
            &'x DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]>,
            &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Features]>,
        ),
    ) -> Self::Output {
        let bias: DmTensor<f32, Chip, Cluster, Slice, m![Features]> = self.bias.to_dm(&mut device.tdma);
        let bias: VrfTensor<f32, Chip, Cluster, Slice, m![Features]> =
            registers::<m![Features / 8], Lanes<Features>, _, _, _, _>(device, bias.view());
        let widen = AddWidened::<f32>::new();
        let update = widen.forward(device, (update, &bias));
        add_halves::<Rows, m![Features], _, _>(device, stream, &update)
    }
}
