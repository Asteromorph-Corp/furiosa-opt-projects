//! Gating: `bf16(sigmoid(x))`, the product `bf16(a · b)` of two BF16 tensors, and the gate `bf16(bf16(sigmoid(g)) · x)`
//! they make together. Each computes in FP32 and rounds once.
use crate::nn::{Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

axes![Operands = 2];

/// `bf16(sigmoid(x))` of each value of `[Rows, Columns]` rows read from a view, in FP32, rounded once.
pub struct Sigmoid<Rows, Columns> {
    rows: PhantomData<(Rows, Columns)>,
}

impl<Rows, Columns> Sigmoid<Rows, Columns> {
    pub fn new() -> Self {
        Self { rows: PhantomData }
    }
}

impl<'x, Cluster: M, Slice: M, Rows: M, Columns: AxisName, Element: M>
    Module<DmTensorView<'x, bf16, Chip, Cluster, Slice, Element>> for Sigmoid<Rows, Columns>
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Columns]>;

    fn forward(
        &self,
        device: &mut Device,
        x: DmTensorView<'x, bf16, Chip, Cluster, Slice, Element>,
    ) -> Self::Output {
        device
            .main
            .begin(x)
            .fetch::<m![{ Rows }, Columns / 16], m![Columns % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Rows }, Columns / 8], m![Columns % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Rows }, Columns / 4], m![Columns % 4]>()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_widen_concat::<m![{ Rows }, Columns / 8], m![Columns % 8]>()
            .vector_final()
            .cast::<bf16, m![Columns % 8 # 16]>()
            .commit_trim::<m![Columns % 8]>()
            .commit()
    }
}

pub struct Interleaved;

pub struct Registered;

/// `bf16(a · b)` of each pair of values of two `[Rows, Columns]` BF16 tensors, multiplied in FP32 and rounded once.
pub struct Multiply<Rows, Form> {
    rows: PhantomData<(Rows, Form)>,
}

impl<Rows, Form> Multiply<Rows, Form> {
    pub fn new() -> Self {
        Self { rows: PhantomData }
    }
}

pub(crate) type Operands2<'x, Cluster, Slice, Rows, Columns> = (
    &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Columns]>,
    &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Columns]>,
);

macro_rules! impl_multiply_interleaved {
    (
        [ $( $gen:ident : $bound:ident ),+ ], $input:ty, $target:ty => $out:ty;
        fetch($ft:ty, $fp:ty) $( $cast:ident )?, collect($ct:ty, $cp:ty),
        unzip($ut:ty), narrow($nt:ty, $np:ty), cast($out_cast:ty)
    ) => {
        impl<'x, Cluster: M, Slice: M, Rows: M, $( $gen : $bound ),+>
            Module<$input> for $target
        {
            type Output = DmTensor<bf16, Chip, Cluster, Slice, $out>;

            fn forward(&self, device: &mut Device, (a, b): $input) -> Self::Output {
                device
                    .main
                    .begin_interleaved::<Operands, _, _, _, _, _>(a.view(), b.view())
                    .fetch::<$ft, $fp>()
                    $( .$cast::<f32>() )?
                    .collect::<$ct, $cp>()
                    .vector_init()
                    .vector_intra_slice_unzip::<Operands, $ut>()
                    .vector_narrow_split::<$nt, $np>()
                    .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
                    .vector_widen_concat::<$ut, $cp>()
                    .vector_final()
                    .cast::<bf16, $out_cast>()
                    .commit_trim::<$cp>()
                    .commit()
            }
        }
    };
}

macro_rules! impl_multiply_registered {
    (
        [ $( $gen:ident : $bound:ident ),+ ], $input:ty, $target:ty => $out:ty;
        vrf($vrf_elem:ty, $bft:ty, $bct:ty),
        stream($aft:ty, $act:ty, $ant:ty),
        packets($fp:ty, $cp:ty, $np:ty, $out_cast:ty)
    ) => {
        impl<'x, Cluster: M, Slice: M, Rows: M, $( $gen : $bound ),+>
            Module<$input> for $target
        {
            type Output = DmTensor<bf16, Chip, Cluster, Slice, $out>;

            fn forward(&self, device: &mut Device, (a, b): $input) -> Self::Output {
                let b: VrfTensor<f32, Chip, Cluster, Slice, $vrf_elem> = device
                    .sub
                    .begin(b.view())
                    .fetch::<$bft, $fp>()
                    .fetch_cast::<f32>()
                    .collect::<$bct, $cp>()
                    .to_vrf();
                device
                    .main
                    .begin(a.view())
                    .fetch::<$aft, $fp>()
                    .fetch_cast::<f32>()
                    .collect::<$act, $cp>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<$ant, $np>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &b)
                    .vector_widen_concat::<$act, $cp>()
                    .vector_final()
                    .cast::<bf16, $out_cast>()
                    .commit_trim::<$cp>()
                    .commit()
            }
        }
    };
}

impl_multiply_interleaved!(
    [Columns: AxisName],
    Operands2<'x, Cluster, Slice, Rows, Columns>,
    Multiply<Rows, Interleaved> => m![{ Rows }, Columns];
    fetch(m![{ Rows }, Columns / 16, Operands], m![Columns % 16]) fetch_cast,
    collect(m![{ Rows }, Columns / 16, Operands, Columns % 16 / 8], m![Columns % 8]),
    unzip(m![{ Rows }, Columns / 8]),
    narrow(m![{ Rows }, Columns / 4], m![Columns % 4]),
    cast(m![Columns % 8 # 16])
);

impl_multiply_registered!(
    [Columns: AxisName],
    Operands2<'x, Cluster, Slice, Rows, Columns>,
    Multiply<Rows, Registered> => m![{ Rows }, Columns];
    vrf(m![{ Rows }, Columns], m![{ Rows }, Columns / 16], m![{ Rows }, Columns / 8]),
    stream(m![{ Rows }, Columns / 16], m![{ Rows }, Columns / 8], m![{ Rows }, Columns / 4]),
    packets(m![Columns % 16], m![Columns % 8], m![Columns % 4], m![Columns % 8 # 16])
);

/// The operands' columns are a slice's block of an axis, the mapping `Columns`, read as `Form` says.
pub struct Block<Columns, Form>(PhantomData<(Columns, Form)>);

pub(crate) type BlockOperands<'x, D, Cluster, Slice, Rows, Columns> = (
    &'x DmTensor<D, Chip, Cluster, Slice, m![{ Rows }, { Columns }]>,
    &'x DmTensor<D, Chip, Cluster, Slice, m![{ Rows }, { Columns }]>,
);

/// [`Multiply`] of BF16 operands whose columns are a block, read as one interleaved stream.
impl_multiply_interleaved!(
    [Columns: M],
    BlockOperands<'x, bf16, Cluster, Slice, Rows, Columns>,
    Multiply<Rows, Block<Columns, Interleaved>> => m![{ Rows }, { Columns }];
    fetch(m![{ Rows }, { Columns } / 16, Operands], m![{ Columns } % 16]) fetch_cast,
    collect(m![{ Rows }, { Columns } / 16, Operands, { Columns } % 16 / 8], m![{ Columns } % 8]),
    unzip(m![{ Rows }, { Columns } / 8]),
    narrow(m![{ Rows }, { Columns } / 4], m![{ Columns } % 4]),
    cast(m![{ Columns } % 8 # 16])
);

/// [`Multiply`] of FP32 operands, the columns a block, read as one interleaved stream: the product in FP32, rounded
/// once.
impl_multiply_interleaved!(
    [Columns: M],
    BlockOperands<'x, f32, Cluster, Slice, Rows, Columns>,
    Multiply<Rows, Block<Columns, Interleaved>> => m![{ Rows }, { Columns }];
    fetch(m![{ Rows }, { Columns } / 8, Operands], m![{ Columns } % 8]),
    collect(m![{ Rows }, { Columns } / 8, Operands], m![{ Columns } % 8]),
    unzip(m![{ Rows }, { Columns } / 8]),
    narrow(m![{ Rows }, { Columns } / 4], m![{ Columns } % 4]),
    cast(m![{ Columns } % 8 # 16])
);

/// [`Multiply`] of BF16 operands whose columns are a block, the second widened into the vector registers first; it may
/// lack some of the first's rows (`Shared`) and is then the same for each of them.
impl_multiply_registered!(
    [Shared: M, Columns: M],
    (
        &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, { Columns }]>,
        &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Shared }, { Columns }]>,
    ),
    Multiply<Rows, Block<Columns, Registered>> => m![{ Rows }, { Columns }];
    vrf(m![{ Shared }, { Columns }], m![{ Shared }, { Columns } / 16], m![{ Shared }, { Columns } / 8]),
    stream(m![{ Rows }, { Columns } / 16], m![{ Rows }, { Columns } / 8], m![{ Rows }, { Columns } / 4]),
    packets(m![{ Columns } % 16], m![{ Columns } % 8], m![{ Columns } % 4], m![{ Columns } % 8 # 16])
);

/// `bf16(bf16(sigmoid(g)) · x)`: the gate `g`, read from a view, applied to `x` `[Rows, Columns]`.
pub struct SigmoidGate<Rows, Columns, Form> {
    rows: PhantomData<(Rows, Columns, Form)>,
}

impl<Rows, Columns, Form> SigmoidGate<Rows, Columns, Form> {
    pub fn new() -> Self {
        Self { rows: PhantomData }
    }
}

impl<'g, 'x, Cluster, Slice, Rows, Columns, Element, Form>
    Module<(
        DmTensorView<'g, bf16, Chip, Cluster, Slice, Element>,
        &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Columns]>,
    )> for SigmoidGate<Rows, Columns, Form>
where
    Cluster: M,
    Slice: M,
    Rows: M,
    Columns: AxisName,
    Element: M,
    Multiply<Rows, Form>: for<'a> Module<
            Operands2<'a, Cluster, Slice, Rows, Columns>,
            Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Columns]>,
        >,
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Columns]>;

    fn forward(
        &self,
        device: &mut Device,
        (gate, x): (
            DmTensorView<'g, bf16, Chip, Cluster, Slice, Element>,
            &'x DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Columns]>,
        ),
    ) -> Self::Output {
        let sigmoid = Sigmoid::<Rows, Columns>::new();
        let gate = sigmoid.forward(device, gate);
        let multiply = Multiply::<Rows, Form>::new();
        multiply.forward(device, (&gate, x))
    }
}
