//! Host-side value vectors: FP32 checkpoint values rounded to BF16 for upload, and FP32 values written to disk.
use eyre::Result;
use furiosa_opt_std::prelude::*;
use std::cell::RefCell;
use std::ops::Deref;
use std::path::Path;

/// Each FP32 value rounded to the nearest BF16, ties to even (`bf16::from_f32`).
pub(crate) fn bf16_values(values: impl AsRef<[f32]>) -> Vec<bf16> {
    values
        .as_ref()
        .iter()
        .map(|&value| bf16::from_f32(value))
        .collect()
}

/// Writes `values` as little-endian FP32 bytes to `directory/name.f32`, creating the directory.
pub(crate) fn write_f32_file(directory: &Path, name: &str, values: &[f32]) -> Result<()> {
    std::fs::create_dir_all(directory)?;
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    std::fs::write(directory.join(format!("{name}.f32")), bytes)?;
    Ok(())
}

/// An HBM tensor whose values a kernel may read under another mapping of the same size.
pub trait HbmValues: Sized {
    type Element: Scalar;

    /// The same values under `Mapping`.
    fn relabel<Mapping: M>(self) -> HbmTensor<Self::Element, m![1], Mapping>;

    /// The values of `tensor`, read under this type's mapping.
    fn relabeled<Mapping: M>(tensor: HbmTensor<Self::Element, m![1], Mapping>) -> Self;

    /// The same values under `Mapping`, borrowed for a kernel that reads a view.
    fn view_as<Mapping: M>(&self) -> HbmTensorView<'_, Self::Element, m![1], Mapping>
    where
        Self::Element: MaterializableScalar;

    fn bytes() -> usize;
}

impl<D: Scalar, Values: M> HbmValues for HbmTensor<D, m![1], Values> {
    type Element = D;

    fn relabel<Mapping: M>(self) -> HbmTensor<D, m![1], Mapping> {
        const { assert!(<Values as M>::SIZE == <Mapping as M>::SIZE) };
        // SAFETY: both mappings name the same number of values in row-major order.
        unsafe { self.reshape() }
    }

    fn relabeled<Mapping: M>(tensor: HbmTensor<D, m![1], Mapping>) -> Self {
        tensor.relabel()
    }

    fn view_as<Mapping: M>(&self) -> HbmTensorView<'_, D, m![1], Mapping>
    where
        D: MaterializableScalar,
    {
        const { assert!(<Values as M>::SIZE == <Mapping as M>::SIZE) };
        // SAFETY: as in `relabel`; the view borrows the tensor, so no handle under the old mapping writes meanwhile.
        unsafe { self.view().reshape() }
    }

    fn bytes() -> usize {
        Self::size()
    }
}

/// `values` uploaded as an HBM tensor of `Mapping`, which holds exactly as many.
pub(crate) async fn upload<D: MaterializableScalar, Mapping: M>(
    device: &mut Device,
    values: Vec<D>,
) -> Result<HbmTensor<D, m![1], Mapping>> {
    eyre::ensure!(values.len() == Mapping::SIZE, "upload shape: {} values for {}", values.len(), Mapping::SIZE);
    Ok(HostTensor::<D, Mapping>::from_vec(values)
        .to_hbm(&mut device.pdma)
        .await?)
}

/// FP32 `values` rounded to BF16 and uploaded as an HBM tensor of `Mapping`.
pub(crate) async fn upload_bf16<Mapping: M>(
    device: &mut Device,
    values: impl AsRef<[f32]>,
) -> Result<HbmTensor<bf16, m![1], Mapping>> {
    upload(device, bf16_values(values)).await
}

/// Allocates a zero-initialized FP32 tensor in HBM under `Mapping`.
pub(crate) async fn zeros_f32<Mapping: M>(device: &mut Device) -> Result<HbmTensor<f32, m![1], Mapping>> {
    upload(device, vec![0.0; Mapping::SIZE]).await
}

/// Allocates a zero-initialized BF16 tensor in HBM under `Mapping`.
pub(crate) async fn zeros_bf16<Mapping: M>(device: &mut Device) -> Result<HbmTensor<bf16, m![1], Mapping>> {
    upload(device, vec![bf16::from_f32(0.0); Mapping::SIZE]).await
}

/// A value taken from its owner, which gets it back when this drops, on error paths too.
pub struct Lent<'a, T> {
    value: Option<T>,
    give_back: Option<Box<dyn FnOnce(T) + 'a>>,
}

impl<'a, T> Lent<'a, T> {
    /// `value`, which `give_back` returns to its owner.
    pub fn new(value: T, give_back: impl FnOnce(T) + 'a) -> Self {
        Self {
            value: Some(value),
            give_back: Some(Box::new(give_back)),
        }
    }
}

impl<T> Deref for Lent<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.value.as_ref().expect("a lent value is held until dropped")
    }
}

impl<T> Drop for Lent<'_, T> {
    fn drop(&mut self) {
        if let (Some(value), Some(give_back)) = (self.value.take(), self.give_back.take()) {
            give_back(value);
        }
    }
}

/// The tensor in `cell`, lent under `Mapping` for a kernel that names its axes otherwise; `owner` names it in the
/// error when the cell is empty.
pub(crate) fn lend<'a, S: HbmValues + 'a, Mapping: M>(
    cell: &'a RefCell<Option<S>>,
    owner: &str,
) -> Result<Lent<'a, HbmTensor<S::Element, m![1], Mapping>>> {
    let value = cell
        .try_borrow_mut()?
        .take()
        .ok_or_else(|| eyre::eyre!("{owner} missing or already checked out"))?;
    Ok(Lent::new(value.relabel(), move |value| {
        cell.replace(Some(HbmValues::relabeled(value)));
    }))
}
