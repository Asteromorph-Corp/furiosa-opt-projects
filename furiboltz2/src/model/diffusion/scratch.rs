//! Buffers the sampler's launches pass to each other, allocated once per sampling call.
use super::shape::{Chip, Hbm};
use eyre::Result;
use furiosa_opt_std::prelude::*;

/// T tensor that converts to another tensor type naming the same bytes.
pub trait Relabel<T> {
    /// The same bytes as `T`.
    ///
    /// # Safety
    /// Both mappings must lay the elements out in the same order.
    unsafe fn relabel(self) -> T;
}

impl<D: Scalar, E: M, E2: M> Relabel<HbmTensor<D, Chip, E2>> for HbmTensor<D, Chip, E> {
    unsafe fn relabel(self) -> HbmTensor<D, Chip, E2> {
        unsafe { self.reshape::<Chip, E2>() }
    }
}

/// One HBM buffer that two kernels name with different types `T` and `U` for the same bytes; [`Self::first`] and
/// [`Self::second`] lend it under either name without moving data.
pub struct SameBytes<T, U> {
    named: Named<T, U>,
}

enum Named<T, U> {
    First(T),
    Second(U),
    Switching,
}

impl<T: Relabel<U>, U: Relabel<T>> SameBytes<T, U> {
    /// `tensor`, to be lent as `T` or `U`.
    ///
    /// # Safety
    /// `T` and `U` must lay the elements out in the same order.
    pub unsafe fn new(tensor: T) -> Self {
        Self { named: Named::First(tensor) }
    }

    pub fn first(&mut self) -> &mut T {
        if let Named::Second(_) = self.named {
            let Named::Second(b) = std::mem::replace(&mut self.named, Named::Switching) else { unreachable!() };
            self.named = Named::First(unsafe { b.relabel() });
        }
        match &mut self.named {
            Named::First(a) => a,
            _ => unreachable!("a switch always completes"),
        }
    }

    pub fn second(&mut self) -> &mut U {
        if let Named::First(_) = self.named {
            let Named::First(a) = std::mem::replace(&mut self.named, Named::Switching) else { unreachable!() };
            self.named = Named::Second(unsafe { a.relabel() });
        }
        match &mut self.named {
            Named::Second(b) => b,
            _ => unreachable!("a switch always completes"),
        }
    }
}

impl<T: Hbm + Relabel<U>, U: Relabel<T>> SameBytes<T, U> {
    /// T zeroed buffer.
    ///
    /// # Safety
    /// As [`Self::new`].
    pub async unsafe fn zeros(device: &mut Device) -> Result<Self> {
        Ok(unsafe { Self::new(T::zeros(device).await?) })
    }
}
