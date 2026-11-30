//! Traits for vectors of pointers.

mod const_ptr;
mod mut_ptr;

pub use const_ptr::*;
pub use mut_ptr::*;

use crate::simd::{Mask, Simd};

/// Creates pointers with the given addresses and no provenance.
///
/// Equivalent to calling [`core::ptr::without_provenance`] on each element.
#[inline]
pub fn without_provenance<T, const N: usize>(addr: Simd<usize, N>) -> Simd<*const T, N> {
    Simd::from_array(core::array::from_fn(|lane| {
        core::ptr::without_provenance::<T>(addr.as_array()[lane])
    }))
}

/// Creates mutable pointers with the given addresses and no provenance.
///
/// Equivalent to calling [`core::ptr::without_provenance_mut`] on each element.
#[inline]
pub fn without_provenance_mut<T, const N: usize>(addr: Simd<usize, N>) -> Simd<*mut T, N> {
    Simd::from_array(core::array::from_fn(|lane| {
        core::ptr::without_provenance_mut::<T>(addr.as_array()[lane])
    }))
}

/// Converts addresses back to pointers, picking up some previously "exposed" provenance.
///
/// Equivalent to calling [`core::ptr::with_exposed_provenance`] on each element.
#[inline]
pub fn with_exposed_provenance<T, const N: usize>(addr: Simd<usize, N>) -> Simd<*const T, N> {
    // SAFETY: addr is a vector of usize
    unsafe { core::intrinsics::simd::simd_with_exposed_provenance(addr) }
}

/// Converts addresses back to mutable pointers, picking up some previously "exposed" provenance.
///
/// Equivalent to calling [`core::ptr::with_exposed_provenance_mut`] on each element.
#[inline]
pub fn with_exposed_provenance_mut<T, const N: usize>(addr: Simd<usize, N>) -> Simd<*mut T, N> {
    // SAFETY: addr is a vector of usize
    unsafe { core::intrinsics::simd::simd_with_exposed_provenance(addr) }
}

/// Projects a SIMD vector of pointers to a struct onto one of its fields.
///
/// The field's byte offset is computed with [`core::mem::offset_of!`], then
/// added independently to every pointer. The result type is inferred from the
/// surrounding context:
///
/// ```ignore
/// let field_ptrs: Simd<*const u64, 4> = simd_field_ptr!(record_ptrs, Record, value);
/// ```
///
/// The input must be a vector of pointers to `$parent`. This macro does not
/// dereference or validate those pointers. Any later access must still obey
/// the usual raw-pointer validity and alignment requirements. In particular,
/// fields of packed structs may be unaligned and require unaligned access.
/// The parent and projected field must be sized; SIMD pointer casts currently
/// support only zero-sized pointer metadata.
///
/// Enum variant fields are also supported when the caller enables the nightly
/// `offset_of_enum` feature, for example `simd_field_ptr!(ptrs, Message, Number.0)`.
/// Such a projected pointer may only be dereferenced in lanes whose enum value
/// actually matches that variant. Use `simd_ptr_matches` to build that mask.
///
/// The pointer casts and wrapping byte offsets preserve the provenance of each
/// input pointer.
#[macro_export]
macro_rules! simd_field_ptr {
    ($base:expr, $parent:ty, $($field:tt)+) => {{
        use $crate::simd::ptr::{SimdConstPtr as _, SimdMutPtr as _};

        let __simd_field_base = $base;
        let __simd_field_offset = core::mem::offset_of!($parent, $($field)+);
        __simd_field_base
            .cast::<u8>()
            .wrapping_add($crate::simd::Simd::splat(__simd_field_offset))
            .cast()
    }};
}

/// Evaluates a predicate on each value referenced by a SIMD vector of pointers.
///
/// The predicate is called once per lane, in lane order, and its results are
/// returned as a SIMD mask. This is a scalar fallback for operations such as
/// enum pattern matching, where inspecting a discriminant as raw SIMD bits
/// would rely on Rust enum layout or niche-optimization details.
///
/// # Safety
///
/// Every pointer must be non-null, correctly aligned, and point to a live,
/// initialized value of type `T` for the duration of this call. Pointers may
/// alias because this function only creates shared references.
///
/// # Examples
///
/// ```ignore
/// enum Message {
///     Empty,
///     Number(u32),
///     Text(&'static str),
/// }
///
/// let numbers = unsafe {
///     simd_ptr_matches(message_ptrs, |message| matches!(message, Message::Number(_)))
/// };
/// assert_eq!(numbers.to_array(), [false, true, false, true]);
/// ```
#[inline]
#[must_use = "method returns a mask and does not mutate the original value"]
pub unsafe fn simd_ptr_matches<T, const N: usize>(
    pointers: Simd<*const T, N>,
    mut predicate: impl FnMut(&T) -> bool,
) -> Mask<isize, N> {
    // Borrow the packed SIMD storage instead of materializing a large array.
    // Large repr(simd) vectors have exposed backend miscompilations when copied
    // through `to_array()` in optimized builds.
    let pointers = pointers.as_array();
    let matches = core::array::from_fn(|lane| {
        // SAFETY: the caller guarantees every pointer is valid for a shared read.
        predicate(unsafe { &*pointers[lane] })
    });
    Mask::from_array(matches)
}
