//! Traits for vectors of pointers.

mod const_ptr;
mod mut_ptr;

pub use const_ptr::*;
pub use mut_ptr::*;

use crate::simd::Simd;

/// Creates pointers with the given addresses and no provenance.
///
/// Equivalent to calling [`core::ptr::without_provenance`] on each element.
#[inline]
pub fn without_provenance<T, const N: usize>(addr: Simd<usize, N>) -> Simd<*const T, N> {
    Simd::from_array(addr.to_array().map(core::ptr::without_provenance::<T>))
}

/// Creates mutable pointers with the given addresses and no provenance.
///
/// Equivalent to calling [`core::ptr::without_provenance_mut`] on each element.
#[inline]
pub fn without_provenance_mut<T, const N: usize>(addr: Simd<usize, N>) -> Simd<*mut T, N> {
    Simd::from_array(addr.to_array().map(core::ptr::without_provenance_mut::<T>))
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
/// The pointer casts and wrapping byte offsets preserve the provenance of each
/// input pointer.
#[macro_export]
macro_rules! simd_field_ptr {
    ($base:expr, $parent:ty, $field:tt) => {{
        use $crate::simd::ptr::{SimdConstPtr as _, SimdMutPtr as _};

        let __simd_field_base = $base;
        let __simd_field_offset = core::mem::offset_of!($parent, $field);
        __simd_field_base
            .cast::<u8>()
            .wrapping_add($crate::simd::Simd::splat(__simd_field_offset))
            .cast()
    }};
}
