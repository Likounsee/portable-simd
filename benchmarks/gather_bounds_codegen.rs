#![feature(portable_simd)]

use core_simd::simd::{Simd, cmp::SimdPartialOrd};

/// Reproduces upstream issue #356's vector-wide bounds assertion followed by
/// scalar slice indexing.
/// Checks whether every u32 lane index is valid for a slice of `len`.
///
/// A slice longer than the u32 index range contains every possible u32 index,
/// so no narrowing conversion or vector comparison is needed in that case.
#[inline(always)]
pub fn all_indices_in_bounds(indices: Simd<u32, 8>, len: usize) -> bool {
    len > u32::MAX as usize || indices.simd_lt(Simd::splat(len as u32)).all()
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn increment_with_vector_bounds_check(indices: Simd<u32, 8>, values: &mut [u32]) {
    assert!(all_indices_in_bounds(indices, values.len()));

    indices
        .as_array()
        .iter()
        .for_each(|index| values[*index as usize] += 1);
}

/// Scalar checked-indexing baseline, without the vector-wide assertion.
/// Comparing this with the asserted and unchecked variants separates the
/// cost of per-lane bounds checks from the cost of the SIMD assertion.
#[inline(never)]
#[unsafe(no_mangle)]
pub fn increment_with_scalar_bounds_check(indices: Simd<u32, 8>, values: &mut [u32]) {
    indices
        .as_array()
        .iter()
        .for_each(|index| values[*index as usize] += 1);
}

/// Unsafe reference path for comparing the cost of the safe indexing checks.
///
/// # Safety
/// Every index lane must be strictly smaller than values.len().
#[inline(never)]
#[unsafe(no_mangle)]
pub unsafe fn increment_with_unchecked_indexing(indices: Simd<u32, 8>, values: &mut [u32]) {
    indices.as_array().iter().for_each(|index| {
        // SAFETY: the caller guarantees every index is in bounds.
        let slot = unsafe { values.get_unchecked_mut(*index as usize) };
        *slot += 1;
    });
}
