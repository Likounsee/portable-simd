#![feature(portable_simd)]

use core_simd::simd::{Simd, cmp::SimdPartialOrd};

/// Reproduces upstream issue #356's vector-wide bounds assertion followed by
/// scalar slice indexing.
#[inline(never)]
#[unsafe(no_mangle)]
pub fn increment_with_vector_bounds_check(indices: Simd<u32, 8>, values: &mut [u32]) {
    assert!(
        values.len() > u32::MAX as usize || indices.simd_lt(Simd::splat(values.len() as u32)).all()
    );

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
