#![feature(portable_simd)]

#[path = "../../../benchmarks/gather_bounds_codegen.rs"]
mod gather_bounds_codegen;

use core_simd::simd::Simd;

#[test]
fn vector_assertion_allows_valid_indices_and_updates_each_lane() {
    let indices = Simd::from_array([0_u32, 1, 2, 3, 4, 5, 6, 7]);
    let mut values = [10_u32; 8];

    gather_bounds_codegen::increment_with_vector_bounds_check(indices, &mut values);

    assert_eq!(values, [11; 8]);
}

#[test]
fn vector_assertion_rejects_an_out_of_bounds_lane_before_writing() {
    let indices = Simd::from_array([0_u32, 1, 2, 3, 4, 5, 6, 8]);
    let mut values = [10_u32; 8];

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gather_bounds_codegen::increment_with_vector_bounds_check(indices, &mut values);
    }));

    assert!(result.is_err());
    assert_eq!(values, [10; 8], "the assertion must run before any lane writes");
}

#[test]
fn scalar_and_unchecked_baselines_match_for_valid_indices() {
    let indices = Simd::from_array([7_u32, 0, 5, 2, 6, 1, 4, 3]);
    let mut checked = [0_u32; 8];
    let mut unchecked = [0_u32; 8];

    gather_bounds_codegen::increment_with_scalar_bounds_check(indices, &mut checked);
    // SAFETY: every lane is in the range 0..8.
    unsafe {
        gather_bounds_codegen::increment_with_unchecked_indexing(indices, &mut unchecked);
    }

    assert_eq!(checked, [1; 8]);
    assert_eq!(unchecked, checked);
}
