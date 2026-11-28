#![feature(portable_simd)]

use core_simd::simd::{Mask, Simd};

#[test]
fn generic_gather_accepts_narrow_signed_indices() {
    let values = [10_i32, 20, 30, 40];
    let indices = Simd::from_array([3_i8, -1, 0, i8::MAX]);
    let fallback = Simd::from_array([-1, -2, -3, -4]);

    assert_eq!(
        Simd::gather_or_index(&values, indices, fallback),
        Simd::from_array([40, -2, 10, -4])
    );
}

#[test]
fn generic_gather_default_accepts_narrow_signed_indices() {
    let values = [10_i32, 20, 30, 40];
    let indices = Simd::from_array([1_i16, -1, 3, i16::MAX]);

    assert_eq!(
        Simd::gather_or_default_index(&values, indices),
        Simd::from_array([20, 0, 40, 0])
    );
}

#[test]
fn generic_gather_select_accepts_unsigned_indices_and_mask() {
    let values = [10_i32, 20, 30, 40];
    let indices = Simd::from_array([2_u16, 1, u16::MAX, 3]);
    let enable = Mask::from_array([true, false, true, true]);
    let fallback = Simd::from_array([-1, -2, -3, -4]);

    assert_eq!(
        Simd::gather_select_index(&values, enable, indices, fallback),
        Simd::from_array([30, -2, -3, 40])
    );
}

#[test]
fn generic_gather_handles_large_unsigned_indices() {
    let values = [10_i32, 20, 30, 40];
    let indices = Simd::from_array([3_u64, 1, u64::MAX, 0]);
    let fallback = Simd::from_array([-1, -2, -3, -4]);

    assert_eq!(
        Simd::gather_or_index(&values, indices, fallback),
        Simd::from_array([40, 20, -3, 10])
    );
}

#[test]
fn generic_gather_on_empty_slice_returns_fallback() {
    let indices = Simd::from_array([0_i16, -1, 1, i16::MAX]);
    let fallback = Simd::from_array([10_i32, 20, 30, 40]);

    assert_eq!(
        Simd::<i32, 4>::gather_or_index(&[], indices, fallback),
        fallback
    );
}

#[test]
fn generic_gather_accepts_pointer_sized_signed_indices_at_extremes() {
    let values = [10_i32, 20, 30, 40];
    let indices = Simd::from_array([0_isize, 3, isize::MIN, isize::MAX]);
    let fallback = Simd::from_array([-1, -2, -3, -4]);

    assert_eq!(
        Simd::gather_or_index(&values, indices, fallback),
        Simd::from_array([10, 40, -3, -4])
    );
}

#[test]
fn generic_gather_select_masks_invalid_pointer_sized_indices() {
    let values = [10_i32, 20, 30, 40];
    let indices = Simd::from_array([isize::MIN, 1, isize::MAX, 2]);
    let enable = Mask::from_array([false, true, true, false]);
    let fallback = Simd::from_array([-1, -2, -3, -4]);

    assert_eq!(
        Simd::gather_select_index(&values, enable, indices, fallback),
        Simd::from_array([-1, 20, -3, -4])
    );
}

#[test]
fn generic_gather_rejects_signed_i64_extremes_on_all_pointer_widths() {
    let values = [10_i32, 20, 30, 40];
    let indices = Simd::from_array([0_i64, 3, i64::MAX, i64::MIN]);
    let fallback = Simd::from_array([-1, -2, -3, -4]);

    // i64::MAX is either unrepresentable as usize (32-bit) or representable
    // but out of bounds (64-bit); both cases must select the fallback.
    assert_eq!(
        Simd::gather_or_index(&values, indices, fallback),
        Simd::from_array([10, 40, -3, -4])
    );
}

#[test]
fn generic_gather_masks_signed_i64_extremes_before_access() {
    let values = [10_i32, 20, 30, 40];
    let indices = Simd::from_array([i64::MAX, 1, i64::MIN, 2]);
    let enable = Mask::from_array([true, true, false, false]);
    let fallback = Simd::from_array([-1, -2, -3, -4]);

    assert_eq!(
        Simd::gather_select_index(&values, enable, indices, fallback),
        Simd::from_array([-1, 20, -3, -4])
    );
}

macro_rules! signed_index_lane_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn gather_signed_indices_cover_all_lane_counts<const LANES: usize>() {
                    let indices: Simd<$ty, LANES> = Simd::from_array(
                        core::array::from_fn(|lane| match lane {
                            0 => 0,
                            1 => 2,
                            2 => -1,
                            3 => 3,
                            4 => 1,
                            _ => -1,
                        }),
                    );
                    let fallback = Simd::<i32, LANES>::splat(-7);
                    let actual = Simd::gather_or_index(&[10_i32, 20, 30], indices, fallback);
                    let expected: [i32; LANES] = core::array::from_fn(|lane| match lane {
                        0 => 10,
                        1 => 30,
                        4 => 20,
                        _ => -7,
                    });
                    assert_eq!(actual.to_array(), expected);

                    let defaults = Simd::<i32, LANES>::gather_or_default_index(&[10, 20, 30], indices);
                    let expected_defaults: [i32; LANES] = core::array::from_fn(|lane| match lane {
                        0 => 10,
                        1 => 30,
                        4 => 20,
                        _ => 0,
                    });
                    assert_eq!(defaults.to_array(), expected_defaults);
                }

                fn gather_signed_masked_indices_cover_all_lane_counts<const LANES: usize>() {
                    let indices: Simd<$ty, LANES> = Simd::from_array(
                        core::array::from_fn(|lane| match lane {
                            0 => 0,
                            1 => 2,
                            2 => -1,
                            3 => 3,
                            4 => 1,
                            _ => -1,
                        }),
                    );
                    let enable = Mask::from_array(core::array::from_fn(|lane| lane % 2 == 0));
                    let fallback = Simd::<i32, LANES>::splat(-9);
                    let actual =
                        Simd::gather_select_index(&[10_i32, 20, 30], enable, indices, fallback);
                    let expected: [i32; LANES] = core::array::from_fn(|lane| match lane {
                        0 => 10,
                        4 => 20,
                        _ => -9,
                    });
                    assert_eq!(actual.to_array(), expected);
                }
            }
        }
    };
}

macro_rules! unsigned_index_lane_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn gather_unsigned_indices_cover_all_lane_counts<const LANES: usize>() {
                    let indices: Simd<$ty, LANES> = Simd::from_array(
                        core::array::from_fn(|lane| match lane {
                            0 => 0,
                            1 => 2,
                            2 => <$ty>::MAX,
                            3 => 3,
                            4 => 1,
                            _ => <$ty>::MAX,
                        }),
                    );
                    let fallback = Simd::<i32, LANES>::splat(-7);
                    let actual = Simd::gather_or_index(&[10_i32, 20, 30], indices, fallback);
                    let expected: [i32; LANES] = core::array::from_fn(|lane| match lane {
                        0 => 10,
                        1 => 30,
                        4 => 20,
                        _ => -7,
                    });
                    assert_eq!(actual.to_array(), expected);

                    let defaults = Simd::<i32, LANES>::gather_or_default_index(&[10, 20, 30], indices);
                    let expected_defaults: [i32; LANES] = core::array::from_fn(|lane| match lane {
                        0 => 10,
                        1 => 30,
                        4 => 20,
                        _ => 0,
                    });
                    assert_eq!(defaults.to_array(), expected_defaults);
                }

                fn gather_unsigned_masked_indices_cover_all_lane_counts<const LANES: usize>() {
                    let indices: Simd<$ty, LANES> = Simd::from_array(
                        core::array::from_fn(|lane| match lane {
                            0 => 0,
                            1 => 2,
                            2 => <$ty>::MAX,
                            3 => 3,
                            4 => 1,
                            _ => <$ty>::MAX,
                        }),
                    );
                    let enable = Mask::from_array(core::array::from_fn(|lane| lane % 2 == 0));
                    let fallback = Simd::<i32, LANES>::splat(-9);
                    let actual =
                        Simd::gather_select_index(&[10_i32, 20, 30], enable, indices, fallback);
                    let expected: [i32; LANES] = core::array::from_fn(|lane| match lane {
                        0 => 10,
                        4 => 20,
                        _ => -9,
                    });
                    assert_eq!(actual.to_array(), expected);
                }
            }
        }
    };
}

signed_index_lane_tests! { i8_lane_tests, i8 }
signed_index_lane_tests! { i16_lane_tests, i16 }
signed_index_lane_tests! { i32_lane_tests, i32 }
signed_index_lane_tests! { i64_lane_tests, i64 }
signed_index_lane_tests! { isize_lane_tests, isize }

unsigned_index_lane_tests! { u8_lane_tests, u8 }
unsigned_index_lane_tests! { u16_lane_tests, u16 }
unsigned_index_lane_tests! { u32_lane_tests, u32 }
unsigned_index_lane_tests! { u64_lane_tests, u64 }
unsigned_index_lane_tests! { usize_lane_tests, usize }
