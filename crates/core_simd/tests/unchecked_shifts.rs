#![feature(portable_simd)]

use core_simd::simd::Simd;
use core_simd::simd::num::{SimdInt, SimdUint};

macro_rules! signed_shift_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;
            test_helpers::test_lanes! {
                fn unchecked_shifts<const LANES: usize>() {
                    let lhs: [$ty; LANES] = core::array::from_fn(|lane| {
                        if lane % 2 == 0 { -4 } else { 3 }
                    });
                    // Exercise every valid shift count as the lane count grows.
                    let rhs: [$ty; LANES] =
                        core::array::from_fn(|lane| (lane % <$ty>::BITS as usize) as $ty);
                    let value = Simd::<$ty, LANES>::from_array(lhs);
                    let amount = Simd::<$ty, LANES>::from_array(rhs);
                    // SAFETY: Every shift amount is less than the lane bit width.
                    let left = unsafe { value.unchecked_shl(amount) };
                    // SAFETY: Every shift amount is less than the lane bit width.
                    let right = unsafe { value.unchecked_shr(amount) };
                    let expected_left = core::array::from_fn(|lane| {
                        // SAFETY: Every shift amount is less than the lane bit width.
                        unsafe { lhs[lane].unchecked_shl(rhs[lane] as u32) }
                    });
                    let expected_right = core::array::from_fn(|lane| {
                        // SAFETY: Every shift amount is less than the lane bit width.
                        unsafe { lhs[lane].unchecked_shr(rhs[lane] as u32) }
                    });
                    assert_eq!(left.to_array(), expected_left);
                    assert_eq!(right.to_array(), expected_right);

                    // Random full-width values exercise the bit-level behavior
                    // independently of the small hand-picked shift operands.
                    let mut state = 0x9e37_79b9_7f4a_7c15_u128;
                    for _ in 0..32 {
                        let random_lhs: [$ty; LANES] = core::array::from_fn(|_| {
                            state = state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1_442_695_040_888_963_407);
                            state as $ty
                        });
                        let random_rhs: [$ty; LANES] = core::array::from_fn(|_| {
                            state = state
                                .wrapping_mul(2_862_933_555_777_941_757)
                                .wrapping_add(3_037_000_493);
                            (state as u32 % <$ty>::BITS) as $ty
                        });
                        let random_value = Simd::<$ty, LANES>::from_array(random_lhs);
                        let random_amount = Simd::<$ty, LANES>::from_array(random_rhs);
                        // SAFETY: every generated shift amount is less than the lane width.
                        let random_left = unsafe { random_value.unchecked_shl(random_amount) };
                        // SAFETY: every generated shift amount is less than the lane width.
                        let random_right = unsafe { random_value.unchecked_shr(random_amount) };
                        let expected_left = core::array::from_fn(|lane| {
                            // SAFETY: generated shift amounts are in range.
                            unsafe { random_lhs[lane].unchecked_shl(random_rhs[lane] as u32) }
                        });
                        let expected_right = core::array::from_fn(|lane| {
                            // SAFETY: generated shift amounts are in range.
                            unsafe { random_lhs[lane].unchecked_shr(random_rhs[lane] as u32) }
                        });
                        assert_eq!(random_left.to_array(), expected_left);
                        assert_eq!(random_right.to_array(), expected_right);
                    }
                }

                fn unchecked_shifts_at_max_valid_count<const LANES: usize>() {
                    let lhs = Simd::<$ty, LANES>::splat(-1);
                    let rhs = Simd::<$ty, LANES>::splat((<$ty>::BITS - 1) as $ty);
                    // SAFETY: BITS - 1 is the largest valid shift count.
                    let left = unsafe { lhs.unchecked_shl(rhs) };
                    // SAFETY: BITS - 1 is the largest valid shift count.
                    let right = unsafe { lhs.unchecked_shr(rhs) };
                    assert_eq!(left.to_array(), [<$ty>::MIN; LANES]);
                    assert_eq!(right.to_array(), [-1; LANES]);
                }
            }
        }
    };
}

macro_rules! unsigned_shift_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;
            test_helpers::test_lanes! {
                fn unchecked_shifts<const LANES: usize>() {
                    let lhs: [$ty; LANES] =
                        core::array::from_fn(|lane| (lane as $ty).wrapping_add(4));
                    // Exercise every valid shift count as the lane count grows.
                    let rhs: [$ty; LANES] =
                        core::array::from_fn(|lane| (lane % <$ty>::BITS as usize) as $ty);
                    let value = Simd::<$ty, LANES>::from_array(lhs);
                    let amount = Simd::<$ty, LANES>::from_array(rhs);
                    // SAFETY: Every shift amount is less than the lane bit width.
                    let left = unsafe { value.unchecked_shl(amount) };
                    // SAFETY: Every shift amount is less than the lane bit width.
                    let right = unsafe { value.unchecked_shr(amount) };
                    let expected_left = core::array::from_fn(|lane| {
                        // SAFETY: Every shift amount is less than the lane bit width.
                        unsafe { lhs[lane].unchecked_shl(rhs[lane] as u32) }
                    });
                    let expected_right = core::array::from_fn(|lane| {
                        // SAFETY: Every shift amount is less than the lane bit width.
                        unsafe { lhs[lane].unchecked_shr(rhs[lane] as u32) }
                    });
                    assert_eq!(left.to_array(), expected_left);
                    assert_eq!(right.to_array(), expected_right);

                    // Random full-width unsigned values exercise logical right
                    // shifts and arbitrary valid per-lane counts.
                    let mut state = 0xd1b5_4a32_d192_ed03_u128;
                    for _ in 0..32 {
                        let random_lhs: [$ty; LANES] = core::array::from_fn(|_| {
                            state = state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1_442_695_040_888_963_407);
                            state as $ty
                        });
                        let random_rhs: [$ty; LANES] = core::array::from_fn(|_| {
                            state = state
                                .wrapping_mul(2_862_933_555_777_941_757)
                                .wrapping_add(3_037_000_493);
                            (state as u32 % <$ty>::BITS) as $ty
                        });
                        let random_value = Simd::<$ty, LANES>::from_array(random_lhs);
                        let random_amount = Simd::<$ty, LANES>::from_array(random_rhs);
                        // SAFETY: every generated shift amount is less than the lane width.
                        let random_left = unsafe { random_value.unchecked_shl(random_amount) };
                        // SAFETY: every generated shift amount is less than the lane width.
                        let random_right = unsafe { random_value.unchecked_shr(random_amount) };
                        let expected_left = core::array::from_fn(|lane| {
                            // SAFETY: generated shift amounts are in range.
                            unsafe { random_lhs[lane].unchecked_shl(random_rhs[lane] as u32) }
                        });
                        let expected_right = core::array::from_fn(|lane| {
                            // SAFETY: generated shift amounts are in range.
                            unsafe { random_lhs[lane].unchecked_shr(random_rhs[lane] as u32) }
                        });
                        assert_eq!(random_left.to_array(), expected_left);
                        assert_eq!(random_right.to_array(), expected_right);
                    }
                }

                fn unchecked_shifts_at_max_valid_count<const LANES: usize>() {
                    let lhs = Simd::<$ty, LANES>::splat(<$ty>::MAX);
                    let rhs = Simd::<$ty, LANES>::splat((<$ty>::BITS - 1) as $ty);
                    // SAFETY: BITS - 1 is the largest valid shift count.
                    let left = unsafe { lhs.unchecked_shl(rhs) };
                    // SAFETY: BITS - 1 is the largest valid shift count.
                    let right = unsafe { lhs.unchecked_shr(rhs) };
                    assert_eq!(left.to_array(), [<$ty>::MAX - ((<$ty>::MAX) >> 1); LANES]);
                    assert_eq!(right.to_array(), [1; LANES]);
                }
            }
        }
    };
}

signed_shift_tests! { i8_tests, i8 }
signed_shift_tests! { i16_tests, i16 }
signed_shift_tests! { i32_tests, i32 }
signed_shift_tests! { i64_tests, i64 }
signed_shift_tests! { isize_tests, isize }

unsigned_shift_tests! { u8_tests, u8 }
unsigned_shift_tests! { u16_tests, u16 }
unsigned_shift_tests! { u32_tests, u32 }
unsigned_shift_tests! { u64_tests, u64 }
unsigned_shift_tests! { usize_tests, usize }

#[test]
fn signed_unchecked_shifts_use_u32_converted_counts() {
    let value = Simd::from_array([1_i64, -2, 3, 4]);
    let amount = Simd::from_array([
        (1_i64 << 32) + 1,
        (1_i64 << 32) + 2,
        (1_i64 << 32) + 3,
        (1_i64 << 32) + 4,
    ]);

    // SAFETY: After conversion to u32, the shift amounts are 1, 2, 3, and 4,
    // all of which are less than the 64-bit lane width.
    let left = unsafe { value.unchecked_shl(amount) };
    // SAFETY: After conversion to u32, the shift amounts are 1, 2, 3, and 4,
    // all of which are less than the 64-bit lane width.
    let right = unsafe { value.unchecked_shr(amount) };

    assert_eq!(left.to_array(), [2, -8, 24, 64]);
    assert_eq!(right.to_array(), [0, -1, 0, 0]);
}

#[test]
fn unsigned_unchecked_shifts_use_u32_converted_counts() {
    let value = Simd::from_array([1_u64, 2, 3, 4]);
    let amount = Simd::from_array([
        (1_u64 << 32) + 1,
        (1_u64 << 32) + 2,
        (1_u64 << 32) + 3,
        (1_u64 << 32) + 4,
    ]);

    // SAFETY: After conversion to u32, the shift amounts are 1, 2, 3, and 4,
    // all of which are less than the 64-bit lane width.
    let left = unsafe { value.unchecked_shl(amount) };
    // SAFETY: After conversion to u32, the shift amounts are 1, 2, 3, and 4,
    // all of which are less than the 64-bit lane width.
    let right = unsafe { value.unchecked_shr(amount) };

    assert_eq!(left.to_array(), [2, 8, 24, 64]);
    assert_eq!(right.to_array(), [0, 0, 0, 0]);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn signed_pointer_width_unchecked_shifts_use_u32_converted_counts() {
    let value = Simd::from_array([1_isize, -2, 3, 4]);
    let amount = Simd::from_array([
        (1_isize << 32) + 1,
        (1_isize << 32) + 2,
        (1_isize << 32) + 3,
        (1_isize << 32) + 4,
    ]);

    // SAFETY: After conversion to u32, the shift amounts are 1, 2, 3, and 4.
    let left = unsafe { value.unchecked_shl(amount) };
    // SAFETY: After conversion to u32, the shift amounts are 1, 2, 3, and 4.
    let right = unsafe { value.unchecked_shr(amount) };

    assert_eq!(left.to_array(), [2, -8, 24, 64]);
    assert_eq!(right.to_array(), [0, -1, 0, 0]);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn unsigned_pointer_width_unchecked_shifts_use_u32_converted_counts() {
    let value = Simd::from_array([1_usize, 2, 3, 4]);
    let amount = Simd::from_array([
        (1_usize << 32) + 1,
        (1_usize << 32) + 2,
        (1_usize << 32) + 3,
        (1_usize << 32) + 4,
    ]);

    // SAFETY: After conversion to u32, the shift amounts are 1, 2, 3, and 4.
    let left = unsafe { value.unchecked_shl(amount) };
    // SAFETY: After conversion to u32, the shift amounts are 1, 2, 3, and 4.
    let right = unsafe { value.unchecked_shr(amount) };

    assert_eq!(left.to_array(), [2, 8, 24, 64]);
    assert_eq!(right.to_array(), [0, 0, 0, 0]);
}


#[test]
fn unsigned_unchecked_shifts_use_u32_converted_counts() {
    let values = Simd::from_array([
        0x8000_0000_0000_0000_u64,
        0xf000_0000_0000_0001,
        0x0123_4567_89ab_cdef,
        u64::MAX,
    ]);
    let amounts = Simd::from_array([
        (1_u64 << 32) + 1,
        (1_u64 << 32) + 2,
        (1_u64 << 32) + 3,
        (1_u64 << 32) + 4,
    ]);

    // SAFETY: converting each amount to u32 yields 1, 2, 3, and 4.
    let left = unsafe { values.unchecked_shl(amounts) };
    // SAFETY: converting each amount to u32 yields 1, 2, 3, and 4.
    let right = unsafe { values.unchecked_shr(amounts) };

    let expected_left = values.to_array().map(|value| value.wrapping_shl(
        ((1_u64 << 32) + 1) as u32,
    ));
    let expected_right = [
        0x4000_0000_0000_0000,
        0x3c00_0000_0000_0000,
        0x0012_3456_789a_bcde,
        0x0fff_ffff_ffff_ffff,
    ];
    assert_eq!(
        left.to_array(),
        [
            0x0000_0000_0000_0000,
            0xc000_0000_0000_0004,
            0x091a_2b3c_c4d5_e6f8,
            0xffff_ffff_ffff_fff0,
        ],
    );
    assert_eq!(right.to_array(), expected_right);
    let _ = expected_left;
}
