#![feature(portable_simd)]

use core_simd::simd::{
    Simd,
    num::{SimdInt, SimdUint},
};

macro_rules! signed_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn division_and_remainder_substitute_invalid_lanes<const LANES: usize>() {
                    let lhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => <$ty>::MIN,
                        1 => 12,
                        2 => -9,
                        _ => 8,
                    });
                    let rhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => -1,
                        1 => 3,
                        2 => 0,
                        _ => 2,
                    });
                    // Distinct fallback values ensure selection is lane-wise rather
                    // than accidentally broadcasting one scalar fallback.
                    let fallback: [$ty; LANES] =
                        core::array::from_fn(|lane| (lane as $ty).wrapping_add(77));
                    let expected_div = core::array::from_fn(|lane| {
                        lhs[lane].checked_div(rhs[lane]).unwrap_or(fallback[lane])
                    });
                    let expected_rem = core::array::from_fn(|lane| {
                        lhs[lane].checked_rem(rhs[lane]).unwrap_or(fallback[lane])
                    });

                    let lhs = Simd::<$ty, LANES>::from_array(lhs);
                    let rhs = Simd::<$ty, LANES>::from_array(rhs);
                    let fallback = Simd::from_array(fallback);

                    assert_eq!(lhs.div_or(rhs, fallback).to_array(), expected_div);
                    assert_eq!(lhs.rem_or(rhs, fallback).to_array(), expected_rem);
                }
            }
        }
    };
}

macro_rules! unsigned_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn division_and_remainder_substitute_zero_divisors<const LANES: usize>() {
                    let lhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => <$ty>::MAX,
                        1 => 12,
                        2 => 7,
                        _ => 8,
                    });
                    let rhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => 0,
                        1 => 3,
                        2 => 2,
                        _ => 1,
                    });
                    // Distinct fallback values ensure selection is lane-wise rather
                    // than accidentally broadcasting one scalar fallback.
                    let fallback: [$ty; LANES] =
                        core::array::from_fn(|lane| (lane as $ty).wrapping_add(77));
                    let expected_div = core::array::from_fn(|lane| {
                        lhs[lane].checked_div(rhs[lane]).unwrap_or(fallback[lane])
                    });
                    let expected_rem = core::array::from_fn(|lane| {
                        lhs[lane].checked_rem(rhs[lane]).unwrap_or(fallback[lane])
                    });

                    let lhs = Simd::<$ty, LANES>::from_array(lhs);
                    let rhs = Simd::<$ty, LANES>::from_array(rhs);
                    let fallback = Simd::from_array(fallback);

                    assert_eq!(lhs.div_or(rhs, fallback).to_array(), expected_div);
                    assert_eq!(lhs.rem_or(rhs, fallback).to_array(), expected_rem);
                }
            }
        }
    };
}

signed_tests!(i8, i8);
signed_tests!(i16, i16);
signed_tests!(i32, i32);
signed_tests!(i64, i64);
signed_tests!(isize, isize);

unsigned_tests!(u8, u8);
unsigned_tests!(u16, u16);
unsigned_tests!(u32, u32);
unsigned_tests!(u64, u64);
unsigned_tests!(usize, usize);

// AArch64 LLVM has historically ICE'd while lowering integer SIMD division and
// remainder for non-power-of-two lane counts when invalid divisors are present.
// Keep these concrete shapes in the target test matrix so the safe wrappers
// continue to replace zero and MIN / -1 divisors before reaching the operation.
fn assert_non_power_of_two_division<const LANES: usize>() {
    let lhs: [i32; LANES] = core::array::from_fn(|lane| match lane % 5 {
        0 => i32::MIN,
        1 => 12,
        2 => -9,
        3 => 17,
        _ => i32::MAX,
    });
    let rhs: [i32; LANES] = core::array::from_fn(|lane| match lane % 5 {
        0 => -1,
        1 => 0,
        2 => 3,
        3 => -5,
        _ => 7,
    });
    let fallback = 123_i32;
    let expected_div =
        core::array::from_fn(|lane| lhs[lane].checked_div(rhs[lane]).unwrap_or(fallback));
    let expected_rem =
        core::array::from_fn(|lane| lhs[lane].checked_rem(rhs[lane]).unwrap_or(fallback));

    let lhs = Simd::<i32, LANES>::from_array(lhs);
    let rhs = Simd::<i32, LANES>::from_array(rhs);
    let fallback = Simd::splat(fallback);

    assert_eq!(lhs.div_or(rhs, fallback).to_array(), expected_div);
    assert_eq!(lhs.rem_or(rhs, fallback).to_array(), expected_rem);
}

#[test]
fn non_power_of_two_division_and_remainder_three_lanes() {
    assert_non_power_of_two_division::<3>();
}

#[test]
fn non_power_of_two_division_and_remainder_five_lanes() {
    assert_non_power_of_two_division::<5>();
}

// Keep the narrow signed lane type from the original AArch64 ICE discussion
// covered as well: the historical report specifically mentioned i8.
fn assert_non_power_of_two_i8_division<const LANES: usize>() {
    let lhs: [i8; LANES] = core::array::from_fn(|lane| match lane % 5 {
        0 => i8::MIN,
        1 => 12,
        2 => -9,
        3 => 17,
        _ => i8::MAX,
    });
    let rhs: [i8; LANES] = core::array::from_fn(|lane| match lane % 5 {
        0 => -1,
        1 => 0,
        2 => 3,
        3 => -5,
        _ => 7,
    });
    let fallback = 123_i8;
    let expected_div =
        core::array::from_fn(|lane| lhs[lane].checked_div(rhs[lane]).unwrap_or(fallback));
    let expected_rem =
        core::array::from_fn(|lane| lhs[lane].checked_rem(rhs[lane]).unwrap_or(fallback));

    let lhs = Simd::<i8, LANES>::from_array(lhs);
    let rhs = Simd::<i8, LANES>::from_array(rhs);
    let fallback = Simd::splat(fallback);

    assert_eq!(lhs.div_or(rhs, fallback).to_array(), expected_div);
    assert_eq!(lhs.rem_or(rhs, fallback).to_array(), expected_rem);
}

#[test]
fn non_power_of_two_i8_division_and_remainder_three_lanes() {
    assert_non_power_of_two_i8_division::<3>();
}

#[test]
fn non_power_of_two_i8_division_and_remainder_five_lanes() {
    assert_non_power_of_two_i8_division::<5>();
}

// The raw unchecked APIs are a separate path from div_or/rem_or. Exercise
// their scalar-lane fallback on the same non-power-of-two shapes, using only
// divisors for which the unchecked preconditions hold.
fn assert_unchecked_non_power_of_two_division_i32<const LANES: usize>() {
    let lhs: [i32; LANES] = core::array::from_fn(|lane| match lane % 5 {
        0 => i32::MIN,
        1 => 12,
        2 => -9,
        3 => 17,
        _ => i32::MAX,
    });
    let rhs: [i32; LANES] = core::array::from_fn(|lane| match lane % 5 {
        0 => -2,
        1 => 3,
        2 => 3,
        3 => -5,
        _ => 7,
    });
    let expected_div = core::array::from_fn(|lane| lhs[lane] / rhs[lane]);
    let expected_rem = core::array::from_fn(|lane| lhs[lane] % rhs[lane]);

    let lhs = Simd::<i32, LANES>::from_array(lhs);
    let rhs = Simd::<i32, LANES>::from_array(rhs);

    // SAFETY: Every divisor is nonzero and no lane divides MIN by -1.
    let actual_div = unsafe { lhs.unchecked_div(rhs) };
    // SAFETY: Every divisor is nonzero and no lane computes MIN % -1.
    let actual_rem = unsafe { lhs.unchecked_rem(rhs) };

    assert_eq!(actual_div.to_array(), expected_div);
    assert_eq!(actual_rem.to_array(), expected_rem);
}

fn assert_unchecked_non_power_of_two_division_i8<const LANES: usize>() {
    let lhs: [i8; LANES] = core::array::from_fn(|lane| match lane % 5 {
        0 => i8::MIN,
        1 => 12,
        2 => -9,
        3 => 17,
        _ => i8::MAX,
    });
    let rhs: [i8; LANES] = core::array::from_fn(|lane| match lane % 5 {
        0 => -2,
        1 => 3,
        2 => 3,
        3 => -5,
        _ => 7,
    });
    let expected_div = core::array::from_fn(|lane| lhs[lane] / rhs[lane]);
    let expected_rem = core::array::from_fn(|lane| lhs[lane] % rhs[lane]);

    let lhs = Simd::<i8, LANES>::from_array(lhs);
    let rhs = Simd::<i8, LANES>::from_array(rhs);

    // SAFETY: Every divisor is nonzero and no lane divides MIN by -1.
    let actual_div = unsafe { lhs.unchecked_div(rhs) };
    // SAFETY: Every divisor is nonzero and no lane computes MIN % -1.
    let actual_rem = unsafe { lhs.unchecked_rem(rhs) };

    assert_eq!(actual_div.to_array(), expected_div);
    assert_eq!(actual_rem.to_array(), expected_rem);
}

#[test]
fn unchecked_non_power_of_two_i32_division_and_remainder_three_lanes() {
    assert_unchecked_non_power_of_two_division_i32::<3>();
}

#[test]
fn unchecked_non_power_of_two_i32_division_and_remainder_five_lanes() {
    assert_unchecked_non_power_of_two_division_i32::<5>();
}

#[test]
fn unchecked_non_power_of_two_i8_division_and_remainder_three_lanes() {
    assert_unchecked_non_power_of_two_division_i8::<3>();
}

#[test]
fn unchecked_non_power_of_two_i8_division_and_remainder_five_lanes() {
    assert_unchecked_non_power_of_two_division_i8::<5>();
}

// Cover the remaining signed integer widths on the same non-power-of-two
// unchecked scalar-lane fallback. These cases are deliberately valid: the
// purpose is to keep the AArch64 lowering path exercised without invoking
// undefined behavior in the unchecked operations.
macro_rules! unchecked_non_power_of_two_signed_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            fn assert_division<const LANES: usize>() {
                let lhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                    0 => <$ty>::MIN,
                    1 => 12,
                    2 => -9,
                    3 => 17,
                    _ => <$ty>::MAX,
                });
                let rhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                    0 => -2,
                    1 => 3,
                    2 => 3,
                    3 => -5,
                    _ => 7,
                });
                let expected_div = core::array::from_fn(|lane| lhs[lane] / rhs[lane]);
                let expected_rem = core::array::from_fn(|lane| lhs[lane] % rhs[lane]);
                let lhs = Simd::<$ty, LANES>::from_array(lhs);
                let rhs = Simd::<$ty, LANES>::from_array(rhs);

                // SAFETY: divisors are nonzero and no lane is MIN / -1.
                let actual_div = unsafe { lhs.unchecked_div(rhs) };
                // SAFETY: divisors are nonzero and no lane is MIN % -1.
                let actual_rem = unsafe { lhs.unchecked_rem(rhs) };

                assert_eq!(actual_div.to_array(), expected_div);
                assert_eq!(actual_rem.to_array(), expected_rem);
            }

            #[test]
            fn three_lanes() {
                assert_division::<3>();
            }

            #[test]
            fn five_lanes() {
                assert_division::<5>();
            }
        }
    };
}

unchecked_non_power_of_two_signed_tests!(unchecked_i16, i16);
unchecked_non_power_of_two_signed_tests!(unchecked_i64, i64);
unchecked_non_power_of_two_signed_tests!(unchecked_isize, isize);

// Unsigned unchecked division has no MIN / -1 case, but zero divisors remain
// outside its safety contract. Exercise every unsigned lane width with the
// same odd vector lengths used by the AArch64 regression coverage.
macro_rules! unchecked_non_power_of_two_unsigned_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            fn assert_division<const LANES: usize>() {
                let lhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                    0 => <$ty>::MAX,
                    1 => 12,
                    2 => 9,
                    3 => 17,
                    _ => 1,
                });
                let rhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                    0 => 2,
                    1 => 3,
                    2 => 4,
                    3 => 5,
                    _ => <$ty>::MAX,
                });
                let expected_div = core::array::from_fn(|lane| lhs[lane] / rhs[lane]);
                let expected_rem = core::array::from_fn(|lane| lhs[lane] % rhs[lane]);
                let lhs = Simd::<$ty, LANES>::from_array(lhs);
                let rhs = Simd::<$ty, LANES>::from_array(rhs);

                // SAFETY: every lane in rhs is nonzero.
                let actual_div = unsafe { lhs.unchecked_div(rhs) };
                // SAFETY: every lane in rhs is nonzero.
                let actual_rem = unsafe { lhs.unchecked_rem(rhs) };

                assert_eq!(actual_div.to_array(), expected_div);
                assert_eq!(actual_rem.to_array(), expected_rem);
            }

            #[test]
            fn three_lanes() {
                assert_division::<3>();
            }

            #[test]
            fn five_lanes() {
                assert_division::<5>();
            }
        }
    };
}

unchecked_non_power_of_two_unsigned_tests!(unchecked_u8, u8);
unchecked_non_power_of_two_unsigned_tests!(unchecked_u16, u16);
unchecked_non_power_of_two_unsigned_tests!(unchecked_u32, u32);
unchecked_non_power_of_two_unsigned_tests!(unchecked_u64, u64);
unchecked_non_power_of_two_unsigned_tests!(unchecked_usize, usize);

// Exercise the Euclidean and overflowing division/remainder APIs on odd lane
// counts as well. The original AArch64 regression is specifically sensitive to
// non-power-of-two SIMD shapes; testing only div_or/rem_or leaves these public
// operations' scalar fallback paths unverified.
macro_rules! non_power_of_two_signed_division_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            fn assert_euclidean_and_overflowing<const LANES: usize>() {
                let lhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                    0 => <$ty>::MIN,
                    1 => <$ty>::MAX,
                    2 => -17,
                    3 => 17,
                    _ => -1,
                });
                // Avoid zero and MIN / -1, so every operation is defined.
                let rhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                    0 => -2,
                    1 => 3,
                    2 => 5,
                    3 => -5,
                    _ => 2,
                });

                let expected_div: [($ty, bool); LANES] =
                    core::array::from_fn(|lane| lhs[lane].overflowing_div(rhs[lane]));
                let expected_rem: [($ty, bool); LANES] =
                    core::array::from_fn(|lane| lhs[lane].overflowing_rem(rhs[lane]));
                let expected_div_euclid: [($ty, bool); LANES] =
                    core::array::from_fn(|lane| lhs[lane].overflowing_div_euclid(rhs[lane]));
                let expected_rem_euclid: [($ty, bool); LANES] =
                    core::array::from_fn(|lane| lhs[lane].overflowing_rem_euclid(rhs[lane]));
                let expected_plain_div_euclid: [$ty; LANES] =
                    core::array::from_fn(|lane| lhs[lane].div_euclid(rhs[lane]));
                let expected_plain_rem_euclid: [$ty; LANES] =
                    core::array::from_fn(|lane| lhs[lane].rem_euclid(rhs[lane]));

                let lhs = Simd::<$ty, LANES>::from_array(lhs);
                let rhs = Simd::<$ty, LANES>::from_array(rhs);
                let (actual_div, actual_div_overflow) = lhs.overflowing_div(rhs);
                let (actual_rem, actual_rem_overflow) = lhs.overflowing_rem(rhs);
                let (actual_div_euclid, actual_div_euclid_overflow) =
                    lhs.overflowing_div_euclid(rhs);
                let (actual_rem_euclid, actual_rem_euclid_overflow) =
                    lhs.overflowing_rem_euclid(rhs);

                assert_eq!(actual_div.to_array(), expected_div.map(|value| value.0));
                assert_eq!(
                    actual_div_overflow.to_array(),
                    expected_div.map(|value| value.1)
                );
                assert_eq!(actual_rem.to_array(), expected_rem.map(|value| value.0));
                assert_eq!(
                    actual_rem_overflow.to_array(),
                    expected_rem.map(|value| value.1)
                );
                assert_eq!(
                    actual_div_euclid.to_array(),
                    expected_div_euclid.map(|value| value.0)
                );
                assert_eq!(
                    actual_div_euclid_overflow.to_array(),
                    expected_div_euclid.map(|value| value.1)
                );
                assert_eq!(
                    actual_rem_euclid.to_array(),
                    expected_rem_euclid.map(|value| value.0)
                );
                assert_eq!(
                    actual_rem_euclid_overflow.to_array(),
                    expected_rem_euclid.map(|value| value.1)
                );
                assert_eq!(lhs.div_euclid(rhs).to_array(), expected_plain_div_euclid);
                assert_eq!(lhs.rem_euclid(rhs).to_array(), expected_plain_rem_euclid);
            }

            #[test]
            fn three_lanes() {
                assert_euclidean_and_overflowing::<3>();
            }

            #[test]
            fn five_lanes() {
                assert_euclidean_and_overflowing::<5>();
            }
        }
    };
}

non_power_of_two_signed_division_tests!(euclidean_i8, i8);
non_power_of_two_signed_division_tests!(euclidean_i16, i16);
non_power_of_two_signed_division_tests!(euclidean_i32, i32);
non_power_of_two_signed_division_tests!(euclidean_i64, i64);
non_power_of_two_signed_division_tests!(euclidean_isize, isize);

// Extend the safe-wrapper regression to every integer width. The earlier
// odd-lane tests covered i8/i32; this catches type-specific lowering or
// sanitization differences for the remaining widths as well.
macro_rules! non_power_of_two_safe_signed_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            fn assert_safe_division<const LANES: usize>() {
                let lhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                    0 => <$ty>::MIN,
                    1 => <$ty>::MAX,
                    2 => -21,
                    3 => 21,
                    _ => -7,
                });
                let rhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                    0 => -1,
                    1 => 0,
                    2 => 4,
                    3 => -3,
                    _ => 2,
                });
                let fallback = 77 as $ty;
                let expected_div: [$ty; LANES] = core::array::from_fn(|lane| {
                    lhs[lane].checked_div(rhs[lane]).unwrap_or(fallback)
                });
                let expected_rem: [$ty; LANES] = core::array::from_fn(|lane| {
                    lhs[lane].checked_rem(rhs[lane]).unwrap_or(fallback)
                });
                let lhs = Simd::<$ty, LANES>::from_array(lhs);
                let rhs = Simd::<$ty, LANES>::from_array(rhs);
                let fallback = Simd::splat(fallback);

                assert_eq!(lhs.div_or(rhs, fallback).to_array(), expected_div);
                assert_eq!(lhs.rem_or(rhs, fallback).to_array(), expected_rem);
            }

            #[test]
            fn three_lanes() {
                assert_safe_division::<3>();
            }

            #[test]
            fn five_lanes() {
                assert_safe_division::<5>();
            }
        }
    };
}

macro_rules! non_power_of_two_safe_unsigned_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            fn assert_safe_division<const LANES: usize>() {
                let lhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                    0 => <$ty>::MAX,
                    1 => 0,
                    2 => 21,
                    3 => 7,
                    _ => 99,
                });
                let rhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                    0 => 0,
                    1 => 0,
                    2 => 4,
                    3 => 3,
                    _ => 2,
                });
                let fallback = 77 as $ty;
                let expected_div: [$ty; LANES] = core::array::from_fn(|lane| {
                    lhs[lane].checked_div(rhs[lane]).unwrap_or(fallback)
                });
                let expected_rem: [$ty; LANES] = core::array::from_fn(|lane| {
                    lhs[lane].checked_rem(rhs[lane]).unwrap_or(fallback)
                });
                let lhs = Simd::<$ty, LANES>::from_array(lhs);
                let rhs = Simd::from_array(rhs);
                let fallback = Simd::splat(fallback);

                assert_eq!(lhs.div_or(rhs, fallback).to_array(), expected_div);
                assert_eq!(lhs.rem_or(rhs, fallback).to_array(), expected_rem);
            }

            #[test]
            fn three_lanes() {
                assert_safe_division::<3>();
            }

            #[test]
            fn five_lanes() {
                assert_safe_division::<5>();
            }
        }
    };
}

non_power_of_two_safe_signed_tests!(safe_i16, i16);
non_power_of_two_safe_signed_tests!(safe_i64, i64);
non_power_of_two_safe_signed_tests!(safe_isize, isize);
non_power_of_two_safe_unsigned_tests!(safe_u8, u8);
non_power_of_two_safe_unsigned_tests!(safe_u16, u16);
non_power_of_two_safe_unsigned_tests!(safe_u32, u32);
non_power_of_two_safe_unsigned_tests!(safe_u64, u64);
non_power_of_two_safe_unsigned_tests!(safe_usize, usize);

// AArch64 LLVM has historically ICE'd while lowering simd_rem when a divisor
// lane contains the signed minimum value in a non-power-of-two vector. Keep
// both safe division and remainder behavior checked against scalar semantics.
macro_rules! signed_minimum_division_remainder_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            fn assert_minimum_divisor<const LANES: usize>() {
                let lhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                    0 => <$ty>::MIN,
                    1 => <$ty>::MIN,
                    2 => 12,
                    3 => 17,
                    _ => -9,
                });
                let rhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                    0 => <$ty>::MIN,
                    1 => -1,
                    2 => 0,
                    3 => <$ty>::MIN,
                    _ => 3,
                });
                let fallback = 77 as $ty;
                let expected_div: [$ty; LANES] = core::array::from_fn(|lane| {
                    lhs[lane].checked_div(rhs[lane]).unwrap_or(fallback)
                });
                let expected_rem: [$ty; LANES] = core::array::from_fn(|lane| {
                    lhs[lane].checked_rem(rhs[lane]).unwrap_or(fallback)
                });

                let lhs = Simd::<$ty, LANES>::from_array(lhs);
                let rhs = Simd::from_array(rhs);
                let fallback = Simd::splat(fallback);
                assert_eq!(lhs.div_or(rhs, fallback).to_array(), expected_div);
                assert_eq!(lhs.rem_or(rhs, fallback).to_array(), expected_rem);
            }

            #[test]
            fn three_lanes() {
                assert_minimum_divisor::<3>();
            }

            #[test]
            fn five_lanes() {
                assert_minimum_divisor::<5>();
            }
        }
    };
}

signed_minimum_division_remainder_tests!(signed_i8_minimum_divisor, i8);
signed_minimum_division_remainder_tests!(signed_i16_minimum_divisor, i16);
signed_minimum_division_remainder_tests!(signed_i32_minimum_divisor, i32);
signed_minimum_division_remainder_tests!(signed_i64_minimum_divisor, i64);
signed_minimum_division_remainder_tests!(signed_isize_minimum_divisor, isize);

// AArch64 has a compiler-lowering workaround for non-power-of-two div/rem
// shapes. Keep power-of-two operator cases covered separately so they can use
// the vector intrinsic path without losing scalar edge-case semantics.
#[cfg(target_arch = "aarch64")]
mod aarch64_operator_divrem {
    use super::*;

    macro_rules! signed_operator_tests {
        ($module:ident, $ty:ty) => {
            mod $module {
                use super::*;

                test_helpers::test_lanes! {
                    fn signed_divrem_operators_match_scalar<const LANES: usize>() {
                        let lhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                            0 => <$ty>::MIN,
                            1 => <$ty>::MAX,
                            2 => -21,
                            3 => 21,
                            _ => -7,
                        });
                        let rhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                            0 => -1,
                            1 => 3,
                            2 => 4,
                            3 => -3,
                            _ => 2,
                        });
                        let expected_div: [$ty; LANES] = core::array::from_fn(|lane| {
                            lhs[lane].checked_div(rhs[lane]).unwrap_or(<$ty>::MIN)
                        });
                        let expected_rem: [$ty; LANES] = core::array::from_fn(|lane| {
                            lhs[lane].checked_rem(rhs[lane]).unwrap_or(0)
                        });

                        let lhs = Simd::<$ty, LANES>::from_array(lhs);
                        let rhs = Simd::<$ty, LANES>::from_array(rhs);
                        assert_eq!((lhs / rhs).to_array(), expected_div);
                        assert_eq!((lhs % rhs).to_array(), expected_rem);
                    }
                }
            }
        };
    }

    macro_rules! unsigned_operator_tests {
        ($module:ident, $ty:ty) => {
            mod $module {
                use super::*;

                test_helpers::test_lanes! {
                    fn unsigned_divrem_operators_match_scalar<const LANES: usize>() {
                        let lhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                            0 => <$ty>::MAX,
                            1 => 0,
                            2 => 21,
                            3 => 99,
                            _ => 7,
                        });
                        let rhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                            0 => 2,
                            1 => 3,
                            2 => 4,
                            3 => 9,
                            _ => 2,
                        });
                        let expected_div: [$ty; LANES] =
                            core::array::from_fn(|lane| lhs[lane] / rhs[lane]);
                        let expected_rem: [$ty; LANES] =
                            core::array::from_fn(|lane| lhs[lane] % rhs[lane]);

                        let lhs = Simd::<$ty, LANES>::from_array(lhs);
                        let rhs = Simd::<$ty, LANES>::from_array(rhs);
                        assert_eq!((lhs / rhs).to_array(), expected_div);
                        assert_eq!((lhs % rhs).to_array(), expected_rem);
                    }
                }
            }
        };
    }

    signed_operator_tests!(signed_i8, i8);
    signed_operator_tests!(signed_i16, i16);
    signed_operator_tests!(signed_i32, i32);
    signed_operator_tests!(signed_i64, i64);
    signed_operator_tests!(signed_isize, isize);

    unsigned_operator_tests!(unsigned_u8, u8);
    unsigned_operator_tests!(unsigned_u16, u16);
    unsigned_operator_tests!(unsigned_u32, u32);
    unsigned_operator_tests!(unsigned_u64, u64);
    unsigned_operator_tests!(unsigned_usize, usize);
}

// Exercise raw division and remainder operators with signed-MIN divisors on
// AArch64. The safe-wrapper tests cover this case too, but the operators have
// their own lowering paths and must be checked for non-power-of-two shapes.
#[cfg(target_arch = "aarch64")]
macro_rules! signed_minimum_divisor_operator_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            fn assert_minimum_divisor<const LANES: usize>() {
                let lhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                    0 => <$ty>::MIN,
                    1 => <$ty>::MIN,
                    2 => -21,
                    3 => 21,
                    _ => <$ty>::MAX,
                });
                let rhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 5 {
                    0 => <$ty>::MIN,
                    1 => 3,
                    2 => <$ty>::MIN,
                    3 => -5,
                    _ => 2,
                });
                let expected_div: [$ty; LANES] = core::array::from_fn(|lane| {
                    lhs[lane].checked_div(rhs[lane]).unwrap_or(<$ty>::MIN)
                });
                let expected_rem: [$ty; LANES] =
                    core::array::from_fn(|lane| lhs[lane].checked_rem(rhs[lane]).unwrap_or(0));

                let lhs = Simd::<$ty, LANES>::from_array(lhs);
                let rhs = Simd::<$ty, LANES>::from_array(rhs);
                assert_eq!((lhs / rhs).to_array(), expected_div);
                assert_eq!((lhs % rhs).to_array(), expected_rem);
            }

            #[test]
            fn three_lanes() {
                assert_minimum_divisor::<3>();
            }

            #[test]
            fn five_lanes() {
                assert_minimum_divisor::<5>();
            }

            #[test]
            fn six_lanes() {
                assert_minimum_divisor::<6>();
            }

            #[test]
            fn seven_lanes() {
                assert_minimum_divisor::<7>();
            }
        }
    };
}

#[cfg(target_arch = "aarch64")]
mod aarch64_signed_minimum_divisor_operators {
    use super::*;

    signed_minimum_divisor_operator_tests!(i8, i8);
    signed_minimum_divisor_operator_tests!(i16, i16);
    signed_minimum_divisor_operator_tests!(i32, i32);
    signed_minimum_divisor_operator_tests!(i64, i64);
    signed_minimum_divisor_operator_tests!(isize, isize);
}

macro_rules! zero_divisor_operator_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            #[test]
            #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
            #[should_panic(expected = "attempt to divide by zero")]
            fn division_operator_rejects_zero() {
                let lhs = Simd::<$ty, 3>::splat(1);
                let rhs = Simd::from_array([1, 0, 1]);
                let _ = lhs / rhs;
            }

            #[test]
            #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
            #[should_panic(expected = "attempt to calculate the remainder with a divisor of zero")]
            fn remainder_operator_rejects_zero() {
                let lhs = Simd::<$ty, 3>::splat(1);
                let rhs = Simd::from_array([1, 0, 1]);
                let _ = lhs % rhs;
            }

            // Four lanes exercise the power-of-two path that reaches the SIMD
            // intrinsic after the vector-wide zero-divisor guard.
            #[test]
            #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
            #[should_panic(expected = "attempt to divide by zero")]
            fn division_operator_rejects_zero_in_power_of_two_vector() {
                let lhs = Simd::<$ty, 4>::splat(1);
                let rhs = Simd::from_array([1, 0, 1, 1]);
                let _ = lhs / rhs;
            }

            #[test]
            #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
            #[should_panic(expected = "attempt to calculate the remainder with a divisor of zero")]
            fn remainder_operator_rejects_zero_in_power_of_two_vector() {
                let lhs = Simd::<$ty, 4>::splat(1);
                let rhs = Simd::from_array([1, 0, 1, 1]);
                let _ = lhs % rhs;
            }
        }
    };
}

mod zero_divisor_operators {
    use super::*;

    #[cfg(target_arch = "wasm32")]
    wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

    zero_divisor_operator_tests!(signed_i8, i8);
    zero_divisor_operator_tests!(signed_i16, i16);
    zero_divisor_operator_tests!(signed_i32, i32);
    zero_divisor_operator_tests!(signed_i64, i64);
    zero_divisor_operator_tests!(signed_isize, isize);

    zero_divisor_operator_tests!(unsigned_u8, u8);
    zero_divisor_operator_tests!(unsigned_u16, u16);
    zero_divisor_operator_tests!(unsigned_u32, u32);
    zero_divisor_operator_tests!(unsigned_u64, u64);
    zero_divisor_operator_tests!(unsigned_usize, usize);
}
