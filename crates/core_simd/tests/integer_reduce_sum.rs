#![feature(portable_simd)]

use core_simd::simd::{
    Simd,
    num::{SimdInt, SimdUint},
};

macro_rules! signed_reduce_sum_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn reduce_sum_matches_wrapping_scalar_fold<const LANES: usize>() {
                    let values: [$ty; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => <$ty>::MIN,
                        1 => <$ty>::MAX,
                        2 => -1,
                        3 => 1,
                        4 => <$ty>::MIN + 1,
                        5 => <$ty>::MAX - 1,
                        6 => 0,
                        _ => lane as $ty,
                    });
                    let expected = values
                        .into_iter()
                        .fold(0 as $ty, |sum, value| sum.wrapping_add(value));

                    assert_eq!(
                        Simd::<$ty, LANES>::from_array(values).reduce_sum(),
                        expected,
                        "signed wrapping reduction, lanes={LANES}",
                    );
                }
            }
        }
    };
}

macro_rules! unsigned_reduce_sum_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn reduce_sum_matches_wrapping_scalar_fold<const LANES: usize>() {
                    let values: [$ty; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 0,
                        1 => <$ty>::MAX,
                        2 => <$ty>::MAX - 1,
                        3 => 1,
                        4 => <$ty>::MAX / 2,
                        5 => <$ty>::MAX / 3,
                        6 => 0,
                        _ => lane as $ty,
                    });
                    let expected = values
                        .into_iter()
                        .fold(0 as $ty, |sum, value| sum.wrapping_add(value));

                    assert_eq!(
                        Simd::<$ty, LANES>::from_array(values).reduce_sum(),
                        expected,
                        "unsigned wrapping reduction, lanes={LANES}",
                    );
                }
            }
        }
    };
}

signed_reduce_sum_tests!(i8_cases, i8);
signed_reduce_sum_tests!(i16_cases, i16);
signed_reduce_sum_tests!(i32_cases, i32);
signed_reduce_sum_tests!(i64_cases, i64);
signed_reduce_sum_tests!(isize_cases, isize);

unsigned_reduce_sum_tests!(u8_cases, u8);
unsigned_reduce_sum_tests!(u16_cases, u16);
unsigned_reduce_sum_tests!(u32_cases, u32);
unsigned_reduce_sum_tests!(u64_cases, u64);
unsigned_reduce_sum_tests!(usize_cases, usize);
