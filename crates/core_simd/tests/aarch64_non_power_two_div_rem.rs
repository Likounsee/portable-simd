#![cfg(target_arch = "aarch64")]
#![cfg_attr(target_arch = "aarch64", feature(portable_simd))]

use core_simd::simd::{
    Simd,
    num::{SimdInt, SimdUint},
};

macro_rules! signed_non_power_of_two_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            fn check<const LANES: usize>(rotation: usize) {
                let lhs: [$ty; LANES] = core::array::from_fn(|lane| match (lane + rotation) % 5 {
                    0 => <$ty>::MIN,
                    1 => -17,
                    2 => <$ty>::MAX,
                    3 => <$ty>::MIN,
                    _ => <$ty>::MIN,
                });
                let rhs: [$ty; LANES] = core::array::from_fn(|lane| match (lane + rotation) % 5 {
                    0 => <$ty>::MIN,
                    1 => <$ty>::MIN,
                    2 => <$ty>::MIN,
                    3 => 0,
                    _ => -1,
                });
                let fallback = <$ty>::MIN + 7;
                let actual = Simd::<$ty, LANES>::from_array(lhs)
                    .rem_or(Simd::from_array(rhs), Simd::splat(fallback))
                    .to_array();
                let expected = core::array::from_fn(|lane| {
                    if rhs[lane] == 0 || (lhs[lane] == <$ty>::MIN && rhs[lane] == -1) {
                        fallback
                    } else {
                        lhs[lane] % rhs[lane]
                    }
                });
                assert_eq!(actual, expected, "signed rem_or for {} lanes", LANES);

                let div_actual = Simd::<$ty, LANES>::from_array(lhs)
                    .div_or(Simd::from_array(rhs), Simd::splat(fallback))
                    .to_array();
                let div_expected = core::array::from_fn(|lane| {
                    if rhs[lane] == 0 || (lhs[lane] == <$ty>::MIN && rhs[lane] == -1) {
                        fallback
                    } else {
                        lhs[lane] / rhs[lane]
                    }
                });
                assert_eq!(
                    div_actual, div_expected,
                    "signed div_or for {} lanes",
                    LANES
                );
            }

            #[test]
            fn three_lanes() {
                for rotation in 0..5 {
                    check::<3>(rotation);
                }
            }

            #[test]
            fn five_lanes() {
                for rotation in 0..5 {
                    check::<5>(rotation);
                }
            }

            #[test]
            fn six_lanes() {
                for rotation in 0..5 {
                    check::<6>(rotation);
                }
            }

            #[test]
            fn seven_lanes() {
                for rotation in 0..5 {
                    check::<7>(rotation);
                }
            }
        }
    };
}

macro_rules! unsigned_non_power_of_two_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            fn check<const LANES: usize>(rotation: usize) {
                let lhs: [$ty; LANES] = core::array::from_fn(|lane| match (lane + rotation) % 5 {
                    0 => <$ty>::MAX,
                    1 => <$ty>::MAX - 1,
                    2 => 17,
                    3 => 0,
                    _ => 42,
                });
                let rhs: [$ty; LANES] = core::array::from_fn(|lane| match (lane + rotation) % 5 {
                    0 => <$ty>::MIN,
                    1 => 0,
                    2 => <$ty>::MAX,
                    3 => 1,
                    _ => 3,
                });
                let fallback = <$ty>::MAX - 7;
                let vector = Simd::<$ty, LANES>::from_array(lhs);
                let divisors = Simd::from_array(rhs);
                let actual_rem = vector.rem_or(divisors, Simd::splat(fallback)).to_array();
                let expected_rem = core::array::from_fn(|lane| {
                    if rhs[lane] == 0 {
                        fallback
                    } else {
                        lhs[lane] % rhs[lane]
                    }
                });
                assert_eq!(
                    actual_rem, expected_rem,
                    "unsigned rem_or for {} lanes",
                    LANES
                );

                let actual_div = vector.div_or(divisors, Simd::splat(fallback)).to_array();
                let expected_div = core::array::from_fn(|lane| {
                    if rhs[lane] == 0 {
                        fallback
                    } else {
                        lhs[lane] / rhs[lane]
                    }
                });
                assert_eq!(
                    actual_div, expected_div,
                    "unsigned div_or for {} lanes",
                    LANES
                );
            }

            #[test]
            fn three_lanes() {
                for rotation in 0..5 {
                    check::<3>(rotation);
                }
            }

            #[test]
            fn five_lanes() {
                for rotation in 0..5 {
                    check::<5>(rotation);
                }
            }

            #[test]
            fn six_lanes() {
                for rotation in 0..5 {
                    check::<6>(rotation);
                }
            }

            #[test]
            fn seven_lanes() {
                for rotation in 0..5 {
                    check::<7>(rotation);
                }
            }
        }
    };
}

signed_non_power_of_two_tests!(i8_cases, i8);
signed_non_power_of_two_tests!(i16_cases, i16);
signed_non_power_of_two_tests!(i32_cases, i32);
signed_non_power_of_two_tests!(i64_cases, i64);
signed_non_power_of_two_tests!(isize_cases, isize);

unsigned_non_power_of_two_tests!(u8_cases, u8);
unsigned_non_power_of_two_tests!(u16_cases, u16);
unsigned_non_power_of_two_tests!(u32_cases, u32);
unsigned_non_power_of_two_tests!(u64_cases, u64);
unsigned_non_power_of_two_tests!(usize_cases, usize);
NaN