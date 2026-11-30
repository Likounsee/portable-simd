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

            #[test]
            fn larger_non_power_of_two_shapes() {
                for rotation in 0..5 {
                    check::<9>(rotation);
                    check::<15>(rotation);
                    check::<17>(rotation);
                    check::<31>(rotation);
                    check::<33>(rotation);
                    check::<47>(rotation);
                    check::<63>(rotation);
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

            #[test]
            fn larger_non_power_of_two_shapes() {
                for rotation in 0..5 {
                    check::<9>(rotation);
                    check::<15>(rotation);
                    check::<17>(rotation);
                    check::<31>(rotation);
                    check::<33>(rotation);
                    check::<47>(rotation);
                    check::<63>(rotation);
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

// Directly exercise the raw integer operators, rather than only the safe
// wrappers. This covers the AArch64 odd-lane fallback and signed wrapping
// behavior for MIN / -1.
macro_rules! signed_raw_operator_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            fn check<const LANES: usize>() {
                const LHS: [$ty; 6] = [<$ty>::MIN, -1, 0, 1, 17, <$ty>::MAX];
                const RHS: [$ty; 6] = [<$ty>::MIN, -3, -1, 1, 3, <$ty>::MAX];

                for base in (0..36).step_by(LANES) {
                    let lhs: [$ty; LANES] =
                        core::array::from_fn(|lane| LHS[((base + lane) % 36) / 6]);
                    let rhs: [$ty; LANES] = core::array::from_fn(|lane| RHS[(base + lane) % 6]);
                    let expected_div: [$ty; LANES] =
                        core::array::from_fn(|lane| lhs[lane].wrapping_div(rhs[lane]));
                    let expected_rem: [$ty; LANES] =
                        core::array::from_fn(|lane| lhs[lane].wrapping_rem(rhs[lane]));
                    let lhs = Simd::<$ty, LANES>::from_array(lhs);
                    let rhs = Simd::<$ty, LANES>::from_array(rhs);

                    assert_eq!((lhs / rhs).to_array(), expected_div);
                    assert_eq!((lhs % rhs).to_array(), expected_rem);
                }
            }

            #[test]
            fn three_lanes() {
                check::<3>();
            }
            #[test]
            fn five_lanes() {
                check::<5>();
            }
            #[test]
            fn six_lanes() {
                check::<6>();
            }
            #[test]
            fn seven_lanes() {
                check::<7>();
            }

            #[test]
            fn larger_non_power_of_two_shapes() {
                check::<9>();
                check::<15>();
                check::<17>();
                check::<31>();
                check::<33>();
                check::<47>();
                check::<63>();
            }
        }
    };
}

macro_rules! unsigned_raw_operator_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            fn check<const LANES: usize>() {
                const LHS: [$ty; 6] = [0, 1, 2, 17, <$ty>::MAX / 2, <$ty>::MAX];
                const RHS: [$ty; 6] = [1, 2, 3, 5, <$ty>::MAX / 2, <$ty>::MAX];

                for base in (0..36).step_by(LANES) {
                    let lhs: [$ty; LANES] =
                        core::array::from_fn(|lane| LHS[((base + lane) % 36) / 6]);
                    let rhs: [$ty; LANES] = core::array::from_fn(|lane| RHS[(base + lane) % 6]);
                    let expected_div: [$ty; LANES] =
                        core::array::from_fn(|lane| lhs[lane] / rhs[lane]);
                    let expected_rem: [$ty; LANES] =
                        core::array::from_fn(|lane| lhs[lane] % rhs[lane]);
                    let lhs = Simd::<$ty, LANES>::from_array(lhs);
                    let rhs = Simd::from_array(rhs);

                    assert_eq!((lhs / rhs).to_array(), expected_div);
                    assert_eq!((lhs % rhs).to_array(), expected_rem);
                }
            }

            #[test]
            fn three_lanes() {
                check::<3>();
            }
            #[test]
            fn five_lanes() {
                check::<5>();
            }
            #[test]
            fn six_lanes() {
                check::<6>();
            }
            #[test]
            fn seven_lanes() {
                check::<7>();
            }

            #[test]
            fn larger_non_power_of_two_shapes() {
                check::<9>();
                check::<15>();
                check::<17>();
                check::<31>();
                check::<33>();
                check::<47>();
                check::<63>();
            }
        }
    };
}

signed_raw_operator_tests!(raw_i8, i8);
signed_raw_operator_tests!(raw_i16, i16);
signed_raw_operator_tests!(raw_i32, i32);
signed_raw_operator_tests!(raw_i64, i64);
signed_raw_operator_tests!(raw_isize, isize);

unsigned_raw_operator_tests!(raw_u8, u8);
unsigned_raw_operator_tests!(raw_u16, u16);
unsigned_raw_operator_tests!(raw_u32, u32);
unsigned_raw_operator_tests!(raw_u64, u64);
unsigned_raw_operator_tests!(raw_usize, usize);

// Randomized odd-lane regression coverage. Keep the generator integer-only so
// the same reproducible vectors are exercised on every AArch64 runner.
macro_rules! signed_randomized_non_power_of_two_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            fn check<const LANES: usize>() {
                let mut lhs_state = 0x9e37_79b9_7f4a_7c15_u64;
                let mut rhs_state = 0xd1b5_4a32_d192_ed03_u64;
                let fallback = <$ty>::MIN + 11;

                for round in 0..256 {
                    let lhs: [$ty; LANES] = core::array::from_fn(|lane| {
                        lhs_state = lhs_state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        match (round + lane) % 13 {
                            0 => <$ty>::MIN,
                            1 => <$ty>::MAX,
                            2 => -1,
                            _ => lhs_state as $ty,
                        }
                    });
                    let rhs: [$ty; LANES] = core::array::from_fn(|lane| {
                        rhs_state = rhs_state
                            .wrapping_mul(2_862_933_555_777_941_757)
                            .wrapping_add(3_037_000_493);
                        match (round + lane) % 13 {
                            0 => -1,
                            1 => <$ty>::MIN,
                            2 => 0,
                            _ => {
                                let value = rhs_state as $ty;
                                if value == 0 { 1 } else { value }
                            }
                        }
                    });

                    let raw_rhs = rhs.map(|value| if value == 0 { 1 } else { value });
                    let expected_div =
                        core::array::from_fn(|lane| lhs[lane].wrapping_div(raw_rhs[lane]));
                    let expected_rem =
                        core::array::from_fn(|lane| lhs[lane].wrapping_rem(raw_rhs[lane]));
                    let vector = Simd::<$ty, LANES>::from_array(lhs);
                    let divisors = Simd::<$ty, LANES>::from_array(raw_rhs);
                    assert_eq!((vector / divisors).to_array(), expected_div);
                    assert_eq!((vector % divisors).to_array(), expected_rem);

                    let expected_safe_div = core::array::from_fn(|lane| {
                        if rhs[lane] == 0 || (lhs[lane] == <$ty>::MIN && rhs[lane] == -1) {
                            fallback
                        } else {
                            lhs[lane] / rhs[lane]
                        }
                    });
                    let expected_safe_rem = core::array::from_fn(|lane| {
                        if rhs[lane] == 0 || (lhs[lane] == <$ty>::MIN && rhs[lane] == -1) {
                            fallback
                        } else {
                            lhs[lane] % rhs[lane]
                        }
                    });
                    let divisors = Simd::<$ty, LANES>::from_array(rhs);
                    assert_eq!(
                        vector.div_or(divisors, Simd::splat(fallback)).to_array(),
                        expected_safe_div
                    );
                    assert_eq!(
                        vector.rem_or(divisors, Simd::splat(fallback)).to_array(),
                        expected_safe_rem
                    );
                }
            }

            #[test]
            fn randomized_three_lanes() {
                check::<3>();
            }
            #[test]
            fn randomized_five_lanes() {
                check::<5>();
            }
            #[test]
            fn randomized_six_lanes() {
                check::<6>();
            }
            #[test]
            fn randomized_seven_lanes() {
                check::<7>();
            }

            #[test]
            fn randomized_larger_non_power_of_two_shapes() {
                check::<9>();
                check::<15>();
                check::<17>();
                check::<31>();
                check::<33>();
                check::<47>();
                check::<63>();
            }
        }
    };
}

macro_rules! unsigned_randomized_non_power_of_two_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            fn check<const LANES: usize>() {
                let mut lhs_state = 0x9e37_79b9_7f4a_7c15_u64;
                let mut rhs_state = 0xd1b5_4a32_d192_ed03_u64;
                let fallback = <$ty>::MAX - 11;

                for round in 0..256 {
                    let lhs: [$ty; LANES] = core::array::from_fn(|lane| {
                        lhs_state = lhs_state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        match (round + lane) % 11 {
                            0 => 0,
                            1 => <$ty>::MAX,
                            _ => lhs_state as $ty,
                        }
                    });
                    let rhs: [$ty; LANES] = core::array::from_fn(|lane| {
                        rhs_state = rhs_state
                            .wrapping_mul(2_862_933_555_777_941_757)
                            .wrapping_add(3_037_000_493);
                        if (round + lane) % 11 == 0 {
                            0
                        } else {
                            let value = rhs_state as $ty;
                            if value == 0 { 1 } else { value }
                        }
                    });

                    let raw_rhs = rhs.map(|value| if value == 0 { 1 } else { value });
                    let expected_div = core::array::from_fn(|lane| lhs[lane] / raw_rhs[lane]);
                    let expected_rem = core::array::from_fn(|lane| lhs[lane] % raw_rhs[lane]);
                    let vector = Simd::<$ty, LANES>::from_array(lhs);
                    let divisors = Simd::<$ty, LANES>::from_array(raw_rhs);
                    assert_eq!((vector / divisors).to_array(), expected_div);
                    assert_eq!((vector % divisors).to_array(), expected_rem);

                    let expected_safe_div = core::array::from_fn(|lane| {
                        if rhs[lane] == 0 {
                            fallback
                        } else {
                            lhs[lane] / rhs[lane]
                        }
                    });
                    let expected_safe_rem = core::array::from_fn(|lane| {
                        if rhs[lane] == 0 {
                            fallback
                        } else {
                            lhs[lane] % rhs[lane]
                        }
                    });
                    let divisors = Simd::<$ty, LANES>::from_array(rhs);
                    assert_eq!(
                        vector.div_or(divisors, Simd::splat(fallback)).to_array(),
                        expected_safe_div
                    );
                    assert_eq!(
                        vector.rem_or(divisors, Simd::splat(fallback)).to_array(),
                        expected_safe_rem
                    );
                }
            }

            #[test]
            fn randomized_three_lanes() {
                check::<3>();
            }
            #[test]
            fn randomized_five_lanes() {
                check::<5>();
            }
            #[test]
            fn randomized_six_lanes() {
                check::<6>();
            }
            #[test]
            fn randomized_seven_lanes() {
                check::<7>();
            }

            #[test]
            fn randomized_larger_non_power_of_two_shapes() {
                check::<9>();
                check::<15>();
                check::<17>();
                check::<31>();
                check::<33>();
                check::<47>();
                check::<63>();
            }
        }
    };
}

signed_randomized_non_power_of_two_tests!(random_i8, i8);
signed_randomized_non_power_of_two_tests!(random_i16, i16);
signed_randomized_non_power_of_two_tests!(random_i32, i32);
signed_randomized_non_power_of_two_tests!(random_i64, i64);
signed_randomized_non_power_of_two_tests!(random_isize, isize);

unsigned_randomized_non_power_of_two_tests!(random_u8, u8);
unsigned_randomized_non_power_of_two_tests!(random_u16, u16);
unsigned_randomized_non_power_of_two_tests!(random_u32, u32);
unsigned_randomized_non_power_of_two_tests!(random_u64, u64);
unsigned_randomized_non_power_of_two_tests!(random_usize, usize);
