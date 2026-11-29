#![feature(portable_simd)]

use core_simd::simd::Simd;
use core_simd::simd::num::{SimdInt, SimdUint};

macro_rules! signed_unchecked_arithmetic_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            #[test]
            fn unchecked_div_rem_signed_boundaries() {
                let lhs = Simd::<$ty, 4>::from_array([<$ty>::MIN, <$ty>::MAX, -1, 1]);
                let rhs = Simd::<$ty, 4>::from_array([1, -1, <$ty>::MIN, <$ty>::MAX]);

                // SAFETY: Divisors are nonzero and MIN / -1 is never evaluated.
                let quotient = unsafe { lhs.unchecked_div(rhs) };
                // SAFETY: Divisors are nonzero and MIN % -1 is never evaluated.
                let remainder = unsafe { lhs.unchecked_rem(rhs) };

                assert_eq!(quotient.to_array(), [<$ty>::MIN, -(<$ty>::MAX), 0, 0]);
                assert_eq!(remainder.to_array(), [0, 0, -1, 1]);
            }

            test_helpers::test_lanes! {
                fn unchecked_arithmetic<const LANES: usize>() {
                    let lhs: [$ty; LANES] = core::array::from_fn(|lane| {
                        match lane % 4 {
                            0 => -6,
                            1 => -3,
                            2 => 2,
                            _ => 5,
                        }
                    });
                    let rhs: [$ty; LANES] = core::array::from_fn(|lane| {
                        match lane % 4 {
                            0 => 2,
                            1 => -2,
                            2 => 3,
                            _ => -1,
                        }
                    });
                    let left = Simd::<$ty, LANES>::from_array(lhs);
                    let right = Simd::<$ty, LANES>::from_array(rhs);

                    // SAFETY: The chosen operands cannot overflow for any supported integer width.
                    let add = unsafe { left.unchecked_add(right) };
                    // SAFETY: The chosen operands cannot overflow for any supported integer width.
                    let sub = unsafe { left.unchecked_sub(right) };
                    // SAFETY: The chosen operands cannot overflow for any supported integer width.
                    let mul = unsafe { left.unchecked_mul(right) };
                    // SAFETY: Every divisor is nonzero and no signed MIN / -1 pair occurs.
                    let div = unsafe { left.unchecked_div(right) };
                    // SAFETY: Every divisor is nonzero and no signed MIN % -1 pair occurs.
                    let rem = unsafe { left.unchecked_rem(right) };

                    let expected_add = core::array::from_fn(|lane| {
                        // SAFETY: The chosen operands cannot overflow.
                        unsafe { lhs[lane].unchecked_add(rhs[lane]) }
                    });
                    let expected_sub = core::array::from_fn(|lane| {
                        // SAFETY: The chosen operands cannot overflow.
                        unsafe { lhs[lane].unchecked_sub(rhs[lane]) }
                    });
                    let expected_mul = core::array::from_fn(|lane| {
                        // SAFETY: The chosen operands cannot overflow.
                        unsafe { lhs[lane].unchecked_mul(rhs[lane]) }
                    });
                    // The scalar reference uses checked operators; the selected inputs are
                    // valid, so this independently verifies the SIMD unchecked operations.
                    let expected_div =
                        core::array::from_fn(|lane| lhs[lane] / rhs[lane]);
                    let expected_rem =
                        core::array::from_fn(|lane| lhs[lane] % rhs[lane]);

                    assert_eq!(add.to_array(), expected_add);
                    assert_eq!(sub.to_array(), expected_sub);
                    assert_eq!(mul.to_array(), expected_mul);
                    assert_eq!(div.to_array(), expected_div);
                    assert_eq!(rem.to_array(), expected_rem);

                    // Exercise arbitrary bit patterns as well as the small
                    // hand-picked values above. Keep every divisor valid for
                    // the unchecked contract, including MIN / -1.
                    let mut state = 0x9e37_79b9_7f4a_7c15_u128;
                    for _ in 0..16 {
                        let random_lhs: [$ty; LANES] = core::array::from_fn(|_| {
                            state = state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1_442_695_040_888_963_407);
                            state as $ty
                        });
                        let random_rhs: [$ty; LANES] = core::array::from_fn(|lane| {
                            state = state
                                .wrapping_mul(2_862_933_555_777_941_757)
                                .wrapping_add(3_037_000_493);
                            let divisor = state as $ty;
                            if divisor == 0 || (random_lhs[lane] == <$ty>::MIN && divisor == -1) {
                                1
                            } else {
                                divisor
                            }
                        });
                        let lhs = Simd::<$ty, LANES>::from_array(random_lhs);
                        let rhs = Simd::<$ty, LANES>::from_array(random_rhs);
                        // SAFETY: Divisors are nonzero and MIN / -1 is excluded above.
                        let quotient = unsafe { lhs.unchecked_div(rhs) };
                        // SAFETY: Divisors are nonzero and MIN % -1 is excluded above.
                        let remainder = unsafe { lhs.unchecked_rem(rhs) };
                        assert_eq!(
                            quotient.to_array(),
                            core::array::from_fn(|lane| random_lhs[lane] / random_rhs[lane]),
                        );
                        assert_eq!(
                            remainder.to_array(),
                            core::array::from_fn(|lane| random_lhs[lane] % random_rhs[lane]),
                        );
                    }
                }
            }
        }
    };
}

macro_rules! unsigned_unchecked_arithmetic_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            #[test]
            fn unchecked_div_rem_unsigned_boundaries() {
                let lhs = Simd::<$ty, 4>::from_array([<$ty>::MAX, <$ty>::MAX, 0, <$ty>::MAX]);
                let rhs = Simd::<$ty, 4>::from_array([1, <$ty>::MAX, <$ty>::MAX, 2]);

                // SAFETY: Every divisor is nonzero.
                let quotient = unsafe { lhs.unchecked_div(rhs) };
                // SAFETY: Every divisor is nonzero.
                let remainder = unsafe { lhs.unchecked_rem(rhs) };

                assert_eq!(quotient.to_array(), [<$ty>::MAX, 1, 0, <$ty>::MAX / 2]);
                assert_eq!(remainder.to_array(), [0, 0, 0, <$ty>::MAX % 2]);
            }

            test_helpers::test_lanes! {
                fn unchecked_arithmetic<const LANES: usize>() {
                    let lhs: [$ty; LANES] =
                        core::array::from_fn(|lane| (lane as $ty).wrapping_add(10));
                    let rhs: [$ty; LANES] =
                        core::array::from_fn(|lane| (lane % 3 + 1) as $ty);
                    let left = Simd::<$ty, LANES>::from_array(lhs);
                    let right = Simd::<$ty, LANES>::from_array(rhs);

                    // SAFETY: The chosen operands cannot overflow for any supported integer width.
                    let add = unsafe { left.unchecked_add(right) };
                    // SAFETY: lhs is always greater than rhs.
                    let sub = unsafe { left.unchecked_sub(right) };
                    // SAFETY: The chosen operands cannot overflow for any supported integer width.
                    let mul = unsafe { left.unchecked_mul(right) };
                    // SAFETY: rhs is always nonzero.
                    let div = unsafe { left.unchecked_div(right) };
                    // SAFETY: rhs is always nonzero.
                    let rem = unsafe { left.unchecked_rem(right) };

                    let expected_add = core::array::from_fn(|lane| {
                        // SAFETY: The chosen operands cannot overflow.
                        unsafe { lhs[lane].unchecked_add(rhs[lane]) }
                    });
                    let expected_sub = core::array::from_fn(|lane| {
                        // SAFETY: lhs is always greater than rhs.
                        unsafe { lhs[lane].unchecked_sub(rhs[lane]) }
                    });
                    let expected_mul = core::array::from_fn(|lane| {
                        // SAFETY: The chosen operands cannot overflow.
                        unsafe { lhs[lane].unchecked_mul(rhs[lane]) }
                    });
                    // The scalar reference uses checked operators; rhs is always nonzero.
                    let expected_div =
                        core::array::from_fn(|lane| lhs[lane] / rhs[lane]);
                    let expected_rem =
                        core::array::from_fn(|lane| lhs[lane] % rhs[lane]);

                    assert_eq!(add.to_array(), expected_add);
                    assert_eq!(sub.to_array(), expected_sub);
                    assert_eq!(mul.to_array(), expected_mul);
                    assert_eq!(div.to_array(), expected_div);
                    assert_eq!(rem.to_array(), expected_rem);

                    // Exercise arbitrary unsigned bit patterns with nonzero
                    // divisors so SIMD lowering is compared against scalar
                    // checked division and remainder for every lane shape.
                    let mut state = 0xd1b5_4a32_d192_ed03_u128;
                    for _ in 0..16 {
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
                            let divisor = state as $ty;
                            if divisor == 0 { 1 } else { divisor }
                        });
                        let lhs = Simd::<$ty, LANES>::from_array(random_lhs);
                        let rhs = Simd::<$ty, LANES>::from_array(random_rhs);
                        // SAFETY: Every generated divisor is nonzero.
                        let quotient = unsafe { lhs.unchecked_div(rhs) };
                        // SAFETY: Every generated divisor is nonzero.
                        let remainder = unsafe { lhs.unchecked_rem(rhs) };
                        assert_eq!(
                            quotient.to_array(),
                            core::array::from_fn(|lane| random_lhs[lane] / random_rhs[lane]),
                        );
                        assert_eq!(
                            remainder.to_array(),
                            core::array::from_fn(|lane| random_lhs[lane] % random_rhs[lane]),
                        );
                    }
                }
            }
        }
    };
}

signed_unchecked_arithmetic_tests! { i8_tests, i8 }
signed_unchecked_arithmetic_tests! { i16_tests, i16 }
signed_unchecked_arithmetic_tests! { i32_tests, i32 }
signed_unchecked_arithmetic_tests! { i64_tests, i64 }
signed_unchecked_arithmetic_tests! { isize_tests, isize }

unsigned_unchecked_arithmetic_tests! { u8_tests, u8 }
unsigned_unchecked_arithmetic_tests! { u16_tests, u16 }
unsigned_unchecked_arithmetic_tests! { u32_tests, u32 }
unsigned_unchecked_arithmetic_tests! { u64_tests, u64 }
unsigned_unchecked_arithmetic_tests! { usize_tests, usize }
