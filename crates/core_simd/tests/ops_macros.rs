/// Implements a test on a unary operation using proptest.
///
/// Compares the vector operation to the equivalent scalar operation.
#[macro_export]
macro_rules! impl_unary_op_test {
    { $scalar:ty, $trait:ident :: $fn:ident, $scalar_fn:expr } => {
        test_helpers::test_lanes! {
            fn $fn<const LANES: usize>() {
                test_helpers::test_unary_elementwise_flush_subnormals(
                    &<core_simd::simd::Simd<$scalar, LANES> as core::ops::$trait>::$fn,
                    &$scalar_fn,
                    &|_| true,
                );
            }
        }
    };
    { $scalar:ty, $trait:ident :: $fn:ident } => {
        impl_unary_op_test! { $scalar, $trait::$fn, <$scalar as core::ops::$trait>::$fn }
    };
}

/// Implements a test on a binary operation using proptest.
///
/// Compares the vector operation to the equivalent scalar operation.
#[macro_export]
macro_rules! impl_binary_op_test {
    { $scalar:ty, $trait:ident :: $fn:ident, $trait_assign:ident :: $fn_assign:ident, $scalar_fn:expr } => {
        mod $fn {
            use super::*;
            use core_simd::simd::Simd;

            test_helpers::test_lanes! {
                fn normal<const LANES: usize>() {
                    test_helpers::test_binary_elementwise_flush_subnormals(
                        &<Simd<$scalar, LANES> as core::ops::$trait>::$fn,
                        &$scalar_fn,
                        &|_, _| true,
                    );
                }

                fn assign<const LANES: usize>() {
                    test_helpers::test_binary_elementwise_flush_subnormals(
                        &|mut a, b| { <Simd<$scalar, LANES> as core::ops::$trait_assign>::$fn_assign(&mut a, b); a },
                        &$scalar_fn,
                        &|_, _| true,
                    );
                }
            }
        }
    };
    { $scalar:ty, $trait:ident :: $fn:ident, $trait_assign:ident :: $fn_assign:ident } => {
        impl_binary_op_test! { $scalar, $trait::$fn, $trait_assign::$fn_assign, <$scalar as core::ops::$trait>::$fn }
    };
}

/// Implements a test on a binary operation using proptest.
///
/// Like `impl_binary_op_test`, but allows providing a function for rejecting particular inputs
/// (like the `proptest_assume` macro).
///
/// Compares the vector operation to the equivalent scalar operation.
#[macro_export]
macro_rules! impl_binary_checked_op_test {
    { $scalar:ty, $trait:ident :: $fn:ident, $trait_assign:ident :: $fn_assign:ident, $scalar_fn:expr, $check_fn:expr } => {
        mod $fn {
            use super::*;
            use core_simd::simd::Simd;

            test_helpers::test_lanes! {
                fn normal<const LANES: usize>() {
                    #![allow(clippy::redundant_closure_call)]
                    test_helpers::test_binary_elementwise(
                        &<Simd<$scalar, LANES> as core::ops::$trait>::$fn,
                        &$scalar_fn,
                        &|x, y| x.iter().zip(y.iter()).all(|(x, y)| $check_fn(*x, *y)),
                    );
                }

                fn assign<const LANES: usize>() {
                    #![allow(clippy::redundant_closure_call)]
                    test_helpers::test_binary_elementwise(
                        &|mut a, b| { <Simd<$scalar, LANES> as core::ops::$trait_assign>::$fn_assign(&mut a, b); a },
                        &$scalar_fn,
                        &|x, y| x.iter().zip(y.iter()).all(|(x, y)| $check_fn(*x, *y)),
                    )
                }
            }
        }
    };
    { $scalar:ty, $trait:ident :: $fn:ident, $trait_assign:ident :: $fn_assign:ident, $check_fn:expr } => {
        impl_binary_checked_op_test! { $scalar, $trait::$fn, $trait_assign::$fn_assign, <$scalar as core::ops::$trait>::$fn, $check_fn }
    };
}

#[macro_export]
macro_rules! impl_common_integer_tests {
    { $vector:ident, $scalar:ident } => {
        test_helpers::test_lanes! {
            fn shr<const LANES: usize>() {
                use core::ops::Shr;
                let shr = |x: $scalar, y: $scalar| x.wrapping_shr(y as _);
                test_helpers::test_binary_elementwise(
                    &<$vector::<LANES> as Shr<$vector::<LANES>>>::shr,
                    &shr,
                    &|_, _| true,
                );
                test_helpers::test_binary_scalar_rhs_elementwise(
                    &<$vector::<LANES> as Shr<$scalar>>::shr,
                    &shr,
                    &|_, _| true,
                );
            }

            fn shl<const LANES: usize>() {
                use core::ops::Shl;
                let shl = |x: $scalar, y: $scalar| x.wrapping_shl(y as _);
                test_helpers::test_binary_elementwise(
                    &<$vector::<LANES> as Shl<$vector::<LANES>>>::shl,
                    &shl,
                    &|_, _| true,
                );
                test_helpers::test_binary_scalar_rhs_elementwise(
                    &<$vector::<LANES> as Shl<$scalar>>::shl,
                    &shl,
                    &|_, _| true,
                );
            }

            fn rotate_left<const LANES: usize>() {
                let values: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                    0 => 0,
                    1 => 1,
                    2 => Scalar::MAX,
                    _ => Scalar::MIN,
                });
                let vector = $vector::<LANES>::from_array(values);
                for shift in [0, 1, Scalar::BITS - 1, Scalar::BITS, Scalar::BITS + 1] {
                    let expected = core::array::from_fn(|lane| values[lane].rotate_left(shift));
                    assert_eq!(vector.rotate_left(shift).to_array(), expected);
                }
            }

            fn rotate_right<const LANES: usize>() {
                let values: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                    0 => 0,
                    1 => 1,
                    2 => Scalar::MAX,
                    _ => Scalar::MIN,
                });
                let vector = $vector::<LANES>::from_array(values);
                for shift in [0, 1, Scalar::BITS - 1, Scalar::BITS, Scalar::BITS + 1] {
                    let expected = core::array::from_fn(|lane| values[lane].rotate_right(shift));
                    assert_eq!(vector.rotate_right(shift).to_array(), expected);
                }
            }

            fn reduce_sum<const LANES: usize>() {
                test_helpers::test_1(&|x| {
                    use test_helpers::subnormals::{flush, flush_in};
                    test_helpers::prop_assert_biteq! (
                        $vector::<LANES>::from_array(x).reduce_sum(),
                        x.iter().copied().fold(0 as $scalar, $scalar::wrapping_add),
                        flush(x.iter().copied().map(flush_in).fold(0 as $scalar, $scalar::wrapping_add)),
                    );
                    Ok(())
                });
            }

            fn reduce_product<const LANES: usize>() {
                test_helpers::test_1(&|x| {
                    use test_helpers::subnormals::{flush, flush_in};
                    test_helpers::prop_assert_biteq! (
                        $vector::<LANES>::from_array(x).reduce_product(),
                        x.iter().copied().fold(1 as $scalar, $scalar::wrapping_mul),
                        flush(x.iter().copied().map(flush_in).fold(1 as $scalar, $scalar::wrapping_mul)),
                    );
                    Ok(())
                });
            }

            fn reduce_and<const LANES: usize>() {
                test_helpers::test_1(&|x| {
                    test_helpers::prop_assert_biteq! (
                        $vector::<LANES>::from_array(x).reduce_and(),
                        x.iter().copied().fold(-1i8 as $scalar, <$scalar as core::ops::BitAnd>::bitand),
                    );
                    Ok(())
                });
            }

            fn reduce_or<const LANES: usize>() {
                test_helpers::test_1(&|x| {
                    test_helpers::prop_assert_biteq! (
                        $vector::<LANES>::from_array(x).reduce_or(),
                        x.iter().copied().fold(0 as $scalar, <$scalar as core::ops::BitOr>::bitor),
                    );
                    Ok(())
                });
            }

            fn reduce_xor<const LANES: usize>() {
                test_helpers::test_1(&|x| {
                    test_helpers::prop_assert_biteq! (
                        $vector::<LANES>::from_array(x).reduce_xor(),
                        x.iter().copied().fold(0 as $scalar, <$scalar as core::ops::BitXor>::bitxor),
                    );
                    Ok(())
                });
            }

            fn reduce_max<const LANES: usize>() {
                test_helpers::test_1(&|x| {
                    test_helpers::prop_assert_biteq! (
                        $vector::<LANES>::from_array(x).reduce_max(),
                        x.iter().copied().max().unwrap(),
                    );
                    Ok(())
                });
            }

            fn reduce_min<const LANES: usize>() {
                test_helpers::test_1(&|x| {
                    test_helpers::prop_assert_biteq! (
                        $vector::<LANES>::from_array(x).reduce_min(),
                        x.iter().copied().min().unwrap(),
                    );
                    Ok(())
                });
            }

            fn reduce_min_index<const LANES: usize>() {
                test_helpers::test_1(&|x| {
                    let vector = $vector::<LANES>::from_array(x);
                    let min = vector.reduce_min();
                    let expected = x.iter().position(|value| *value == min).unwrap();
                    assert_eq!(vector.reduce_min_index(), expected);
                    Ok(())
                });

                // Tied extrema must return the first matching lane, including
                // vectors whose minimum is at both ends.
                let mut tied = [$scalar::MAX; LANES];
                tied[0] = $scalar::MIN;
                tied[LANES - 1] = $scalar::MIN;
                assert_eq!($vector::<LANES>::from_array(tied).reduce_min_index(), 0);
                assert_eq!($vector::<LANES>::splat($scalar::MAX).reduce_min_index(), 0);
            }

            fn reduce_max_index<const LANES: usize>() {
                test_helpers::test_1(&|x| {
                    let vector = $vector::<LANES>::from_array(x);
                    let max = vector.reduce_max();
                    let expected = x.iter().position(|value| *value == max).unwrap();
                    assert_eq!(vector.reduce_max_index(), expected);
                    Ok(())
                });

                // Tied extrema must return the first matching lane, including
                // vectors whose maximum is at both ends.
                let mut tied = [$scalar::MIN; LANES];
                tied[0] = $scalar::MAX;
                tied[LANES - 1] = $scalar::MAX;
                assert_eq!($vector::<LANES>::from_array(tied).reduce_max_index(), 0);
                assert_eq!($vector::<LANES>::splat($scalar::MIN).reduce_max_index(), 0);
            }

            fn endian_conversions<const LANES: usize>() {
                let values: [$scalar; LANES] =
                    core::array::from_fn(|lane| ($scalar::MAX / 3).wrapping_add(lane as $scalar));
                let vector = $vector::<LANES>::from_array(values);
                assert_eq!(vector.from_be().to_array(), values.map($scalar::from_be));
                assert_eq!(vector.from_le().to_array(), values.map($scalar::from_le));
                assert_eq!(vector.to_be().to_array(), values.map($scalar::to_be));
                assert_eq!(vector.to_le().to_array(), values.map($scalar::to_le));
            }

            fn swap_bytes<const LANES: usize>() {
                test_helpers::test_unary_elementwise(
                    &$vector::<LANES>::swap_bytes,
                    &$scalar::swap_bytes,
                    &|_| true,
                )
            }

            fn reverse_bits<const LANES: usize>() {
                test_helpers::test_unary_elementwise(
                    &$vector::<LANES>::reverse_bits,
                    &$scalar::reverse_bits,
                    &|_| true,
                )
            }

            fn count_ones<const LANES: usize>() {
                test_helpers::test_unary_elementwise(
                    &$vector::<LANES>::count_ones,
                    &|x| x.count_ones() as _,
                    &|_| true,
                )
            }

            fn count_zeros<const LANES: usize>() {
                test_helpers::test_unary_elementwise(
                    &$vector::<LANES>::count_zeros,
                    &|x| x.count_zeros() as _,
                    &|_| true,
                )
            }

            fn leading_zeros<const LANES: usize>() {
                test_helpers::test_unary_elementwise(
                    &$vector::<LANES>::leading_zeros,
                    &|x| x.leading_zeros() as _,
                    &|_| true,
                )
            }

            fn trailing_zeros<const LANES: usize>() {
                test_helpers::test_unary_elementwise(
                    &$vector::<LANES>::trailing_zeros,
                    &|x| x.trailing_zeros() as _,
                    &|_| true,
                )
            }

            fn leading_ones<const LANES: usize>() {
                test_helpers::test_unary_elementwise(
                    &$vector::<LANES>::leading_ones,
                    &|x| x.leading_ones() as _,
                    &|_| true,
                )
            }

            fn trailing_ones<const LANES: usize>() {
                test_helpers::test_unary_elementwise(
                    &$vector::<LANES>::trailing_ones,
                    &|x| x.trailing_ones() as _,
                    &|_| true,
                )
            }
        }
    }
}

/// Implement tests for signed integers.
#[macro_export]
macro_rules! impl_signed_tests {
    { $scalar:tt } => {
        mod $scalar {
            use core_simd::simd::num::SimdInt;
            type Vector<const LANES: usize> = core_simd::simd::Simd<Scalar, LANES>;
            type Scalar = $scalar;

            impl_common_integer_tests! { Vector, Scalar }

            test_helpers::test_lanes! {
                fn overflowing_euclidean_division<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => Scalar::MIN,
                        1 => Scalar::MIN,
                        2 => -17,
                        _ => 17,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => -1,
                        1 => 3,
                        2 => -5,
                        _ => 5,
                    });
                    let (actual_div, actual_div_overflow) =
                        Vector::<LANES>::from_array(lhs)
                            .overflowing_div_euclid(Vector::from_array(rhs));
                    let expected_div = core::array::from_fn(|lane| lhs[lane].overflowing_div_euclid(rhs[lane]));
                    assert_eq!(actual_div.to_array(), expected_div.map(|result| result.0));
                    assert_eq!(actual_div_overflow.to_array(), expected_div.map(|result| result.1));

                    let (actual_rem, actual_rem_overflow) =
                        Vector::<LANES>::from_array(lhs)
                            .overflowing_rem_euclid(Vector::from_array(rhs));
                    let expected_rem = core::array::from_fn(|lane| lhs[lane].overflowing_rem_euclid(rhs[lane]));
                    assert_eq!(actual_rem.to_array(), expected_rem.map(|result| result.0));
                    assert_eq!(actual_rem_overflow.to_array(), expected_rem.map(|result| result.1));
                }

                fn div_euclid<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| (lane as Scalar).wrapping_mul(7).wrapping_sub(19));
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| if lane % 2 == 0 { 3 } else { 5 });
                    let actual = Vector::<LANES>::from_array(lhs)
                        .div_euclid(Vector::from_array(rhs));
                    let expected = core::array::from_fn(|lane| lhs[lane].div_euclid(rhs[lane]));
                    assert_eq!(actual.to_array(), expected);

                    // Exercise negative divisors and integer boundaries. Avoid the
                    // overflowing MIN / -1 pair, which panics for scalar integers.
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => Scalar::MIN,
                        1 => Scalar::MAX,
                        2 => -7,
                        3 => 7,
                        4 => -1,
                        _ => 0,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => -3,
                        1 => -3,
                        2 => 3,
                        3 => -3,
                        4 => Scalar::MIN,
                        _ => Scalar::MAX,
                    });
                    let actual = Vector::<LANES>::from_array(lhs)
                        .div_euclid(Vector::from_array(rhs));
                    let expected = core::array::from_fn(|lane| lhs[lane].div_euclid(rhs[lane]));
                    assert_eq!(actual.to_array(), expected);
                }

                fn signed_division_operators_wrap_min_over_negative_one<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| {
                        if lane % 2 == 0 { Scalar::MIN } else { Scalar::MAX }
                    });
                    let rhs = [-1 as Scalar; LANES];
                    let actual_div =
                        Vector::<LANES>::from_array(lhs) / Vector::from_array(rhs);
                    let actual_rem =
                        Vector::<LANES>::from_array(lhs) % Vector::from_array(rhs);
                    let expected_div = lhs.map(|value| value.wrapping_div(-1));
                    let expected_rem = lhs.map(|value| value.wrapping_rem(-1));

                    assert_eq!(actual_div.to_array(), expected_div);
                    assert_eq!(actual_rem.to_array(), expected_rem);
                }

                fn rem_euclid<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| (lane as Scalar).wrapping_mul(7).wrapping_sub(19));
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| if lane % 2 == 0 { 3 } else { 5 });
                    let actual = Vector::<LANES>::from_array(lhs)
                        .rem_euclid(Vector::from_array(rhs));
                    let expected = core::array::from_fn(|lane| lhs[lane].rem_euclid(rhs[lane]));
                    assert_eq!(actual.to_array(), expected);

                    // Exercise negative divisors and integer boundaries. Avoid the
                    // overflowing MIN / -1 pair, which panics for scalar integers.
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => Scalar::MIN,
                        1 => Scalar::MAX,
                        2 => -7,
                        3 => 7,
                        4 => -1,
                        _ => 0,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => -3,
                        1 => -3,
                        2 => 3,
                        3 => -3,
                        4 => Scalar::MIN,
                        _ => Scalar::MAX,
                    });
                    let actual = Vector::<LANES>::from_array(lhs)
                        .rem_euclid(Vector::from_array(rhs));
                    let expected = core::array::from_fn(|lane| lhs[lane].rem_euclid(rhs[lane]));
                    assert_eq!(actual.to_array(), expected);
                }
            }

            test_helpers::test_lanes! {
                fn unchecked_shl<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => 0,
                        1 => 1,
                        2 => -1,
                        3 => Scalar::MIN,
                        4 => Scalar::MAX,
                        _ => 42,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 3 {
                        0 => 0,
                        1 => 1,
                        _ => (Scalar::BITS - 1) as Scalar,
                    });
                    // SAFETY: Every shift count is strictly smaller than the scalar bit width.
                    let actual = unsafe {
                        Vector::<LANES>::from_array(lhs)
                            .unchecked_shl(Vector::<LANES>::from_array(rhs))
                    };
                    let expected = core::array::from_fn(|lane| unsafe {
                        lhs[lane].unchecked_shl(rhs[lane] as u32)
                    });
                    assert_eq!(actual.to_array(), expected);
                }

                fn unchecked_shr<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => 0,
                        1 => 1,
                        2 => -1,
                        3 => Scalar::MIN,
                        4 => Scalar::MAX,
                        _ => -42,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 3 {
                        0 => 0,
                        1 => 1,
                        _ => (Scalar::BITS - 1) as Scalar,
                    });
                    // SAFETY: Every shift count is strictly smaller than the scalar bit width.
                    let actual = unsafe {
                        Vector::<LANES>::from_array(lhs)
                            .unchecked_shr(Vector::<LANES>::from_array(rhs))
                    };
                    let expected = core::array::from_fn(|lane| unsafe {
                        lhs[lane].unchecked_shr(rhs[lane] as u32)
                    });
                    assert_eq!(actual.to_array(), expected);
                }

                fn unchecked_add<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => Scalar::MAX - 1,
                        1 => Scalar::MIN + 1,
                        2 => -5,
                        _ => 7,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => 1,
                        1 => -1,
                        2 => 5,
                        _ => 2,
                    });
                    // SAFETY: Every pair above has a representable sum.
                    let actual = unsafe {
                        Vector::<LANES>::from_array(lhs)
                            .unchecked_add(Vector::<LANES>::from_array(rhs))
                    };
                    let expected = core::array::from_fn(|lane| lhs[lane] + rhs[lane]);
                    assert_eq!(actual.to_array(), expected);
                }

                fn unchecked_sub<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => Scalar::MIN + 1,
                        1 => Scalar::MAX - 1,
                        2 => 5,
                        _ => -5,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => 1,
                        1 => -1,
                        2 => 5,
                        _ => -5,
                    });
                    // SAFETY: Every pair above has a representable difference.
                    let actual = unsafe {
                        Vector::<LANES>::from_array(lhs)
                            .unchecked_sub(Vector::<LANES>::from_array(rhs))
                    };
                    let expected = core::array::from_fn(|lane| lhs[lane] - rhs[lane]);
                    assert_eq!(actual.to_array(), expected);
                }

                fn unchecked_mul<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => Scalar::MAX / 2,
                        1 => Scalar::MIN / 2,
                        2 => -7,
                        _ => 0,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => 2,
                        1 => 2,
                        2 => -3,
                        _ => Scalar::MAX,
                    });
                    // SAFETY: Every pair above has a representable product.
                    let actual = unsafe {
                        Vector::<LANES>::from_array(lhs)
                            .unchecked_mul(Vector::<LANES>::from_array(rhs))
                    };
                    let expected = core::array::from_fn(|lane| lhs[lane] * rhs[lane]);
                    assert_eq!(actual.to_array(), expected);
                }

                fn mul_high<const LANES: usize>() {
                    test_helpers::test_binary_elementwise(
                        &Vector::<LANES>::mul_high,
                        &|a: Scalar, b: Scalar| (((a as i128) * (b as i128)) >> Scalar::BITS) as Scalar,
                        &|_, _| true,
                    );

                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => Scalar::MAX,
                        1 => Scalar::MIN,
                        2 => Scalar::MAX,
                        3 => Scalar::MIN,
                        4 => -1,
                        _ => 1,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => Scalar::MAX,
                        1 => Scalar::MIN,
                        2 => Scalar::MIN,
                        3 => Scalar::MAX,
                        4 => Scalar::MIN,
                        _ => Scalar::MAX,
                    });
                    let expected = core::array::from_fn(|lane| {
                        (((lhs[lane] as i128) * (rhs[lane] as i128)) >> Scalar::BITS) as Scalar
                    });
                    assert_eq!(
                        Vector::<LANES>::from_array(lhs)
                            .mul_high(Vector::<LANES>::from_array(rhs))
                            .to_array(),
                        expected,
                    );
                }

                fn saturating_add<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MAX,
                        1 => Scalar::MIN,
                        2 => Scalar::MAX - 1,
                        3 => Scalar::MIN + 1,
                        4 => 12,
                        5 => -12,
                        6 => 0,
                        _ => 1,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 1,
                        1 => -1,
                        2 => 1,
                        3 => -1,
                        4 => 12,
                        5 => -12,
                        6 => Scalar::MIN,
                        _ => Scalar::MAX,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].saturating_add(rhs[lane]));
                    assert_eq!(
                        Vector::<LANES>::from_array(lhs)
                            .saturating_add(Vector::from_array(rhs))
                            .to_array(),
                        expected,
                    );
                }

                fn saturating_sub<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MIN,
                        1 => Scalar::MAX,
                        2 => Scalar::MIN + 1,
                        3 => Scalar::MAX - 1,
                        4 => -12,
                        5 => 12,
                        6 => 0,
                        _ => 1,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 1,
                        1 => -1,
                        2 => 1,
                        3 => -1,
                        4 => 12,
                        5 => -12,
                        6 => Scalar::MAX,
                        _ => Scalar::MIN,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].saturating_sub(rhs[lane]));
                    assert_eq!(
                        Vector::<LANES>::from_array(lhs)
                            .saturating_sub(Vector::from_array(rhs))
                            .to_array(),
                        expected,
                    );
                }

                fn saturating_abs<const LANES: usize>() {
                    let values: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MIN,
                        1 => Scalar::MIN + 1,
                        2 => -1,
                        3 => 0,
                        4 => 1,
                        5 => Scalar::MAX,
                        6 => Scalar::MAX - 1,
                        _ => -42,
                    });
                    let expected = values.map(Scalar::saturating_abs);
                    assert_eq!(
                        Vector::<LANES>::from_array(values).saturating_abs().to_array(),
                        expected,
                    );
                }

                fn saturating_neg<const LANES: usize>() {
                    let values: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MIN,
                        1 => Scalar::MIN + 1,
                        2 => -1,
                        3 => 0,
                        4 => 1,
                        5 => Scalar::MAX,
                        6 => Scalar::MAX - 1,
                        _ => 42,
                    });
                    let expected = values.map(Scalar::saturating_neg);
                    assert_eq!(
                        Vector::<LANES>::from_array(values).saturating_neg().to_array(),
                        expected,
                    );
                }

                fn saturating_mul<const LANES: usize>() {
                    test_helpers::test_binary_elementwise(
                        &Vector::<LANES>::saturating_mul,
                        &Scalar::saturating_mul,
                        &|_, _| true,
                    );

                    // Explicitly cover positive and negative saturation boundaries.
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MIN,
                        1 => Scalar::MIN,
                        2 => Scalar::MAX,
                        3 => Scalar::MAX,
                        4 => Scalar::MIN,
                        5 => -1,
                        6 => Scalar::MIN,
                        _ => 0,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => -1,
                        1 => 2,
                        2 => 2,
                        3 => -1,
                        4 => 1,
                        5 => Scalar::MAX,
                        6 => -1,
                        _ => Scalar::MIN,
                    });
                    let expected =
                        core::array::from_fn(|lane| lhs[lane].saturating_mul(rhs[lane]));
                    assert_eq!(
                        Vector::<LANES>::from_array(lhs)
                            .saturating_mul(Vector::from_array(rhs))
                            .to_array(),
                        expected,
                    );
                }

                fn saturating_pow<const LANES: usize>() {
                    let values: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MAX,
                        1 => Scalar::MIN,
                        2 => -2,
                        3 => -1,
                        4 => 0,
                        5 => 1,
                        6 => 2,
                        _ => 3,
                    });
                    let vector = Vector::<LANES>::from_array(values);
                    for exp in [0, 1, 2, 3, 4, 7, u32::MAX] {
                        let expected = values.map(|value| value.saturating_pow(exp));
                        assert_eq!(vector.saturating_pow(exp).to_array(), expected);
                    }
                }



                fn overflowing_div<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MIN,
                        1 => Scalar::MAX,
                        2 => -21,
                        3 => 21,
                        4 => -1,
                        5 => 0,
                        6 => Scalar::MIN,
                        _ => Scalar::MAX,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => -1, // The sole signed division overflow case.
                        1 => -1,
                        2 => 5,
                        3 => -7,
                        4 => Scalar::MIN,
                        5 => -1,
                        6 => 2,
                        _ => -3,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].overflowing_div(rhs[lane]));
                    let (actual, overflow) =
                        Vector::<LANES>::from_array(lhs).overflowing_div(Vector::from_array(rhs));
                    assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                    assert_eq!(
                        overflow,
                        Vector::<LANES>::from_array(expected.map(|(_, did_overflow)| did_overflow as Scalar)).to_mask(),
                    );
                }

                fn overflowing_rem<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MIN,
                        1 => Scalar::MAX,
                        2 => -21,
                        3 => 21,
                        4 => -1,
                        5 => 0,
                        6 => Scalar::MIN,
                        _ => Scalar::MAX,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => -1, // The sole signed remainder overflow case.
                        1 => -1,
                        2 => 5,
                        3 => -7,
                        4 => Scalar::MIN,
                        5 => -1,
                        6 => 2,
                        _ => -3,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].overflowing_rem(rhs[lane]));
                    let (actual, overflow) =
                        Vector::<LANES>::from_array(lhs).overflowing_rem(Vector::from_array(rhs));
                    assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                    assert_eq!(
                        overflow,
                        Vector::<LANES>::from_array(expected.map(|(_, did_overflow)| did_overflow as Scalar)).to_mask(),
                    );
                }


                fn overflowing_add<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MAX,
                        1 => Scalar::MIN,
                        2 => Scalar::MAX,
                        3 => Scalar::MIN,
                        4 => Scalar::MAX / 2,
                        5 => Scalar::MIN / 2,
                        6 => -12,
                        _ => 0,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 1,
                        1 => -1,
                        2 => 0,
                        3 => 0,
                        4 => 2,
                        5 => -2,
                        6 => 12,
                        _ => Scalar::MIN,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].overflowing_add(rhs[lane]));
                    let (actual, overflow) =
                        Vector::<LANES>::from_array(lhs).overflowing_add(Vector::from_array(rhs));
                    assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                    assert_eq!(
                        overflow,
                        Vector::<LANES>::from_array(expected.map(|(_, did_overflow)| did_overflow as Scalar)).to_mask(),
                    );
                }

                fn overflowing_sub<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MAX,
                        1 => Scalar::MIN,
                        2 => Scalar::MAX,
                        3 => Scalar::MIN,
                        4 => Scalar::MIN / 2,
                        5 => Scalar::MAX / 2,
                        6 => -12,
                        _ => 0,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => -1,
                        1 => 1,
                        2 => 0,
                        3 => 0,
                        4 => 2,
                        5 => -2,
                        6 => -12,
                        _ => Scalar::MIN,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].overflowing_sub(rhs[lane]));
                    let (actual, overflow) =
                        Vector::<LANES>::from_array(lhs).overflowing_sub(Vector::from_array(rhs));
                    assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                    assert_eq!(
                        overflow,
                        Vector::<LANES>::from_array(expected.map(|(_, did_overflow)| did_overflow as Scalar)).to_mask(),
                    );
                }



                fn overflowing_pow<const LANES: usize>() {
                    let values: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MAX,
                        1 => Scalar::MIN,
                        2 => -2,
                        3 => -1,
                        4 => 0,
                        5 => 1,
                        6 => 2,
                        _ => 3,
                    });
                    let vector = Vector::<LANES>::from_array(values);
                    for exp in [0, 1, 2, 3, 4, 7, u32::MAX] {
                        let expected = values.map(|value| value.overflowing_pow(exp));
                        let (actual, overflow) = vector.overflowing_pow(exp);
                        assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                        assert_eq!(
                            overflow,
                            Vector::<LANES>::from_array(
                                expected.map(|(_, did_overflow)| did_overflow as Scalar),
                            )
                            .to_mask(),
                        );
                    }
                }

                fn overflowing_mul<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MAX,
                        1 => Scalar::MIN,
                        2 => Scalar::MAX,
                        3 => Scalar::MIN,
                        4 => Scalar::MIN,
                        5 => -Scalar::MAX,
                        6 => 0,
                        _ => -12,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 2,
                        1 => 2,
                        2 => 1,
                        3 => 1,
                        4 => -1,
                        5 => -1,
                        6 => Scalar::MIN,
                        _ => 3,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].overflowing_mul(rhs[lane]));
                    let (actual, overflow) =
                        Vector::<LANES>::from_array(lhs).overflowing_mul(Vector::from_array(rhs));
                    assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                    assert_eq!(
                        overflow,
                        Vector::<LANES>::from_array(expected.map(|(_, did_overflow)| did_overflow as Scalar)).to_mask(),
                    );
                }

                fn neg<const LANES: usize>() {
                    test_helpers::test_unary_elementwise(
                        &<Vector::<LANES> as core::ops::Neg>::neg,
                        &<Scalar as core::ops::Neg>::neg,
                        &|x| !x.contains(&Scalar::MIN),
                    );
                }

                fn overflowing_neg<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => Scalar::MIN,
                        1 => Scalar::MAX,
                        2 => -1,
                        _ => 0,
                    });
                    let expected = lhs.map(Scalar::overflowing_neg);
                    let (actual, overflow) = Vector::<LANES>::from_array(lhs).overflowing_neg();
                    assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                    assert_eq!(
                        overflow,
                        Vector::<LANES>::from_array(
                            expected.map(|(_, did_overflow)| did_overflow as Scalar),
                        )
                        .to_mask(),
                    );
                }

                fn overflowing_abs<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => Scalar::MIN,
                        1 => Scalar::MAX,
                        2 => -1,
                        _ => 0,
                    });
                    let expected = lhs.map(Scalar::overflowing_abs);
                    let (actual, overflow) = Vector::<LANES>::from_array(lhs).overflowing_abs();
                    assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                    assert_eq!(
                        overflow,
                        Vector::<LANES>::from_array(
                            expected.map(|(_, did_overflow)| did_overflow as Scalar),
                        )
                        .to_mask(),
                    );
                }

                fn overflowing_shl<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => 3,
                        1 => -2,
                        2 => 1,
                        _ => Scalar::MAX,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => 0,
                        1 => 1,
                        2 => Scalar::BITS as Scalar,
                        3 => 2,
                        4 => -1,
                        _ => Scalar::MIN,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].overflowing_shl(rhs[lane] as u32));
                    let (actual, overflow) =
                        Vector::<LANES>::from_array(lhs).overflowing_shl(Vector::from_array(rhs));
                    assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                    assert_eq!(
                        overflow,
                        Vector::<LANES>::from_array(
                            expected.map(|(_, did_overflow)| did_overflow as Scalar),
                        )
                        .to_mask(),
                    );
                }

                fn overflowing_shr<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => 12,
                        1 => -8,
                        2 => Scalar::MIN,
                        _ => Scalar::MAX,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => 0,
                        1 => 1,
                        2 => Scalar::BITS as Scalar,
                        3 => 2,
                        4 => -1,
                        _ => Scalar::MIN,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].overflowing_shr(rhs[lane] as u32));
                    let (actual, overflow) =
                        Vector::<LANES>::from_array(lhs).overflowing_shr(Vector::from_array(rhs));
                    assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                    assert_eq!(
                        overflow,
                        Vector::<LANES>::from_array(
                            expected.map(|(_, did_overflow)| did_overflow as Scalar),
                        )
                        .to_mask(),
                    );
                }

                fn to_mask<const LANES: usize>() {
                    test_helpers::test_unary_mask_elementwise(
                        &<Vector<LANES> as SimdInt>::to_mask,
                        &|x: Scalar| x != 0,
                        &|_| true,
                    );
                }

                fn abs<const LANES: usize>() {
                    let values: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 5 {
                        0 => Scalar::MIN,
                        1 => Scalar::MIN + 1,
                        2 => -1,
                        3 => 0,
                        _ => Scalar::MAX,
                    });
                    // SIMD abs wraps for the signed minimum value, unlike scalar abs
                    // in debug builds, which panics on overflow.
                    let expected = values.map(Scalar::wrapping_abs);
                    assert_eq!(
                        Vector::<LANES>::from_array(values).abs().to_array(),
                        expected,
                    );
                }

                fn is_positive<const LANES: usize>() {
                    test_helpers::test_unary_mask_elementwise(
                        &Vector::<LANES>::is_positive,
                        &Scalar::is_positive,
                        &|_| true,
                    );

                    let values: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 5 {
                        0 => Scalar::MIN,
                        1 => -1,
                        2 => 0,
                        3 => 1,
                        _ => Scalar::MAX,
                    });
                    let expected = values.map(Scalar::is_positive);
                    assert_eq!(
                        Vector::<LANES>::from_array(values).is_positive(),
                        Vector::<LANES>::from_array(expected.map(|value| value as Scalar)).to_mask(),
                    );
                }

                fn is_negative<const LANES: usize>() {
                    test_helpers::test_unary_mask_elementwise(
                        &Vector::<LANES>::is_negative,
                        &Scalar::is_negative,
                        &|_| true,
                    );

                    let values: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 5 {
                        0 => Scalar::MIN,
                        1 => -1,
                        2 => 0,
                        3 => 1,
                        _ => Scalar::MAX,
                    });
                    let expected = values.map(Scalar::is_negative);
                    assert_eq!(
                        Vector::<LANES>::from_array(values).is_negative(),
                        Vector::<LANES>::from_array(expected.map(|value| value as Scalar)).to_mask(),
                    );
                }

                fn signum<const LANES: usize>() {
                    test_helpers::test_unary_elementwise(
                        &Vector::<LANES>::signum,
                        &Scalar::signum,
                        &|_| true,
                    );

                    let values: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 5 {
                        0 => Scalar::MIN,
                        1 => -1,
                        2 => 0,
                        3 => 1,
                        _ => Scalar::MAX,
                    });
                    let expected = values.map(Scalar::signum);
                    assert_eq!(
                        Vector::<LANES>::from_array(values).signum().to_array(),
                        expected,
                    );
                }

                fn abs_diff<const LANES: usize>() {
                    test_helpers::test_binary_elementwise(
                        &Vector::<LANES>::abs_diff,
                        &Scalar::abs_diff,
                        &|_, _| true,
                    );

                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => Scalar::MIN,
                        1 => Scalar::MAX,
                        2 => Scalar::MIN,
                        3 => Scalar::MAX,
                        4 => -1,
                        _ => 0,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => Scalar::MAX,
                        1 => Scalar::MIN,
                        2 => 0,
                        3 => 0,
                        4 => Scalar::MIN,
                        _ => Scalar::MAX,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].abs_diff(rhs[lane]));
                    assert_eq!(
                        Vector::<LANES>::from_array(lhs)
                            .abs_diff(Vector::<LANES>::from_array(rhs))
                            .to_array(),
                        expected,
                    );
                }

                fn simd_min<const LANES: usize>() {
                    use core_simd::simd::cmp::SimdOrd;
                    let a = Vector::<LANES>::splat(Scalar::MIN);
                    let b = Vector::<LANES>::splat(0);
                    assert_eq!(a.simd_min(b), a);
                    let a = Vector::<LANES>::splat(Scalar::MAX);
                    let b = Vector::<LANES>::splat(0);
                    assert_eq!(a.simd_min(b), b);
                }

                fn simd_max<const LANES: usize>() {
                    use core_simd::simd::cmp::SimdOrd;
                    let a = Vector::<LANES>::splat(Scalar::MIN);
                    let b = Vector::<LANES>::splat(0);
                    assert_eq!(a.simd_max(b), b);
                    let a = Vector::<LANES>::splat(Scalar::MAX);
                    let b = Vector::<LANES>::splat(0);
                    assert_eq!(a.simd_max(b), a);
                }

                fn simd_clamp<const LANES: usize>() {
                    use core_simd::simd::cmp::SimdOrd;
                    let min = Vector::<LANES>::splat(Scalar::MIN);
                    let max = Vector::<LANES>::splat(Scalar::MAX);
                    let zero = Vector::<LANES>::splat(0);
                    let one = Vector::<LANES>::splat(1);
                    let negone = Vector::<LANES>::splat(-1);
                    assert_eq!(zero.simd_clamp(min, max), zero);
                    assert_eq!(zero.simd_clamp(min, one), zero);
                    assert_eq!(zero.simd_clamp(one, max), one);
                    assert_eq!(zero.simd_clamp(min, negone), negone);
                }
            }

            test_helpers::test_lanes_panic! {
                fn div_by_all_zeros_panics<const LANES: usize>() {
                    let a = Vector::<LANES>::splat(42);
                    let b = Vector::<LANES>::splat(0);
                    let _ = a / b;
                }

                fn div_by_one_zero_panics<const LANES: usize>() {
                    let a = Vector::<LANES>::splat(42);
                    let mut b = Vector::<LANES>::splat(21);
                    b.set(0, 0 as _);
                    let _ = a / b;
                }

                fn rem_zero_panic<const LANES: usize>() {
                    let a = Vector::<LANES>::splat(42);
                    let b = Vector::<LANES>::splat(0);
                    let _ = a % b;
                }

                fn div_euclid_zero_panic<const LANES: usize>() {
                    let a = Vector::<LANES>::splat(42);
                    let b = Vector::<LANES>::splat(0);
                    let _ = a.div_euclid(b);
                }

                fn rem_euclid_zero_panic<const LANES: usize>() {
                    let a = Vector::<LANES>::splat(42);
                    let b = Vector::<LANES>::splat(0);
                    let _ = a.rem_euclid(b);
                }
            }

            test_helpers::test_lanes! {
                fn div_neg_one_no_panic<const LANES: usize>() {
                    let a = Vector::<LANES>::splat(42);
                    let b = Vector::<LANES>::splat(-1);
                    let _ = a / b;
                }

                fn rem_neg_one_no_panic<const LANES: usize>() {
                    let a = Vector::<LANES>::splat(42);
                    let b = Vector::<LANES>::splat(-1);
                    let _ = a % b;
                }

                // Issue #427: exercise the overflow boundary cases on every
                // generated lane width, including non-power-of-two widths 3
                // and 6 on AArch64 and under Miri.
                fn div_min_may_overflow<const LANES: usize>() {
                    let a = Vector::<LANES>::splat(Scalar::MIN);
                    let b = Vector::<LANES>::splat(-1);
                    assert_eq!(a / b, a);
                }

                fn rem_min_may_overflow<const LANES: usize>() {
                    let a = Vector::<LANES>::splat(Scalar::MIN);
                    let b = Vector::<LANES>::splat(-1);
                    assert_eq!(a % b, Vector::<LANES>::splat(0));
                }

                // The original report specifically identifies Scalar::MIN as
                // the divisor (rhs), not the dividend.
                fn rem_by_min_divisor<const LANES: usize>() {
                    let divisor = Vector::<LANES>::splat(Scalar::MIN);

                    // Exercise ordinary values and the signed boundaries.
                    for (dividend, expected) in [
                        (42, 42),
                        (-42, -42),
                        (Scalar::MIN, 0),
                        (Scalar::MAX, Scalar::MAX),
                        (-1, -1),
                        (0, 0),
                    ] {
                        let lhs = Vector::<LANES>::splat(dividend);
                        assert_eq!(
                            lhs % divisor,
                            Vector::<LANES>::splat(expected),
                            "dividend={dividend:?}, divisor=MIN",
                        );
                    }
                }

                // Mix the minimum signed divisor with ordinary divisors in one
                // vector, so the regression also exercises lane-wise
                // remainder selection rather than only splatted operands.
                fn rem_by_min_divisor_mixed_lanes<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| {
                        match lane % 6 {
                            0 => Scalar::MIN,
                            1 => Scalar::MAX,
                            2 => -42,
                            3 => 42,
                            4 => -1,
                            _ => 0,
                        }
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 | 1 | 4 => Scalar::MIN,
                        2 | 5 => 7,
                        _ => -7,
                    });
                    let expected: [Scalar; LANES] =
                        core::array::from_fn(|lane| lhs[lane].wrapping_rem(rhs[lane]));

                    let actual = (Vector::<LANES>::from_array(lhs)
                        % Vector::<LANES>::from_array(rhs))
                        .to_array();
                    assert_eq!(actual, expected);
                }
            }

            impl_binary_op_test!(Scalar, Add::add, AddAssign::add_assign, Scalar::wrapping_add);
            impl_binary_op_test!(Scalar, Sub::sub, SubAssign::sub_assign, Scalar::wrapping_sub);
            impl_binary_op_test!(Scalar, Mul::mul, MulAssign::mul_assign, Scalar::wrapping_mul);

            // Exclude Div and Rem panicking cases
            impl_binary_checked_op_test!(Scalar, Div::div, DivAssign::div_assign, Scalar::wrapping_div, |x, y| y != 0 && !(x == Scalar::MIN && y == -1));
            impl_binary_checked_op_test!(Scalar, Rem::rem, RemAssign::rem_assign, Scalar::wrapping_rem, |x, y| y != 0 && !(x == Scalar::MIN && y == -1));

            impl_unary_op_test!(Scalar, Not::not);
            impl_binary_op_test!(Scalar, BitAnd::bitand, BitAndAssign::bitand_assign);
            impl_binary_op_test!(Scalar, BitOr::bitor, BitOrAssign::bitor_assign);
            impl_binary_op_test!(Scalar, BitXor::bitxor, BitXorAssign::bitxor_assign);
        }
    }
}

/// Implement tests for unsigned integers.
#[macro_export]
macro_rules! impl_unsigned_tests {
    { $scalar:tt } => {
        mod $scalar {
            use core_simd::simd::num::SimdUint;
            type Vector<const LANES: usize> = core_simd::simd::Simd<Scalar, LANES>;
            type Scalar = $scalar;

            impl_common_integer_tests! { Vector, Scalar }

            test_helpers::test_lanes! {
                fn overflowing_euclidean_division<const LANES: usize>() {
                    let lhs: [Scalar; LANES] =
                        core::array::from_fn(|lane| (Scalar::MAX / 3).wrapping_add(lane as Scalar));
                    let rhs: [Scalar; LANES] =
                        core::array::from_fn(|lane| if lane % 2 == 0 { 3 } else { 5 });
                    let (actual_div, actual_div_overflow) =
                        Vector::<LANES>::from_array(lhs)
                            .overflowing_div_euclid(Vector::from_array(rhs));
                    let expected_div = core::array::from_fn(|lane| lhs[lane].overflowing_div_euclid(rhs[lane]));
                    assert_eq!(actual_div.to_array(), expected_div.map(|result| result.0));
                    assert_eq!(actual_div_overflow.to_array(), expected_div.map(|result| result.1));

                    let (actual_rem, actual_rem_overflow) =
                        Vector::<LANES>::from_array(lhs)
                            .overflowing_rem_euclid(Vector::from_array(rhs));
                    let expected_rem = core::array::from_fn(|lane| lhs[lane].overflowing_rem_euclid(rhs[lane]));
                    assert_eq!(actual_rem.to_array(), expected_rem.map(|result| result.0));
                    assert_eq!(actual_rem_overflow.to_array(), expected_rem.map(|result| result.1));
                }

                fn div_euclid<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => 0,
                        1 => 1,
                        2 => Scalar::MAX,
                        3 => Scalar::MAX - 1,
                        4 => Scalar::MAX / 2,
                        _ => 2,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => Scalar::MAX,
                        1 => Scalar::MAX,
                        2 => Scalar::MAX,
                        3 => 2,
                        4 => 3,
                        _ => 1,
                    });
                    let actual = Vector::<LANES>::from_array(lhs)
                        .div_euclid(Vector::from_array(rhs));
                    let expected = core::array::from_fn(|lane| lhs[lane].div_euclid(rhs[lane]));
                    assert_eq!(actual.to_array(), expected);
                }

                fn rem_euclid<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => 0,
                        1 => 1,
                        2 => Scalar::MAX,
                        3 => Scalar::MAX - 1,
                        4 => Scalar::MAX / 2,
                        _ => 2,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => Scalar::MAX,
                        1 => Scalar::MAX,
                        2 => Scalar::MAX,
                        3 => 2,
                        4 => 3,
                        _ => 1,
                    });
                    let actual = Vector::<LANES>::from_array(lhs)
                        .rem_euclid(Vector::from_array(rhs));
                    let expected = core::array::from_fn(|lane| lhs[lane].rem_euclid(rhs[lane]));
                    assert_eq!(actual.to_array(), expected);
                }
            }

            test_helpers::test_lanes! {
                fn unchecked_shl<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => 0,
                        1 => 1,
                        2 => 0,
                        3 => 0,
                        4 => Scalar::MAX,
                        _ => 42,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 3 {
                        0 => 0,
                        1 => 1,
                        _ => (Scalar::BITS - 1) as Scalar,
                    });
                    // SAFETY: Every shift count is strictly smaller than the scalar bit width.
                    let actual = unsafe {
                        Vector::<LANES>::from_array(lhs)
                            .unchecked_shl(Vector::<LANES>::from_array(rhs))
                    };
                    let expected = core::array::from_fn(|lane| unsafe {
                        lhs[lane].unchecked_shl(rhs[lane] as u32)
                    });
                    assert_eq!(actual.to_array(), expected);
                }

                fn unchecked_shr<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => 0,
                        1 => 1,
                        2 => 0,
                        3 => 0,
                        4 => Scalar::MAX,
                        _ => 42,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 3 {
                        0 => 0,
                        1 => 1,
                        _ => (Scalar::BITS - 1) as Scalar,
                    });
                    // SAFETY: Every shift count is strictly smaller than the scalar bit width.
                    let actual = unsafe {
                        Vector::<LANES>::from_array(lhs)
                            .unchecked_shr(Vector::<LANES>::from_array(rhs))
                    };
                    let expected = core::array::from_fn(|lane| unsafe {
                        lhs[lane].unchecked_shr(rhs[lane] as u32)
                    });
                    assert_eq!(actual.to_array(), expected);
                }

                fn unchecked_add<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => Scalar::MAX - 1,
                        1 => 0,
                        2 => 10,
                        _ => 4,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => 1,
                        1 => 0,
                        2 => 20,
                        _ => 5,
                    });
                    // SAFETY: Every pair above has a representable sum.
                    let actual = unsafe {
                        Vector::<LANES>::from_array(lhs)
                            .unchecked_add(Vector::<LANES>::from_array(rhs))
                    };
                    let expected = core::array::from_fn(|lane| lhs[lane] + rhs[lane]);
                    assert_eq!(actual.to_array(), expected);
                }

                fn unchecked_sub<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => Scalar::MAX,
                        1 => 1,
                        2 => 20,
                        _ => 5,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => 1,
                        1 => 1,
                        2 => 10,
                        _ => 5,
                    });
                    // SAFETY: Every pair above has a non-underflowing difference.
                    let actual = unsafe {
                        Vector::<LANES>::from_array(lhs)
                            .unchecked_sub(Vector::<LANES>::from_array(rhs))
                    };
                    let expected = core::array::from_fn(|lane| lhs[lane] - rhs[lane]);
                    assert_eq!(actual.to_array(), expected);
                }

                fn unchecked_mul<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => Scalar::MAX / 2,
                        1 => 0,
                        2 => 10,
                        _ => 4,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => 2,
                        1 => Scalar::MAX,
                        2 => 3,
                        _ => 5,
                    });
                    // SAFETY: Every pair above has a representable product.
                    let actual = unsafe {
                        Vector::<LANES>::from_array(lhs)
                            .unchecked_mul(Vector::<LANES>::from_array(rhs))
                    };
                    let expected = core::array::from_fn(|lane| lhs[lane] * rhs[lane]);
                    assert_eq!(actual.to_array(), expected);
                }

            }

            test_helpers::test_lanes! {
                fn mul_high<const LANES: usize>() {
                    test_helpers::test_binary_elementwise(
                        &Vector::<LANES>::mul_high,
                        &|a: Scalar, b: Scalar| (((a as u128) * (b as u128)) >> Scalar::BITS) as Scalar,
                        &|_, _| true,
                    );

                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => Scalar::MAX,
                        1 => Scalar::MAX / 2,
                        2 => Scalar::MAX,
                        3 => 1,
                        4 => 0,
                        _ => 2,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => Scalar::MAX,
                        1 => Scalar::MAX,
                        2 => 1,
                        3 => Scalar::MAX,
                        4 => Scalar::MAX,
                        _ => 3,
                    });
                    let expected = core::array::from_fn(|lane| {
                        (((lhs[lane] as u128) * (rhs[lane] as u128)) >> Scalar::BITS) as Scalar
                    });
                    assert_eq!(
                        Vector::<LANES>::from_array(lhs)
                            .mul_high(Vector::<LANES>::from_array(rhs))
                            .to_array(),
                        expected,
                    );
                }

                fn saturating_add<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MAX,
                        1 => Scalar::MAX - 1,
                        2 => Scalar::MAX / 2,
                        3 => 0,
                        4 => 1,
                        5 => 12,
                        6 => 0,
                        _ => Scalar::MAX,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 1,
                        1 => 1,
                        2 => 2,
                        3 => 0,
                        4 => Scalar::MAX,
                        5 => 12,
                        6 => Scalar::MAX,
                        _ => 0,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].saturating_add(rhs[lane]));
                    assert_eq!(
                        Vector::<LANES>::from_array(lhs)
                            .saturating_add(Vector::from_array(rhs))
                            .to_array(),
                        expected,
                    );
                }

                fn saturating_sub<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 0,
                        1 => 1,
                        2 => Scalar::MAX,
                        3 => Scalar::MAX - 1,
                        4 => 12,
                        5 => 0,
                        6 => Scalar::MAX / 2,
                        _ => Scalar::MAX,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 1,
                        1 => 0,
                        2 => Scalar::MAX,
                        3 => Scalar::MAX,
                        4 => 12,
                        5 => Scalar::MAX,
                        6 => 2,
                        _ => 0,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].saturating_sub(rhs[lane]));
                    assert_eq!(
                        Vector::<LANES>::from_array(lhs)
                            .saturating_sub(Vector::from_array(rhs))
                            .to_array(),
                        expected,
                    );
                }

                fn overflowing_div<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MAX,
                        1 => Scalar::MAX - 1,
                        2 => Scalar::MAX / 2,
                        3 => 21,
                        4 => 1,
                        5 => 0,
                        6 => Scalar::MAX,
                        _ => 42,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 1,
                        1 => 2,
                        2 => 3,
                        3 => 7,
                        4 => Scalar::MAX,
                        5 => Scalar::MAX,
                        6 => 2,
                        _ => 6,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].overflowing_div(rhs[lane]));
                    let (actual, overflow) =
                        Vector::<LANES>::from_array(lhs).overflowing_div(Vector::from_array(rhs));
                    assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                    assert_eq!(
                        overflow,
                        Vector::<LANES>::from_array(
                            expected.map(|(_, did_overflow)| did_overflow as Scalar),
                        )
                        .to_mask(),
                    );
                }

                fn overflowing_rem<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MAX,
                        1 => Scalar::MAX - 1,
                        2 => Scalar::MAX / 2,
                        3 => 21,
                        4 => 1,
                        5 => 0,
                        6 => Scalar::MAX,
                        _ => 42,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 1,
                        1 => 2,
                        2 => 3,
                        3 => 7,
                        4 => Scalar::MAX,
                        5 => Scalar::MAX,
                        6 => 2,
                        _ => 6,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].overflowing_rem(rhs[lane]));
                    let (actual, overflow) =
                        Vector::<LANES>::from_array(lhs).overflowing_rem(Vector::from_array(rhs));
                    assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                    assert_eq!(
                        overflow,
                        Vector::<LANES>::from_array(
                            expected.map(|(_, did_overflow)| did_overflow as Scalar),
                        )
                        .to_mask(),
                    );
                }

                fn saturating_mul<const LANES: usize>() {
                    test_helpers::test_binary_elementwise(
                        &Vector::<LANES>::saturating_mul,
                        &Scalar::saturating_mul,
                        &|_, _| true,
                    );

                    // Explicitly cover the saturation boundary for every lane width.
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => Scalar::MAX,
                        1 => Scalar::MAX,
                        2 => Scalar::MAX / 2,
                        3 => Scalar::MAX / 2,
                        4 => 0,
                        _ => 1,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => 2,
                        1 => Scalar::MAX,
                        2 => 3,
                        3 => 2,
                        4 => Scalar::MAX,
                        _ => Scalar::MAX,
                    });
                    let expected =
                        core::array::from_fn(|lane| lhs[lane].saturating_mul(rhs[lane]));
                    assert_eq!(
                        Vector::<LANES>::from_array(lhs)
                            .saturating_mul(Vector::from_array(rhs))
                            .to_array(),
                        expected,
                    );
                }

                fn saturating_pow<const LANES: usize>() {
                    let values: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MAX,
                        1 => Scalar::MAX / 2,
                        2 => Scalar::MAX - 1,
                        3 => 0,
                        4 => 1,
                        5 => 2,
                        6 => 3,
                        _ => 4,
                    });
                    let vector = Vector::<LANES>::from_array(values);
                    for exp in [0, 1, 2, 3, 4, 7, u32::MAX] {
                        let expected = values.map(|value| value.saturating_pow(exp));
                        assert_eq!(vector.saturating_pow(exp).to_array(), expected);
                    }
                }
            }

            test_helpers::test_lanes! {
                fn overflowing_add<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MAX,
                        1 => Scalar::MAX,
                        2 => Scalar::MAX - 1,
                        3 => 0,
                        4 => 1,
                        5 => Scalar::MAX / 2,
                        6 => 12,
                        _ => 0,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 1,
                        1 => 0,
                        2 => 1,
                        3 => 0,
                        4 => Scalar::MAX,
                        5 => 2,
                        6 => 12,
                        _ => Scalar::MAX,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].overflowing_add(rhs[lane]));
                    let (actual, overflow) =
                        Vector::<LANES>::from_array(lhs).overflowing_add(Vector::from_array(rhs));
                    assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                    assert_eq!(
                        overflow,
                        Vector::<LANES>::from_array(
                            expected.map(|(_, did_overflow)| did_overflow as Scalar),
                        )
                        .to_mask(),
                    );
                }

                fn overflowing_sub<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 0,
                        1 => 1,
                        2 => Scalar::MAX,
                        3 => Scalar::MAX,
                        4 => Scalar::MAX / 2,
                        5 => 12,
                        6 => Scalar::MAX,
                        _ => 0,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 1,
                        1 => 0,
                        2 => Scalar::MAX,
                        3 => 0,
                        4 => 2,
                        5 => 12,
                        6 => Scalar::MAX,
                        _ => 0,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].overflowing_sub(rhs[lane]));
                    let (actual, overflow) =
                        Vector::<LANES>::from_array(lhs).overflowing_sub(Vector::from_array(rhs));
                    assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                    assert_eq!(
                        overflow,
                        Vector::<LANES>::from_array(
                            expected.map(|(_, did_overflow)| did_overflow as Scalar),
                        )
                        .to_mask(),
                    );
                }

                fn overflowing_mul<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MAX,
                        1 => Scalar::MAX / 2,
                        2 => Scalar::MAX,
                        3 => 0,
                        4 => 1,
                        5 => 2,
                        6 => Scalar::MAX / 3,
                        _ => 12,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 2,
                        1 => 3,
                        2 => 1,
                        3 => Scalar::MAX,
                        4 => Scalar::MAX,
                        5 => 2,
                        6 => 3,
                        _ => 12,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].overflowing_mul(rhs[lane]));
                    let (actual, overflow) =
                        Vector::<LANES>::from_array(lhs).overflowing_mul(Vector::from_array(rhs));
                    assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                    assert_eq!(
                        overflow,
                        Vector::<LANES>::from_array(
                            expected.map(|(_, did_overflow)| did_overflow as Scalar),
                        )
                        .to_mask(),
                    );
                }

                fn overflowing_pow<const LANES: usize>() {
                    let values: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => Scalar::MAX,
                        1 => Scalar::MAX / 2,
                        2 => Scalar::MAX - 1,
                        3 => 0,
                        4 => 1,
                        5 => 2,
                        6 => 3,
                        _ => 4,
                    });
                    let vector = Vector::<LANES>::from_array(values);
                    for exp in [0, 1, 2, 3, 4, 7, u32::MAX] {
                        let expected = values.map(|value| value.overflowing_pow(exp));
                        let (actual, overflow) = vector.overflowing_pow(exp);
                        assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                        assert_eq!(
                            overflow,
                            Vector::<LANES>::from_array(
                                expected.map(|(_, did_overflow)| did_overflow as Scalar),
                            )
                            .to_mask(),
                        );
                    }
                }

                fn overflowing_shl<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 0,
                        1 => 1,
                        2 => Scalar::MAX,
                        3 => Scalar::MAX / 2,
                        4 => Scalar::MAX - 1,
                        5 => 3,
                        6 => 7,
                        _ => Scalar::MAX / 3,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 0,
                        1 => 1,
                        2 => (Scalar::BITS - 1) as Scalar,
                        3 => Scalar::BITS as Scalar,
                        4 => (Scalar::BITS + 1) as Scalar,
                        5 => 2,
                        6 => Scalar::MAX,
                        _ => 3,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].overflowing_shl(rhs[lane] as u32));
                    let (actual, overflow) =
                        Vector::<LANES>::from_array(lhs).overflowing_shl(Vector::from_array(rhs));
                    assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                    assert_eq!(
                        overflow,
                        Vector::<LANES>::from_array(
                            expected.map(|(_, did_overflow)| did_overflow as Scalar),
                        )
                        .to_mask(),
                    );
                }

                fn overflowing_shr<const LANES: usize>() {
                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 0,
                        1 => 1,
                        2 => Scalar::MAX,
                        3 => Scalar::MAX / 2,
                        4 => Scalar::MAX - 1,
                        5 => 3,
                        6 => 7,
                        _ => Scalar::MAX / 3,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 8 {
                        0 => 0,
                        1 => 1,
                        2 => (Scalar::BITS - 1) as Scalar,
                        3 => Scalar::BITS as Scalar,
                        4 => (Scalar::BITS + 1) as Scalar,
                        5 => 2,
                        6 => Scalar::MAX,
                        _ => 3,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].overflowing_shr(rhs[lane] as u32));
                    let (actual, overflow) =
                        Vector::<LANES>::from_array(lhs).overflowing_shr(Vector::from_array(rhs));
                    assert_eq!(actual.to_array(), expected.map(|(value, _)| value));
                    assert_eq!(
                        overflow,
                        Vector::<LANES>::from_array(
                            expected.map(|(_, did_overflow)| did_overflow as Scalar),
                        )
                        .to_mask(),
                    );
                }
            }

            test_helpers::test_lanes_panic! {
                fn div_by_all_zeros_panics<const LANES: usize>() {
                    let a = Vector::<LANES>::splat(42);
                    let b = Vector::<LANES>::splat(0);
                    let _ = a / b;
                }

                fn div_by_one_zero_panics<const LANES: usize>() {
                    let a = Vector::<LANES>::splat(42);
                    let mut b = Vector::<LANES>::splat(21);
                    b.set(0, 0);
                    let _ = a / b;
                }

                fn rem_zero_panic<const LANES: usize>() {
                    let a = Vector::<LANES>::splat(42);
                    let b = Vector::<LANES>::splat(0);
                    let _ = a % b;
                }

                fn div_euclid_zero_panic<const LANES: usize>() {
                    let a = Vector::<LANES>::splat(42);
                    let b = Vector::<LANES>::splat(0);
                    let _ = a.div_euclid(b);
                }

                fn rem_euclid_zero_panic<const LANES: usize>() {
                    let a = Vector::<LANES>::splat(42);
                    let b = Vector::<LANES>::splat(0);
                    let _ = a.rem_euclid(b);
                }
            }

            test_helpers::test_lanes! {
                fn to_mask<const LANES: usize>() {
                    test_helpers::test_unary_mask_elementwise(
                        &<Vector<LANES> as SimdUint>::to_mask,
                        &|x: Scalar| x != 0,
                        &|_| true,
                    );
                }

                fn wrapping_neg<const LANES: usize>() {
                    test_helpers::test_unary_elementwise(
                        &Vector::<LANES>::wrapping_neg,
                        &Scalar::wrapping_neg,
                        &|_| true,
                    );

                    let values: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => 0,
                        1 => 1,
                        2 => 2,
                        3 => Scalar::MAX,
                        4 => Scalar::MAX - 1,
                        _ => Scalar::MAX / 2 + 1,
                    });
                    let expected = values.map(Scalar::wrapping_neg);
                    assert_eq!(
                        Vector::<LANES>::from_array(values).wrapping_neg().to_array(),
                        expected,
                    );
                }

                fn abs_diff<const LANES: usize>() {
                    test_helpers::test_binary_elementwise(
                        &Vector::<LANES>::abs_diff,
                        &Scalar::abs_diff,
                        &|_, _| true,
                    );

                    let lhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => Scalar::MIN,
                        1 => Scalar::MAX,
                        2 => Scalar::MIN,
                        3 => Scalar::MAX,
                        4 => 1,
                        _ => 0,
                    });
                    let rhs: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => Scalar::MAX,
                        1 => Scalar::MIN,
                        2 => 0,
                        3 => 0,
                        4 => Scalar::MIN,
                        _ => Scalar::MAX,
                    });
                    let expected = core::array::from_fn(|lane| lhs[lane].abs_diff(rhs[lane]));
                    assert_eq!(
                        Vector::<LANES>::from_array(lhs)
                            .abs_diff(Vector::<LANES>::from_array(rhs))
                            .to_array(),
                        expected,
                    );
                }
            }

            impl_binary_op_test!(Scalar, Add::add, AddAssign::add_assign, Scalar::wrapping_add);
            impl_binary_op_test!(Scalar, Sub::sub, SubAssign::sub_assign, Scalar::wrapping_sub);
            impl_binary_op_test!(Scalar, Mul::mul, MulAssign::mul_assign, Scalar::wrapping_mul);

            // Exclude Div and Rem panicking cases
            impl_binary_checked_op_test!(Scalar, Div::div, DivAssign::div_assign, Scalar::wrapping_div, |_, y| y != 0);
            impl_binary_checked_op_test!(Scalar, Rem::rem, RemAssign::rem_assign, Scalar::wrapping_rem, |_, y| y != 0);

            impl_unary_op_test!(Scalar, Not::not);
            impl_binary_op_test!(Scalar, BitAnd::bitand, BitAndAssign::bitand_assign);
            impl_binary_op_test!(Scalar, BitOr::bitor, BitOrAssign::bitor_assign);
            impl_binary_op_test!(Scalar, BitXor::bitxor, BitXorAssign::bitxor_assign);
        }
    }
}

/// Implement tests for floating point numbers.
#[macro_export]
macro_rules! impl_float_tests {
    { $scalar:tt, $int_scalar:tt } => {
        mod $scalar {
            use core_simd::simd::num::SimdFloat;
            type Vector<const LANES: usize> = core_simd::simd::Simd<Scalar, LANES>;
            type Scalar = $scalar;

            impl_unary_op_test!(Scalar, Neg::neg);
            impl_binary_op_test!(Scalar, Add::add, AddAssign::add_assign);
            impl_binary_op_test!(Scalar, Sub::sub, SubAssign::sub_assign);
            impl_binary_op_test!(Scalar, Mul::mul, MulAssign::mul_assign);
            impl_binary_op_test!(Scalar, Div::div, DivAssign::div_assign);
            impl_binary_op_test!(Scalar, Rem::rem, RemAssign::rem_assign);

            test_helpers::test_lanes! {
                fn algebraic_add<const LANES: usize>() {
                    test_helpers::test_binary_elementwise_approx(
                        &Vector::<LANES>::algebraic_add,
                        &Scalar::algebraic_add,
                        &|_, _| true,
                        16,
                    );
                }

                fn algebraic_sub<const LANES: usize>() {
                    test_helpers::test_binary_elementwise_approx(
                        &Vector::<LANES>::algebraic_sub,
                        &Scalar::algebraic_sub,
                        &|_, _| true,
                        16,
                    );
                }

                fn algebraic_mul<const LANES: usize>() {
                    test_helpers::test_binary_elementwise_approx(
                        &Vector::<LANES>::algebraic_mul,
                        &Scalar::algebraic_mul,
                        &|_, _| true,
                        16,
                    );
                }

                fn algebraic_div<const LANES: usize>() {
                    test_helpers::test_binary_elementwise_approx(
                        &Vector::<LANES>::algebraic_div,
                        &Scalar::algebraic_div,
                        &|_, _| true,
                        16,
                    );
                }

                fn algebraic_rem<const LANES: usize>() {
                    test_helpers::test_binary_elementwise_approx(
                        &Vector::<LANES>::algebraic_rem,
                        &Scalar::algebraic_rem,
                        &|_, _| true,
                        16,
                    );
                }

                fn mul_add_relaxed<const LANES: usize>() {
                    let a = Vector::<LANES>::splat(2.0);
                    let b = Vector::<LANES>::splat(3.0);
                    let c = Vector::<LANES>::splat(1.0);
                    assert_eq!(a.mul_add_relaxed(b, c), Vector::<LANES>::splat(7.0));
                }

                fn to_mask<const LANES: usize>() {
                    test_helpers::test_unary_mask_elementwise(
                        &<Vector<LANES> as SimdFloat>::to_mask,
                        &|x: Scalar| x != 0.0,
                        &|_| true,
                    );
                }

                fn is_sign_positive<const LANES: usize>() {
                    test_helpers::test_unary_mask_elementwise(
                        &Vector::<LANES>::is_sign_positive,
                        &Scalar::is_sign_positive,
                        &|_| true,
                    );
                }

                fn is_sign_negative<const LANES: usize>() {
                    test_helpers::test_unary_mask_elementwise(
                        &Vector::<LANES>::is_sign_negative,
                        &Scalar::is_sign_negative,
                        &|_| true,
                    );
                }

                fn sign_predicates_cover_signed_zero_and_nan<const LANES: usize>() {
                    let values: [Scalar; LANES] = core::array::from_fn(|lane| match lane % 6 {
                        0 => 0.0,
                        1 => -0.0,
                        2 => Scalar::INFINITY,
                        3 => Scalar::NEG_INFINITY,
                        4 => Scalar::NAN,
                        _ => -Scalar::NAN,
                    });
                    let vector = Vector::<LANES>::from_array(values);
                    let expected_positive = values.map(Scalar::is_sign_positive);
                    let expected_negative = values.map(Scalar::is_sign_negative);

                    assert_eq!(vector.is_sign_positive().to_array(), expected_positive);
                    assert_eq!(vector.is_sign_negative().to_array(), expected_negative);
                }

                fn is_finite<const LANES: usize>() {
                    test_helpers::test_unary_mask_elementwise(
                        &Vector::<LANES>::is_finite,
                        &Scalar::is_finite,
                        &|_| true,
                    );
                }

                fn is_infinite<const LANES: usize>() {
                    test_helpers::test_unary_mask_elementwise(
                        &Vector::<LANES>::is_infinite,
                        &Scalar::is_infinite,
                        &|_| true,
                    );
                }

                fn is_nan<const LANES: usize>() {
                    test_helpers::test_unary_mask_elementwise(
                        &Vector::<LANES>::is_nan,
                        &Scalar::is_nan,
                        &|_| true,
                    );
                }

                fn is_normal<const LANES: usize>() {
                    // Arm v7 Neon violates float opsem re: subnormals, see
                    // https://github.com/rust-lang/portable-simd/issues/439
                    #[cfg(not(target_arch = "arm"))]
                    test_helpers::test_unary_mask_elementwise(
                        &Vector::<LANES>::is_normal,
                        &Scalar::is_normal,
                        &|_| true,
                    );
                }

                fn is_subnormal<const LANES: usize>() {
                    // Arm v7 Neon violates float opsem re: subnormals, see
                    // https://github.com/rust-lang/portable-simd/issues/439
                    #[cfg(not(target_arch = "arm"))]
                    test_helpers::test_unary_mask_elementwise(
                        &Vector::<LANES>::is_subnormal,
                        &Scalar::is_subnormal,
                        &|_| true,
                    );
                }

                fn abs<const LANES: usize>() {
                    test_helpers::test_unary_elementwise(
                        &Vector::<LANES>::abs,
                        &Scalar::abs,
                        &|_| true,
                    )
                }

                fn recip<const LANES: usize>() {
                    test_helpers::test_unary_elementwise(
                        &Vector::<LANES>::recip,
                        &Scalar::recip,
                        &|_| true,
                    )
                }

                fn to_degrees<const LANES: usize>() {
                    test_helpers::test_unary_elementwise_flush_subnormals(
                        &Vector::<LANES>::to_degrees,
                        &Scalar::to_degrees,
                        &|_| true,
                    )
                }

                fn to_radians<const LANES: usize>() {
                    test_helpers::test_unary_elementwise_flush_subnormals(
                        &Vector::<LANES>::to_radians,
                        &Scalar::to_radians,
                        &|_| true,
                    )
                }

                fn signum<const LANES: usize>() {
                    test_helpers::test_unary_elementwise(
                        &Vector::<LANES>::signum,
                        &Scalar::signum,
                        &|_| true,
                    )
                }

                fn copysign<const LANES: usize>() {
                    test_helpers::test_binary_elementwise(
                        &Vector::<LANES>::copysign,
                        &Scalar::copysign,
                        &|_, _| true,
                    )
                }

                fn simd_min<const LANES: usize>() {
                    // Regular conditions (both values aren't zero)
                    test_helpers::test_binary_elementwise(
                        &Vector::<LANES>::simd_min,
                        &Scalar::min,
                        // Reject the case where both values are zero with different signs
                        &|a, b| {
                            for (a, b) in a.iter().zip(b.iter()) {
                                if *a == 0. && *b == 0. && a.signum() != b.signum() {
                                    return false;
                                }
                            }
                            true
                        }
                    );

                    // Special case where both values are zero
                    let p_zero = Vector::<LANES>::splat(0.);
                    let n_zero = Vector::<LANES>::splat(-0.);
                    assert!(p_zero.simd_min(n_zero).to_array().iter().all(|x| *x == 0.));
                    assert!(n_zero.simd_min(p_zero).to_array().iter().all(|x| *x == 0.));

                    // A single NaN must not poison the numeric operand.
                    let nan = Vector::<LANES>::splat(Scalar::NAN);
                    let number = Vector::<LANES>::splat(3.0);
                    assert_eq!(nan.simd_min(number), number);
                    assert_eq!(number.simd_min(nan), number);
                    assert!(nan.simd_min(nan).is_nan().all());
                }

                fn simd_max<const LANES: usize>() {
                    // Regular conditions (both values aren't zero)
                    test_helpers::test_binary_elementwise(
                        &Vector::<LANES>::simd_max,
                        &Scalar::max,
                        // Reject the case where both values are zero with different signs
                        &|a, b| {
                            for (a, b) in a.iter().zip(b.iter()) {
                                if *a == 0. && *b == 0. && a.signum() != b.signum() {
                                    return false;
                                }
                            }
                            true
                        }
                    );

                    // Special case where both values are zero
                    let p_zero = Vector::<LANES>::splat(0.);
                    let n_zero = Vector::<LANES>::splat(-0.);
                    assert!(p_zero.simd_max(n_zero).to_array().iter().all(|x| *x == 0.));
                    assert!(n_zero.simd_max(p_zero).to_array().iter().all(|x| *x == 0.));

                    // A single NaN must not poison the numeric operand.
                    let nan = Vector::<LANES>::splat(Scalar::NAN);
                    let number = Vector::<LANES>::splat(3.0);
                    assert_eq!(nan.simd_max(number), number);
                    assert_eq!(number.simd_max(nan), number);
                    assert!(nan.simd_max(nan).is_nan().all());
                }

                fn simd_clamp<const LANES: usize>() {
                    if cfg!(all(target_arch = "powerpc64", target_feature = "vsx")) {
                        // https://gitlab.com/qemu-project/qemu/-/issues/1780
                        return;
                    }
                    test_helpers::test_3(&|value: [Scalar; LANES], mut min: [Scalar; LANES], mut max: [Scalar; LANES]| {
                        use test_helpers::subnormals::flush_in;
                        for (min, max) in min.iter_mut().zip(max.iter_mut()) {
                            if max < min {
                                core::mem::swap(min, max);
                            }
                            if min.is_nan() {
                                *min = Scalar::NEG_INFINITY;
                            }
                            if max.is_nan() {
                                *max = Scalar::INFINITY;
                            }
                        }

                        let mut result_scalar = [Scalar::default(); LANES];
                        for i in 0..LANES {
                            result_scalar[i] = value[i].clamp(min[i], max[i]);
                        }
                        let mut result_scalar_flush = [Scalar::default(); LANES];
                        for i in 0..LANES {
                            // Comparisons flush-to-zero, but return value selection is _not_ flushed.
                            let mut value = value[i];
                            if flush_in(value) < flush_in(min[i]) {
                                value = min[i];
                            }
                            if flush_in(value) > flush_in(max[i]) {
                                value = max[i];
                            }
                            result_scalar_flush[i] = value
                        }
                        let result_vector = Vector::from_array(value).simd_clamp(min.into(), max.into()).to_array();
                        test_helpers::prop_assert_biteq!(result_vector, result_scalar, result_scalar_flush);
                        Ok(())
                    });

                    // Comparisons with NaN are false, so clamping must preserve a NaN
                    // value rather than replacing it with either bound.
                    let nan = Vector::<LANES>::splat(Scalar::NAN);
                    let min = Vector::<LANES>::splat(-1.0);
                    let max = Vector::<LANES>::splat(1.0);
                    assert!(nan.simd_clamp(min, max).is_nan().all());
                }

                fn reduce_sum<const LANES: usize>() {
                    test_helpers::test_1(&|x| {
                        test_helpers::prop_assert_biteq! (
                            Vector::<LANES>::from_array(x).reduce_sum(),
                            x.iter().sum(),
                        );
                        Ok(())
                    });
                }

                fn algebraic_reduce_sum<const LANES: usize>() {
                    test_helpers::test_1(&|x: [Scalar; LANES]| {
                        // Keep every possible reassociation within a finite range. In
                        // particular, f16 can overflow an intermediate pairwise sum even
                        // when the sequential scalar fold remains finite. Normalize the
                        // generated values instead of rejecting cases, which can exhaust
                        // proptest's global rejection limit for wider vectors.
                        let x = x.map(|value| {
                            if value.is_finite() {
                                value.clamp(-1.0, 1.0)
                            } else {
                                0.0
                            }
                        });
                        // ARMv7 NEON and older AltiVec configurations may flush
                        // subnormal values during arithmetic. Algebraic reductions permit
                        // that relaxed behavior, so compare after applying the same target
                        // subnormal policy to the inputs and result.
                        use test_helpers::subnormals::{flush, flush_in};
                        let actual = flush(Vector::<LANES>::from_array(x).algebraic_reduce_sum());
                        // Relaxed algebraic operations may flush subnormal inputs, but
                        // they are not required to do so. Accept both valid target
                        // behaviors: preserving the input subnormal or flushing it.
                        let expected = x
                            .iter()
                            .copied()
                            .fold(0.0, Scalar::algebraic_add);
                        let expected_flushed = x
                            .iter()
                            .copied()
                            .map(flush_in)
                            .fold(0.0, Scalar::algebraic_add);

                        // ULP distance is unstable around zero, especially for f16
                        // under Miri. Bound the absolute error by the input magnitude
                        // instead, which remains meaningful when cancellation occurs.
                        let magnitude = x.iter().copied().map(Scalar::abs).sum::<Scalar>();
                        // Keep a nonzero tolerance when the input magnitude is subnormal:
                        // multiplying a subnormal by EPSILON can underflow to zero.
                        let tolerance = magnitude.max(Scalar::MIN_POSITIVE) * Scalar::EPSILON * 128.0;
                        let matches = |expected: Scalar| (actual - expected).abs() <= tolerance;
                        proptest::prop_assert!(
                            matches(expected) || matches(expected_flushed),
                            "actual={actual:?}, expected={expected:?}, expected_flushed={expected_flushed:?}, tolerance={tolerance:?}",
                        );
                        Ok(())
                    });
                }

                fn reduce_product<const LANES: usize>() {
                    test_helpers::test_1(&|x| {
                        test_helpers::prop_assert_biteq! (
                            Vector::<LANES>::from_array(x).reduce_product(),
                            x.iter().product(),
                        );
                        Ok(())
                    });
                }

                fn reduce_max<const LANES: usize>() {
                    test_helpers::test_1(&|x| {
                        let vmax = Vector::<LANES>::from_array(x).reduce_max();
                        let smax = x.iter().copied().fold(Scalar::NAN, Scalar::max);
                        // 0 and -0 are treated the same
                        if !(x.contains(&0.) && x.contains(&-0.) && vmax.abs() == 0. && smax.abs() == 0.) {
                            test_helpers::prop_assert_biteq!(vmax, smax);
                        }
                        Ok(())
                    });
                }

                fn reduce_min<const LANES: usize>() {
                    test_helpers::test_1(&|x| {
                        let vmax = Vector::<LANES>::from_array(x).reduce_min();
                        let smax = x.iter().copied().fold(Scalar::NAN, Scalar::min);
                        // 0 and -0 are treated the same
                        if !(x.contains(&0.) && x.contains(&-0.) && vmax.abs() == 0. && smax.abs() == 0.) {
                            test_helpers::prop_assert_biteq!(vmax, smax);
                        }
                        Ok(())
                    });
                }
            }

            test_helpers::test_lanes_panic! {
                fn simd_clamp_panics_when_bounds_are_reversed<const LANES: usize>() {
                    let value = Vector::<LANES>::splat(0.0);
                    let min = Vector::<LANES>::splat(1.0);
                    let max = Vector::<LANES>::splat(-1.0);
                    let _ = value.simd_clamp(min, max);
                }

                fn simd_clamp_panics_when_bounds_contain_nan<const LANES: usize>() {
                    let value = Vector::<LANES>::splat(0.0);
                    let min = Vector::<LANES>::splat(Scalar::NAN);
                    let max = Vector::<LANES>::splat(1.0);
                    let _ = value.simd_clamp(min, max);
                }
            }

            #[cfg(feature = "std")]
            mod std {
                use std_float::StdFloat;

                use super::*;
                test_helpers::test_lanes! {
                    fn sqrt<const LANES: usize>() {
                        test_helpers::test_unary_elementwise(
                            &Vector::<LANES>::sqrt,
                            &Scalar::sqrt,
                            &|_| true,
                        )
                    }

                    fn mul_add<const LANES: usize>() {
                        test_helpers::test_ternary_elementwise(
                            &Vector::<LANES>::mul_add,
                            &Scalar::mul_add,
                            &|_, _, _| true,
                        )
                    }
                }
            }
        }
    }
}
