#![feature(portable_simd)]

use core_simd::simd::Simd;
use core_simd::simd::num::{SimdInt, SimdUint};

macro_rules! signed_mul_high_tests {
    ($module:ident, $ty:ty, $wide:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn mul_high_matches_full_width_product<const LANES: usize>() {
                    let lhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => <$ty>::MIN,
                        1 => <$ty>::MAX,
                        2 => -1,
                        _ => <$ty>::MAX / 3,
                    });
                    let rhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => <$ty>::MIN,
                        1 => <$ty>::MAX,
                        2 => -1,
                        _ => <$ty>::MAX / 2,
                    });

                    let actual = Simd::<$ty, LANES>::from_array(lhs)
                        .mul_high(Simd::from_array(rhs))
                        .to_array();
                    let expected = core::array::from_fn(|lane| {
                        let product = (lhs[lane] as $wide) * (rhs[lane] as $wide);
                        (product >> <$ty>::BITS) as $ty
                    });

                    assert_eq!(actual, expected);
                }
            }
        }
    };
}

macro_rules! unsigned_mul_high_tests {
    ($module:ident, $ty:ty, $wide:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn mul_high_matches_full_width_product<const LANES: usize>() {
                    let lhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => 0,
                        1 => <$ty>::MAX,
                        2 => <$ty>::MAX - 1,
                        _ => <$ty>::MAX / 2,
                    });
                    let rhs: [$ty; LANES] = core::array::from_fn(|lane| match lane % 4 {
                        0 => <$ty>::MAX,
                        1 => <$ty>::MAX,
                        2 => 3,
                        _ => <$ty>::MAX / 2,
                    });

                    let actual = Simd::<$ty, LANES>::from_array(lhs)
                        .mul_high(Simd::from_array(rhs))
                        .to_array();
                    let expected = core::array::from_fn(|lane| {
                        let product = (lhs[lane] as $wide) * (rhs[lane] as $wide);
                        (product >> <$ty>::BITS) as $ty
                    });

                    assert_eq!(actual, expected);
                }
            }
        }
    };
}

signed_mul_high_tests! { i8_tests, i8, i16 }
signed_mul_high_tests! { i16_tests, i16, i32 }
signed_mul_high_tests! { i32_tests, i32, i64 }
signed_mul_high_tests! { i64_tests, i64, i128 }
signed_mul_high_tests! { isize_tests, isize, i128 }

unsigned_mul_high_tests! { u8_tests, u8, u16 }
unsigned_mul_high_tests! { u16_tests, u16, u32 }
unsigned_mul_high_tests! { u32_tests, u32, u64 }
unsigned_mul_high_tests! { u64_tests, u64, u128 }
unsigned_mul_high_tests! { usize_tests, usize, u128 }

#[test]
fn i8_mul_high_exhaustively_matches_full_width_product() {
    for lhs in i16::from(i8::MIN)..=i16::from(i8::MAX) {
        let lhs = lhs as i8;
        let lhs_vector = Simd::<i8, 8>::splat(lhs);

        for rhs_start in (0_u16..=u8::MAX as u16).step_by(8) {
            let rhs = core::array::from_fn(|lane| (rhs_start + lane as u16) as u8 as i8);
            let actual = lhs_vector.mul_high(Simd::from_array(rhs)).to_array();
            let expected = rhs.map(|value| (((lhs as i16) * (value as i16)) >> i8::BITS) as i8);

            assert_eq!(actual, expected, "lhs={lhs}, rhs={rhs:?}");
        }
    }
}

#[test]
fn u8_mul_high_exhaustively_matches_full_width_product() {
    for lhs in u8::MIN..=u8::MAX {
        let lhs_vector = Simd::<u8, 8>::splat(lhs);

        for rhs_start in (0_u16..=u8::MAX as u16).step_by(8) {
            let rhs = core::array::from_fn(|lane| (rhs_start + lane as u16) as u8);
            let actual = lhs_vector.mul_high(Simd::from_array(rhs)).to_array();
            let expected = rhs.map(|value| (((lhs as u16) * (value as u16)) >> u8::BITS) as u8);

            assert_eq!(actual, expected, "lhs={lhs}, rhs={rhs:?}");
        }
    }
}

// The u64 implementation uses a 32-bit-limb decomposition rather than a
// scalar lane loop. Compare it against a u128 reference for random bit patterns.
mod u64_randomized {
    use super::*;

    test_helpers::test_lanes! {
        fn randomized_u64_mul_high_matches_u128<const LANES: usize>() {
            let mut lhs_state = 0x9e37_79b9_7f4a_7c15_u64;
            let mut rhs_state = 0xd1b5_4a32_d192_ed03_u64;
            let lhs: [u64; LANES] = core::array::from_fn(|_| {
                lhs_state = lhs_state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                lhs_state
            });
            let rhs: [u64; LANES] = core::array::from_fn(|_| {
                rhs_state = rhs_state
                    .wrapping_mul(2_862_933_555_777_941_757)
                    .wrapping_add(3_037_000_493);
                rhs_state
            });

            let actual = Simd::<u64, LANES>::from_array(lhs)
                .mul_high(Simd::from_array(rhs))
                .to_array();
            let expected: [u64; LANES] = core::array::from_fn(|lane| {
                (((lhs[lane] as u128) * (rhs[lane] as u128)) >> 64) as u64
            });
            assert_eq!(actual, expected);
        }
    }
}

// Pointer-width unsigned multiplication must exercise the selected 32-bit
// widening or 64-bit limb implementation, not just fixed-width u64.
mod usize_randomized {
    use super::*;

    test_helpers::test_lanes! {
        fn randomized_usize_mul_high_matches_u128<const LANES: usize>() {
            let mut lhs_state = 0x9e37_79b9_7f4a_7c15_u64;
            let mut rhs_state = 0xd1b5_4a32_d192_ed03_u64;
            let lhs: [usize; LANES] = core::array::from_fn(|_| {
                lhs_state = lhs_state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                lhs_state as usize
            });
            let rhs: [usize; LANES] = core::array::from_fn(|_| {
                rhs_state = rhs_state
                    .wrapping_mul(2_862_933_555_777_941_757)
                    .wrapping_add(3_037_000_493);
                rhs_state as usize
            });

            let actual = Simd::<usize, LANES>::from_array(lhs)
                .mul_high(Simd::from_array(rhs))
                .to_array();
            let expected: [usize; LANES] = core::array::from_fn(|lane| {
                (((lhs[lane] as u128) * (rhs[lane] as u128)) >> usize::BITS) as usize
            });
            assert_eq!(actual, expected);
        }
    }
}

// Signed i64 high-half multiplication uses the same vectorized 32-bit-limb
// decomposition as u64, followed by two's-complement high-half correction.
mod i64_randomized {
    use super::*;

    test_helpers::test_lanes! {
        fn randomized_i64_mul_high_matches_i128<const LANES: usize>() {
            let mut lhs_state = 0x9e37_79b9_7f4a_7c15_u64;
            let mut rhs_state = 0xd1b5_4a32_d192_ed03_u64;
            let lhs: [i64; LANES] = core::array::from_fn(|_| {
                lhs_state = lhs_state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                lhs_state as i64
            });
            let rhs: [i64; LANES] = core::array::from_fn(|_| {
                rhs_state = rhs_state
                    .wrapping_mul(2_862_933_555_777_941_757)
                    .wrapping_add(3_037_000_493);
                rhs_state as i64
            });

            let actual = Simd::<i64, LANES>::from_array(lhs)
                .mul_high(Simd::from_array(rhs))
                .to_array();
            let expected: [i64; LANES] = core::array::from_fn(|lane| {
                (((lhs[lane] as i128) * (rhs[lane] as i128)) >> 64) as i64
            });
            assert_eq!(actual, expected);
        }
    }
}

#[cfg(target_pointer_width = "64")]
mod isize_randomized {
    use super::*;

    test_helpers::test_lanes! {
        fn randomized_isize_mul_high_matches_i128<const LANES: usize>() {
            let mut lhs_state = 0x9e37_79b9_7f4a_7c15_u64;
            let mut rhs_state = 0xd1b5_4a32_d192_ed03_u64;
            let lhs: [isize; LANES] = core::array::from_fn(|_| {
                lhs_state = lhs_state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                lhs_state as isize
            });
            let rhs: [isize; LANES] = core::array::from_fn(|_| {
                rhs_state = rhs_state
                    .wrapping_mul(2_862_933_555_777_941_757)
                    .wrapping_add(3_037_000_493);
                rhs_state as isize
            });

            let actual = Simd::<isize, LANES>::from_array(lhs)
                .mul_high(Simd::from_array(rhs))
                .to_array();
            let expected: [isize; LANES] = core::array::from_fn(|lane| {
                (((lhs[lane] as i128) * (rhs[lane] as i128)) >> 64) as isize
            });
            assert_eq!(actual, expected);
        }
    }
}

macro_rules! signed_i64_mul_high_edge_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn signed_wide_mul_high_handles_extreme_sign_combinations<const LANES: usize>() {
                    const VALUES: [$ty; 8] = [
                        <$ty>::MIN,
                        <$ty>::MIN + 1,
                        -1,
                        0,
                        1,
                        2,
                        <$ty>::MAX - 1,
                        <$ty>::MAX,
                    ];

                    // Test every signed boundary/sign combination in batches.
                    for base in (0..VALUES.len() * VALUES.len()).step_by(LANES) {
                        let lhs: [$ty; LANES] = core::array::from_fn(|lane| {
                            VALUES[((base + lane) % (VALUES.len() * VALUES.len())) / VALUES.len()]
                        });
                        let rhs: [$ty; LANES] = core::array::from_fn(|lane| {
                            VALUES[(base + lane) % VALUES.len()]
                        });

                        let actual = Simd::<$ty, LANES>::from_array(lhs)
                            .mul_high(Simd::from_array(rhs))
                            .to_array();
                        let expected: [$ty; LANES] = core::array::from_fn(|lane| {
                            (((lhs[lane] as i128) * (rhs[lane] as i128)) >> <$ty>::BITS) as $ty
                        });
                        assert_eq!(actual, expected, "LANES={LANES}, lhs={lhs:?}, rhs={rhs:?}");
                    }
                }
            }
        }
    };
}

signed_i64_mul_high_edge_tests!(i64_edge_tests, i64);
#[cfg(target_pointer_width = "64")]
signed_i64_mul_high_edge_tests!(isize_edge_tests, isize);

/// Reproduce the i16 high-half multiply followed by a shift from upstream #440.
/// Visit every possible left operand against signed boundary values in a 16-lane
/// vector, then compare the shifted result with an i32 scalar reference.
#[test]
fn i16x16_mul_high_then_shift_matches_scalar_for_every_lhs() {
    const RHS: [i16; 16] = [
        i16::MIN,
        i16::MIN + 1,
        -3,
        -2,
        -1,
        0,
        1,
        2,
        3,
        i16::MAX / 2,
        i16::MAX - 2,
        i16::MAX - 1,
        i16::MAX,
        0x5555,
        0x3333,
        -0x3333,
    ];

    for base in (i16::MIN as i32..=i16::MAX as i32).step_by(16) {
        let lhs: [i16; 16] = core::array::from_fn(|lane| (base + lane as i32) as i16);
        let actual = (Simd::<i16, 16>::from_array(lhs).mul_high(Simd::from_array(RHS))
            >> Simd::splat(1))
        .to_array();
        let expected: [i16; 16] = core::array::from_fn(|lane| {
            let product = (lhs[lane] as i32) * (RHS[lane] as i32);
            ((product >> i16::BITS) >> 1) as i16
        });

        assert_eq!(actual, expected, "lhs={lhs:?}");
    }
}

// Exercise the 64-bit limb decomposition at boundaries that maximize each
// partial product and the carry accumulated by the middle 64-bit limb.
mod u64_edge_cases {
    use super::*;

    test_helpers::test_lanes! {
        fn u64_mul_high_handles_limb_and_sign_boundaries<const LANES: usize>() {
            const TWO32: u64 = 1_u64 << 32;
            const VALUES: [u64; 8] = [
                0,
                1,
                u32::MAX as u64,
                TWO32,
                TWO32 + 1,
                1_u64 << 63,
                u64::MAX - 1,
                u64::MAX,
            ];
            const RHS: [u64; 8] = [
                u64::MAX,
                u64::MAX,
                u64::MAX,
                u64::MAX,
                TWO32 + 1,
                1_u64 << 63,
                u64::MAX - 1,
                u64::MAX,
            ];

            // Exercise the full Cartesian product of limb boundaries, not only
            // the eight pairings that happen to share an array position.
            for base in (0..VALUES.len() * RHS.len()).step_by(LANES) {
                let lhs: [u64; LANES] = core::array::from_fn(|lane| {
                    VALUES[((base + lane) % (VALUES.len() * RHS.len())) / RHS.len()]
                });
                let rhs: [u64; LANES] = core::array::from_fn(|lane| {
                    RHS[(base + lane) % RHS.len()]
                });
                let actual = Simd::<u64, LANES>::from_array(lhs)
                    .mul_high(Simd::from_array(rhs))
                    .to_array();
                let expected: [u64; LANES] = core::array::from_fn(|lane| {
                    (((lhs[lane] as u128) * (rhs[lane] as u128)) >> 64) as u64
                });

                assert_eq!(actual, expected, "LANES={LANES}, lhs={lhs:?}, rhs={rhs:?}");
            }
        }
    }
}

// Exercise the complete Cartesian product of representative sign and width
// boundaries for every integer width. The older lane-pattern tests paired only
// a handful of operands; this matrix makes each boundary interact with every
// other boundary, independent of the vector's lane count.
macro_rules! signed_mul_high_boundary_matrix {
    ($module:ident, $ty:ty, $wide:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn every_signed_boundary_pair_matches_wide_product<const LANES: usize>() {
                    const VALUES: [$ty; 8] = [
                        <$ty>::MIN,
                        <$ty>::MIN + 1,
                        -2,
                        -1,
                        0,
                        1,
                        <$ty>::MAX - 1,
                        <$ty>::MAX,
                    ];

                    for base in (0..VALUES.len() * VALUES.len()).step_by(LANES) {
                        let lhs: [$ty; LANES] = core::array::from_fn(|lane| {
                            VALUES[((base + lane) % 64) / VALUES.len()]
                        });
                        let rhs: [$ty; LANES] = core::array::from_fn(|lane| {
                            VALUES[(base + lane) % VALUES.len()]
                        });
                        let actual = Simd::<$ty, LANES>::from_array(lhs)
                            .mul_high(Simd::from_array(rhs))
                            .to_array();
                        let expected: [$ty; LANES] = core::array::from_fn(|lane| {
                            (((lhs[lane] as $wide) * (rhs[lane] as $wide))
                                >> <$ty>::BITS) as $ty
                        });
                        assert_eq!(actual, expected,
                            "signed boundary matrix: LANES={LANES}, base={base}");
                    }
                }
            }
        }
    };
}

macro_rules! unsigned_mul_high_boundary_matrix {
    ($module:ident, $ty:ty, $wide:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn every_unsigned_boundary_pair_matches_wide_product<const LANES: usize>() {
                    const VALUES: [$ty; 8] = [
                        0,
                        1,
                        2,
                        <$ty>::MAX / 2,
                        <$ty>::MAX / 2 + 1,
                        <$ty>::MAX - 1,
                        <$ty>::MAX - 2,
                        <$ty>::MAX,
                    ];

                    for base in (0..VALUES.len() * VALUES.len()).step_by(LANES) {
                        let lhs: [$ty; LANES] = core::array::from_fn(|lane| {
                            VALUES[((base + lane) % 64) / VALUES.len()]
                        });
                        let rhs: [$ty; LANES] = core::array::from_fn(|lane| {
                            VALUES[(base + lane) % VALUES.len()]
                        });
                        let actual = Simd::<$ty, LANES>::from_array(lhs)
                            .mul_high(Simd::from_array(rhs))
                            .to_array();
                        let expected: [$ty; LANES] = core::array::from_fn(|lane| {
                            (((lhs[lane] as $wide) * (rhs[lane] as $wide))
                                >> <$ty>::BITS) as $ty
                        });
                        assert_eq!(actual, expected,
                            "unsigned boundary matrix: LANES={LANES}, base={base}");
                    }
                }
            }
        }
    };
}

signed_mul_high_boundary_matrix!(i8_boundary_matrix, i8, i16);
signed_mul_high_boundary_matrix!(i16_boundary_matrix, i16, i32);
signed_mul_high_boundary_matrix!(i32_boundary_matrix, i32, i64);
signed_mul_high_boundary_matrix!(i64_boundary_matrix, i64, i128);
signed_mul_high_boundary_matrix!(isize_boundary_matrix, isize, i128);

unsigned_mul_high_boundary_matrix!(u8_boundary_matrix, u8, u16);
unsigned_mul_high_boundary_matrix!(u16_boundary_matrix, u16, u32);
unsigned_mul_high_boundary_matrix!(u32_boundary_matrix, u32, u64);
unsigned_mul_high_boundary_matrix!(u64_boundary_matrix, u64, u128);
unsigned_mul_high_boundary_matrix!(usize_boundary_matrix, usize, u128);


// Deterministic randomized coverage for the widened-product SIMD paths. These
// tests deliberately include the largest lane counts from test_lanes! so the
// eight-lane chunk loop and its partial tails are exercised with varied bits,
// not only with a small fixed boundary matrix.
macro_rules! signed_randomized_mul_high_tests {
    ($module:ident, $ty:ty, $wide:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn randomized_products_match_full_width_reference<const LANES: usize>() {
                    let mut lhs_state = 0x243f_6a88_85a3_08d3_u64;
                    let mut rhs_state = 0x1319_8a2e_0370_7344_u64;

                    for round in 0..256 {
                        let lhs: [$ty; LANES] = core::array::from_fn(|lane| {
                            lhs_state = lhs_state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1_442_695_040_888_963_407);
                            match (round + lane) % 8 {
                                0 => <$ty>::MIN,
                                1 => <$ty>::MIN + 1,
                                2 => -1,
                                3 => 0,
                                4 => 1,
                                5 => <$ty>::MAX - 1,
                                6 => <$ty>::MAX,
                                _ => lhs_state as $ty,
                            }
                        });
                        let rhs: [$ty; LANES] = core::array::from_fn(|lane| {
                            rhs_state = rhs_state
                                .wrapping_mul(2_862_933_555_777_941_757)
                                .wrapping_add(3_037_000_493);
                            match (round + lane * 3) % 8 {
                                0 => <$ty>::MIN,
                                1 => <$ty>::MIN + 1,
                                2 => -1,
                                3 => 0,
                                4 => 1,
                                5 => <$ty>::MAX - 1,
                                6 => <$ty>::MAX,
                                _ => rhs_state as $ty,
                            }
                        });

                        let actual = Simd::<$ty, LANES>::from_array(lhs)
                            .mul_high(Simd::from_array(rhs))
                            .to_array();
                        let expected: [$ty; LANES] = core::array::from_fn(|lane| {
                            (((lhs[lane] as $wide) * (rhs[lane] as $wide))
                                >> <$ty>::BITS) as $ty
                        });
                        assert_eq!(
                            actual, expected,
                            "signed randomized mul_high: LANES={LANES}, round={round}"
                        );
                    }
                }
            }
        }
    };
}

macro_rules! unsigned_randomized_mul_high_tests {
    ($module:ident, $ty:ty, $wide:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn randomized_products_match_full_width_reference<const LANES: usize>() {
                    let mut lhs_state = 0xa409_3822_299f_31d0_u64;
                    let mut rhs_state = 0x082e_fa98_ec4e_6c89_u64;

                    for round in 0..256 {
                        let lhs: [$ty; LANES] = core::array::from_fn(|lane| {
                            lhs_state = lhs_state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1_442_695_040_888_963_407);
                            match (round + lane) % 8 {
                                0 => 0,
                                1 => 1,
                                2 => 2,
                                3 => <$ty>::MAX / 2,
                                4 => <$ty>::MAX / 2 + 1,
                                5 => <$ty>::MAX - 1,
                                6 => <$ty>::MAX,
                                _ => lhs_state as $ty,
                            }
                        });
                        let rhs: [$ty; LANES] = core::array::from_fn(|lane| {
                            rhs_state = rhs_state
                                .wrapping_mul(2_862_933_555_777_941_757)
                                .wrapping_add(3_037_000_493);
                            match (round + lane * 3) % 8 {
                                0 => 0,
                                1 => 1,
                                2 => 2,
                                3 => <$ty>::MAX / 2,
                                4 => <$ty>::MAX / 2 + 1,
                                5 => <$ty>::MAX - 1,
                                6 => <$ty>::MAX,
                                _ => rhs_state as $ty,
                            }
                        });

                        let actual = Simd::<$ty, LANES>::from_array(lhs)
                            .mul_high(Simd::from_array(rhs))
                            .to_array();
                        let expected: [$ty; LANES] = core::array::from_fn(|lane| {
                            (((lhs[lane] as $wide) * (rhs[lane] as $wide))
                                >> <$ty>::BITS) as $ty
                        });
                        assert_eq!(
                            actual, expected,
                            "unsigned randomized mul_high: LANES={LANES}, round={round}"
                        );
                    }
                }
            }
        }
    };
}

signed_randomized_mul_high_tests!(i8_randomized_large, i8, i16);
signed_randomized_mul_high_tests!(i16_randomized_large, i16, i32);
signed_randomized_mul_high_tests!(i32_randomized_large, i32, i64);
unsigned_randomized_mul_high_tests!(u8_randomized_large, u8, u16);
unsigned_randomized_mul_high_tests!(u16_randomized_large, u16, u32);
unsigned_randomized_mul_high_tests!(u32_randomized_large, u32, u64);

// overflowing_mul on 64-bit lanes derives its overflow mask from the
// high-half product. Check the same complete boundary matrix against the
// scalar primitive so the high-half correction and overflow comparison are
// verified together.
macro_rules! signed_overflowing_mul_boundary_matrix {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn every_signed_boundary_pair_matches_scalar_overflowing_mul<const LANES: usize>() {
                    const VALUES: [$ty; 8] = [
                        <$ty>::MIN,
                        <$ty>::MIN + 1,
                        -2,
                        -1,
                        0,
                        1,
                        <$ty>::MAX - 1,
                        <$ty>::MAX,
                    ];

                    for base in (0..64).step_by(LANES) {
                        let lhs: [$ty; LANES] = core::array::from_fn(|lane| {
                            VALUES[((base + lane) % 64) / 8]
                        });
                        let rhs: [$ty; LANES] = core::array::from_fn(|lane| {
                            VALUES[(base + lane) % 8]
                        });
                        let (actual, actual_overflow) = Simd::<$ty, LANES>::from_array(lhs)
                            .overflowing_mul(Simd::from_array(rhs));
                        let expected: [$ty; LANES] = core::array::from_fn(|lane| {
                            lhs[lane].overflowing_mul(rhs[lane]).0
                        });
                        let expected_overflow: [bool; LANES] = core::array::from_fn(|lane| {
                            lhs[lane].overflowing_mul(rhs[lane]).1
                        });
                        assert_eq!(actual.to_array(), expected,
                            "signed overflowing_mul values: LANES={LANES}, base={base}");
                        assert_eq!(actual_overflow.to_array(), expected_overflow,
                            "signed overflowing_mul mask: LANES={LANES}, base={base}");
                    }
                }
            }
        }
    };
}

macro_rules! unsigned_overflowing_mul_boundary_matrix {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn every_unsigned_boundary_pair_matches_scalar_overflowing_mul<const LANES: usize>() {
                    const VALUES: [$ty; 8] = [
                        0,
                        1,
                        2,
                        <$ty>::MAX / 2,
                        <$ty>::MAX / 2 + 1,
                        <$ty>::MAX - 1,
                        <$ty>::MAX - 2,
                        <$ty>::MAX,
                    ];

                    for base in (0..64).step_by(LANES) {
                        let lhs: [$ty; LANES] = core::array::from_fn(|lane| {
                            VALUES[((base + lane) % 64) / 8]
                        });
                        let rhs: [$ty; LANES] = core::array::from_fn(|lane| {
                            VALUES[(base + lane) % 8]
                        });
                        let (actual, actual_overflow) = Simd::<$ty, LANES>::from_array(lhs)
                            .overflowing_mul(Simd::from_array(rhs));
                        let expected: [$ty; LANES] = core::array::from_fn(|lane| {
                            lhs[lane].overflowing_mul(rhs[lane]).0
                        });
                        let expected_overflow: [bool; LANES] = core::array::from_fn(|lane| {
                            lhs[lane].overflowing_mul(rhs[lane]).1
                        });
                        assert_eq!(actual.to_array(), expected,
                            "unsigned overflowing_mul values: LANES={LANES}, base={base}");
                        assert_eq!(actual_overflow.to_array(), expected_overflow,
                            "unsigned overflowing_mul mask: LANES={LANES}, base={base}");
                    }
                }
            }
        }
    };
}

signed_overflowing_mul_boundary_matrix!(i8_overflow_matrix, i8);
signed_overflowing_mul_boundary_matrix!(i16_overflow_matrix, i16);
signed_overflowing_mul_boundary_matrix!(i32_overflow_matrix, i32);
signed_overflowing_mul_boundary_matrix!(i64_overflow_matrix, i64);
signed_overflowing_mul_boundary_matrix!(isize_overflow_matrix, isize);

unsigned_overflowing_mul_boundary_matrix!(u8_overflow_matrix, u8);
unsigned_overflowing_mul_boundary_matrix!(u16_overflow_matrix, u16);
unsigned_overflowing_mul_boundary_matrix!(u32_overflow_matrix, u32);
unsigned_overflowing_mul_boundary_matrix!(u64_overflow_matrix, u64);
unsigned_overflowing_mul_boundary_matrix!(usize_overflow_matrix, usize);

// Explicit large-lane regression shapes from issue #440. These cover the
// 47/56/64-lane u16 case and the 32/64-lane widened u32 and 64-lane u64 paths.
macro_rules! signed_large_lane_mul_high_test {
    ($name:ident, $ty:ty, $wide:ty, $lanes:literal) => {
        #[test]
        fn $name() {
            const LANES: usize = $lanes;
            const BOUNDARIES: [$ty; 8] = [
                <$ty>::MIN,
                <$ty>::MIN + 1,
                -2,
                -1,
                0,
                1,
                <$ty>::MAX - 1,
                <$ty>::MAX,
            ];
            let mut state = 0x9e37_79b9_7f4a_7c15_u64;
            for base in 0..(BOUNDARIES.len() * BOUNDARIES.len()) {
                let lhs: [$ty; LANES] = core::array::from_fn(|lane| {
                    BOUNDARIES[((base + lane) % 64) / BOUNDARIES.len()]
                });
                let rhs: [$ty; LANES] =
                    core::array::from_fn(|lane| BOUNDARIES[(base + lane) % BOUNDARIES.len()]);
                let actual = Simd::<$ty, LANES>::from_array(lhs)
                    .mul_high(Simd::from_array(rhs))
                    .to_array();
                let expected: [$ty; LANES] = core::array::from_fn(|lane| {
                    (((lhs[lane] as $wide) * (rhs[lane] as $wide)) >> <$ty>::BITS) as $ty
                });
                assert_eq!(actual, expected, "LANES={LANES}, boundary base={base}");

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
                    state as $ty
                });
                let actual = Simd::<$ty, LANES>::from_array(random_lhs)
                    .mul_high(Simd::from_array(random_rhs))
                    .to_array();
                let expected: [$ty; LANES] = core::array::from_fn(|lane| {
                    (((random_lhs[lane] as $wide) * (random_rhs[lane] as $wide)) >> <$ty>::BITS)
                        as $ty
                });
                assert_eq!(actual, expected, "LANES={LANES}, randomized");
            }
        }
    };
}

macro_rules! unsigned_large_lane_mul_high_test {
    ($name:ident, $ty:ty, $wide:ty, $lanes:literal) => {
        #[test]
        fn $name() {
            const LANES: usize = $lanes;
            const BOUNDARIES: [$ty; 8] = [
                0,
                1,
                2,
                <$ty>::MAX / 2,
                <$ty>::MAX / 2 + 1,
                <$ty>::MAX - 1,
                <$ty>::MAX - 2,
                <$ty>::MAX,
            ];
            let mut state = 0xd1b5_4a32_d192_ed03_u64;
            for base in 0..(BOUNDARIES.len() * BOUNDARIES.len()) {
                let lhs: [$ty; LANES] = core::array::from_fn(|lane| {
                    BOUNDARIES[((base + lane) % 64) / BOUNDARIES.len()]
                });
                let rhs: [$ty; LANES] =
                    core::array::from_fn(|lane| BOUNDARIES[(base + lane) % BOUNDARIES.len()]);
                let actual = Simd::<$ty, LANES>::from_array(lhs)
                    .mul_high(Simd::from_array(rhs))
                    .to_array();
                let expected: [$ty; LANES] = core::array::from_fn(|lane| {
                    (((lhs[lane] as $wide) * (rhs[lane] as $wide)) >> <$ty>::BITS) as $ty
                });
                assert_eq!(actual, expected, "LANES={LANES}, boundary base={base}");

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
                    state as $ty
                });
                let actual = Simd::<$ty, LANES>::from_array(random_lhs)
                    .mul_high(Simd::from_array(random_rhs))
                    .to_array();
                let expected: [$ty; LANES] = core::array::from_fn(|lane| {
                    (((random_lhs[lane] as $wide) * (random_rhs[lane] as $wide)) >> <$ty>::BITS)
                        as $ty
                });
                assert_eq!(actual, expected, "LANES={LANES}, randomized");
            }
        }
    };
}

mod issue_440_large_lane_shapes {
    use super::*;

    signed_large_lane_mul_high_test!(i8x47_release_regression, i8, i16, 47);
    signed_large_lane_mul_high_test!(i8x56_release_regression, i8, i16, 56);
    signed_large_lane_mul_high_test!(i8x64_release_regression, i8, i16, 64);
    unsigned_large_lane_mul_high_test!(u8x47_release_regression, u8, u16, 47);
    unsigned_large_lane_mul_high_test!(u8x56_release_regression, u8, u16, 56);
    unsigned_large_lane_mul_high_test!(u8x64_release_regression, u8, u16, 64);

    signed_large_lane_mul_high_test!(i16x47_release_regression, i16, i32, 47);
    signed_large_lane_mul_high_test!(i16x56_release_regression, i16, i32, 56);
    signed_large_lane_mul_high_test!(i16x64_release_regression, i16, i32, 64);
    unsigned_large_lane_mul_high_test!(u16x47_release_regression, u16, u32, 47);
    unsigned_large_lane_mul_high_test!(u16x56_release_regression, u16, u32, 56);
    unsigned_large_lane_mul_high_test!(u16x64_release_regression, u16, u32, 64);

    signed_large_lane_mul_high_test!(i32x47_release_regression, i32, i64, 47);
    signed_large_lane_mul_high_test!(i32x56_release_regression, i32, i64, 56);
    signed_large_lane_mul_high_test!(i32x32_release_regression, i32, i64, 32);
    signed_large_lane_mul_high_test!(i32x64_release_regression, i32, i64, 64);
    unsigned_large_lane_mul_high_test!(u32x47_release_regression, u32, u64, 47);
    unsigned_large_lane_mul_high_test!(u32x56_release_regression, u32, u64, 56);
    unsigned_large_lane_mul_high_test!(u32x32_release_regression, u32, u64, 32);
    unsigned_large_lane_mul_high_test!(u32x64_release_regression, u32, u64, 64);

    signed_large_lane_mul_high_test!(i64x47_chunk_tail_regression, i64, i128, 47);
    signed_large_lane_mul_high_test!(i64x56_chunk_boundary_regression, i64, i128, 56);
    signed_large_lane_mul_high_test!(i64x16_release_regression, i64, i128, 16);
    signed_large_lane_mul_high_test!(i64x32_release_regression, i64, i128, 32);
    signed_large_lane_mul_high_test!(i64x64_release_regression, i64, i128, 64);
    unsigned_large_lane_mul_high_test!(u64x16_release_regression, u64, u128, 16);
    unsigned_large_lane_mul_high_test!(u64x32_release_regression, u64, u128, 32);
    unsigned_large_lane_mul_high_test!(u64x47_chunk_tail_regression, u64, u128, 47);
    unsigned_large_lane_mul_high_test!(u64x56_chunk_boundary_regression, u64, u128, 56);
    unsigned_large_lane_mul_high_test!(u64x64_release_regression, u64, u128, 64);

    // Pointer-sized integers select different implementation strategies on
    // 32-bit and 64-bit targets. Keep the large-vector path covered on both.
    signed_large_lane_mul_high_test!(isizex47_release_regression, isize, i128, 47);
    signed_large_lane_mul_high_test!(isizex56_release_regression, isize, i128, 56);
    signed_large_lane_mul_high_test!(isizex16_release_regression, isize, i128, 16);
    signed_large_lane_mul_high_test!(isizex32_release_regression, isize, i128, 32);
    signed_large_lane_mul_high_test!(isizex64_release_regression, isize, i128, 64);
    unsigned_large_lane_mul_high_test!(usizex47_release_regression, usize, u128, 47);
    unsigned_large_lane_mul_high_test!(usizex56_release_regression, usize, u128, 56);
    unsigned_large_lane_mul_high_test!(usizex16_release_regression, usize, u128, 16);
    unsigned_large_lane_mul_high_test!(usizex32_release_regression, usize, u128, 32);
    unsigned_large_lane_mul_high_test!(usizex64_release_regression, usize, u128, 64);
}

// Repeat the wide-lane randomized checks across many independent operand sets.
// This deliberately stresses the eight-lane chunk loop's partial tails (including
// 47 and 56 lanes) instead of relying on one deterministic vector per shape.
mod wide_chunk_stress {
    use super::*;

    macro_rules! unsigned_stress {
        ($module:ident, $ty:ty) => {
            mod $module {
                use super::*;

                test_helpers::test_lanes! {
                    fn randomized_chunk_tails_match_u128<const LANES: usize>() {
                        let mut lhs_state = 0x243f_6a88_85a3_08d3_u128;
                        let mut rhs_state = 0x1319_8a2e_0370_7344_u128;

                        for _ in 0..64 {
                            let lhs: [$ty; LANES] = core::array::from_fn(|_| {
                                lhs_state = lhs_state
                                    .wrapping_mul(0x9e37_79b9_7f4a_7c15_6a09_e667_f3bc_c909)
                                    .wrapping_add(0xda3e_39cb_94b9_5bdb_9e37_79b9_7f4a_7c15);
                                lhs_state as $ty
                            });
                            let rhs: [$ty; LANES] = core::array::from_fn(|_| {
                                rhs_state = rhs_state
                                    .wrapping_mul(0xd134_2543_de82_ef95_a409_3822_299f_31d0)
                                    .wrapping_add(0x94d0_49bb_1331_11eb_8538_ec5a_2e1b_2139);
                                rhs_state as $ty
                            });

                            let actual = Simd::<$ty, LANES>::from_array(lhs)
                                .mul_high(Simd::from_array(rhs))
                                .to_array();
                            let expected: [$ty; LANES] = core::array::from_fn(|lane| {
                                (((lhs[lane] as u128) * (rhs[lane] as u128)) >> <$ty>::BITS)
                                    as $ty
                            });
                            assert_eq!(actual, expected, "LANES={LANES}");
                        }
                    }
                }
            }
        };
    }

    macro_rules! signed_stress {
        ($module:ident, $ty:ty) => {
            mod $module {
                use super::*;

                test_helpers::test_lanes! {
                    fn randomized_chunk_tails_match_i128<const LANES: usize>() {
                        let mut lhs_state = 0x243f_6a88_85a3_08d3_u128;
                        let mut rhs_state = 0x1319_8a2e_0370_7344_u128;

                        for _ in 0..64 {
                            let lhs: [$ty; LANES] = core::array::from_fn(|_| {
                                lhs_state = lhs_state
                                    .wrapping_mul(0x9e37_79b9_7f4a_7c15_6a09_e667_f3bc_c909)
                                    .wrapping_add(0xda3e_39cb_94b9_5bdb_9e37_79b9_7f4a_7c15);
                                lhs_state as $ty
                            });
                            let rhs: [$ty; LANES] = core::array::from_fn(|_| {
                                rhs_state = rhs_state
                                    .wrapping_mul(0xd134_2543_de82_ef95_a409_3822_299f_31d0)
                                    .wrapping_add(0x94d0_49bb_1331_11eb_8538_ec5a_2e1b_2139);
                                rhs_state as $ty
                            });

                            let actual = Simd::<$ty, LANES>::from_array(lhs)
                                .mul_high(Simd::from_array(rhs))
                                .to_array();
                            let expected: [$ty; LANES] = core::array::from_fn(|lane| {
                                (((lhs[lane] as i128) * (rhs[lane] as i128)) >> <$ty>::BITS)
                                    as $ty
                            });
                            assert_eq!(actual, expected, "LANES={LANES}");
                        }
                    }
                }
            }
        };
    }

    unsigned_stress!(u64_cases, u64);
    signed_stress!(i64_cases, i64);
    unsigned_stress!(usize_cases, usize);
    signed_stress!(isize_cases, isize);
}

// Randomized full-width references cover the ordinary widening path for all
// narrow integer widths, including large and irregular SIMD lane counts.
macro_rules! randomized_signed_mul_high_tests {
    ($module:ident, $ty:ty, $wide:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn randomized_mul_high_matches_widened_product<const LANES: usize>() {
                    let mut lhs_state = 0x9e37_79b9_7f4a_7c15_u64;
                    let mut rhs_state = 0xd1b5_4a32_d192_ed03_u64;
                    for _ in 0..256 {
                        let lhs: [$ty; LANES] = core::array::from_fn(|_| {
                            lhs_state = lhs_state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1_442_695_040_888_963_407);
                            lhs_state as $ty
                        });
                        let rhs: [$ty; LANES] = core::array::from_fn(|_| {
                            rhs_state = rhs_state
                                .wrapping_mul(2_862_933_555_777_941_757)
                                .wrapping_add(3_037_000_493);
                            rhs_state as $ty
                        });
                        let actual = Simd::<$ty, LANES>::from_array(lhs)
                            .mul_high(Simd::from_array(rhs))
                            .to_array();
                        let expected: [$ty; LANES] = core::array::from_fn(|lane| {
                            (((lhs[lane] as $wide) * (rhs[lane] as $wide))
                                >> <$ty>::BITS) as $ty
                        });
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    };
}

macro_rules! randomized_unsigned_mul_high_tests {
    ($module:ident, $ty:ty, $wide:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn randomized_mul_high_matches_widened_product<const LANES: usize>() {
                    let mut lhs_state = 0x9e37_79b9_7f4a_7c15_u64;
                    let mut rhs_state = 0xd1b5_4a32_d192_ed03_u64;
                    for _ in 0..256 {
                        let lhs: [$ty; LANES] = core::array::from_fn(|_| {
                            lhs_state = lhs_state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1_442_695_040_888_963_407);
                            lhs_state as $ty
                        });
                        let rhs: [$ty; LANES] = core::array::from_fn(|_| {
                            rhs_state = rhs_state
                                .wrapping_mul(2_862_933_555_777_941_757)
                                .wrapping_add(3_037_000_493);
                            rhs_state as $ty
                        });
                        let actual = Simd::<$ty, LANES>::from_array(lhs)
                            .mul_high(Simd::from_array(rhs))
                            .to_array();
                        let expected: [$ty; LANES] = core::array::from_fn(|lane| {
                            (((lhs[lane] as $wide) * (rhs[lane] as $wide))
                                >> <$ty>::BITS) as $ty
                        });
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    };
}

randomized_signed_mul_high_tests!(i8_randomized_all_lanes, i8, i16);
randomized_signed_mul_high_tests!(i16_randomized_all_lanes, i16, i32);
randomized_signed_mul_high_tests!(i32_randomized_all_lanes, i32, i64);
randomized_unsigned_mul_high_tests!(u8_randomized_all_lanes, u8, u16);
randomized_unsigned_mul_high_tests!(u16_randomized_all_lanes, u16, u32);
randomized_unsigned_mul_high_tests!(u32_randomized_all_lanes, u32, u64);

// Keep the exact #440 composition under test as well: the high-half product
// is consumed by a subsequent lane-wise shift, which is the optimization
// pattern reported to lose its efficient lowering.
mod mul_high_then_shift_randomized {
    use super::*;

    test_helpers::test_lanes! {
        fn signed_i16_mul_high_then_shift_matches_wide_reference<const LANES: usize>() {
            let mut lhs_state = 0x9e37_79b9_7f4a_7c15_u64;
            let mut rhs_state = 0xd1b5_4a32_d192_ed03_u64;
            for _ in 0..512 {
                let lhs: [i16; LANES] = core::array::from_fn(|_| {
                    lhs_state = lhs_state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    lhs_state as i16
                });
                let rhs: [i16; LANES] = core::array::from_fn(|_| {
                    rhs_state = rhs_state
                        .wrapping_mul(2_862_933_555_777_941_757)
                        .wrapping_add(3_037_000_493);
                    rhs_state as i16
                });
                let actual = (Simd::<i16, LANES>::from_array(lhs)
                    .mul_high(Simd::from_array(rhs))
                    >> Simd::splat(1))
                .to_array();
                let expected: [i16; LANES] = core::array::from_fn(|lane| {
                    ((lhs[lane] as i32 * rhs[lane] as i32) >> 17) as i16
                });
                assert_eq!(actual, expected);
            }
        }

        fn unsigned_u16_mul_high_then_shift_matches_wide_reference<const LANES: usize>() {
            let mut lhs_state = 0x9e37_79b9_7f4a_7c15_u64;
            let mut rhs_state = 0xd1b5_4a32_d192_ed03_u64;
            for _ in 0..512 {
                let lhs: [u16; LANES] = core::array::from_fn(|_| {
                    lhs_state = lhs_state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    lhs_state as u16
                });
                let rhs: [u16; LANES] = core::array::from_fn(|_| {
                    rhs_state = rhs_state
                        .wrapping_mul(2_862_933_555_777_941_757)
                        .wrapping_add(3_037_000_493);
                    rhs_state as u16
                });
                let actual = (Simd::<u16, LANES>::from_array(lhs)
                    .mul_high(Simd::from_array(rhs))
                    >> Simd::splat(1))
                .to_array();
                let expected: [u16; LANES] = core::array::from_fn(|lane| {
                    ((lhs[lane] as u32 * rhs[lane] as u32) >> 17) as u16
                });
                assert_eq!(actual, expected);
            }
        }
    }
}
