#![feature(portable_simd)]
#![cfg_attr(target_has_reliable_f16_math, feature(f16))]
#![feature(cfg_target_has_reliable_f16_f128)]
#![expect(internal_features)]

use core_simd::simd::{Simd, num::SimdFloat};

macro_rules! float_portability_tests {
    ($module:ident, $float:ty, $bits:ty, $sign_mask:expr, $exp_mask:expr, $min_normal:expr $(,)?) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn classification_and_sign_bit_operations_match_scalar<const LANES: usize>() {
                    // Exercise IEEE-754 classes without performing arithmetic on NaNs.
                    // This keeps the test meaningful on targets that canonicalize NaNs
                    // during arithmetic (notably WebAssembly).
                    let bits: [$bits; LANES] = core::array::from_fn(|lane| match lane % 20 {
                        0 => 0,
                        1 => $sign_mask,
                        2 => 1,
                        3 => $sign_mask | 1,
                        // Include the largest subnormal as well as the smallest;
                        // these values sit immediately on either side of the
                        // subnormal/normal classification boundary.
                        4 => $min_normal - 1,
                        5 => $sign_mask | ($min_normal - 1),
                        6 => $min_normal,
                        7 => $sign_mask | $min_normal,
                        8 => $exp_mask - 1,
                        9 => $sign_mask | ($min_normal - 1),
                        10 => $exp_mask,
                        11 => $sign_mask | $exp_mask,
                        // Exercise quiet/signaling NaN encodings, both signs,
                        // and low-order as well as maximal fraction payloads.
                        12 => $exp_mask | 1,
                        13 => $sign_mask | $exp_mask | 1,
                        14 => $exp_mask | ($min_normal >> 1),
                        15 => $sign_mask | $exp_mask | ($min_normal >> 1),
                        16 => $exp_mask | ($min_normal >> 1) | 1,
                        17 => $sign_mask | $exp_mask | ($min_normal >> 1) | 1,
                        18 => $exp_mask | ($min_normal - 1),
                        _ => $sign_mask | $exp_mask | ($min_normal - 1),
                    });
                    let values = Simd::<$float, LANES>::from_bits(Simd::from_array(bits));
                    let scalars = bits.map(<$float>::from_bits);

                    assert_eq!(values.is_nan().to_array(), scalars.map(|x| x.is_nan()));
                    assert_eq!(values.is_finite().to_array(), scalars.map(|x| x.is_finite()));
                    assert_eq!(values.is_infinite().to_array(), scalars.map(|x| x.is_infinite()));
                    // Derive normal/subnormal expectations from IEEE exponent and
                    // significand bits. Scalar floating-point classification can itself
                    // observe ARMv7's flush-to-zero mode, so it is not a reliable oracle
                    // for these two classes on the target this test is intended to cover.
                    let expected_normal = bits.map(|bits| {
                        let exponent = bits & $exp_mask;
                        exponent != 0 && exponent != $exp_mask
                    });
                    let expected_subnormal = bits.map(|bits| {
                        let magnitude = bits & !$sign_mask;
                        magnitude != 0 && magnitude & $exp_mask == 0
                    });
                    assert_eq!(values.is_normal().to_array(), expected_normal);
                    assert_eq!(values.is_subnormal().to_array(), expected_subnormal);
                    // to_mask treats both signed zeros as false and every nonzero
                    // bit pattern (including subnormals and NaNs) as true. This is
                    // especially important on ARMv7, where SIMD comparisons may flush
                    // subnormal values to zero.
                    let expected_mask = bits.map(|bits| bits & !$sign_mask != 0);
                    assert_eq!(values.to_mask().to_array(), expected_mask);
                    assert_eq!(
                        values.is_sign_negative().to_array(),
                        bits.map(|x| x & $sign_mask != 0),
                    );
                    assert_eq!(
                        values.is_sign_positive().to_array(),
                        bits.map(|x| x & $sign_mask == 0),
                    );
                    let abs_bits = values.abs().to_bits().to_array();
                    for lane in 0..LANES {
                        let input = <$float>::from_bits(bits[lane]);
                        let output = <$float>::from_bits(abs_bits[lane]);
                        if input.is_nan() {
                            // The API does not promise preservation of signaling state or
                            // NaN payloads; it must preserve NaN-ness and clear the sign.
                            assert!(output.is_nan());
                            assert_eq!(abs_bits[lane] & $sign_mask, 0);
                        } else {
                            assert_eq!(abs_bits[lane], bits[lane] & !$sign_mask);
                        }
                    }

                    let sign_bits: [$bits; LANES] = core::array::from_fn(|lane| {
                        if lane % 2 == 0 { 0 } else { $sign_mask }
                    });
                    let signs = Simd::<$float, LANES>::from_bits(Simd::from_array(sign_bits));
                    let copied_bits = values.copysign(signs).to_bits().to_array();
                    for lane in 0..LANES {
                        let input = <$float>::from_bits(bits[lane]);
                        let output = <$float>::from_bits(copied_bits[lane]);
                        if input.is_nan() {
                            // copysign promises the requested sign, not a particular NaN payload.
                            assert!(output.is_nan());
                            assert_eq!(copied_bits[lane] & $sign_mask, sign_bits[lane]);
                        } else {
                            assert_eq!(
                                copied_bits[lane],
                                (bits[lane] & !$sign_mask) | sign_bits[lane],
                            );
                        }
                    }

                    // Sample arbitrary IEEE bit patterns as well as the hand-picked
                    // boundaries above. Derive expectations from integer fields so
                    // flush-to-zero modes and NaN canonicalization cannot corrupt the oracle.
                    let mut random_state = 0xd1b5_4a32_d192_ed03_u64;
                    for _ in 0..256 {
                        let random_bits: [$bits; LANES] = core::array::from_fn(|_| {
                            random_state = random_state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1_442_695_040_888_963_407);
                            random_state as $bits
                        });
                        let random_values =
                            Simd::<$float, LANES>::from_bits(Simd::from_array(random_bits));
                        let expected_nan = random_bits.map(|bits| {
                            let exponent = bits & $exp_mask;
                            exponent == $exp_mask && bits & ($min_normal - 1) != 0
                        });
                        let expected_infinite = random_bits.map(|bits| {
                            bits & $exp_mask == $exp_mask && bits & ($min_normal - 1) == 0
                        });
                        let expected_finite =
                            random_bits.map(|bits| bits & $exp_mask != $exp_mask);
                        let expected_normal = random_bits.map(|bits| {
                            let exponent = bits & $exp_mask;
                            exponent != 0 && exponent != $exp_mask
                        });
                        let expected_subnormal = random_bits.map(|bits| {
                            let magnitude = bits & !$sign_mask;
                            magnitude != 0 && magnitude & $exp_mask == 0
                        });
                        let expected_nonzero =
                            random_bits.map(|bits| bits & !$sign_mask != 0);
                        let expected_negative =
                            random_bits.map(|bits| bits & $sign_mask != 0);

                        assert_eq!(
                            random_values.is_nan().to_array(),
                            expected_nan,
                            "random NaN classification"
                        );
                        assert_eq!(
                            random_values.is_infinite().to_array(),
                            expected_infinite,
                            "random infinity classification"
                        );
                        assert_eq!(
                            random_values.is_finite().to_array(),
                            expected_finite,
                            "random finite classification"
                        );
                        assert_eq!(
                            random_values.is_normal().to_array(),
                            expected_normal,
                            "random normal classification"
                        );
                        assert_eq!(
                            random_values.is_subnormal().to_array(),
                            expected_subnormal,
                            "random subnormal classification"
                        );
                        assert_eq!(
                            random_values.to_mask().to_array(),
                            expected_nonzero,
                            "random nonzero mask"
                        );
                        assert_eq!(
                            random_values.is_sign_negative().to_array(),
                            expected_negative,
                            "random sign-negative classification"
                        );
                        assert_eq!(
                            random_values.is_sign_positive().to_array(),
                            expected_negative.map(|negative| !negative),
                            "random sign-positive classification"
                        );

                        let abs_bits = random_values.abs().to_bits().to_array();
                        for lane in 0..LANES {
                            if expected_nan[lane] {
                                assert!(<$float>::from_bits(abs_bits[lane]).is_nan());
                                assert_eq!(abs_bits[lane] & $sign_mask, 0);
                            } else {
                                assert_eq!(abs_bits[lane], random_bits[lane] & !$sign_mask);
                            }
                        }

                        let sign_bits: [$bits; LANES] = core::array::from_fn(|lane| {
                            if lane % 2 == 0 { 0 } else { $sign_mask }
                        });
                        let signs =
                            Simd::<$float, LANES>::from_bits(Simd::from_array(sign_bits));
                        let copied_bits = random_values.copysign(signs).to_bits().to_array();
                        for lane in 0..LANES {
                            if expected_nan[lane] {
                                assert!(<$float>::from_bits(copied_bits[lane]).is_nan());
                            } else {
                                assert_eq!(
                                    copied_bits[lane],
                                    (random_bits[lane] & !$sign_mask) | sign_bits[lane]
                                );
                            }
                            assert_eq!(copied_bits[lane] & $sign_mask, sign_bits[lane]);
                        }
                    }

                    // Test every NaN encoding independently so even one-lane
                    // vectors exercise signaling/quiet NaNs, both signs, and
                    // payload variations (rather than relying on lane count).
                    let nan_patterns: [$bits; 8] = [
                        $exp_mask | 1,
                        $sign_mask | $exp_mask | 1,
                        $exp_mask | ($min_normal >> 1),
                        $sign_mask | $exp_mask | ($min_normal >> 1),
                        $exp_mask | ($min_normal >> 1) | 1,
                        $sign_mask | $exp_mask | ($min_normal >> 1) | 1,
                        $exp_mask | ($min_normal - 1),
                        $sign_mask | $exp_mask | ($min_normal - 1),
                    ];
                    for nan_bits in nan_patterns {
                        let nan = Simd::<$float, LANES>::splat(<$float>::from_bits(nan_bits));
                        assert_eq!(nan.is_nan().to_array(), [true; LANES]);
                        assert_eq!(nan.to_mask().to_array(), [true; LANES]);
                        let abs_bits = nan.abs().to_bits().to_array();
                        assert!(abs_bits.iter().all(|bits| {
                            <$float>::from_bits(*bits).is_nan() && bits & $sign_mask == 0
                        }));

                        let expected_signs = core::array::from_fn(|lane| {
                            if lane % 2 == 0 { 0 } else { $sign_mask }
                        });
                        let sign_vector =
                            Simd::<$float, LANES>::from_bits(Simd::from_array(expected_signs));
                        let copied_bits = nan.copysign(sign_vector).to_bits().to_array();
                        for lane in 0..LANES {
                            assert!(<$float>::from_bits(copied_bits[lane]).is_nan());
                            assert_eq!(copied_bits[lane] & $sign_mask, expected_signs[lane]);
                        }
                    }
                }
            }
        }
    };
}

float_portability_tests!(f32_cases, f32, u32, 0x8000_0000, 0x7f80_0000, 0x0080_0000);
#[cfg(target_has_reliable_f16_math)]
float_portability_tests!(f16_cases, f16, u16, 0x8000, 0x7c00, 0x0400);

float_portability_tests!(
    f64_cases,
    f64,
    u64,
    0x8000_0000_0000_0000,
    0x7ff0_0000_0000_0000,
    0x0010_0000_0000_0000,
);

// f16 has only 65,536 bit patterns, so portability-sensitive classification
// and sign operations can be checked exhaustively instead of sampling edge
// cases. Run the same sweep for every supported SIMD lane count.
#[cfg(target_has_reliable_f16_math)]
mod exhaustive_f16_patterns {
    use super::*;

    test_helpers::test_lanes! {
        fn every_f16_encoding_matches_ieee_bit_semantics<const LANES: usize>() {
            let mut base = 0_u32;
            while base <= u16::MAX as u32 {
                let bits: [u16; LANES] = core::array::from_fn(|lane| {
                    let value = base + lane as u32;
                    if value <= u16::MAX as u32 {
                        value as u16
                    } else {
                        0
                    }
                });
                let values = Simd::<f16, LANES>::from_bits(Simd::from_array(bits));

                let expected_nan = bits.map(|value| {
                    value & 0x7c00 == 0x7c00 && value & 0x03ff != 0
                });
                let expected_infinite = bits.map(|value| value & 0x7fff == 0x7c00);
                let expected_finite = bits.map(|value| value & 0x7c00 != 0x7c00);
                let expected_normal = bits.map(|value| {
                    let exponent = value & 0x7c00;
                    exponent != 0 && exponent != 0x7c00
                });
                let expected_subnormal =
                    bits.map(|value| value & 0x7fff != 0 && value & 0x7c00 == 0);
                let expected_nonzero = bits.map(|value| value & 0x7fff != 0);
                let expected_negative = bits.map(|value| value & 0x8000 != 0);

                assert_eq!(values.is_nan().to_array(), expected_nan);
                assert_eq!(values.is_infinite().to_array(), expected_infinite);
                assert_eq!(values.is_finite().to_array(), expected_finite);
                assert_eq!(values.is_normal().to_array(), expected_normal);
                assert_eq!(values.is_subnormal().to_array(), expected_subnormal);
                assert_eq!(values.to_mask().to_array(), expected_nonzero);
                assert_eq!(values.is_sign_negative().to_array(), expected_negative);
                assert_eq!(
                    values.is_sign_positive().to_array(),
                    expected_negative.map(|negative| !negative),
                );

                let abs_bits = values.abs().to_bits().to_array();
                for lane in 0..LANES {
                    if expected_nan[lane] {
                        assert!(f16::from_bits(abs_bits[lane]).is_nan());
                        assert_eq!(abs_bits[lane] & 0x8000, 0);
                    } else {
                        assert_eq!(abs_bits[lane], bits[lane] & 0x7fff);
                    }
                }

                let sign_bits: [u16; LANES] =
                    core::array::from_fn(|lane| if lane % 2 == 0 { 0 } else { 0x8000 });
                let signs = Simd::<f16, LANES>::from_bits(Simd::from_array(sign_bits));
                let copied_bits = values.copysign(signs).to_bits().to_array();
                for lane in 0..LANES {
                    if expected_nan[lane] {
                        assert!(f16::from_bits(copied_bits[lane]).is_nan());
                    } else {
                        assert_eq!(
                            copied_bits[lane],
                            (bits[lane] & 0x7fff) | sign_bits[lane],
                        );
                    }
                    assert_eq!(copied_bits[lane] & 0x8000, sign_bits[lane]);
                }

                base += LANES as u32;
            }
        }
    }
}

// The i586 baseline has no SSE2 and exercises the x87 scalar floating-point
// path. Keep these probes target-gated so they do not impose x87 assumptions
// on x86-64 or on 32-bit targets that use SSE2.
#[cfg(all(target_arch = "x86", not(target_feature = "sse2")))]
mod x87_scalar_regressions {
    use core::hint::black_box;

    #[inline(never)]
    fn round_through_binary32(value: f32) -> f32 {
        // black_box(f32) alone is not a storage boundary on x87: the value
        // may remain in an 80-bit register. Materialize its IEEE-754 bits as
        // an integer first, then reconstruct the f32 value.
        f32::from_bits(black_box(value.to_bits()))
    }

    #[inline(never)]
    fn multiply_then_subtract(lhs: f32, rhs: f32) -> f32 {
        round_through_binary32(lhs * rhs) - 1.0
    }

    #[inline(never)]
    fn add_one(value: f32) -> f32 {
        value + 1.0
    }

    #[test]
    fn scalar_f32_intermediate_is_rounded_to_binary32() {
        // The exact product lies just below the halfway point between 1.0 and
        // the next f32. A correctly rounded f32 intermediate is therefore 1.0,
        // and subtracting 1.0 must produce +0.0. Convert the intermediate
        // to integer bits before black_box so x87 must materialize binary32;
        // passing an f32 directly through black_box can retain 80-bit precision.
        let lhs = black_box(f32::from_bits(0x3f80_0001));
        let rhs = black_box(f32::from_bits(0x3f7f_ffff));
        let rounded_product = round_through_binary32(lhs * rhs);
        assert_eq!(rounded_product.to_bits(), 1.0_f32.to_bits());
        let expected = rounded_product - 1.0;
        assert_eq!(expected.to_bits(), 0.0_f32.to_bits());

        let actual = black_box(multiply_then_subtract(lhs, rhs));
        assert_eq!(actual.to_bits(), expected.to_bits());
    }

    #[test]
    fn scalar_x87_arithmetic_keeps_quiet_and_signaling_nans_nan() {
        for bits in [0x7f80_0001_u32, 0xff80_0001, 0x7fc0_0001, 0xffc0_0001] {
            let input = black_box(f32::from_bits(bits));
            let output = black_box(add_one(input));
            assert!(
                output.is_nan(),
                "input={bits:#010x}, output={:#010x}",
                output.to_bits()
            );
        }
    }
}
