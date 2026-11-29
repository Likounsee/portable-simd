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
                        9 => $sign_mask | ($exp_mask - 1),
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
