#![feature(portable_simd)]
#![feature(f16)]
#![expect(internal_features)]
#![feature(cfg_target_has_reliable_f16_f128)]
#![allow(unused_features)]

// FIXME: f16 SIMD operations can hang on wasm simd; keep this suite gated
// consistently with the existing f16 operation tests.
#[cfg(all(
    target_has_reliable_f16_math,
    not(all(target_arch = "wasm32", target_feature = "simd128"))
))]
mod tests {
    use core_simd::simd::{Simd, num::SimdFloat};

    #[test]
    fn simd_min_matches_scalar_nan_handling_for_f16() {
        let left_vector = Simd::from_array([
            f16::from_bits(0x7e11),
            -5.0_f16,
            3.0,
            f16::INFINITY,
            f16::NEG_INFINITY,
            0.5,
            -2.0,
            8.0,
        ]);
        let right_vector = Simd::from_array([1.0_f16, f16::NAN, 4.0, 7.0, -7.0, -0.5, 2.0, 9.0]);
        let left = left_vector.to_array();
        let right = right_vector.to_array();
        let expected = core::array::from_fn(|i| left[i].min(right[i]).to_bits());

        assert_eq!(
            left_vector.simd_min(right_vector).to_bits().to_array(),
            expected
        );
    }

    #[test]
    fn simd_max_matches_scalar_nan_handling_for_f16() {
        let left_vector = Simd::from_array([
            f16::from_bits(0x7e11),
            -5.0_f16,
            3.0,
            f16::INFINITY,
            f16::NEG_INFINITY,
            0.5,
            -2.0,
            8.0,
        ]);
        let right_vector = Simd::from_array([1.0_f16, f16::NAN, 4.0, 7.0, -7.0, -0.5, 2.0, 9.0]);
        let left = left_vector.to_array();
        let right = right_vector.to_array();
        let expected = core::array::from_fn(|i| left[i].max(right[i]).to_bits());

        assert_eq!(
            left_vector.simd_max(right_vector).to_bits().to_array(),
            expected
        );
    }

    #[test]
    fn simd_clamp_matches_scalar_behavior_for_f16() {
        let values_vector = Simd::from_array([
            f16::from_bits(0x7e11),
            f16::NEG_INFINITY,
            -3.0_f16,
            -1.0,
            0.0,
            1.0,
            3.0,
            f16::INFINITY,
        ]);
        let min = [-2.0_f16, -2.0, -2.0, -1.0, -1.0, 0.0, 2.0, 2.0];
        let max = [2.0_f16, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 2.0];
        let values = values_vector.to_array();
        let expected = core::array::from_fn(|i| values[i].clamp(min[i], max[i]).to_bits());

        assert_eq!(
            values_vector
                .simd_clamp(Simd::from_array(min), Simd::from_array(max))
                .to_bits()
                .to_array(),
            expected
        );
    }

    #[test]
    fn simd_min_and_max_allow_either_signed_zero_for_f16() {
        let left = Simd::from_array([-0.0_f16, 0.0, -0.0, 0.0]);
        let right = Simd::from_array([0.0_f16, -0.0, -0.0, 0.0]);
        for result in [
            left.simd_min(right).to_bits().to_array(),
            left.simd_max(right).to_bits().to_array(),
        ] {
            assert!(result.into_iter().all(|bits| bits & 0x7fff == 0));
        }
    }

    #[test]
    fn simd_min_and_max_keep_both_nan_lanes_nan_for_f16() {
        let left = Simd::from_array([f16::from_bits(0x7e11); 4]);
        let right = Simd::from_array([f16::from_bits(0xfe22); 4]);
        assert!(left.simd_min(right).to_array().into_iter().all(f16::is_nan));
        assert!(left.simd_max(right).to_array().into_iter().all(f16::is_nan));
    }
    test_helpers::test_lanes! {
        fn f16_min_max_and_clamp_cover_supported_lane_counts<const LANES: usize>() {
            let left_array: [f16; LANES] = core::array::from_fn(|lane| match lane % 8 {
                0 => f16::from_bits(0x7e11),
                1 => -0.0,
                2 => f16::NEG_INFINITY,
                3 => -3.0,
                4 => 0.5,
                5 => 3.0,
                6 => f16::INFINITY,
                _ => f16::from_bits(0xfe22),
            });
            let right_array: [f16; LANES] = core::array::from_fn(|lane| match lane % 8 {
                0 => 1.0,
                1 => 0.0,
                2 => -1.0,
                3 => f16::NAN,
                4 => -0.5,
                5 => 2.0,
                6 => f16::NEG_INFINITY,
                _ => f16::from_bits(0x7e33),
            });
            let left = Simd::from_array(left_array);
            let right = Simd::from_array(right_array);
            let actual_min = left.simd_min(right).to_bits().to_array();
            let actual_max = left.simd_max(right).to_bits().to_array();
            // The public contract permits either signed zero when the
            // operands compare equal. It also does not promise a particular
            // NaN payload when both operands are NaN.
            for lane in 0..LANES {
                let lhs = left_array[lane];
                let rhs = right_array[lane];
                if lhs.is_nan() && rhs.is_nan() {
                    assert!(f16::from_bits(actual_min[lane]).is_nan(), "f16 min NaN, lanes={LANES}, lane={lane}");
                    assert!(f16::from_bits(actual_max[lane]).is_nan(), "f16 max NaN, lanes={LANES}, lane={lane}");
                } else {
                    let expected_min = if lhs.is_nan() { rhs.to_bits() } else if rhs.is_nan() { lhs.to_bits() } else { lhs.min(rhs).to_bits() };
                    let expected_max = if lhs.is_nan() { rhs.to_bits() } else if rhs.is_nan() { lhs.to_bits() } else { lhs.max(rhs).to_bits() };
                    if lhs == 0.0 && rhs == 0.0 {
                        assert_eq!(actual_min[lane] & 0x7fff, 0, "f16 min signed zero, lanes={LANES}, lane={lane}");
                        assert_eq!(actual_max[lane] & 0x7fff, 0, "f16 max signed zero, lanes={LANES}, lane={lane}");
                    } else {
                        assert_eq!(actual_min[lane], expected_min, "f16 min, lanes={LANES}, lane={lane}");
                        assert_eq!(actual_max[lane], expected_max, "f16 max, lanes={LANES}, lane={lane}");
                    }
                }
            }

            let values: [f16; LANES] = core::array::from_fn(|lane| left_array[lane]);
            let lower: [f16; LANES] =
                core::array::from_fn(|lane| if lane % 2 == 0 { -2.0 } else { -1.0 });
            let upper: [f16; LANES] =
                core::array::from_fn(|lane| if lane % 2 == 0 { 2.0 } else { 1.0 });
            let actual = Simd::from_array(values)
                .simd_clamp(Simd::from_array(lower), Simd::from_array(upper))
                .to_bits()
                .to_array();
            let expected = core::array::from_fn(|lane| {
                values[lane].clamp(lower[lane], upper[lane]).to_bits()
            });
            assert_eq!(actual, expected, "f16 clamp, lanes={LANES}");
        }
    }
}
