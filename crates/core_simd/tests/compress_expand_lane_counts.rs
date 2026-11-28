#![feature(portable_simd)]

use core_simd::simd::{Mask, Select, Simd};

test_helpers::test_lanes! {
    fn compress_expand_round_trip_for_supported_lane_counts<const LANES: usize>() {
        let values_array: [i32; LANES] =
            core::array::from_fn(|lane| lane as i32 * 17 - 31);
        let fallback_array: [i32; LANES] =
            core::array::from_fn(|lane| -1000 - lane as i32);
        let values = Simd::from_array(values_array);
        let fallback = Simd::from_array(fallback_array);

        // Exercise sparse, dense, alternating, edge, and irregular masks for every
        // representative lane count, including odd and non-power-of-two vectors.
        for pattern in 0..6 {
            let selected: [bool; LANES] = core::array::from_fn(|lane| match pattern {
                0 => false,
                1 => true,
                2 => lane % 2 == 0,
                3 => lane % 2 == 1,
                4 => lane == 0 || lane + 1 == LANES,
                _ => lane % 3 == 1,
            });
            let mask = Mask::from_array(selected);
            let selected_count = selected.iter().filter(|&&value| value).count();

            let mut expected_compressed = fallback_array;
            let mut packed_count = 0;
            for lane in 0..LANES {
                if selected[lane] {
                    expected_compressed[packed_count] = values_array[lane];
                    packed_count += 1;
                }
            }

            let compressed = values.compress(mask, fallback);
            assert_eq!(
                compressed.to_array(),
                expected_compressed,
                "register compress: lanes={LANES}, pattern={pattern}"
            );
            assert_eq!(
                compressed.expand(mask, fallback),
                mask.select(values, fallback),
                "register expand round trip: lanes={LANES}, pattern={pattern}"
            );

            for capacity in 0..=LANES {
                let mut output = [i32::MIN; LANES];
                let written = values.compress_store(&mut output[..capacity], mask);
                let expected_written = selected_count.min(capacity);
                assert_eq!(
                    written, expected_written,
                    "compress count: lanes={LANES}, pattern={pattern}, capacity={capacity}"
                );

                let mut expected_output = [i32::MIN; LANES];
                let mut output_index = 0;
                for lane in 0..LANES {
                    if selected[lane] && output_index < expected_written {
                        expected_output[output_index] = values_array[lane];
                        output_index += 1;
                    }
                }
                assert_eq!(
                    output, expected_output,
                    "compress contents/bounds: lanes={LANES}, pattern={pattern}, capacity={capacity}"
                );

                let input: [i32; LANES] =
                    core::array::from_fn(|index| 10000 + index as i32);
                let (expanded, consumed) =
                    Simd::<i32, LANES>::expand_load(&input[..capacity], mask, fallback);
                assert_eq!(
                    consumed, expected_written,
                    "expand count: lanes={LANES}, pattern={pattern}, capacity={capacity}"
                );

                let mut expected_expanded = fallback_array;
                let mut input_index = 0;
                for lane in 0..LANES {
                    if selected[lane] && input_index < expected_written {
                        expected_expanded[lane] = input[input_index];
                        input_index += 1;
                    }
                }
                assert_eq!(
                    expanded.to_array(),
                    expected_expanded,
                    "expand contents/fallback: lanes={LANES}, pattern={pattern}, capacity={capacity}"
                );
            }
        }
    }
}

fn check_exhaustive_small_masks<const LANES: usize>() {
    let values: [i32; LANES] = core::array::from_fn(|lane| lane as i32 * 19 - 37);
    let fallback: [i32; LANES] = core::array::from_fn(|lane| -500 - lane as i32);
    let vector = Simd::<i32, LANES>::from_array(values);
    let fallback_vector = Simd::<i32, LANES>::from_array(fallback);

    // Every mask for 1..=8 lanes is cheap enough to enumerate. This exhausts
    // both the contiguous-prefix fast path and every sparse/irregular path.
    for bits in 0_u16..(1_u16 << LANES) {
        let selected: [bool; LANES] =
            core::array::from_fn(|lane| bits & (1_u16 << lane) != 0);
        let mask = Mask::from_array(selected);
        let selected_count = selected.iter().filter(|&&value| value).count();

        let mut packed_expected = fallback;
        let mut packed_count = 0;
        for lane in 0..LANES {
            if selected[lane] {
                packed_expected[packed_count] = values[lane];
                packed_count += 1;
            }
        }
        assert_eq!(
            vector.compress(mask, fallback_vector).to_array(),
            packed_expected,
            "compress LANES={LANES}, mask={bits:#x}"
        );

        let expanded_expected = core::array::from_fn(|lane| {
            if selected[lane] {
                let packed_lane = selected[..lane].iter().filter(|&&v| v).count();
                values[packed_lane]
            } else {
                fallback[lane]
            }
        });
        let packed = Simd::<i32, LANES>::from_array(packed_expected);
        assert_eq!(
            packed.expand(mask, fallback_vector).to_array(),
            expanded_expected,
            "expand LANES={LANES}, mask={bits:#x}"
        );

        for capacity in 0..=LANES {
            let mut output = [i32::MIN; LANES];
            let written = vector.compress_store(&mut output[..capacity], mask);
            let expected_written = selected_count.min(capacity);
            assert_eq!(
                written, expected_written,
                "compress_store count LANES={LANES}, mask={bits:#x}, capacity={capacity}"
            );
            let mut expected_output = [i32::MIN; LANES];
            let mut cursor = 0;
            for lane in 0..LANES {
                if selected[lane] && cursor < expected_written {
                    expected_output[cursor] = values[lane];
                    cursor += 1;
                }
            }
            assert_eq!(
                output, expected_output,
                "compress_store LANES={LANES}, mask={bits:#x}, capacity={capacity}"
            );

            let input: [i32; LANES] =
                core::array::from_fn(|lane| 1000 + lane as i32 * 7);
            let (expanded, consumed) =
                Simd::<i32, LANES>::expand_load(&input[..capacity], mask, fallback_vector);
            assert_eq!(
                consumed, expected_written,
                "expand_load count LANES={LANES}, mask={bits:#x}, capacity={capacity}"
            );
            let mut expected_load = fallback;
            let mut input_cursor = 0;
            for lane in 0..LANES {
                if selected[lane] && input_cursor < expected_written {
                    expected_load[lane] = input[input_cursor];
                    input_cursor += 1;
                }
            }
            assert_eq!(
                expanded.to_array(), expected_load,
                "expand_load LANES={LANES}, mask={bits:#x}, capacity={capacity}"
            );
        }
    }
}

#[test]
fn compress_expand_exhaust_every_mask_for_one_through_eight_lanes() {
    check_exhaustive_small_masks::<1>();
    check_exhaustive_small_masks::<2>();
    check_exhaustive_small_masks::<3>();
    check_exhaustive_small_masks::<4>();
    check_exhaustive_small_masks::<5>();
    check_exhaustive_small_masks::<6>();
    check_exhaustive_small_masks::<7>();
    check_exhaustive_small_masks::<8>();
}
