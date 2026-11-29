#![feature(portable_simd)]

use core_simd::simd::{Mask, Simd};

// Regression coverage for rust-lang/portable-simd#290. The original report
// failed during release LTO with LLVM 14 when lowering f64x8 scatter_select.
fn scatter_f64x8(
    target_slice: &mut [f64],
    values: Simd<f64, 8>,
    mask: Mask<isize, 8>,
    indices: Simd<usize, 8>,
) {
    values.scatter_select(target_slice, mask, indices);
}

fn assert_scatter_case(
    mask: [bool; 8],
    indices: [usize; 8],
    input: [f64; 8],
    offset: usize,
) {
    let mut storage = vec![-1234.5_f64; 132];
    let target = &mut storage[offset..offset + 129];
    let mask = Mask::<isize, 8>::from_array(mask);
    scatter_f64x8(
        target,
        Simd::from_array(input),
        mask,
        Simd::from_array(indices),
    );

    for lane in 0..8 {
        let index = offset + indices[lane];
        if mask.to_array()[lane] {
            assert_eq!(
                storage[index], input[lane],
                "selected lane {lane} did not scatter to index {}",
                indices[lane],
            );
        }
    }

    // Every non-selected location must retain its sentinel. This also catches
    // writes through the wrong base pointer when the slice is deliberately
    // offset from the allocation's natural alignment.
    for (index, value) in storage.iter().enumerate() {
        let relative = index.checked_sub(offset);
        let selected = relative.is_some_and(|relative| {
            (0..8).any(|lane| mask.to_array()[lane] && indices[lane] == relative)
        });
        if !selected {
            assert_eq!(*value, -1234.5, "unexpected write at storage index {index}");
        }
    }
}

#[test]
fn f64x8_scatter_select_writes_all_selected_lanes() {
    // Preserve the exact all-enabled, repeated-index reproducer from the
    // upstream report. Repeated indices are intentional here: all lanes write
    // the same value, so the final result is deterministic.
    let mut values = vec![0.0_f64; 129];
    let target = Simd::<f64, 8>::splat(1.0);
    target.scatter_select(
        &mut values,
        Mask::splat(true),
        Simd::splat(1),
    );
    assert_eq!(values[1], 1.0);
    assert!(values.iter().enumerate().all(|(index, value)| {
        index == 1 || *value == 0.0
    }));
}

#[test]
fn f64x8_scatter_select_handles_sparse_masks_distinct_indices_and_unaligned_base() {
    assert_scatter_case(
        [true, false, true, false, true, false, true, false],
        [0, 3, 8, 13, 21, 34, 55, 89],
        [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
        1,
    );
    assert_scatter_case(
        [false, true, true, false, false, true, false, true],
        [128, 127, 96, 64, 32, 16, 8, 4],
        [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0],
        3,
    );
}

#[test]
fn f64x8_scatter_select_with_no_enabled_lanes_is_a_noop() {
    let mut values = vec![42.0_f64; 129];
    scatter_f64x8(
        &mut values,
        Simd::splat(7.0),
        Mask::splat(false),
        Simd::splat(1),
    );
    assert!(values.iter().all(|&value| value == 42.0));
}
