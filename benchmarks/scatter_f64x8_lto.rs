#![feature(portable_simd)]

use core_simd::simd::{Mask, Simd};

#[inline(never)]
fn scatter_f64x8(
    target_slice: &mut [f64],
    values: Simd<f64, 8>,
    mask: Mask<isize, 8>,
    indices: Simd<usize, 8>,
) {
    values.scatter_select(target_slice, mask, indices);
}

fn main() {
    // Keep the original LLVM 14 release-LTO reproducer intact.
    let mut original = vec![0.0_f64; 129];
    scatter_f64x8(
        &mut original,
        Simd::splat(1.0),
        Mask::splat(true),
        Simd::splat(1),
    );
    assert_eq!(original[1], 1.0);
    assert!(
        original
            .iter()
            .enumerate()
            .all(|(index, value)| index == 1 || *value == 0.0)
    );

    // Also lower distinct indices, sparse masks, and a deliberately offset
    // slice base through the same non-inlined LTO boundary.
    let mut storage = vec![-1234.5_f64; 132];
    let mask_bits = [true, false, true, false, true, false, true, false];
    let indices = [0_usize, 3, 8, 13, 21, 34, 55, 89];
    let input = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0];
    scatter_f64x8(
        &mut storage[1..130],
        Simd::from_array(input),
        Mask::from_array(mask_bits),
        Simd::from_array(indices),
    );
    for lane in 0..8 {
        if mask_bits[lane] {
            assert_eq!(storage[1 + indices[lane]], input[lane]);
        }
    }
    for (index, value) in storage.iter().enumerate() {
        let selected = index >= 1
            && index < 130
            && (0..8).any(|lane| mask_bits[lane] && 1 + indices[lane] == index);
        if !selected {
            assert_eq!(*value, -1234.5);
        }
    }

    // An all-disabled mask must leave the complete destination untouched.
    let mut disabled = vec![42.0_f64; 129];
    scatter_f64x8(
        &mut disabled,
        Simd::splat(7.0),
        Mask::splat(false),
        Simd::splat(1),
    );
    assert!(disabled.iter().all(|&value| value == 42.0));
}
