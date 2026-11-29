#![feature(portable_simd)]

use core_simd::simd::{Simd, num::SimdFloat};

/// Scalar and portable-SIMD float-to-int conversions for codegen inspection.
/// Inputs are deliberately within the representable i32 range.
#[inline(never)]
#[unsafe(no_mangle)]
pub fn scalar_f32x4_to_i32(input: [f32; 4]) -> [i32; 4] {
    input.map(|lane| lane as i32)
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn simd_f32x4_to_i32(input: Simd<f32, 4>) -> Simd<i32, 4> {
    input.cast()
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn scalar_f64x2_to_i64(input: [f64; 2]) -> [i64; 2] {
    input.map(|lane| lane as i64)
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn simd_f64x2_to_i64(input: Simd<f64, 2>) -> Simd<i64, 2> {
    input.cast()
}

fn main() {
    let input32 = [1.75, -2.75, 42.0, -0.5];
    let input64 = [1.75, -2.75];
    assert_eq!(
        scalar_f32x4_to_i32(input32),
        simd_f32x4_to_i32(Simd::from_array(input32)).to_array()
    );
    assert_eq!(
        scalar_f64x2_to_i64(input64),
        simd_f64x2_to_i64(Simd::from_array(input64)).to_array()
    );
}
