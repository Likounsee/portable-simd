#![feature(portable_simd)]

use core_simd::simd::Simd;

/// Compare scalar indexing with the public exact-width SIMD slice conversion.
#[inline(never)]
#[unsafe(no_mangle)]
pub fn scalar_load_u32x4(input: &[u32; 4]) -> [u32; 4] {
    core::array::from_fn(|i| input[i])
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn simd_load_u32x4(input: &[u32; 4]) -> Simd<u32, 4> {
    Simd::from_slice(input)
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn scalar_store_u32x4(input: [u32; 4], output: &mut [u32; 4]) {
    for i in 0..4 {
        output[i] = input[i];
    }
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn simd_store_u32x4(input: Simd<u32, 4>, output: &mut [u32; 4]) {
    input.copy_to_slice(output);
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn scalar_load_u8x16(input: &[u8; 16]) -> [u8; 16] {
    core::array::from_fn(|i| input[i])
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn simd_load_u8x16(input: &[u8; 16]) -> Simd<u8, 16> {
    Simd::from_slice(input)
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn scalar_store_u8x16(input: [u8; 16], output: &mut [u8; 16]) {
    for i in 0..16 {
        output[i] = input[i];
    }
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn simd_store_u8x16(input: Simd<u8, 16>, output: &mut [u8; 16]) {
    input.copy_to_slice(output);
}

fn main() {
    let source32 = [1, 2, 3, 4];
    let source8 = core::array::from_fn(|i| (i * 13) as u8);
    assert_eq!(
        scalar_load_u32x4(&source32),
        simd_load_u32x4(&source32).to_array()
    );
    assert_eq!(
        scalar_load_u8x16(&source8),
        simd_load_u8x16(&source8).to_array()
    );

    let mut scalar32 = [0; 4];
    let mut vector32 = [0; 4];
    scalar_store_u32x4(source32, &mut scalar32);
    simd_store_u32x4(Simd::from_array(source32), &mut vector32);
    assert_eq!(scalar32, vector32);

    let mut scalar8 = [0; 16];
    let mut vector8 = [0; 16];
    scalar_store_u8x16(source8, &mut scalar8);
    simd_store_u8x16(Simd::from_array(source8), &mut vector8);
    assert_eq!(scalar8, vector8);
}
