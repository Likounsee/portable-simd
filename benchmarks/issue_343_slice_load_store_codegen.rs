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

/// Dynamic-slice variants keep the length checks visible to the optimizer and
/// allow callers to pass naturally unaligned subslices.
#[inline(never)]
#[unsafe(no_mangle)]
pub fn scalar_load_u32x4_slice(input: &[u32]) -> [u32; 4] {
    core::array::from_fn(|i| input[i])
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn simd_load_u32x4_slice(input: &[u32]) -> Simd<u32, 4> {
    Simd::from_slice(&input[..4])
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn scalar_store_u32x4_slice(input: [u32; 4], output: &mut [u32]) {
    for i in 0..4 {
        output[i] = input[i];
    }
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn simd_store_u32x4_slice(input: Simd<u32, 4>, output: &mut [u32]) {
    input.copy_to_slice(&mut output[..4]);
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn scalar_load_u8x16_slice(input: &[u8]) -> [u8; 16] {
    core::array::from_fn(|i| input[i])
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn simd_load_u8x16_slice(input: &[u8]) -> Simd<u8, 16> {
    Simd::from_slice(&input[..16])
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn scalar_store_u8x16_slice(input: [u8; 16], output: &mut [u8]) {
    for i in 0..16 {
        output[i] = input[i];
    }
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn simd_store_u8x16_slice(input: Simd<u8, 16>, output: &mut [u8]) {
    input.copy_to_slice(&mut output[..16]);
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

    // Sweep all four u32 offsets within a 16-byte vector register. Source and
    // destination are offset independently so store alignment is genuinely tested.
    for offset in 0..4 {
        let mut source = [0_u32; 8];
        source[offset..offset + 4].copy_from_slice(&source32);
        let input = &source[offset..offset + 4];
        let scalar = scalar_load_u32x4_slice(input);
        let vector = simd_load_u32x4_slice(input);
        assert_eq!(scalar, vector.to_array());

        let mut scalar_output = [0xdead_beef_u32; 8];
        let mut vector_output = [0xdead_beef_u32; 8];
        scalar_store_u32x4_slice(scalar, &mut scalar_output[offset..offset + 4]);
        simd_store_u32x4_slice(vector, &mut vector_output[offset..offset + 4]);
        assert_eq!(scalar_output, vector_output);
        assert!(
            scalar_output[..offset]
                .iter()
                .all(|value| *value == 0xdead_beef)
        );
        assert!(
            scalar_output[offset + 4..]
                .iter()
                .all(|value| *value == 0xdead_beef)
        );
    }

    // Exercise every byte offset modulo a 16-byte vector register.
    for offset in 0..16 {
        let mut source = [0_u8; 32];
        source[offset..offset + 16].copy_from_slice(&source8);
        let input = &source[offset..offset + 16];
        let scalar = scalar_load_u8x16_slice(input);
        let vector = simd_load_u8x16_slice(input);
        assert_eq!(scalar, vector.to_array());

        let mut scalar_output = [0xa5_u8; 32];
        let mut vector_output = [0xa5_u8; 32];
        scalar_store_u8x16_slice(scalar, &mut scalar_output[offset..offset + 16]);
        simd_store_u8x16_slice(vector, &mut vector_output[offset..offset + 16]);
        assert_eq!(scalar_output, vector_output);
        assert!(scalar_output[..offset].iter().all(|value| *value == 0xa5));
        assert!(
            scalar_output[offset + 16..]
                .iter()
                .all(|value| *value == 0xa5)
        );
    }
}
