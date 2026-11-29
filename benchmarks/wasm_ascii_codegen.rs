#![feature(portable_simd)]

use core_simd::simd::{Simd, cmp::SimdPartialEq};

/// Reproduces the 32-byte ASCII classification from upstream issue #320.
#[inline(never)]
#[unsafe(no_mangle)]
pub fn all_ascii_simd_std(input: &[u8; 32]) -> bool {
    let high_bits = Simd::<u8, 32>::splat(0x80);
    let zero = Simd::<u8, 32>::splat(0);
    (Simd::from_array(*input) & high_bits).simd_eq(zero).all()
}

/// Native WebAssembly reference using two 128-bit loads and bitmask extraction.
#[cfg(target_arch = "wasm32")]
#[inline(never)]
#[unsafe(no_mangle)]
pub fn all_ascii_native_wasm(input: &[u8; 32]) -> bool {
    use core::arch::wasm32::{u8x16_bitmask, v128_load, v128_or};

    // SAFETY: both loads stay within the 32-byte input array; WebAssembly
    // v128 loads permit unaligned addresses.
    unsafe {
        let lower = v128_load(input.as_ptr().cast());
        let upper = v128_load(input.as_ptr().add(16).cast());
        u8x16_bitmask(v128_or(lower, upper)) == 0
    }
}
