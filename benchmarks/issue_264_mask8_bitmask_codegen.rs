#![feature(portable_simd)]

use core_simd::simd::Mask;

/// Inspect the narrow eight-lane mask conversion independently from arithmetic.
#[inline(never)]
#[unsafe(no_mangle)]
pub fn mask8_from_bitmask(bits: u8) -> Mask<i8, 8> {
    Mask::from_bitmask(bits as u64)
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn mask8_to_bitmask(mask: Mask<i8, 8>) -> u8 {
    mask.to_bitmask() as u8
}

fn main() {
    for bits in 0..=u8::MAX {
        let mask = mask8_from_bitmask(bits);
        assert_eq!(mask8_to_bitmask(mask), bits);
    }
}
