#![feature(portable_simd)]

use core_simd::simd::{Mask, Simd};

#[inline(never)]
#[unsafe(no_mangle)]
pub fn mask_ops_codegen(a: u64, b: u64, c: u64) -> [i32; 8] {
    let a = Mask::<i32, 8>::from_bitmask(a);
    let b = Mask::<i32, 8>::from_bitmask(b);
    let c = Mask::<i32, 8>::from_bitmask(c);

    ((a & b) | (a ^ c)).to_simd().to_array()
}

#[inline(never)]
/// # Safety
/// Every lane in `a`, `b`, and `c` must be either zero or all ones.
#[unsafe(no_mangle)]
pub unsafe fn mask_fullwidth_ops_codegen(
    a: Simd<i32, 8>,
    b: Simd<i32, 8>,
    c: Simd<i32, 8>,
) -> [i32; 8] {
    // SAFETY: the caller constructs each vector from a canonical SIMD mask.
    let a = unsafe { Mask::<i32, 8>::from_simd_unchecked(a) };
    // SAFETY: the caller constructs each vector from a canonical SIMD mask.
    let b = unsafe { Mask::<i32, 8>::from_simd_unchecked(b) };
    // SAFETY: the caller constructs each vector from a canonical SIMD mask.
    let c = unsafe { Mask::<i32, 8>::from_simd_unchecked(c) };

    ((a & b) | (a ^ c)).to_simd().to_array()
}

fn main() {
    let mut checksum = 0_i64;
    for value in 0..1024_u64 {
        let lanes = mask_ops_codegen(
            std::hint::black_box(value & 0xff),
            std::hint::black_box(value.rotate_left(17) & 0xff),
            std::hint::black_box(value.rotate_right(11) & 0xff),
        );
        checksum = checksum.wrapping_add(lanes.into_iter().map(i64::from).sum::<i64>());

        let a = Mask::<i32, 8>::from_bitmask(value & 0xff).to_simd();
        let b = Mask::<i32, 8>::from_bitmask(value.rotate_left(17) & 0xff).to_simd();
        let c = Mask::<i32, 8>::from_bitmask(value.rotate_right(11) & 0xff).to_simd();
        // SAFETY: all three vectors were created from valid `Mask` values.
        let fullwidth = unsafe { mask_fullwidth_ops_codegen(a, b, c) };
        checksum = checksum.wrapping_add(fullwidth.into_iter().map(i64::from).sum::<i64>());
    }
    println!("{checksum}");
}
