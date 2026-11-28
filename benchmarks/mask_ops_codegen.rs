#![feature(portable_simd)]

use core_simd::simd::Mask;

#[inline(never)]
#[unsafe(no_mangle)]
pub fn mask_ops_codegen(a: u64, b: u64, c: u64) -> [i32; 8] {
    let a = Mask::<i32, 8>::from_bitmask(a);
    let b = Mask::<i32, 8>::from_bitmask(b);
    let c = Mask::<i32, 8>::from_bitmask(c);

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
    }
    println!("{checksum}");
}
