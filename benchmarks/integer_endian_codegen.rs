#![feature(portable_simd)]

use core_simd::simd::{
    num::{SimdInt, SimdUint},
    Simd,
};

#[inline(never)]
#[unsafe(no_mangle)]
pub fn endian_u32x4(values: Simd<u32, 4>) -> [u32; 4] {
    values.from_be().to_array()
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn endian_i32x4(values: Simd<i32, 4>) -> [i32; 4] {
    values.to_be().to_array()
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn endian_u64x2(values: Simd<u64, 2>) -> [u64; 2] {
    values.from_le().to_array()
}

fn main() {
    let mut checksum = 0_u64;
    for value in 0..4096_u64 {
        let u32_values = Simd::from_array([
            value as u32,
            (value.wrapping_mul(3)) as u32,
            (value.wrapping_mul(7)) as u32,
            (value.wrapping_mul(11)) as u32,
        ]);
        let i32_values = u32_values.cast::<i32>();
        let u64_values = Simd::from_array([value, value.rotate_left(29)]);

        checksum = checksum.wrapping_add(
            endian_u32x4(std::hint::black_box(u32_values))
                .into_iter()
                .map(u64::from)
                .sum::<u64>(),
        );
        checksum = checksum.wrapping_add(
            endian_i32x4(std::hint::black_box(i32_values))
                .into_iter()
                .map(|lane| lane as u32 as u64)
                .sum::<u64>(),
        );
        checksum = checksum.wrapping_add(
            endian_u64x2(std::hint::black_box(u64_values))
                .into_iter()
                .sum::<u64>(),
        );
    }
    println!("{checksum}");
}
