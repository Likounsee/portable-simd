#![feature(portable_simd)]

use core_simd::simd::{
    Simd,
    num::{SimdInt, SimdUint},
};

// Keep each shape in a separate exported function so optimized assembly and
// LLVM IR expose the exact lowering selected for that vector width.
macro_rules! mul_high_probe {
    ($name:ident, $ty:ty, $lanes:literal) => {
        #[inline(never)]
        #[unsafe(no_mangle)]
        pub fn $name(lhs: Simd<$ty, $lanes>, rhs: Simd<$ty, $lanes>) -> Simd<$ty, $lanes> {
            lhs.mul_high(rhs)
        }
    };
}

mul_high_probe!(mul_high_i16x8, i16, 8);
mul_high_probe!(mul_high_i16x16, i16, 16);

// Reproduce the exact upstream #440 pattern: high-half multiply followed by
// a right shift. Keep this exported separately so codegen artifacts show
// whether the high-half instruction survives the following operation.
#[inline(never)]
#[unsafe(no_mangle)]
pub fn mul_high_i16x16_then_shift(
    lhs: Simd<i16, 16>,
    rhs: Simd<i16, 16>,
) -> Simd<i16, 16> {
    lhs.mul_high(rhs) >> Simd::splat(1)
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn mul_high_u16x16_then_shift(
    lhs: Simd<u16, 16>,
    rhs: Simd<u16, 16>,
) -> Simd<u16, 16> {
    lhs.mul_high(rhs) >> Simd::splat(1)
}
mul_high_probe!(mul_high_i16x32, i16, 32);
mul_high_probe!(mul_high_i32x4, i32, 4);
mul_high_probe!(mul_high_i32x8, i32, 8);
mul_high_probe!(mul_high_i32x16, i32, 16);
mul_high_probe!(mul_high_i64x4, i64, 4);
mul_high_probe!(mul_high_i64x8, i64, 8);
mul_high_probe!(mul_high_u16x8, u16, 8);
mul_high_probe!(mul_high_u16x16, u16, 16);
mul_high_probe!(mul_high_u16x32, u16, 32);
mul_high_probe!(mul_high_u32x4, u32, 4);
mul_high_probe!(mul_high_u32x8, u32, 8);
mul_high_probe!(mul_high_u32x16, u32, 16);
mul_high_probe!(mul_high_u64x4, u64, 4);
mul_high_probe!(mul_high_u64x8, u64, 8);

mul_high_probe!(mul_high_i8x47, i8, 47);
mul_high_probe!(mul_high_i8x56, i8, 56);
mul_high_probe!(mul_high_i8x64, i8, 64);
mul_high_probe!(mul_high_u8x47, u8, 47);
mul_high_probe!(mul_high_u8x56, u8, 56);
mul_high_probe!(mul_high_u8x64, u8, 64);
mul_high_probe!(mul_high_i32x47, i32, 47);
mul_high_probe!(mul_high_i32x56, i32, 56);
mul_high_probe!(mul_high_u32x47, u32, 47);
mul_high_probe!(mul_high_u32x56, u32, 56);

mul_high_probe!(mul_high_i16x47, i16, 47);
mul_high_probe!(mul_high_i16x56, i16, 56);
mul_high_probe!(mul_high_u16x47, u16, 47);
mul_high_probe!(mul_high_u16x56, u16, 56);
mul_high_probe!(mul_high_i16x64, i16, 64);
mul_high_probe!(mul_high_i32x32, i32, 32);
mul_high_probe!(mul_high_i32x64, i32, 64);
mul_high_probe!(mul_high_i64x16, i64, 16);
mul_high_probe!(mul_high_i64x32, i64, 32);
mul_high_probe!(mul_high_i64x47, i64, 47);
mul_high_probe!(mul_high_i64x56, i64, 56);
mul_high_probe!(mul_high_i64x64, i64, 64);
mul_high_probe!(mul_high_u16x64, u16, 64);
mul_high_probe!(mul_high_u32x32, u32, 32);
mul_high_probe!(mul_high_u32x64, u32, 64);
mul_high_probe!(mul_high_u64x16, u64, 16);
mul_high_probe!(mul_high_u64x32, u64, 32);
mul_high_probe!(mul_high_u64x47, u64, 47);
mul_high_probe!(mul_high_u64x56, u64, 56);
mul_high_probe!(mul_high_u64x64, u64, 64);

// Pointer-width aliases exercise the isize/usize implementation selection
// independently from the fixed-width i64/u64 entry points.
mul_high_probe!(mul_high_isizex16, isize, 16);
mul_high_probe!(mul_high_isizex32, isize, 32);
mul_high_probe!(mul_high_isizex64, isize, 64);
mul_high_probe!(mul_high_usizex16, usize, 16);
mul_high_probe!(mul_high_usizex32, usize, 32);
mul_high_probe!(mul_high_usizex64, usize, 64);
