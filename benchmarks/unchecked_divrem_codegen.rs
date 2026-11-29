#![feature(portable_simd)]

// Code-generation probes for the unchecked integer division/remainder APIs.
// The caller must uphold each operation's documented safety preconditions.
use core_simd::simd::{
    Simd,
    num::{SimdInt, SimdUint},
};

macro_rules! divrem_probe {
    ($div_name:ident, $rem_name:ident, $ty:ty, $lanes:literal) => {
        #[inline(never)]
        #[unsafe(no_mangle)]
        pub unsafe fn $div_name(
            lhs: Simd<$ty, $lanes>,
            rhs: Simd<$ty, $lanes>,
        ) -> Simd<$ty, $lanes> {
            // SAFETY: this probe's caller must provide nonzero divisors and,
            // for signed types, exclude MIN / -1.
            unsafe { lhs.unchecked_div(rhs) }
        }

        #[inline(never)]
        #[unsafe(no_mangle)]
        pub unsafe fn $rem_name(
            lhs: Simd<$ty, $lanes>,
            rhs: Simd<$ty, $lanes>,
        ) -> Simd<$ty, $lanes> {
            // SAFETY: this probe's caller must provide nonzero divisors and,
            // for signed types, exclude MIN % -1.
            unsafe { lhs.unchecked_rem(rhs) }
        }
    };
}

divrem_probe!(unchecked_div_i8x16, unchecked_rem_i8x16, i8, 16);
divrem_probe!(unchecked_div_u8x16, unchecked_rem_u8x16, u8, 16);
divrem_probe!(unchecked_div_i16x8, unchecked_rem_i16x8, i16, 8);
divrem_probe!(unchecked_div_u16x8, unchecked_rem_u16x8, u16, 8);
divrem_probe!(unchecked_div_i32x4, unchecked_rem_i32x4, i32, 4);
divrem_probe!(unchecked_div_u32x4, unchecked_rem_u32x4, u32, 4);
divrem_probe!(unchecked_div_i64x2, unchecked_rem_i64x2, i64, 2);
divrem_probe!(unchecked_div_u64x2, unchecked_rem_u64x2, u64, 2);

divrem_probe!(unchecked_div_i8x32, unchecked_rem_i8x32, i8, 32);
divrem_probe!(unchecked_div_u8x32, unchecked_rem_u8x32, u8, 32);
divrem_probe!(unchecked_div_i16x16, unchecked_rem_i16x16, i16, 16);
divrem_probe!(unchecked_div_u16x16, unchecked_rem_u16x16, u16, 16);
divrem_probe!(unchecked_div_i32x8, unchecked_rem_i32x8, i32, 8);
divrem_probe!(unchecked_div_u32x8, unchecked_rem_u32x8, u32, 8);
divrem_probe!(unchecked_div_i64x4, unchecked_rem_i64x4, i64, 4);
divrem_probe!(unchecked_div_u64x4, unchecked_rem_u64x4, u64, 4);

// Odd lane counts exercise the AArch64 scalar fallback as well as the
// non-AArch64 SIMD lowering for the same logical vector shapes.
divrem_probe!(unchecked_div_i32x3, unchecked_rem_i32x3, i32, 3);
divrem_probe!(unchecked_div_u32x3, unchecked_rem_u32x3, u32, 3);
divrem_probe!(unchecked_div_i32x5, unchecked_rem_i32x5, i32, 5);
divrem_probe!(unchecked_div_u32x5, unchecked_rem_u32x5, u32, 5);
