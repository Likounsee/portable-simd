#![feature(portable_simd)]

use core::mem::{align_of, size_of};
use core_simd::simd::Simd;

macro_rules! layout_probe {
    ($name:ident, $ty:ty) => {
        #[inline(never)]
        #[unsafe(no_mangle)]
        pub fn $name() -> [usize; 16] {
            [
                size_of::<$ty>(),
                align_of::<$ty>(),
                size_of::<Simd<$ty, 1>>(),
                align_of::<Simd<$ty, 1>>(),
                size_of::<Simd<$ty, 2>>(),
                align_of::<Simd<$ty, 2>>(),
                size_of::<Simd<$ty, 4>>(),
                align_of::<Simd<$ty, 4>>(),
                size_of::<Simd<$ty, 8>>(),
                align_of::<Simd<$ty, 8>>(),
                size_of::<Simd<$ty, 16>>(),
                align_of::<Simd<$ty, 16>>(),
                size_of::<Simd<$ty, 32>>(),
                align_of::<Simd<$ty, 32>>(),
                size_of::<Simd<$ty, 64>>(),
                align_of::<Simd<$ty, 64>>(),
            ]
        }
    };
}

layout_probe!(layout_u8, u8);
layout_probe!(layout_u16, u16);
layout_probe!(layout_u32, u32);
layout_probe!(layout_u64, u64);
layout_probe!(layout_usize, usize);

fn main() {
    println!("scalar size/align, then Simd<T, N> size/align for N=1,2,4,8,16,32,64");
    println!("u8:    {:?}", layout_u8());
    println!("u16:   {:?}", layout_u16());
    println!("u32:   {:?}", layout_u32());
    println!("u64:   {:?}", layout_u64());
    println!("usize: {:?}", layout_usize());
}
