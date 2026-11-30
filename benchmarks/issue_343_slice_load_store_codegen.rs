#![feature(portable_simd)]

//! Issue #343: compare scalar indexing with exact-width portable-SIMD
//! slice conversion. The matrix deliberately includes odd and power-of-two
//! lane counts, several integer widths, dynamic slice lengths, and independent
//! source/destination offsets. CI compiles this probe for x86-64, AArch64,
//! and WASM SIMD128 and executes its semantic/canary checks on the host.

use core::mem::size_of;
use core_simd::simd::Simd;

macro_rules! slice_probe {
    (
        $scalar:ty, $lanes:literal, $tag:ident,
        $scalar_load:ident, $simd_load:ident,
        $scalar_store:ident, $simd_store:ident,
        $scalar_load_slice:ident, $simd_load_slice:ident,
        $scalar_store_slice:ident, $simd_store_slice:ident,
        $check:ident, $sentinel:expr
    ) => {
        #[inline(never)]
        #[unsafe(no_mangle)]
        pub fn $scalar_load(input: &[$scalar; $lanes]) -> [$scalar; $lanes] {
            core::array::from_fn(|i| input[i])
        }

        #[inline(never)]
        #[unsafe(no_mangle)]
        pub fn $simd_load(input: &[$scalar; $lanes]) -> Simd<$scalar, $lanes> {
            Simd::from_slice(input)
        }

        #[inline(never)]
        #[unsafe(no_mangle)]
        pub fn $scalar_store(input: [$scalar; $lanes], output: &mut [$scalar; $lanes]) {
            for i in 0..$lanes {
                output[i] = input[i];
            }
        }

        #[inline(never)]
        #[unsafe(no_mangle)]
        pub fn $simd_store(input: Simd<$scalar, $lanes>, output: &mut [$scalar; $lanes]) {
            input.copy_to_slice(output);
        }

        #[inline(never)]
        #[unsafe(no_mangle)]
        pub fn $scalar_load_slice(input: &[$scalar]) -> [$scalar; $lanes] {
            core::array::from_fn(|i| input[i])
        }

        #[inline(never)]
        #[unsafe(no_mangle)]
        pub fn $simd_load_slice(input: &[$scalar]) -> Simd<$scalar, $lanes> {
            Simd::from_slice(input)
        }

        #[inline(never)]
        #[unsafe(no_mangle)]
        pub fn $scalar_store_slice(input: [$scalar; $lanes], output: &mut [$scalar]) {
            for i in 0..$lanes {
                output[i] = input[i];
            }
        }

        #[inline(never)]
        #[unsafe(no_mangle)]
        pub fn $simd_store_slice(input: Simd<$scalar, $lanes>, output: &mut [$scalar]) {
            input.copy_to_slice(output);
        }

        fn $check() {
            let mut source = [0 as $scalar; $lanes + 18];
            for (index, value) in source.iter_mut().enumerate() {
                *value = (index * 13 + 3) as $scalar;
            }

            // Cover every element offset that can occur within a 16-byte
            // vector boundary, and lengths from exactly N through N + 2.
            for offset in 0..(16 / size_of::<$scalar>()) {
                for length in $lanes..=$lanes + 2 {
                    let input = &source[offset..offset + length];
                    let scalar = $scalar_load_slice(input);
                    let vector = $simd_load_slice(input);
                    assert_eq!(scalar, vector.to_array(), stringify!($tag));

                    let mut scalar_output = [$sentinel; $lanes + 18];
                    let mut vector_output = [$sentinel; $lanes + 18];
                    $scalar_store_slice(scalar, &mut scalar_output[offset..offset + length]);
                    $simd_store_slice(vector, &mut vector_output[offset..offset + length]);
                    assert_eq!(scalar_output, vector_output, stringify!($tag));
                    assert!(scalar_output[..offset].iter().all(|v| *v == $sentinel));
                    assert!(
                        scalar_output[offset + $lanes..]
                            .iter()
                            .all(|v| *v == $sentinel),
                        stringify!($tag)
                    );
                }
            }

            // The fixed-array and dynamic-slice entry points must agree too.
            let fixed: &[$scalar; $lanes] = source[..$lanes].try_into().unwrap();
            let scalar = $scalar_load(fixed);
            let vector = $simd_load(fixed);
            assert_eq!(scalar, vector.to_array(), stringify!($tag));
            let mut scalar_output = [$sentinel; $lanes];
            let mut vector_output = [$sentinel; $lanes];
            $scalar_store(scalar, &mut scalar_output);
            $simd_store(vector, &mut vector_output);
            assert_eq!(scalar_output, vector_output, stringify!($tag));
        }
    };
}

slice_probe!(
    u8,
    16,
    u8x16,
    scalar_load_u8x16,
    simd_load_u8x16,
    scalar_store_u8x16,
    simd_store_u8x16,
    scalar_load_u8x16_slice,
    simd_load_u8x16_slice,
    scalar_store_u8x16_slice,
    simd_store_u8x16_slice,
    check_u8x16,
    0xa5
);
slice_probe!(
    u16,
    8,
    u16x8,
    scalar_load_u16x8,
    simd_load_u16x8,
    scalar_store_u16x8,
    simd_store_u16x8,
    scalar_load_u16x8_slice,
    simd_load_u16x8_slice,
    scalar_store_u16x8_slice,
    simd_store_u16x8_slice,
    check_u16x8,
    0xa55a
);
slice_probe!(
    u32,
    4,
    u32x4,
    scalar_load_u32x4,
    simd_load_u32x4,
    scalar_store_u32x4,
    simd_store_u32x4,
    scalar_load_u32x4_slice,
    simd_load_u32x4_slice,
    scalar_store_u32x4_slice,
    simd_store_u32x4_slice,
    check_u32x4,
    0xdead_beef
);
slice_probe!(
    u32,
    3,
    u32x3,
    scalar_load_u32x3,
    simd_load_u32x3,
    scalar_store_u32x3,
    simd_store_u32x3,
    scalar_load_u32x3_slice,
    simd_load_u32x3_slice,
    scalar_store_u32x3_slice,
    simd_store_u32x3_slice,
    check_u32x3,
    0xdead_beef
);
slice_probe!(
    u64,
    2,
    u64x2,
    scalar_load_u64x2,
    simd_load_u64x2,
    scalar_store_u64x2,
    simd_store_u64x2,
    scalar_load_u64x2_slice,
    simd_load_u64x2_slice,
    scalar_store_u64x2_slice,
    simd_store_u64x2_slice,
    check_u64x2,
    0xdead_beef_dead_beef
);
slice_probe!(
    i32,
    7,
    i32x7,
    scalar_load_i32x7,
    simd_load_i32x7,
    scalar_store_i32x7,
    simd_store_i32x7,
    scalar_load_i32x7_slice,
    simd_load_i32x7_slice,
    scalar_store_i32x7_slice,
    simd_store_i32x7_slice,
    check_i32x7,
    -0x1234_567
);

fn main() {
    check_u8x16();
    check_u16x8();
    check_u32x4();
    check_u32x3();
    check_u64x2();
    check_i32x7();
}
