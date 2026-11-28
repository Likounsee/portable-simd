#![feature(portable_simd)]

use core_simd::simd::{
    Simd,
    num::{SimdInt, SimdUint},
};

macro_rules! signed_endian_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn endian_conversions_match_scalar<const LANES: usize>() {
                    let values: [$ty; LANES] =
                        core::array::from_fn(|lane| lane as $ty);
                    let vector = Simd::<$ty, LANES>::from_array(values);

                    assert_eq!(vector.swap_bytes().to_array(), values.map(<$ty>::swap_bytes));
                    assert_eq!(vector.from_be().to_array(), values.map(<$ty>::from_be));
                    assert_eq!(vector.from_le().to_array(), values.map(<$ty>::from_le));
                    assert_eq!(vector.to_be().to_array(), values.map(<$ty>::to_be));
                    assert_eq!(vector.to_le().to_array(), values.map(<$ty>::to_le));
                }
            }
        }
    };
}

macro_rules! unsigned_endian_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn endian_conversions_match_scalar<const LANES: usize>() {
                    let values: [$ty; LANES] =
                        core::array::from_fn(|lane| lane as $ty);
                    let vector = Simd::<$ty, LANES>::from_array(values);

                    assert_eq!(vector.swap_bytes().to_array(), values.map(<$ty>::swap_bytes));
                    assert_eq!(vector.from_be().to_array(), values.map(<$ty>::from_be));
                    assert_eq!(vector.from_le().to_array(), values.map(<$ty>::from_le));
                    assert_eq!(vector.to_be().to_array(), values.map(<$ty>::to_be));
                    assert_eq!(vector.to_le().to_array(), values.map(<$ty>::to_le));
                }
            }
        }
    };
}

signed_endian_tests!(i8_cases, i8);
signed_endian_tests!(i16_cases, i16);
signed_endian_tests!(i32_cases, i32);
signed_endian_tests!(i64_cases, i64);
signed_endian_tests!(isize_cases, isize);

unsigned_endian_tests!(u8_cases, u8);
unsigned_endian_tests!(u16_cases, u16);
unsigned_endian_tests!(u32_cases, u32);
unsigned_endian_tests!(u64_cases, u64);
unsigned_endian_tests!(usize_cases, usize);
