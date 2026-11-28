#![feature(portable_simd)]

use core_simd::simd::{Mask, Simd};

#[test]
fn gather_ptr_reads_every_lane() {
    let values = [10_i32, 20, 30, 40];
    let base = values.as_ptr();
    let pointers = Simd::from_array([
        base.wrapping_add(3),
        base,
        base.wrapping_add(2),
        base.wrapping_add(1),
    ]);

    // SAFETY: every pointer targets an initialized element of values.
    let actual = unsafe { Simd::gather_ptr(pointers) };
    assert_eq!(actual, Simd::from_array([40, 10, 30, 20]));
}

#[test]
fn gather_ptr_supports_single_lane() {
    let values = [42_i32];
    let pointers = Simd::from_array([values.as_ptr()]);

    // SAFETY: the only pointer targets the initialized element of values.
    let actual = unsafe { Simd::gather_ptr(pointers) };
    assert_eq!(actual, Simd::from_array([42]));
}

#[test]
fn gather_ptr_preserves_float_lane_bits() {
    let values = [
        f32::from_bits(0x8000_0000),
        f32::from_bits(0x0000_0001),
        f32::INFINITY,
        f32::from_bits(0x7fc1_2345),
    ];
    let base = values.as_ptr();
    let pointers = Simd::from_array([
        base.wrapping_add(3),
        base.wrapping_add(1),
        base,
        base.wrapping_add(2),
    ]);

    // SAFETY: every pointer targets an initialized element of values.
    let actual = unsafe { Simd::gather_ptr(pointers) };
    assert_eq!(
        actual.to_array().map(f32::to_bits),
        [0x7fc1_2345, 0x0000_0001, 0x8000_0000, 0x7f80_0000]
    );
}

#[test]
fn gather_or_supports_simd_lookup_tables() {
    // A small lookup table can be indexed by every lane independently.
    // Out-of-range indices use the caller-provided fallback value.
    let table = [10_i32, 20, 30, 40];
    let indices = Simd::from_array([3_usize, 0, 3, 5]);
    let fallback = Simd::splat(-1);

    let actual = Simd::gather_or(&table, indices, fallback);

    assert_eq!(actual.to_array(), [40, 10, 40, -1]);
}

// Exercise the generic fallible-index APIs with every integer width. Each
// generated vector contains valid, negative/unrepresentable, and out-of-bounds
// values, while masked lanes deliberately carry invalid indices.
macro_rules! signed_index_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn gather_and_scatter_reject_invalid_signed_indices<const LANES: usize>() {
                    let indices: [$ty; LANES] = core::array::from_fn(|lane| match lane {
                        0 => 0,
                        1 => 1,
                        2 => 2,
                        3 => -1,
                        4 => <$ty>::MAX,
                        _ => <$ty>::MIN,
                    });
                    let enabled: [bool; LANES] =
                        core::array::from_fn(|lane| lane % 2 == 0);
                    let values: [i32; LANES] =
                        core::array::from_fn(|lane| lane as i32 + 10);
                    let table = [101_i32, 202, 303];
                    let fallback = Simd::<i32, LANES>::splat(-99);
                    let index_vector = Simd::from_array(indices);
                    let enable = Mask::from_array(enabled);

                    let gathered = Simd::<i32, LANES>::gather_select_index(
                        &table,
                        enable,
                        index_vector,
                        fallback,
                    );
                    let expected: [i32; LANES] = core::array::from_fn(|lane| {
                        if enabled[lane] {
                            indices[lane]
                                .try_into()
                                .ok()
                                .filter(|&index: &usize| index < table.len())
                                .map(|index| table[index])
                                .unwrap_or(-99)
                        } else {
                            -99
                        }
                    });
                    assert_eq!(gathered.to_array(), expected);

                    let gathered_all =
                        Simd::<i32, LANES>::gather_or_index(&table, index_vector, fallback);
                    let expected_all: [i32; LANES] = core::array::from_fn(|lane| {
                        indices[lane]
                            .try_into()
                            .ok()
                            .filter(|&index: &usize| index < table.len())
                            .map(|index| table[index])
                            .unwrap_or(-99)
                    });
                    assert_eq!(gathered_all.to_array(), expected_all);

                    let mut destination = [0_i32; 3];
                    Simd::from_array(values).scatter_select_index(
                        &mut destination,
                        enable,
                        index_vector,
                    );
                    let mut expected_destination = [0_i32; 3];
                    for lane in 0..LANES {
                        if enabled[lane] {
                            if let Some(index) = usize::try_from(indices[lane]).ok() {
                                if index < expected_destination.len() {
                                    expected_destination[index] = values[lane];
                                }
                            }
                        }
                    }
                    assert_eq!(destination, expected_destination);

                    let mut unmasked_destination = [0_i32; 3];
                    Simd::from_array(values).scatter_index(&mut unmasked_destination, index_vector);
                    let mut expected_unmasked = [0_i32; 3];
                    for lane in 0..LANES {
                        if let Some(index) = usize::try_from(indices[lane]).ok() {
                            if index < expected_unmasked.len() {
                                expected_unmasked[index] = values[lane];
                            }
                        }
                    }
                    assert_eq!(unmasked_destination, expected_unmasked);
                }
            }
        }
    };
}

macro_rules! unsigned_index_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            test_helpers::test_lanes! {
                fn gather_and_scatter_reject_invalid_unsigned_indices<const LANES: usize>() {
                    let indices: [$ty; LANES] = core::array::from_fn(|lane| match lane {
                        0 => 0,
                        1 => 1,
                        2 => 2,
                        3 => <$ty>::MAX,
                        _ => <$ty>::MAX - 1,
                    });
                    let enabled: [bool; LANES] =
                        core::array::from_fn(|lane| lane % 2 == 0);
                    let values: [i32; LANES] =
                        core::array::from_fn(|lane| lane as i32 + 10);
                    let table = [101_i32, 202, 303];
                    let fallback = Simd::<i32, LANES>::splat(-99);
                    let index_vector = Simd::from_array(indices);
                    let enable = Mask::from_array(enabled);

                    let gathered = Simd::<i32, LANES>::gather_select_index(
                        &table,
                        enable,
                        index_vector,
                        fallback,
                    );
                    let expected: [i32; LANES] = core::array::from_fn(|lane| {
                        if enabled[lane] {
                            usize::try_from(indices[lane])
                                .ok()
                                .filter(|&index| index < table.len())
                                .map(|index| table[index])
                                .unwrap_or(-99)
                        } else {
                            -99
                        }
                    });
                    assert_eq!(gathered.to_array(), expected);

                    let gathered_all =
                        Simd::<i32, LANES>::gather_or_index(&table, index_vector, fallback);
                    let expected_all: [i32; LANES] = core::array::from_fn(|lane| {
                        usize::try_from(indices[lane])
                            .ok()
                            .filter(|&index| index < table.len())
                            .map(|index| table[index])
                            .unwrap_or(-99)
                    });
                    assert_eq!(gathered_all.to_array(), expected_all);

                    let mut destination = [0_i32; 3];
                    Simd::from_array(values).scatter_select_index(
                        &mut destination,
                        enable,
                        index_vector,
                    );
                    let mut expected_destination = [0_i32; 3];
                    for lane in 0..LANES {
                        if enabled[lane] {
                            if let Some(index) = usize::try_from(indices[lane]).ok() {
                                if index < expected_destination.len() {
                                    expected_destination[index] = values[lane];
                                }
                            }
                        }
                    }
                    assert_eq!(destination, expected_destination);

                    let mut unmasked_destination = [0_i32; 3];
                    Simd::from_array(values).scatter_index(&mut unmasked_destination, index_vector);
                    let mut expected_unmasked = [0_i32; 3];
                    for lane in 0..LANES {
                        if let Some(index) = usize::try_from(indices[lane]).ok() {
                            if index < expected_unmasked.len() {
                                expected_unmasked[index] = values[lane];
                            }
                        }
                    }
                    assert_eq!(unmasked_destination, expected_unmasked);
                }
            }
        }
    };
}

signed_index_tests!(i8_indices, i8);
signed_index_tests!(i16_indices, i16);
signed_index_tests!(i32_indices, i32);
signed_index_tests!(i64_indices, i64);
signed_index_tests!(isize_indices, isize);

unsigned_index_tests!(u8_indices, u8);
unsigned_index_tests!(u16_indices, u16);
unsigned_index_tests!(u32_indices, u32);
unsigned_index_tests!(u64_indices, u64);
unsigned_index_tests!(usize_indices, usize);
