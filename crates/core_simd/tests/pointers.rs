#![feature(portable_simd)]

use core_simd::simd::prelude::simd_field_ptr;
use core_simd::simd::{
    Simd,
    ptr::{self, SimdConstPtr, SimdMutPtr},
};

macro_rules! common_tests {
    { $constness:ident } => {
        test_helpers::test_lanes! {
            fn is_null<const LANES: usize>() {
                test_helpers::test_unary_mask_elementwise(
                    &Simd::<*$constness u32, LANES>::is_null,
                    &<*$constness u32>::is_null,
                    &|_| true,
                );

                let dangling = core::ptr::NonNull::<u32>::dangling().as_ptr() as *$constness u32;
                let pointers: [*$constness u32; LANES] =
                    core::array::from_fn(|lane| if lane % 2 == 0 { core::ptr::null_mut() as *$constness u32 } else { dangling });
                let actual = Simd::<*$constness u32, LANES>::from_array(pointers)
                    .is_null()
                    .to_array();
                let expected = core::array::from_fn(|lane| lane % 2 == 0);
                assert_eq!(actual, expected);
            }

            fn addr<const LANES: usize>() {
                test_helpers::test_unary_elementwise(
                    &Simd::<*$constness u32, LANES>::addr,
                    &<*$constness u32>::addr,
                    &|_| true,
                );
            }

            fn with_addr<const LANES: usize>() {
                test_helpers::test_binary_elementwise(
                    &Simd::<*$constness u32, LANES>::with_addr,
                    &<*$constness u32>::with_addr,
                    &|_, _| true,
                );

                let mut storage = [0u32; LANES];
                let base: [*$constness u32; LANES] = core::array::from_fn(|lane| {
                    storage.as_mut_ptr().wrapping_add(lane) as *$constness u32
                });
                let target_addresses: [usize; LANES] = core::array::from_fn(|lane| {
                    storage
                        .as_mut_ptr()
                        .wrapping_add(LANES - 1 - lane)
                        .addr()
                });

                let actual = Simd::<*$constness u32, LANES>::from_array(base)
                    .with_addr(Simd::from_array(target_addresses))
                    .addr()
                    .to_array();
                assert_eq!(actual, target_addresses);
            }

            fn expose_provenance<const LANES: usize>() {
                test_helpers::test_unary_elementwise(
                    &Simd::<*$constness u32, LANES>::expose_provenance,
                    &<*$constness u32>::expose_provenance,
                    &|_| true,
                );
            }

            fn wrapping_offset<const LANES: usize>() {
                test_helpers::test_binary_elementwise(
                    &Simd::<*$constness u32, LANES>::wrapping_offset,
                    &<*$constness u32>::wrapping_offset,
                    &|_, _| true,
                );

                let storage = [0u32; LANES];
                let midpoint = LANES / 2;
                let base = unsafe { storage.as_ptr().add(midpoint) } as *$constness u32;
                let offsets: [isize; LANES] =
                    core::array::from_fn(|lane| lane as isize - midpoint as isize);
                let actual = Simd::<*$constness u32, LANES>::splat(base)
                    .wrapping_offset(Simd::from_array(offsets))
                    .addr()
                    .to_array();
                let expected = core::array::from_fn(|lane| {
                    base.wrapping_offset(offsets[lane]).addr()
                });
                assert_eq!(actual, expected);
            }

            fn wrapping_add<const LANES: usize>() {
                test_helpers::test_binary_elementwise(
                    &Simd::<*$constness u32, LANES>::wrapping_add,
                    &<*$constness u32>::wrapping_add,
                    &|_, _| true,
                );

                let mut storage = [0u32; LANES];
                let base = storage.as_mut_ptr() as *$constness u32;
                let counts: [usize; LANES] = core::array::from_fn(|lane| lane);
                let actual = Simd::<*$constness u32, LANES>::splat(base)
                    .wrapping_add(Simd::from_array(counts))
                    .addr()
                    .to_array();
                let expected = core::array::from_fn(|lane| {
                    base.wrapping_add(counts[lane]).addr()
                });
                assert_eq!(actual, expected);
            }

            fn wrapping_sub<const LANES: usize>() {
                test_helpers::test_binary_elementwise(
                    &Simd::<*$constness u32, LANES>::wrapping_sub,
                    &<*$constness u32>::wrapping_sub,
                    &|_, _| true,
                );

                let mut storage = [0u32; LANES];
                let base = storage.as_mut_ptr().wrapping_add(LANES - 1) as *$constness u32;
                let counts: [usize; LANES] =
                    core::array::from_fn(|lane| LANES - 1 - lane);
                let actual = Simd::<*$constness u32, LANES>::splat(base)
                    .wrapping_sub(Simd::from_array(counts))
                    .addr()
                    .to_array();
                let expected = core::array::from_fn(|lane| {
                    base.wrapping_sub(counts[lane]).addr()
                });
                assert_eq!(actual, expected);
            }

            fn project_packed_field_address_without_dereference<const LANES: usize>() {
                #[allow(dead_code)]
                #[repr(C, packed)]
                struct PackedRecord {
                    tag: u8,
                    value: u32,
                }

                let mut records = core::array::from_fn::<_, LANES, _>(|lane| PackedRecord {
                    tag: lane as u8,
                    value: lane as u32 + 10,
                });
                let pointers = Simd::<*$constness PackedRecord, LANES>::from_array(
                    core::array::from_fn(|lane| {
                        core::ptr::addr_of_mut!(records[lane]) as *$constness PackedRecord
                    }),
                );
                let fields: Simd<*$constness u32, LANES> =
                    simd_field_ptr!(pointers, PackedRecord, value);
                let base_addresses = pointers.addr().to_array();
                let actual = fields.addr().to_array();
                let offset = core::mem::offset_of!(PackedRecord, value);
                let expected =
                    core::array::from_fn(|lane| base_addresses[lane] + offset);

                // Do not dereference: repr(C, packed) permits an unaligned field.
                assert_eq!(actual, expected);
            }
        }
    }
}

mod const_ptr {
    use super::*;
    common_tests! { const }

    test_helpers::test_lanes! {
        fn cast_mut<const LANES: usize>() {
            test_helpers::test_unary_elementwise(
                &Simd::<*const u32, LANES>::cast_mut,
                &<*const u32>::cast_mut,
                &|_| true,
            );
        }

        fn cast_preserves_addresses<const LANES: usize>() {
            let storage = [0u32; LANES];
            let pointers = Simd::<*const u32, LANES>::from_array(
                core::array::from_fn(|lane| core::ptr::addr_of!(storage[lane])),
            );
            let cast = pointers.cast::<u8>();
            assert_eq!(cast.addr().to_array(), pointers.addr().to_array());
        }

        fn cast_and_offset_project_struct_field<const LANES: usize>() {
            #[repr(C)]
            struct Record {
                prefix: u32,
                value: u64,
            }

            let records = core::array::from_fn::<_, LANES, _>(|lane| Record {
                prefix: lane as u32,
                value: lane as u64 + 100,
            });
            let pointers = Simd::<*const Record, LANES>::from_array(
                core::array::from_fn(|lane| core::ptr::addr_of!(records[lane])),
            );
            let fields: Simd<*const u64, LANES> =
                simd_field_ptr!(pointers, Record, value);
            let fields = fields.to_array();

            // SAFETY: repr(C) gives the field a stable byte offset; each
            // projected pointer is aligned and points to an initialized field.
            let actual = unsafe { fields.map(|pointer| *pointer) };
            let expected = core::array::from_fn(|lane| lane as u64 + 100);
            assert_eq!(actual, expected);
        }

        fn cast_mut_preserves_provenance_for_writes<const LANES: usize>() {
            let mut storage = [0u32; LANES];
            let base = storage.as_mut_ptr();
            let pointers = Simd::<*const u32, LANES>::splat(base as *const u32)
                .wrapping_add(Simd::from_array(core::array::from_fn(|lane| lane)))
                .cast_mut()
                .to_array();

            // SAFETY: each pointer targets a distinct element of the mutable allocation.
            unsafe {
                for (lane, pointer) in pointers.into_iter().enumerate() {
                    pointer.write(lane as u32 + 500);
                }
            }
            assert_eq!(storage, core::array::from_fn(|lane| lane as u32 + 500));
        }

        fn cast_roundtrip_preserves_provenance_for_dereference<const LANES: usize>() {
            let storage = core::array::from_fn::<_, LANES, _>(|lane| lane as u32 + 40);
            let pointers = Simd::<*const u32, LANES>::from_array(
                core::array::from_fn(|lane| core::ptr::addr_of!(storage[lane])),
            );
            let roundtripped = pointers.cast::<u8>().cast::<u32>().to_array();

            // SAFETY: the cast roundtrip preserves each pointer's provenance and address.
            let actual = unsafe { roundtripped.map(|pointer| *pointer) };
            assert_eq!(actual, storage);
        }

        fn with_addr_preserves_provenance_for_dereference<const LANES: usize>() {
            let storage = core::array::from_fn::<_, LANES, _>(|lane| lane as u32 + 10);
            let base = storage.as_ptr();
            let pointers = Simd::<*const u32, LANES>::from_array(
                core::array::from_fn(|lane| base.wrapping_add(lane)),
            );
            let target_addresses = core::array::from_fn(|lane| {
                base.wrapping_add(LANES - 1 - lane).addr()
            });
            let relocated = pointers.with_addr(Simd::from_array(target_addresses)).to_array();

            // SAFETY: every target belongs to the same allocation and each
            // pointer retains provenance through with_addr.
            let actual = unsafe { relocated.map(|pointer| *pointer) };
            let expected = core::array::from_fn(|lane| storage[LANES - 1 - lane]);
            assert_eq!(actual, expected);
        }

        fn wrapping_add_preserves_provenance_for_dereference<const LANES: usize>() {
            let storage = core::array::from_fn::<_, LANES, _>(|lane| lane as u32 + 20);
            let base = storage.as_ptr();
            let relocated = Simd::<*const u32, LANES>::splat(base)
                .wrapping_add(Simd::from_array(core::array::from_fn(|lane| lane)))
                .to_array();

            // SAFETY: every offset selects an element in the same allocation.
            let actual = unsafe { relocated.map(|pointer| *pointer) };
            assert_eq!(actual, storage);
        }

        fn wrapping_sub_preserves_provenance_for_dereference<const LANES: usize>() {
            let storage = core::array::from_fn::<_, LANES, _>(|lane| lane as u32 + 30);
            let base = storage.as_ptr().wrapping_add(LANES - 1);
            let relocated = Simd::<*const u32, LANES>::splat(base)
                .wrapping_sub(Simd::from_array(core::array::from_fn(|lane| lane)))
                .to_array();

            // SAFETY: every offset selects an element in the same allocation.
            let actual = unsafe { relocated.map(|pointer| *pointer) };
            let expected = core::array::from_fn(|lane| storage[LANES - 1 - lane]);
            assert_eq!(actual, expected);
        }

        fn wrapping_offset_preserves_provenance_for_dereference<const LANES: usize>() {
            let storage = core::array::from_fn::<_, LANES, _>(|lane| lane as u32 + 40);
            let midpoint = LANES / 2;
            let base = storage.as_ptr().wrapping_add(midpoint);
            let offsets = core::array::from_fn(|lane| lane as isize - midpoint as isize);
            let relocated = Simd::<*const u32, LANES>::splat(base)
                .wrapping_offset(Simd::from_array(offsets))
                .to_array();

            // SAFETY: every signed offset selects an element in the same allocation.
            let actual = unsafe { relocated.map(|pointer| *pointer) };
            assert_eq!(actual, storage);
        }

        fn with_exposed_provenance<const LANES: usize>() {
            test_helpers::test_unary_elementwise(
                &ptr::with_exposed_provenance::<u32, LANES>,
                &core::ptr::with_exposed_provenance::<u32>,
                &|_| true,
            );
        }

        fn exposed_provenance_can_be_recovered_for_reads<const LANES: usize>() {
            let storage = core::array::from_fn::<_, LANES, _>(|lane| lane as u32 + 50);
            let base = storage.as_ptr();
            let addresses = Simd::<*const u32, LANES>::splat(base)
                .wrapping_add(Simd::from_array(core::array::from_fn(|lane| lane)))
                .expose_provenance();
            let recovered = ptr::with_exposed_provenance::<u32, LANES>(addresses).to_array();

            // SAFETY: each address was exposed from a live pointer into storage.
            let actual = unsafe { recovered.map(|pointer| *pointer) };
            assert_eq!(actual, storage);
        }

        fn without_provenance<const LANES: usize>() {
            test_helpers::test_unary_elementwise(
                &ptr::without_provenance::<u32, LANES>,
                &core::ptr::without_provenance::<u32>,
                &|_| true,
            );
        }

    }
}

mod mut_ptr {
    use super::*;
    common_tests! { mut }

    test_helpers::test_lanes! {
        fn cast_const<const LANES: usize>() {
            test_helpers::test_unary_elementwise(
                &Simd::<*mut u32, LANES>::cast_const,
                &<*mut u32>::cast_const,
                &|_| true,
            );
        }

        fn cast_preserves_addresses<const LANES: usize>() {
            let mut storage = [0u32; LANES];
            let pointers = Simd::<*mut u32, LANES>::from_array(
                core::array::from_fn(|lane| core::ptr::addr_of_mut!(storage[lane])),
            );
            let cast = pointers.cast::<u8>();
            assert_eq!(cast.addr().to_array(), pointers.addr().to_array());
        }

        fn cast_and_offset_project_struct_field_for_writes<const LANES: usize>() {
            #[repr(C)]
            struct Record {
                prefix: u32,
                value: u64,
            }

            let mut records = core::array::from_fn::<_, LANES, _>(|lane| Record {
                prefix: lane as u32,
                value: 0,
            });
            let pointers = Simd::<*mut Record, LANES>::from_array(
                core::array::from_fn(|lane| core::ptr::addr_of_mut!(records[lane])),
            );
            let fields: Simd<*mut u64, LANES> =
                simd_field_ptr!(pointers, Record, value);
            let fields = fields.to_array();

            // SAFETY: each pointer addresses the distinct, properly aligned
            // value field of one live record.
            unsafe {
                for (lane, pointer) in fields.into_iter().enumerate() {
                    pointer.write(lane as u64 + 200);
                }
            }
            let actual = records.map(|record| record.value);
            let expected = core::array::from_fn(|lane| lane as u64 + 200);
            assert_eq!(actual, expected);
        }

        fn cast_const_preserves_provenance_for_dereference<const LANES: usize>() {
            let storage = core::array::from_fn::<_, LANES, _>(|lane| lane as u32 + 600);
            let base = storage.as_ptr() as *mut u32;
            let pointers = Simd::<*mut u32, LANES>::splat(base)
                .wrapping_add(Simd::from_array(core::array::from_fn(|lane| lane)))
                .cast_const()
                .to_array();

            // SAFETY: each pointer targets an initialized element of the live allocation.
            let actual = unsafe { pointers.map(|pointer| *pointer) };
            assert_eq!(actual, storage);
        }

        fn cast_roundtrip_preserves_provenance_for_writes<const LANES: usize>() {
            let mut storage = [0u32; LANES];
            let pointers = Simd::<*mut u32, LANES>::from_array(
                core::array::from_fn(|lane| core::ptr::addr_of_mut!(storage[lane])),
            );
            let roundtripped = pointers.cast::<u8>().cast::<u32>().to_array();

            // SAFETY: the cast roundtrip preserves provenance and each lane is distinct.
            unsafe {
                for (lane, pointer) in roundtripped.into_iter().enumerate() {
                    pointer.write(lane as u32 + 400);
                }
            }
            assert_eq!(storage, core::array::from_fn(|lane| lane as u32 + 400));
        }

        fn with_addr_preserves_provenance_for_writes<const LANES: usize>() {
            let mut storage = [0u32; LANES];
            let base = storage.as_mut_ptr();
            let pointers = Simd::<*mut u32, LANES>::from_array(
                core::array::from_fn(|lane| base.wrapping_add(lane)),
            );
            let target_addresses = core::array::from_fn(|lane| {
                base.wrapping_add(LANES - 1 - lane).addr()
            });
            let relocated = pointers.with_addr(Simd::from_array(target_addresses)).to_array();

            // SAFETY: the target addresses are distinct elements of the
            // allocation and each pointer retains provenance through with_addr.
            unsafe {
                for (lane, pointer) in relocated.into_iter().enumerate() {
                    pointer.write(lane as u32 + 100);
                }
            }

            let expected = core::array::from_fn(|lane| (LANES - 1 - lane) as u32 + 100);
            assert_eq!(storage, expected);
        }

        fn wrapping_add_preserves_provenance_for_writes<const LANES: usize>() {
            let mut storage = [0u32; LANES];
            let base = storage.as_mut_ptr();
            let relocated = Simd::<*mut u32, LANES>::splat(base)
                .wrapping_add(Simd::from_array(core::array::from_fn(|lane| lane)))
                .to_array();

            // SAFETY: every offset selects a distinct element in the allocation.
            unsafe {
                for (lane, pointer) in relocated.into_iter().enumerate() {
                    pointer.write(lane as u32 + 200);
                }
            }
            assert_eq!(storage, core::array::from_fn(|lane| lane as u32 + 200));
        }

        fn wrapping_sub_preserves_provenance_for_writes<const LANES: usize>() {
            let mut storage = [0u32; LANES];
            let base = storage.as_mut_ptr().wrapping_add(LANES - 1);
            let relocated = Simd::<*mut u32, LANES>::splat(base)
                .wrapping_sub(Simd::from_array(core::array::from_fn(|lane| lane)))
                .to_array();

            // SAFETY: every offset selects a distinct element in the allocation.
            unsafe {
                for (lane, pointer) in relocated.into_iter().enumerate() {
                    pointer.write(lane as u32 + 300);
                }
            }
            let expected = core::array::from_fn(|lane| (LANES - 1 - lane) as u32 + 300);
            assert_eq!(storage, expected);
        }

        fn wrapping_offset_preserves_provenance_for_writes<const LANES: usize>() {
            let mut storage = [0u32; LANES];
            let midpoint = LANES / 2;
            let base = storage.as_mut_ptr().wrapping_add(midpoint);
            let offsets = core::array::from_fn(|lane| lane as isize - midpoint as isize);
            let relocated = Simd::<*mut u32, LANES>::splat(base)
                .wrapping_offset(Simd::from_array(offsets))
                .to_array();

            // SAFETY: every signed offset selects a distinct element in the allocation.
            unsafe {
                for (lane, pointer) in relocated.into_iter().enumerate() {
                    pointer.write(lane as u32 + 400);
                }
            }
            assert_eq!(storage, core::array::from_fn(|lane| lane as u32 + 400));
        }

        fn with_exposed_provenance<const LANES: usize>() {
            test_helpers::test_unary_elementwise(
                &ptr::with_exposed_provenance_mut::<u32, LANES>,
                &core::ptr::with_exposed_provenance_mut::<u32>,
                &|_| true,
            );
        }

        fn exposed_provenance_can_be_recovered_for_writes<const LANES: usize>() {
            let mut storage = [0u32; LANES];
            let base = storage.as_mut_ptr();
            let addresses = Simd::<*mut u32, LANES>::splat(base)
                .wrapping_add(Simd::from_array(core::array::from_fn(|lane| lane)))
                .expose_provenance();
            let recovered = ptr::with_exposed_provenance_mut::<u32, LANES>(addresses).to_array();

            // SAFETY: each address was exposed from a distinct live pointer into storage.
            unsafe {
                for (lane, pointer) in recovered.into_iter().enumerate() {
                    pointer.write(lane as u32 + 500);
                }
            }
            assert_eq!(storage, core::array::from_fn(|lane| lane as u32 + 500));
        }

        fn without_provenance<const LANES: usize>() {
            test_helpers::test_unary_elementwise(
                &ptr::without_provenance_mut::<u32, LANES>,
                &core::ptr::without_provenance_mut::<u32>,
                &|_| true,
            );
        }

    }
}

#[test]
fn with_addr_preserves_addresses_across_signed_boundary() {
    let addresses = Simd::from_array([0, isize::MAX as usize, isize::MAX as usize + 1, usize::MAX]);

    let const_pointers = Simd::splat(core::ptr::without_provenance::<u8>(0));
    assert_eq!(const_pointers.with_addr(addresses).addr(), addresses);

    let mut_pointers = Simd::splat(core::ptr::without_provenance_mut::<u8>(0));
    assert_eq!(mut_pointers.with_addr(addresses).addr(), addresses);
}

#[test]
fn wrapping_pointer_offsets_match_scalar_semantics_at_usize_boundaries() {
    let addresses = [0, 1, isize::MAX as usize, usize::MAX];
    let counts = [
        usize::MAX,
        isize::MAX as usize,
        (isize::MAX as usize).wrapping_add(1),
        1,
    ];

    let const_pointers =
        Simd::<*const u8, 4>::from_array(addresses.map(core::ptr::without_provenance::<u8>));
    let vector_counts = Simd::from_array(counts);

    let actual_add = const_pointers.wrapping_add(vector_counts).addr().to_array();
    let expected_add = core::array::from_fn(|lane| {
        core::ptr::without_provenance::<u8>(addresses[lane])
            .wrapping_add(counts[lane])
            .addr()
    });
    assert_eq!(actual_add, expected_add);

    let actual_sub = const_pointers.wrapping_sub(vector_counts).addr().to_array();
    let expected_sub = core::array::from_fn(|lane| {
        core::ptr::without_provenance::<u8>(addresses[lane])
            .wrapping_sub(counts[lane])
            .addr()
    });
    assert_eq!(actual_sub, expected_sub);

    let mut_pointers =
        Simd::<*mut u8, 4>::from_array(addresses.map(core::ptr::without_provenance_mut::<u8>));
    let actual_mut_add = mut_pointers.wrapping_add(vector_counts).addr().to_array();
    let expected_mut_add = core::array::from_fn(|lane| {
        core::ptr::without_provenance_mut::<u8>(addresses[lane])
            .wrapping_add(counts[lane])
            .addr()
    });
    assert_eq!(actual_mut_add, expected_mut_add);

    let actual_mut_sub = mut_pointers.wrapping_sub(vector_counts).addr().to_array();
    let expected_mut_sub = core::array::from_fn(|lane| {
        core::ptr::without_provenance_mut::<u8>(addresses[lane])
            .wrapping_sub(counts[lane])
            .addr()
    });
    assert_eq!(actual_mut_sub, expected_mut_sub);
}

// Exercise wrapping pointer arithmetic for element sizes other than one byte.
// The usize-to-isize conversion in the SIMD implementation must preserve the
// scalar wrapping_add/wrapping_sub semantics even when scaling the offset by
// the pointee size overflows the address width.
fn assert_scaled_wrapping_offsets<T, const LANES: usize>() {
    let addresses: [usize; LANES] = core::array::from_fn(|lane| match lane % 4 {
        0 => 0,
        1 => 3,
        2 => isize::MAX as usize,
        _ => usize::MAX,
    });
    let counts: [usize; LANES] = core::array::from_fn(|lane| match lane % 4 {
        0 => 0,
        1 => 1,
        2 => (isize::MAX as usize).wrapping_add(1),
        _ => usize::MAX,
    });

    let const_pointers =
        Simd::<*const T, LANES>::from_array(addresses.map(core::ptr::without_provenance::<T>));
    let vector_counts = Simd::from_array(counts);

    let actual_add = const_pointers.wrapping_add(vector_counts).addr().to_array();
    let expected_add = core::array::from_fn(|lane| {
        core::ptr::without_provenance::<T>(addresses[lane])
            .wrapping_add(counts[lane])
            .addr()
    });
    assert_eq!(actual_add, expected_add);

    let actual_sub = const_pointers.wrapping_sub(vector_counts).addr().to_array();
    let expected_sub = core::array::from_fn(|lane| {
        core::ptr::without_provenance::<T>(addresses[lane])
            .wrapping_sub(counts[lane])
            .addr()
    });
    assert_eq!(actual_sub, expected_sub);

    let mut_pointers =
        Simd::<*mut T, LANES>::from_array(addresses.map(core::ptr::without_provenance_mut::<T>));
    let actual_mut_add = mut_pointers.wrapping_add(vector_counts).addr().to_array();
    let expected_mut_add = core::array::from_fn(|lane| {
        core::ptr::without_provenance_mut::<T>(addresses[lane])
            .wrapping_add(counts[lane])
            .addr()
    });
    assert_eq!(actual_mut_add, expected_mut_add);

    let actual_mut_sub = mut_pointers.wrapping_sub(vector_counts).addr().to_array();
    let expected_mut_sub = core::array::from_fn(|lane| {
        core::ptr::without_provenance_mut::<T>(addresses[lane])
            .wrapping_sub(counts[lane])
            .addr()
    });
    assert_eq!(actual_mut_sub, expected_mut_sub);

    // Keep the signed-offset API under the same element-size and address
    // boundary matrix. This catches regressions that usize-based add/sub
    // tests cannot detect in the isize conversion path.
    let offsets: [isize; LANES] = core::array::from_fn(|lane| match lane % 4 {
        0 => 0,
        1 => 1,
        2 => isize::MAX,
        _ => isize::MIN,
    });
    let vector_offsets = Simd::from_array(offsets);

    let actual_offset = const_pointers
        .wrapping_offset(vector_offsets)
        .addr()
        .to_array();
    let expected_offset = core::array::from_fn(|lane| {
        core::ptr::without_provenance::<T>(addresses[lane])
            .wrapping_offset(offsets[lane])
            .addr()
    });
    assert_eq!(actual_offset, expected_offset);

    let actual_mut_offset = mut_pointers
        .wrapping_offset(vector_offsets)
        .addr()
        .to_array();
    let expected_mut_offset = core::array::from_fn(|lane| {
        core::ptr::without_provenance_mut::<T>(addresses[lane])
            .wrapping_offset(offsets[lane])
            .addr()
    });
    assert_eq!(actual_mut_offset, expected_mut_offset);
}

macro_rules! scaled_pointer_offset_tests {
    ($module:ident, $ty:ty) => {
        mod $module {
            use super::*;

            #[test]
            fn odd_lane_counts_match_scalar_semantics() {
                assert_scaled_wrapping_offsets::<$ty, 3>();
                assert_scaled_wrapping_offsets::<$ty, 5>();
                assert_scaled_wrapping_offsets::<$ty, 6>();
                assert_scaled_wrapping_offsets::<$ty, 7>();
            }
        }
    };
}

scaled_pointer_offset_tests!(scaled_u16, u16);
scaled_pointer_offset_tests!(scaled_u32, u32);
scaled_pointer_offset_tests!(scaled_u64, u64);
scaled_pointer_offset_tests!(scaled_three_byte_array, [u8; 3]);
