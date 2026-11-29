#![feature(portable_simd)]

use core_simd::simd::{
    Simd,
    prelude::simd_field_ptr,
    ptr::{SimdConstPtr, SimdMutPtr, without_provenance, without_provenance_mut},
};

#[repr(C)]
struct Record {
    _tag: u32,
    value: u64,
}

#[test]
fn projects_const_struct_pointers_to_fields() {
    let records = [
        Record { _tag: 1, value: 11 },
        Record { _tag: 2, value: 22 },
        Record { _tag: 3, value: 33 },
        Record { _tag: 4, value: 44 },
    ];
    let pointers = Simd::<*const Record, 4>::from_array(
        core::array::from_fn(|lane| core::ptr::addr_of!(records[lane])),
    );
    let fields: Simd<*const u64, 4> = simd_field_ptr!(pointers, Record, value);

    // SAFETY: every projected pointer refers to the initialized, aligned
    // `value` field of one of the live repr(C) records above.
    let values = unsafe { fields.to_array().map(|pointer| *pointer) };
    assert_eq!(values, [11, 22, 33, 44]);
}

#[test]
fn projects_mut_struct_pointers_to_fields() {
    let mut records = [
        Record { _tag: 1, value: 11 },
        Record { _tag: 2, value: 22 },
        Record { _tag: 3, value: 33 },
        Record { _tag: 4, value: 44 },
    ];
    let pointers = Simd::<*mut Record, 4>::from_array(
        core::array::from_fn(|lane| core::ptr::addr_of_mut!(records[lane])),
    );
    let fields: Simd<*mut u64, 4> = simd_field_ptr!(pointers, Record, value);
    let fields = fields.to_array();

    // SAFETY: each pointer refers to a distinct, aligned, initialized field
    // in the live mutable records array.
    unsafe {
        *fields[0] = 101;
        *fields[1] = 202;
        *fields[2] = 303;
        *fields[3] = 404;
    }
    assert_eq!(records.map(|record| record.value), [101, 202, 303, 404]);
}

#[test]
fn packed_field_projection_computes_addresses_without_dereferencing() {
    #[repr(C, packed)]
    #[allow(dead_code)]
    struct PackedRecord {
        _tag: u8,
        value: u32,
    }

    let mut records = [
        PackedRecord { _tag: 1, value: 11 },
        PackedRecord { _tag: 2, value: 22 },
        PackedRecord { _tag: 3, value: 33 },
        PackedRecord { _tag: 4, value: 44 },
    ];
    let pointers = Simd::<*mut PackedRecord, 4>::from_array(
        core::array::from_fn(|lane| core::ptr::addr_of_mut!(records[lane])),
    );
    let fields: Simd<*mut u32, 4> = simd_field_ptr!(pointers, PackedRecord, value);
    let base_addresses = pointers.to_array().map(|pointer| pointer as usize);
    let field_addresses = fields.to_array().map(|pointer| pointer as usize);
    let offset = core::mem::offset_of!(PackedRecord, value);
    let expected = base_addresses.map(|address| address + offset);

    // Packed fields may be unaligned; intentionally verify addresses only.
    assert_eq!(field_addresses, expected);
}


#[test]
fn const_pointer_wrapping_offsets_match_scalar_pointer_semantics() {
    let base_addresses = [0x1000_usize; 4];
    let offsets = [
        0,
        isize::MAX as usize,
        (isize::MAX as usize).wrapping_add(1),
        usize::MAX,
    ];
    let pointers = without_provenance::<u8, 4>(Simd::from_array(base_addresses));
    let offsets = Simd::from_array(offsets);

    let actual_add = pointers.wrapping_add(offsets).addr().to_array();
    let actual_sub = pointers.wrapping_sub(offsets).addr().to_array();
    let expected_add = core::array::from_fn(|lane| {
        core::ptr::without_provenance::<u8>(base_addresses[lane])
            .wrapping_add(offsets.as_array()[lane])
            .addr()
    });
    let expected_sub = core::array::from_fn(|lane| {
        core::ptr::without_provenance::<u8>(base_addresses[lane])
            .wrapping_sub(offsets.as_array()[lane])
            .addr()
    });

    assert_eq!(actual_add, expected_add);
    assert_eq!(actual_sub, expected_sub);
}

#[test]
fn mutable_pointer_wrapping_offsets_match_scalar_pointer_semantics() {
    let base_addresses = [0x2000_usize; 4];
    let offsets = [
        0,
        isize::MAX as usize,
        (isize::MAX as usize).wrapping_add(1),
        usize::MAX,
    ];
    let pointers = without_provenance_mut::<u8, 4>(Simd::from_array(base_addresses));
    let offsets = Simd::from_array(offsets);

    let actual_add = pointers.wrapping_add(offsets).addr().to_array();
    let actual_sub = pointers.wrapping_sub(offsets).addr().to_array();
    let expected_add = core::array::from_fn(|lane| {
        core::ptr::without_provenance_mut::<u8>(base_addresses[lane])
            .wrapping_add(offsets.as_array()[lane])
            .addr()
    });
    let expected_sub = core::array::from_fn(|lane| {
        core::ptr::without_provenance_mut::<u8>(base_addresses[lane])
            .wrapping_sub(offsets.as_array()[lane])
            .addr()
    });

    assert_eq!(actual_add, expected_add);
    assert_eq!(actual_sub, expected_sub);
}
