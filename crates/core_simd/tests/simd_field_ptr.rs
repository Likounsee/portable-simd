#![feature(portable_simd)]
#![feature(offset_of_enum)]

use core_simd::simd::{
    Simd,
    prelude::{simd_field_ptr, simd_ptr_matches},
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
    let pointers = Simd::<*const Record, 4>::from_array(core::array::from_fn(|lane| {
        core::ptr::addr_of!(records[lane])
    }));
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
    let pointers = Simd::<*mut Record, 4>::from_array(core::array::from_fn(|lane| {
        core::ptr::addr_of_mut!(records[lane])
    }));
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
    let pointers = Simd::<*mut PackedRecord, 4>::from_array(core::array::from_fn(|lane| {
        core::ptr::addr_of_mut!(records[lane])
    }));
    let fields: Simd<*mut u32, 4> = simd_field_ptr!(pointers, PackedRecord, value);
    let base_addresses = pointers.to_array().map(|pointer| pointer as usize);
    let field_addresses = fields.to_array().map(|pointer| pointer as usize);
    let offset = core::mem::offset_of!(PackedRecord, value);
    let expected = base_addresses.map(|address| address + offset);

    // Packed fields may be unaligned; intentionally verify addresses only.
    assert_eq!(field_addresses, expected);
}

#[repr(C)]
struct TupleRecord(u32, u64);

#[test]
fn projects_tuple_struct_fields_with_their_layout_offset() {
    let records = [
        TupleRecord(1, 11),
        TupleRecord(2, 22),
        TupleRecord(3, 33),
        TupleRecord(4, 44),
    ];
    let pointers = Simd::<*const TupleRecord, 4>::from_array(core::array::from_fn(|lane| {
        core::ptr::addr_of!(records[lane])
    }));
    let fields: Simd<*const u64, 4> = simd_field_ptr!(pointers, TupleRecord, 1);
    let actual = fields.to_array().map(|pointer| pointer as usize);
    let expected = pointers
        .to_array()
        .map(|pointer| pointer as usize + core::mem::offset_of!(TupleRecord, 1));

    assert_eq!(actual, expected);
    // SAFETY: every projected pointer refers to the initialized, aligned
    // second field of a live TupleRecord.
    assert_eq!(
        unsafe { fields.to_array().map(|pointer| *pointer) },
        [11, 22, 33, 44]
    );
}

#[test]
fn pointer_wrapping_offsets_scale_by_the_pointee_size() {
    let values = [10_u32, 20, 30, 40, 50, 60];
    let const_pointers = Simd::<*const u32, 4>::from_array(core::array::from_fn(|lane| {
        core::ptr::addr_of!(values[lane + 1])
    }));
    let mut mutable_values = [10_u32, 20, 30, 40, 50, 60];
    let mutable_pointers = Simd::<*mut u32, 4>::from_array(core::array::from_fn(|lane| {
        core::ptr::addr_of_mut!(mutable_values[lane + 1])
    }));
    let offsets = Simd::from_array([0_usize, 1, 2, 3]);

    let const_add = const_pointers.wrapping_add(offsets).addr().to_array();
    let const_sub = const_pointers.wrapping_sub(offsets).addr().to_array();
    let mutable_add = mutable_pointers.wrapping_add(offsets).addr().to_array();
    let mutable_sub = mutable_pointers.wrapping_sub(offsets).addr().to_array();

    assert_eq!(
        const_add,
        core::array::from_fn(|lane| const_pointers.to_array()[lane].wrapping_add(lane).addr()),
    );
    assert_eq!(
        const_sub,
        core::array::from_fn(|lane| const_pointers.to_array()[lane].wrapping_sub(lane).addr()),
    );
    assert_eq!(
        mutable_add,
        core::array::from_fn(|lane| mutable_pointers.to_array()[lane].wrapping_add(lane).addr()),
    );
    assert_eq!(
        mutable_sub,
        core::array::from_fn(|lane| mutable_pointers.to_array()[lane].wrapping_sub(lane).addr()),
    );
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

#[repr(C)]
struct NestedPayload {
    _prefix: u16,
    value: u64,
}

#[repr(C)]
struct NestedRecord {
    _tag: u8,
    payload: NestedPayload,
}

#[test]
fn nested_field_projection_composes_and_evaluates_each_base_once() {
    use core::cell::Cell;

    let records = [
        NestedRecord {
            _tag: 1,
            payload: NestedPayload {
                _prefix: 10,
                value: 101,
            },
        },
        NestedRecord {
            _tag: 2,
            payload: NestedPayload {
                _prefix: 20,
                value: 202,
            },
        },
        NestedRecord {
            _tag: 3,
            payload: NestedPayload {
                _prefix: 30,
                value: 303,
            },
        },
        NestedRecord {
            _tag: 4,
            payload: NestedPayload {
                _prefix: 40,
                value: 404,
            },
        },
    ];
    let calls = Cell::new(0);
    let make_pointers = || {
        calls.set(calls.get() + 1);
        Simd::<*const NestedRecord, 4>::from_array(core::array::from_fn(|lane| {
            core::ptr::addr_of!(records[lane])
        }))
    };

    // The macro accepts nested projections, and its base expression must be
    // evaluated exactly once even when that expression has observable effects.
    let payloads: Simd<*const NestedPayload, 4> =
        simd_field_ptr!(make_pointers(), NestedRecord, payload);
    assert_eq!(calls.get(), 1);
    let values: Simd<*const u64, 4> = simd_field_ptr!(payloads, NestedPayload, value);

    // SAFETY: every projected pointer refers to a live, initialized u64 field.
    assert_eq!(
        unsafe { values.to_array().map(|pointer| *pointer) },
        [101, 202, 303, 404]
    );
}

#[test]
fn test_64_lane_pointer_address_helpers_match_scalar_strict_provenance() {
    let base_addresses: [usize; 64] =
        core::array::from_fn(|lane| 0x1000_usize.wrapping_add(lane * 16));
    let new_addresses: [usize; 64] =
        core::array::from_fn(|lane| 0x8000_usize.wrapping_add(lane * 32));

    let const_pointers = without_provenance::<u8, 64>(Simd::from_array(base_addresses));
    let mutable_pointers = without_provenance_mut::<u8, 64>(Simd::from_array(base_addresses));

    assert_eq!(const_pointers.addr().as_array(), &base_addresses);
    assert_eq!(mutable_pointers.addr().as_array(), &base_addresses);

    let const_rebased = const_pointers.with_addr(Simd::from_array(new_addresses));
    let mutable_rebased = mutable_pointers.with_addr(Simd::from_array(new_addresses));

    assert_eq!(const_rebased.addr().as_array(), &new_addresses);
    assert_eq!(mutable_rebased.addr().as_array(), &new_addresses);
}

#[test]
fn packed_field_projection_supports_explicit_unaligned_access() {
    #[repr(C, packed)]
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
    let pointers = Simd::<*mut PackedRecord, 4>::from_array(core::array::from_fn(|lane| {
        core::ptr::addr_of_mut!(records[lane])
    }));
    let fields: Simd<*mut u32, 4> = simd_field_ptr!(pointers, PackedRecord, value);
    let fields = fields.to_array();

    assert!(
        fields
            .iter()
            .any(|pointer| (*pointer as usize) % core::mem::align_of::<u32>() != 0)
    );

    // SAFETY: each field pointer is valid but potentially unaligned; use the
    // unaligned pointer operations explicitly as required for packed fields.
    let before = unsafe { fields.map(|pointer| pointer.read_unaligned()) };
    assert_eq!(before, [11, 22, 33, 44]);

    for (lane, pointer) in fields.into_iter().enumerate() {
        // SAFETY: the pointer addresses the corresponding live packed field.
        unsafe { pointer.write_unaligned((lane as u32 + 1) * 100) };
    }

    assert_eq!(records.map(|record| record.value), [100, 200, 300, 400]);
}

#[test]
fn projects_enum_variant_fields_only_for_matching_lanes() {
    enum Message {
        Number { value: u32 },
        Bytes { marker: u8 },
    }

    let messages = [
        Message::Number { value: 11 },
        Message::Bytes { marker: 1 },
        Message::Number { value: 33 },
        Message::Bytes { marker: 2 },
    ];
    let pointers = Simd::<*const Message, 4>::from_array(core::array::from_fn(|lane| {
        core::ptr::addr_of!(messages[lane])
    }));

    // SAFETY: every pointer addresses a live, initialized Message.
    let number_lanes = unsafe {
        simd_ptr_matches(pointers, |message| match message {
            Message::Number { value } => *value != 0,
            Message::Bytes { marker } => *marker == u8::MAX,
        })
    };
    let number_fields: Simd<*const u32, 4> = simd_field_ptr!(pointers, Message, Number.value);
    let number_lanes = number_lanes.to_array();
    let number_fields = number_fields.to_array();

    // Only dereference projected pointers for lanes whose variant matches.
    let values = core::array::from_fn(|lane| {
        if number_lanes[lane] {
            // SAFETY: the matching lane contains Message::Number, so the
            // projected pointer addresses its initialized u32 field.
            Some(unsafe { *number_fields[lane] })
        } else {
            None
        }
    });
    assert_eq!(values, [Some(11), None, Some(33), None]);
}
