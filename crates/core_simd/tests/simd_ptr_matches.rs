#![feature(portable_simd)]

use core::ptr::NonNull;
use core_simd::simd::{Simd, prelude::simd_ptr_matches};

enum Message {
    Empty,
    Number(u32),
    Text(&'static str),
}

#[test]
fn matches_enum_variants_without_inspecting_discriminant_layout() {
    let messages = [
        Message::Empty,
        Message::Number(10),
        Message::Text("hello"),
        Message::Number(20),
    ];
    let pointers = Simd::<*const Message, 4>::from_array(core::array::from_fn(|lane| {
        core::ptr::addr_of!(messages[lane])
    }));

    // SAFETY: every pointer addresses a live, initialized Message in the array.
    let numbers = unsafe {
        simd_ptr_matches(
            pointers,
            |message| matches!(message, Message::Number(value) if *value > 0),
        )
    };
    assert_eq!(numbers.to_array(), [false, true, false, true]);

    // SAFETY: the same live Message array remains valid for this call.
    let text = unsafe {
        simd_ptr_matches(
            pointers,
            |message| matches!(message, Message::Text(value) if *value == "hello"),
        )
    };
    assert_eq!(text.to_array(), [false, false, true, false]);
}

#[test]
fn matches_niche_optimized_option_values_without_layout_assumptions() {
    let dangling = NonNull::<u8>::dangling();
    let values = [None, Some(dangling), None, Some(dangling)];
    let pointers =
        Simd::<*const Option<NonNull<u8>>, 4>::from_array(core::array::from_fn(|lane| {
            core::ptr::addr_of!(values[lane])
        }));

    // SAFETY: every pointer addresses a live, initialized Option in the array.
    let some = unsafe { simd_ptr_matches(pointers, |value| value.is_some()) };
    assert_eq!(some.to_array(), [false, true, false, true]);
}
