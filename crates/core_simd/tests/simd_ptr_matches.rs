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

#[test]
fn matches_all_64_pointer_lanes_in_order() {
    let values: [u32; 64] = core::array::from_fn(|lane| lane as u32);
    let pointers = Simd::<*const u32, 64>::from_array(core::array::from_fn(|lane| {
        core::ptr::addr_of!(values[lane])
    }));
    let mut visited = [usize::MAX; 64];
    let mut next = 0;

    // SAFETY: every pointer addresses one initialized element in values,
    // which remains alive and immutably borrowed for the complete call.
    let matches = unsafe {
        simd_ptr_matches(pointers, |value| {
            visited[next] = *value as usize;
            next += 1;
            *value % 3 == 0
        })
    };

    assert_eq!(next, 64);
    assert_eq!(visited, core::array::from_fn(|lane| lane));
    assert_eq!(
        matches.to_array(),
        core::array::from_fn(|lane| lane % 3 == 0),
    );
}

mod all_lane_counts {
    use super::*;

    test_helpers::test_lanes! {
        fn enum_pattern_matching_covers_every_supported_lane_count<const LANES: usize>() {
            let messages: [Message; LANES] = core::array::from_fn(|lane| match lane % 3 {
                0 => Message::Empty,
                1 => Message::Number(lane as u32),
                _ => Message::Text("payload"),
            });
            let pointers = Simd::<*const Message, LANES>::from_array(
                core::array::from_fn(|lane| core::ptr::addr_of!(messages[lane])),
            );

            // SAFETY: every lane points to a live, initialized Message.
            let numbers = unsafe {
                simd_ptr_matches(pointers, |message| matches!(message, Message::Number(_)))
            };
            assert_eq!(
                numbers.to_array(),
                core::array::from_fn(|lane| lane % 3 == 1),
                "LANES={LANES}",
            );
        }
    }
}

#[test]
fn matching_allows_repeated_shared_pointers() {
    let value = 42_u32;
    let pointers = Simd::<*const u32, 64>::splat(&value);
    let mut calls = 0;

    // SAFETY: all lanes point to the same live value; shared aliasing is valid.
    let matches = unsafe {
        simd_ptr_matches(pointers, |value| {
            calls += 1;
            *value == 42
        })
    };

    assert_eq!(calls, 64);
    assert_eq!(matches.to_array(), [true; 64]);
}
