#![feature(portable_simd)]
use core_simd::simd::{Mask, Simd, Swizzle};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::*;

#[cfg(target_arch = "wasm32")]
wasm_bindgen_test_configure!(run_in_browser);

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
fn dynamic_get_set() {
    let mut vector = Simd::from_array([10_u32, 20, 30, 40]);
    let index = core::hint::black_box(2usize);

    assert_eq!(vector.get(index), 30);
    vector.set(index, 99);
    assert_eq!(vector.to_array(), [10, 20, 99, 40]);

    let index = core::hint::black_box(3usize);
    // SAFETY: index is less than the four lanes in the vector.
    assert_eq!(unsafe { vector.get_unchecked(index) }, 40);
    // SAFETY: index is less than the four lanes in the vector.
    unsafe { vector.set_unchecked(index, 77) };
    assert_eq!(vector.to_array(), [10, 20, 99, 77]);
}

fn check_dynamic_get_checked<const N: usize>() {
    let vector: Simd<u32, N> = Simd::from_array(core::array::from_fn(|lane| lane as u32 * 3 + 1));

    for lane in 0..N {
        assert_eq!(vector.get_checked(lane), Some(lane as u32 * 3 + 1));
    }

    assert_eq!(vector.get_checked(N), None);
    assert_eq!(vector.get_checked(usize::MAX), None);
}

#[test]
fn dynamic_get_checked_handles_all_supported_lane_widths() {
    check_dynamic_get_checked::<1>();
    check_dynamic_get_checked::<2>();
    check_dynamic_get_checked::<4>();
    check_dynamic_get_checked::<8>();
    check_dynamic_get_checked::<16>();
    check_dynamic_get_checked::<32>();
    check_dynamic_get_checked::<64>();
}

fn check_dynamic_get_set<const N: usize>() {
    let mut vector: Simd<u32, N> = Simd::from_array(core::array::from_fn(|lane| lane as u32));
    let index = core::hint::black_box(N - 1);

    assert_eq!(vector.get(index), (N - 1) as u32);
    vector.set(index, 1234);
    assert_eq!(vector.get(index), 1234);
    assert_eq!(vector.get_checked(index), Some(1234));
}

#[test]
fn dynamic_get_set_handles_all_supported_lane_widths() {
    check_dynamic_get_set::<1>();
    check_dynamic_get_set::<2>();
    check_dynamic_get_set::<4>();
    check_dynamic_get_set::<8>();
    check_dynamic_get_set::<16>();
    check_dynamic_get_set::<32>();
    check_dynamic_get_set::<64>();
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn dynamic_get_checks_bounds() {
    let vector = Simd::from_array([1_u32, 2, 3, 4]);
    let _ = vector.get(4);
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn dynamic_set_checks_bounds() {
    let mut vector = Simd::from_array([1_u32, 2, 3, 4]);
    vector.set(4, 5);
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
fn swizzle() {
    struct Index;
    impl Swizzle<4> for Index {
        const INDEX: [usize; 4] = [2, 1, 3, 0];
    }
    impl Swizzle<2> for Index {
        const INDEX: [usize; 2] = [1, 1];
    }

    let vector = Simd::from_array([2, 4, 1, 9]);
    assert_eq!(Index::swizzle(vector).to_array(), [1, 4, 9, 2]);
    assert_eq!(Index::swizzle(vector).to_array(), [4, 4]);
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
fn reverse() {
    let a = Simd::from_array([1, 2, 3, 4]);
    assert_eq!(a.reverse().to_array(), [4, 3, 2, 1]);
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
fn align_elements() {
    let a = Simd::from_array([0, 1, 2, 3]);
    let b = Simd::from_array([4, 5, 6, 7]);

    assert_eq!(a.align_elements::<0>(b).to_array(), [0, 1, 2, 3]);
    assert_eq!(a.align_elements::<1>(b).to_array(), [1, 2, 3, 4]);
    assert_eq!(a.align_elements::<2>(b).to_array(), [2, 3, 4, 5]);
    assert_eq!(a.align_elements::<3>(b).to_array(), [3, 4, 5, 6]);
    assert_eq!(a.align_elements::<4>(b).to_array(), [4, 5, 6, 7]);
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
fn rotate() {
    let a = Simd::from_array([1, 2, 3, 4]);
    assert_eq!(a.rotate_elements_left::<0>().to_array(), [1, 2, 3, 4]);
    assert_eq!(a.rotate_elements_left::<1>().to_array(), [2, 3, 4, 1]);
    assert_eq!(a.rotate_elements_left::<2>().to_array(), [3, 4, 1, 2]);
    assert_eq!(a.rotate_elements_left::<3>().to_array(), [4, 1, 2, 3]);
    assert_eq!(a.rotate_elements_left::<4>().to_array(), [1, 2, 3, 4]);
    assert_eq!(a.rotate_elements_left::<5>().to_array(), [2, 3, 4, 1]);
    assert_eq!(a.rotate_elements_right::<0>().to_array(), [1, 2, 3, 4]);
    assert_eq!(a.rotate_elements_right::<1>().to_array(), [4, 1, 2, 3]);
    assert_eq!(a.rotate_elements_right::<2>().to_array(), [3, 4, 1, 2]);
    assert_eq!(a.rotate_elements_right::<3>().to_array(), [2, 3, 4, 1]);
    assert_eq!(a.rotate_elements_right::<4>().to_array(), [1, 2, 3, 4]);
    assert_eq!(a.rotate_elements_right::<5>().to_array(), [4, 1, 2, 3]);
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
fn rotate_runtime() {
    let vector = Simd::from_array([0, 1, 2, 3]);
    let amount = core::hint::black_box(2usize);
    assert_eq!(
        vector.rotate_elements_left_dyn(amount).to_array(),
        [2, 3, 0, 1]
    );
    assert_eq!(
        vector.rotate_elements_right_dyn(amount).to_array(),
        [2, 3, 0, 1]
    );
    assert_eq!(vector.rotate_elements_left_dyn(0).to_array(), [0, 1, 2, 3]);
    assert_eq!(vector.rotate_elements_right_dyn(4).to_array(), [0, 1, 2, 3]);
    assert_eq!(vector.rotate_elements_left_dyn(5).to_array(), [1, 2, 3, 0]);
    assert_eq!(vector.rotate_elements_right_dyn(5).to_array(), [3, 0, 1, 2]);
    assert_eq!(
        vector.rotate_elements_left_dyn(usize::MAX).to_array(),
        [3, 0, 1, 2]
    );
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
fn shift() {
    let a = Simd::from_array([1, 2, 3, 4]);
    assert_eq!(a.shift_elements_left::<0>(0).to_array(), [1, 2, 3, 4]);
    assert_eq!(a.shift_elements_left::<1>(0).to_array(), [2, 3, 4, 0]);
    assert_eq!(a.shift_elements_left::<2>(9).to_array(), [3, 4, 9, 9]);
    assert_eq!(a.shift_elements_left::<3>(8).to_array(), [4, 8, 8, 8]);
    assert_eq!(a.shift_elements_left::<4>(7).to_array(), [7, 7, 7, 7]);
    assert_eq!(a.shift_elements_left::<5>(6).to_array(), [6, 6, 6, 6]);
    assert_eq!(
        a.shift_elements_left::<{ usize::MAX }>(5).to_array(),
        [5, 5, 5, 5]
    );
    assert_eq!(a.shift_elements_right::<0>(0).to_array(), [1, 2, 3, 4]);
    assert_eq!(a.shift_elements_right::<1>(0).to_array(), [0, 1, 2, 3]);
    assert_eq!(a.shift_elements_right::<2>(-1).to_array(), [-1, -1, 1, 2]);
    assert_eq!(a.shift_elements_right::<3>(-2).to_array(), [-2, -2, -2, 1]);
    assert_eq!(a.shift_elements_right::<4>(-3).to_array(), [-3, -3, -3, -3]);
    assert_eq!(a.shift_elements_right::<5>(-4).to_array(), [-4, -4, -4, -4]);
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
fn interleave() {
    let a = Simd::from_array([0, 1, 2, 3, 4, 5, 6, 7]);
    let b = Simd::from_array([8, 9, 10, 11, 12, 13, 14, 15]);
    let (lo, hi) = a.interleave(b);
    assert_eq!(lo.to_array(), [0, 8, 1, 9, 2, 10, 3, 11]);
    assert_eq!(hi.to_array(), [4, 12, 5, 13, 6, 14, 7, 15]);
    let (even, odd) = lo.deinterleave(hi);
    assert_eq!(even, a);
    assert_eq!(odd, b);
}

// portable-simd#298
#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
fn interleave_one() {
    let a = Simd::from_array([0]);
    let b = Simd::from_array([1]);
    let (lo, hi) = a.interleave(b);
    assert_eq!(lo.to_array(), [0]);
    assert_eq!(hi.to_array(), [1]);
    let (even, odd) = lo.deinterleave(hi);
    assert_eq!(even, a);
    assert_eq!(odd, b);
}

/// Regression coverage for portable-simd#486.
///
/// The unchecked variant requires every index to be in bounds or to have
/// its most significant bit set. Such out-of-bounds indices must produce zero.
#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
fn swizzle_dyn_unchecked_zeroes_high_bit_indices_u8x16() {
    let bytes = Simd::from_array(core::array::from_fn(|i| i as u8));
    let indices = Simd::from_array([
        0, 15, 128, 255, 1, 14, 129, 254, 2, 13, 130, 253, 3, 12, 131, 252,
    ]);

    assert_eq!(
        bytes.swizzle_dyn_unchecked(indices).to_array(),
        [0, 15, 0, 0, 1, 14, 0, 0, 2, 13, 0, 0, 3, 12, 0, 0]
    );
}

/// The same contract must hold when the implementation splits a 32-byte
/// vector into narrower native-width shuffles.
#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
fn swizzle_dyn_unchecked_zeroes_high_bit_indices_u8x32() {
    let bytes = Simd::from_array(core::array::from_fn(|i| i as u8));
    let indices = Simd::from_array([
        0, 31, 128, 255, 1, 30, 129, 254, 2, 29, 130, 253, 3, 28, 131, 252, 4, 27, 132, 251, 5, 26,
        133, 250, 6, 25, 134, 249, 7, 24, 135, 248,
    ]);

    assert_eq!(
        bytes.swizzle_dyn_unchecked(indices).to_array(),
        [
            0, 31, 0, 0, 1, 30, 0, 0, 2, 29, 0, 0, 3, 28, 0, 0, 4, 27, 0, 0, 5, 26, 0, 0, 6, 25, 0,
            0, 7, 24, 0, 0,
        ]
    );
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
fn split_vector_into_equal_halves() {
    let vector = Simd::from_array([0, 1, 2, 3, 4, 5, 6, 7]);
    let [low, high] = vector.split::<4>();
    assert_eq!(low.to_array(), [0, 1, 2, 3]);
    assert_eq!(high.to_array(), [4, 5, 6, 7]);

    let vector = Simd::from_array([10, 20, 30, 40]);
    let [low, high] = vector.split::<2>();
    assert_eq!(low.to_array(), [10, 20]);
    assert_eq!(high.to_array(), [30, 40]);
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
fn concatenate_equal_width_vectors() {
    let first = Simd::from_array([0, 1, 2, 3]);
    let second = Simd::from_array([4, 5, 6, 7]);
    let combined = first.concat::<8, 4>(second);
    assert_eq!(combined.to_array(), [0, 1, 2, 3, 4, 5, 6, 7]);
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
fn xor_index_swizzles() {
    let vector = Simd::from_array([0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(
        vector.swizzle_to_xor_indices::<1>().to_array(),
        [1, 0, 3, 2, 5, 4, 7, 6]
    );
    assert_eq!(
        vector.swizzle_to_xor_indices::<2>().to_array(),
        [2, 3, 0, 1, 6, 7, 4, 5]
    );
    assert_eq!(
        vector.swizzle_to_xor_indices::<4>().to_array(),
        [4, 5, 6, 7, 0, 1, 2, 3]
    );
    assert_eq!(
        vector.swizzle_to_xor_indices::<3>().to_array(),
        [3, 2, 1, 0, 7, 6, 5, 4]
    );
}

// Regression test for rust-lang/portable-simd#292: an unrelated const-generic
// lane-count bound on the enclosing type must not make the fixed input width
// of simd_swizzle! infer as the outer LANES parameter.
// The standard library's LaneCount/SupportedLaneCount markers are not
// publicly nameable from an integration test. Use a local const-generic marker
// with the same shape so this regression still checks that an unrelated bound
// on the enclosing impl does not leak into simd_swizzle!'s fixed input width.
// The marker exists only to reproduce an unrelated const-generic bound; it
// intentionally has no runtime use in this integration test.
#[allow(dead_code)]
trait SupportedTestLaneCount {}
impl SupportedTestLaneCount for [(); 4] {}

struct SwizzleWithUnrelatedLaneBound<const LANES: usize>;

impl<const LANES: usize> SwizzleWithUnrelatedLaneBound<LANES>
where
    [(); LANES]: SupportedTestLaneCount,
{
    fn reorder(input: Simd<usize, 4>) -> Simd<usize, 4> {
        core_simd::simd::simd_swizzle!(input, [1, 3, 0, 2])
    }
}

#[test]
fn simd_swizzle_inference_ignores_unrelated_outer_lane_bound() {
    let input = Simd::from_array([10_usize, 11, 12, 13]);
    let output = SwizzleWithUnrelatedLaneBound::<4>::reorder(input);
    assert_eq!(output.to_array(), [11, 13, 10, 12]);
}


#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
fn mask_rotate_runtime() {
    let mask = Mask::<i32, 4>::from_array([true, false, false, true]);

    assert_eq!(
        mask.rotate_elements_left::<1>().to_array(),
        [false, false, true, true]
    );
    assert_eq!(
        mask.rotate_elements_right::<1>().to_array(),
        [true, true, false, false]
    );
    assert_eq!(
        mask.rotate_elements_left::<5>().to_array(),
        [false, false, true, true]
    );
    assert_eq!(
        mask.rotate_elements_right::<{ usize::MAX }>().to_array(),
        [false, false, true, true]
    );
    assert_eq!(
        mask.rotate_elements_left_dyn(1).to_array(),
        [false, false, true, true]
    );
    assert_eq!(
        mask.rotate_elements_right_dyn(1).to_array(),
        [true, true, false, false]
    );
    assert_eq!(
        mask.rotate_elements_left_dyn(4).to_array(),
        [true, false, false, true]
    );
    assert_eq!(
        mask.rotate_elements_right_dyn(5).to_array(),
        [true, true, false, false]
    );
    assert_eq!(
        mask.rotate_elements_left_dyn(usize::MAX).to_array(),
        [true, true, false, false]
    );
}

test_helpers::test_lanes! {
    fn mask_rotations_cover_supported_lane_widths<const LANES: usize>() {
        let values: [bool; LANES] = core::array::from_fn(|lane| lane % 3 == 1);
        let mask = Mask::<i32, LANES>::from_array(values);

        for offset in [0, 1, LANES, LANES + 1, usize::MAX] {
            let amount = offset % LANES;
            let expected_left =
                core::array::from_fn(|lane| values[(lane + amount) % LANES]);
            let expected_right =
                core::array::from_fn(|lane| values[(lane + LANES - amount) % LANES]);

            assert_eq!(
                mask.rotate_elements_left_dyn(offset).to_array(),
                expected_left,
                "dynamic left rotation: LANES={LANES}, offset={offset}"
            );
            assert_eq!(
                mask.rotate_elements_right_dyn(offset).to_array(),
                expected_right,
                "dynamic right rotation: LANES={LANES}, offset={offset}"
            );
        }

        assert_eq!(
            mask.rotate_elements_left::<1>().to_array(),
            core::array::from_fn(|lane| values[(lane + 1) % LANES]),
            "const left rotation: LANES={LANES}"
        );
        assert_eq!(
            mask.rotate_elements_right::<1>().to_array(),
            core::array::from_fn(|lane| values[(lane + LANES - 1) % LANES]),
            "const right rotation: LANES={LANES}"
        );
    }
}
