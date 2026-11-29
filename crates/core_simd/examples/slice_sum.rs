#![feature(portable_simd)]

//! Sum an arbitrary-length slice with portable SIMD.
//! Run with: cargo test -p core_simd --example slice_sum

use core_simd::simd::num::SimdUint;
use core_simd::simd::Simd;

const LANES: usize = 8;

/// Sum a slice using eight-lane vectors and a scalar tail.
///
/// The operation uses wrapping addition, matching the SIMD integer reduction
/// semantics for all possible u64 inputs.
pub fn simd_sum(values: &[u64]) -> u64 {
    let vector_len = values.len() / LANES * LANES;
    let (vectors, tail) = values.split_at(vector_len);
    let mut total = 0_u64;

    for chunk in vectors.chunks_exact(LANES) {
        let lanes = Simd::<u64, LANES>::from_array(
            core::array::from_fn(|lane| chunk[lane]),
        );
        total = total.wrapping_add(lanes.reduce_sum());
    }

    tail.iter()
        .copied()
        .fold(total, u64::wrapping_add)
}

fn scalar_sum(values: &[u64]) -> u64 {
    values.iter().copied().fold(0, u64::wrapping_add)
}

fn main() {
    let values: Vec<u64> = (0..10_003).map(|value| (value % 97) as u64).collect();
    let expected = scalar_sum(&values);
    let actual = simd_sum(&values);
    assert_eq!(actual, expected);

    println!(
        "portable SIMD sum: {actual} ({} elements, {LANES} lanes)",
        values.len()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_scalar_for_empty_short_and_tail_lengths() {
        let values: Vec<u64> = (0..=LANES * 4 + 3)
            .map(|index| (index * 17 % 101) as u64)
            .collect();

        for len in 0..=values.len() {
            assert_eq!(
                simd_sum(&values[..len]),
                scalar_sum(&values[..len]),
                "sum mismatch for length {len}",
            );
        }
    }

    #[test]
    fn wraps_at_u64_boundary_like_scalar_reference() {
        let values = [
            u64::MAX,
            1,
            u64::MAX - 1,
            3,
            0,
            u64::MAX,
            7,
            11,
            13,
        ];
        assert_eq!(simd_sum(&values), scalar_sum(&values));
    }

    #[test]
    fn handles_multiple_full_vectors_and_remainder() {
        let values: Vec<u64> = (0..LANES * 3 + 5)
            .map(|index| (index as u64).pow(2))
            .collect();
        assert_eq!(simd_sum(&values), scalar_sum(&values));
    }
}
