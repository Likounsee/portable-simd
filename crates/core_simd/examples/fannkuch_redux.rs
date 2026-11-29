#![feature(portable_simd)]

//! Fannkuch Redux: evaluate four independent permutation flip sequences in parallel.
//! Run with: cargo test -p core_simd --example fannkuch_redux

use core_simd::simd::prelude::*;

const LANES: usize = 4;
const MAX_N: usize = 14;

/// Advance the permutation using the counter/rotation order from Fannkuch Redux.
fn advance_permutation(permutation: &mut [u8], counters: &mut [usize]) {
    for index in 1..permutation.len() {
        permutation[..=index].rotate_left(1);
        if counters[index] >= index {
            counters[index] = 0;
        } else {
            counters[index] += 1;
            break;
        }
    }
}

/// Count prefix reversals for four independent permutations at once.
///
/// Each SIMD lane owns one permutation. A lane with first element k reverses
/// its prefix through position k; per-lane masks let different permutations
/// take different reversal lengths without scalarizing the permutation state.
fn count_flips_simd(
    permutations: &mut [Simd<u8, LANES>; MAX_N],
    n: usize,
) -> Simd<u32, LANES> {
    let mut flips = Simd::<u32, LANES>::splat(0);
    let mut active = permutations[0].simd_ne(Simd::splat(0));

    while active.any() {
        let first = permutations[0];

        for k in 1..n {
            let lanes = first.simd_eq(Simd::splat(k as u8));
            for left in 0..=(k - 1) / 2 {
                let right = k - left;
                let old_left = permutations[left];
                let old_right = permutations[right];
                permutations[left] = lanes.select(old_right, old_left);
                permutations[right] = lanes.select(old_left, old_right);
            }
        }

        flips = flips + active.select(Simd::splat(1), Simd::splat(0));
        active = permutations[0].simd_ne(Simd::splat(0));
    }

    flips
}

/// Return the fannkuch checksum and maximum flip count for n in 1..=14.
///
/// Permutation generation and checksum ordering are scalar; the expensive
/// prefix-reversal sequences are evaluated four permutations per SIMD batch.
pub fn fannkuch_redux(n: usize) -> (i32, i32) {
    assert!((1..=MAX_N).contains(&n), "n must be in 1..={MAX_N}");

    let mut permutation: Vec<u8> = (0..n as u8).collect();
    let mut counters = [0_usize; MAX_N];
    let total_permutations = (1..=n as u64).product::<u64>();
    let mut ordinal = 0_u64;
    let mut checksum = 0_i32;
    let mut max_flips = 0_u32;

    while ordinal < total_permutations {
        let mut batch = [[0_u8; LANES]; MAX_N];
        let mut batch_ordinals = [0_u64; LANES];
        let mut valid = [false; LANES];

        for lane in 0..LANES {
            if ordinal >= total_permutations {
                break;
            }

            for position in 0..n {
                batch[position][lane] = permutation[position];
            }
            batch_ordinals[lane] = ordinal;
            valid[lane] = true;
            ordinal += 1;
            if ordinal < total_permutations {
                advance_permutation(&mut permutation, &mut counters);
            }
        }

        let mut vectors: [Simd<u8, LANES>; MAX_N] = core::array::from_fn(|_| Simd::splat(0));
        for position in 0..n {
            vectors[position] = Simd::from_array(batch[position]);
        }

        let flips = count_flips_simd(&mut vectors, n).to_array();
        for lane in 0..LANES {
            if !valid[lane] {
                continue;
            }

            let count = flips[lane] as i32;
            if batch_ordinals[lane] % 2 == 0 {
                checksum += count;
            } else {
                checksum -= count;
            }
            max_flips = max_flips.max(flips[lane]);
        }
    }

    (checksum, max_flips as i32)
}

#[cfg(test)]
fn scalar_reference(n: usize) -> (i32, i32) {
    let mut permutation: Vec<u8> = (0..n as u8).collect();
    let mut counters = [0_usize; MAX_N];
    let total_permutations = (1..=n as u64).product::<u64>();
    let mut checksum = 0_i32;
    let mut max_flips = 0_i32;

    for ordinal in 0..total_permutations {
        let mut current = permutation.clone();
        let mut flips = 0_i32;
        while current[0] != 0 {
            let end = current[0] as usize + 1;
            current[..end].reverse();
            flips += 1;
        }

        if ordinal % 2 == 0 {
            checksum += flips;
        } else {
            checksum -= flips;
        }
        max_flips = max_flips.max(flips);

        if ordinal + 1 < total_permutations {
            advance_permutation(&mut permutation, &mut counters);
        }
    }

    (checksum, max_flips)
}

fn main() {
    let n = std::env::args()
        .nth(1)
        .map(|value| value.parse::<usize>().expect("n must be an integer"))
        .unwrap_or(7);
    let (checksum, max_flips) = fannkuch_redux(n);
    println!("{checksum}\nPfannkuchen({n}) = {max_flips}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_fannkuch_redux_result_for_seven() {
        assert_eq!(fannkuch_redux(7), (228, 16));
    }

    #[test]
    fn known_fannkuch_redux_result_for_nine() {
        assert_eq!(fannkuch_redux(9), (8629, 30));
    }

    #[test]
    fn matches_scalar_reference_across_small_permutation_spaces() {
        // n=9 adds a larger permutation space while remaining practical for CI.
        for n in 1..=9 {
            assert_eq!(
                fannkuch_redux(n),
                scalar_reference(n),
                "fannkuch result differs for n={n}",
            );
        }
    }

    #[test]
    fn handles_partial_final_batches() {
        for n in [2, 3, 4, 5] {
            assert_eq!(fannkuch_redux(n), scalar_reference(n));
        }
    }

    #[test]
    #[should_panic(expected = "n must be in 1..=14")]
    fn rejects_zero_length_permutations() {
        fannkuch_redux(0);
    }
}
