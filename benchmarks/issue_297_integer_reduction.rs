#![feature(portable_simd)]

//! Reproducer for upstream portable-simd issue #297.
//!
//! Compares the three accumulation strategies from the report for f64, i64,
//! and u64: scalar lane accumulation, SIMD accumulation followed by one
//! horizontal reduction, and one horizontal reduction per input vector.
//!
//! Build this standalone benchmark against the same nightly/core_simd build
//! used by the project, then run with `RUSTFLAGS="-C target-cpu=native"`.
//! Record rustc -Vv and the CPU model alongside the results; timings are
//! intentionally not asserted because they are hardware/compiler dependent.

use core_simd::simd::{
    Simd,
    num::{SimdFloat, SimdInt, SimdUint},
};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

const LANES: usize = 8;
const ITERATIONS: u32 = 40;

fn scalar_u64(values: &[u64]) -> u64 {
    values.iter().copied().fold(0, u64::wrapping_add)
}

fn simd_accumulate_u64(values: &[u64]) -> u64 {
    assert_eq!(values.len() % LANES, 0);
    let mut sum = Simd::<u64, LANES>::splat(0);
    for chunk in values.chunks_exact(LANES) {
        sum += Simd::from_array(chunk.try_into().unwrap());
    }
    sum.reduce_sum()
}

fn reduce_each_u64(values: &[u64]) -> u64 {
    assert_eq!(values.len() % LANES, 0);
    values.chunks_exact(LANES).fold(0, |sum, chunk| {
        sum.wrapping_add(Simd::<u64, LANES>::from_array(chunk.try_into().unwrap()).reduce_sum())
    })
}

fn scalar_i64(values: &[i64]) -> i64 {
    values.iter().copied().fold(0, i64::wrapping_add)
}

fn simd_accumulate_i64(values: &[i64]) -> i64 {
    assert_eq!(values.len() % LANES, 0);
    let mut sum = Simd::<i64, LANES>::splat(0);
    for chunk in values.chunks_exact(LANES) {
        sum += Simd::from_array(chunk.try_into().unwrap());
    }
    sum.reduce_sum()
}

fn reduce_each_i64(values: &[i64]) -> i64 {
    assert_eq!(values.len() % LANES, 0);
    values.chunks_exact(LANES).fold(0, |sum, chunk| {
        sum.wrapping_add(Simd::<i64, LANES>::from_array(chunk.try_into().unwrap()).reduce_sum())
    })
}

fn scalar_f64(values: &[f64]) -> f64 {
    values.iter().copied().sum()
}

fn simd_accumulate_f64(values: &[f64]) -> f64 {
    assert_eq!(values.len() % LANES, 0);
    let mut sum = Simd::<f64, LANES>::splat(0.0);
    for chunk in values.chunks_exact(LANES) {
        sum += Simd::from_array(chunk.try_into().unwrap());
    }
    sum.reduce_sum()
}

fn reduce_each_f64(values: &[f64]) -> f64 {
    assert_eq!(values.len() % LANES, 0);
    values.chunks_exact(LANES).fold(0.0, |sum, chunk| {
        sum + Simd::<f64, LANES>::from_array(chunk.try_into().unwrap()).reduce_sum()
    })
}

const SAMPLES: usize = 5;
const WARMUP_ITERATIONS: u32 = 3;

type Reduction<T> = fn(&[T]) -> T;

fn elapsed<T: Copy>(values: &[T], operation: Reduction<T>) -> Duration {
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        black_box(operation(black_box(values)));
    }
    start.elapsed()
}

fn benchmark<T: Copy>(title: &str, values: &[T], strategies: [(&str, Reduction<T>); 3]) {
    // Warm up every implementation before collecting measurements.
    for (_, operation) in strategies.iter().copied() {
        for _ in 0..WARMUP_ITERATIONS {
            black_box(operation(black_box(values)));
        }
    }

    // Rotate execution order between samples to reduce systematic bias from
    // CPU frequency changes, thermal state, and cache/order effects.
    let mut samples = [[Duration::ZERO; SAMPLES]; 3];
    for sample in 0..SAMPLES {
        for offset in 0..strategies.len() {
            let index = (sample + offset) % strategies.len();
            samples[index][sample] = elapsed(values, strategies[index].1);
        }
    }

    println!("\n{title}:");
    for (index, (name, _)) in strategies.iter().copied().enumerate() {
        let mut timings = samples[index];
        timings.sort_unstable();
        let min = timings[0];
        let median = timings[SAMPLES / 2];
        let max = timings[SAMPLES - 1];
        let to_ns_per_iteration =
            |duration: Duration| duration.as_nanos() as f64 / f64::from(ITERATIONS);
        println!(
            "{name:28} median {:>10.3} ns/iteration (min {:>10.3}, max {:>10.3})",
            to_ns_per_iteration(median),
            to_ns_per_iteration(min),
            to_ns_per_iteration(max),
        );
    }
}

fn main() {
    // Divisible by eight, as in the upstream report.
    let u64_values: Vec<u64> = (0..1_024_000).map(|n| (n % 97) as u64).collect();
    let i64_values: Vec<i64> = (0..1_024_000).map(|n| (n % 97) as i64 - 48).collect();
    let f64_values: Vec<f64> = (0..1_024_000).map(|n| n as f64).collect();

    assert_eq!(scalar_u64(&u64_values), simd_accumulate_u64(&u64_values));
    assert_eq!(scalar_u64(&u64_values), reduce_each_u64(&u64_values));
    assert_eq!(scalar_i64(&i64_values), simd_accumulate_i64(&i64_values));
    assert_eq!(scalar_i64(&i64_values), reduce_each_i64(&i64_values));
    // These inputs are consecutive integers whose total and every partial
    // sum remain below 2^53. All three accumulation orders are therefore exact
    // in f64, so equality is a valid correctness check for this benchmark data.
    let scalar_f64_result = scalar_f64(&f64_values);
    assert_eq!(simd_accumulate_f64(&f64_values), scalar_f64_result);
    assert_eq!(reduce_each_f64(&f64_values), scalar_f64_result);

    println!("portable-simd issue #297: integer/floating reduction strategies");
    println!(
        "elements={}, lanes={LANES}, iterations={ITERATIONS}",
        u64_values.len()
    );
    benchmark(
        "u64",
        &u64_values,
        [
            ("scalar", scalar_u64),
            ("SIMD accumulate + reduce", simd_accumulate_u64),
            ("reduce each vector", reduce_each_u64),
        ],
    );
    benchmark(
        "i64",
        &i64_values,
        [
            ("scalar", scalar_i64),
            ("SIMD accumulate + reduce", simd_accumulate_i64),
            ("reduce each vector", reduce_each_i64),
        ],
    );
    benchmark(
        "f64",
        &f64_values,
        [
            ("scalar", scalar_f64),
            ("SIMD accumulate + reduce", simd_accumulate_f64),
            ("reduce each vector", reduce_each_f64),
        ],
    );
}
