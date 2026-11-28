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
const ITERATIONS: u32 = 200;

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
    values
        .chunks_exact(LANES)
        .fold(0.0, |sum, chunk| {
            sum + Simd::<f64, LANES>::from_array(chunk.try_into().unwrap()).reduce_sum()
        })
}

fn measure_u64(label: &str, values: &[u64], mut f: impl FnMut(&[u64]) -> u64) -> Duration {
    let start = Instant::now();
    let mut checksum = 0_u64;
    for _ in 0..ITERATIONS {
        checksum = checksum.wrapping_add(black_box(f(black_box(values))));
    }
    black_box(checksum);
    let elapsed = start.elapsed();
    println!("{label:28} {:>10.3} ns/iteration", elapsed.as_nanos() as f64 / f64::from(ITERATIONS));
    elapsed
}

fn measure_i64(label: &str, values: &[i64], mut f: impl FnMut(&[i64]) -> i64) -> Duration {
    let start = Instant::now();
    let mut checksum = 0_i64;
    for _ in 0..ITERATIONS {
        checksum = checksum.wrapping_add(black_box(f(black_box(values))));
    }
    black_box(checksum);
    let elapsed = start.elapsed();
    println!("{label:28} {:>10.3} ns/iteration", elapsed.as_nanos() as f64 / f64::from(ITERATIONS));
    elapsed
}

fn measure_f64(label: &str, values: &[f64], mut f: impl FnMut(&[f64]) -> f64) -> Duration {
    let start = Instant::now();
    let mut checksum = 0.0_f64;
    for _ in 0..ITERATIONS {
        checksum += black_box(f(black_box(values)));
    }
    black_box(checksum);
    let elapsed = start.elapsed();
    println!("{label:28} {:>10.3} ns/iteration", elapsed.as_nanos() as f64 / f64::from(ITERATIONS));
    elapsed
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
    // Floating-point reduction order differs between scalar and SIMD strategies;
    // only check that these finite inputs produce finite results, not bitwise parity.
    assert!(simd_accumulate_f64(&f64_values).is_finite());
    assert!(reduce_each_f64(&f64_values).is_finite());

    println!("portable-simd issue #297: integer/floating reduction strategies");
    println!("elements={}, lanes={LANES}, iterations={ITERATIONS}", u64_values.len());
    println!("\nu64:");
    measure_u64("scalar", &u64_values, scalar_u64);
    measure_u64("SIMD accumulate + reduce", &u64_values, simd_accumulate_u64);
    measure_u64("reduce each vector", &u64_values, reduce_each_u64);
    println!("\ni64:");
    measure_i64("scalar", &i64_values, scalar_i64);
    measure_i64("SIMD accumulate + reduce", &i64_values, simd_accumulate_i64);
    measure_i64("reduce each vector", &i64_values, reduce_each_i64);
    println!("\nf64:");
    measure_f64("scalar", &f64_values, scalar_f64);
    measure_f64("SIMD accumulate + reduce", &f64_values, simd_accumulate_f64);
    measure_f64("reduce each vector", &f64_values, reduce_each_f64);
}
