#![feature(portable_simd)]

//! Code-generation reproducer for upstream portable-simd issue #426.
//!
//! Compares scalar four-element kernels with equivalent f32x4 portable-SIMD
//! kernels. Inspect optimized LLVM IR and assembly on the x86-64 SSE2 baseline;
//! the scalar versions are deliberately simple so LLVM's auto-vectorizer can
//! be evaluated against the explicit SIMD API.

use core_simd::simd::{Simd, num::SimdFloat};

macro_rules! scalar_probe {
    ($name:ident, $op:expr) => {
        #[inline(never)]
        #[unsafe(no_mangle)]
        pub fn $name(lhs: [f32; 4], rhs: [f32; 4]) -> [f32; 4] {
            core::array::from_fn(|lane| $op(lhs[lane], rhs[lane]))
        }
    };
}

macro_rules! simd_probe {
    ($name:ident, $op:expr) => {
        #[inline(never)]
        #[unsafe(no_mangle)]
        pub fn $name(lhs: Simd<f32, 4>, rhs: Simd<f32, 4>) -> Simd<f32, 4> {
            ($op)(lhs, rhs)
        }
    };
}

scalar_probe!(issue_426_scalar_add, |a: f32, b: f32| a + b);
scalar_probe!(issue_426_scalar_sub, |a: f32, b: f32| a - b);
scalar_probe!(issue_426_scalar_mul, |a: f32, b: f32| a * b);
scalar_probe!(issue_426_scalar_div, |a: f32, b: f32| a / b);
scalar_probe!(issue_426_scalar_mul_add, |a: f32, b: f32| a
    .mul_add(0.75, b));
scalar_probe!(issue_426_scalar_mul_add_relaxed, |a: f32, b: f32| a * 0.75
    + b);

simd_probe!(issue_426_simd_add, |a, b| a + b);
simd_probe!(issue_426_simd_sub, |a, b| a - b);
simd_probe!(issue_426_simd_mul, |a, b| a * b);
simd_probe!(issue_426_simd_div, |a, b| a / b);
#[inline(never)]
#[unsafe(no_mangle)]
pub fn issue_426_simd_mul_add(lhs: Simd<f32, 4>, rhs: Simd<f32, 4>) -> Simd<f32, 4> {
    lhs.mul_add_relaxed(Simd::splat(0.75), rhs)
}

/// Strictly fused SIMD counterpart to the scalar fused multiply-add reference.
#[inline(never)]
#[unsafe(no_mangle)]
pub fn issue_426_simd_mul_add_fused(lhs: Simd<f32, 4>, rhs: Simd<f32, 4>) -> Simd<f32, 4> {
    lhs.mul_add(Simd::splat(0.75), rhs)
}

fn assert_float_lanes_match(expected: [f32; 4], actual: [f32; 4]) {
    for lane in 0..4 {
        if expected[lane].is_nan() {
            // NaN payloads and signs are not part of this arithmetic contract.
            assert!(actual[lane].is_nan(), "lane {lane}: {actual:?}");
        } else if expected[lane] == 0.0 {
            // Preserve the sign of zero when comparing the exact finite result.
            assert_eq!(
                actual[lane].to_bits(),
                expected[lane].to_bits(),
                "lane {lane}"
            );
        } else {
            assert_eq!(actual[lane], expected[lane], "lane {lane}");
        }
    }
}

fn assert_float_lanes_match_either(fused: [f32; 4], unfused: [f32; 4], actual: [f32; 4]) {
    for lane in 0..4 {
        let matches_fused = if fused[lane].is_nan() {
            actual[lane].is_nan()
        } else {
            actual[lane].to_bits() == fused[lane].to_bits()
        };
        let matches_unfused = if unfused[lane].is_nan() {
            actual[lane].is_nan()
        } else {
            actual[lane].to_bits() == unfused[lane].to_bits()
        };
        assert!(
            matches_fused || matches_unfused,
            "lane {lane}: relaxed result {actual:?} is neither fused {fused:?} nor unfused {unfused:?}",
        );
    }
}

fn main() {
    let lhs = [1.25, -2.5, 0.0, 17.0];
    let rhs = [3.0, 4.0, -0.0, 0.125];
    let a = Simd::<f32, 4>::from_array(lhs);
    let b = Simd::<f32, 4>::from_array(rhs);

    assert_float_lanes_match(
        issue_426_scalar_add(lhs, rhs),
        issue_426_simd_add(a, b).to_array(),
    );
    assert_float_lanes_match(
        issue_426_scalar_sub(lhs, rhs),
        issue_426_simd_sub(a, b).to_array(),
    );
    assert_float_lanes_match(
        issue_426_scalar_mul(lhs, rhs),
        issue_426_simd_mul(a, b).to_array(),
    );
    assert_float_lanes_match(
        issue_426_scalar_div(lhs, rhs),
        issue_426_simd_div(a, b).to_array(),
    );
    // Compare fused scalar and SIMD operations with identical rounding contracts.
    assert_float_lanes_match(
        issue_426_scalar_mul_add(lhs, rhs),
        issue_426_simd_mul_add_fused(a, b).to_array(),
    );

    // Relaxed SIMD FMA may legally choose either fused or separate rounding.
    assert_float_lanes_match_either(
        issue_426_scalar_mul_add(lhs, rhs),
        issue_426_scalar_mul_add_relaxed(lhs, rhs),
        issue_426_simd_mul_add(a, b).to_array(),
    );
}
