#![feature(portable_simd)]

//! Price European call and put options in four-lane SIMD batches.
//! Run with: cargo test -p core_simd --example options_pricing

use core_simd::simd::prelude::*;
use std_float::StdFloat;

const INV_SQRT_2PI: f32 = 0.398_942_3;
const CDF_P: f32 = 0.231_641_9;
const CDF_B1: f32 = 0.319_381_53;
const CDF_B2: f32 = -0.356_563_78;
const CDF_B3: f32 = 1.781_477_9;
const CDF_B4: f32 = -1.821_256;
const CDF_B5: f32 = 1.330_274_5;

#[derive(Clone, Copy, Debug)]
pub struct OptionInput {
    pub spot: f32,
    pub strike: f32,
    pub rate: f32,
    pub maturity: f32,
    pub volatility: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OptionPrice {
    pub call: f32,
    pub put: f32,
}

/// Approximate the standard normal cumulative distribution function.
///
/// This polynomial approximation is evaluated independently in each SIMD lane.
fn normal_cdf(x: f32x4) -> f32x4 {
    let magnitude = x.abs();
    let t = f32x4::splat(1.0) / (f32x4::splat(1.0) + magnitude * f32x4::splat(CDF_P));
    let polynomial = f32x4::splat(CDF_B5) * t + f32x4::splat(CDF_B4);
    let polynomial = polynomial * t + f32x4::splat(CDF_B3);
    let polynomial = polynomial * t + f32x4::splat(CDF_B2);
    let polynomial = (polynomial * t + f32x4::splat(CDF_B1)) * t;
    let tail = (-f32x4::splat(0.5) * magnitude * magnitude).exp()
        * f32x4::splat(INV_SQRT_2PI)
        * polynomial;
    let positive = f32x4::splat(1.0) - tail;
    x.simd_lt(f32x4::splat(0.0)).select(tail, positive)
}

/// Return call and put prices for four independent contracts.
///
/// Inputs must have positive spot, strike, maturity, and volatility.
fn price_four(
    spot: f32x4,
    strike: f32x4,
    rate: f32x4,
    maturity: f32x4,
    volatility: f32x4,
) -> (f32x4, f32x4) {
    let root_time = maturity.sqrt();
    let sigma_root_time = volatility * root_time;
    let variance = volatility * volatility;
    let d1 = ((spot / strike).ln()
        + (rate + f32x4::splat(0.5) * variance) * maturity)
        / sigma_root_time;
    let d2 = d1 - sigma_root_time;
    let discounted_strike = strike * (-rate * maturity).exp();

    let call = spot * normal_cdf(d1) - discounted_strike * normal_cdf(d2);
    let put = discounted_strike * normal_cdf(-d2) - spot * normal_cdf(-d1);
    (call, put)
}

/// Price any number of contracts, processing four at a time and handling the tail.
pub fn price_batch(inputs: &[OptionInput]) -> Vec<OptionPrice> {
    let mut prices = Vec::with_capacity(inputs.len());
    for chunk_start in (0..inputs.len()).step_by(4) {
        let chunk = &inputs[chunk_start..(chunk_start + 4).min(inputs.len())];
        for contract in chunk {
            assert!(
                contract.spot.is_finite()
                    && contract.spot > 0.0
                    && contract.strike.is_finite()
                    && contract.strike > 0.0
                    && contract.rate.is_finite()
                    && contract.maturity.is_finite()
                    && contract.maturity > 0.0
                    && contract.volatility.is_finite()
                    && contract.volatility > 0.0,
                "spot, strike, rate, maturity, and volatility must be finite; spot, strike, maturity, and volatility must be positive",
            );
        }

        // Valid neutral padding keeps the unused lanes away from log(0) and 0/0.
        let lane = |index: usize, field: fn(&OptionInput) -> f32| {
            chunk.get(index).map_or(1.0, field)
        };
        let spot = f32x4::from_array(core::array::from_fn(|i| lane(i, |x| x.spot)));
        let strike = f32x4::from_array(core::array::from_fn(|i| lane(i, |x| x.strike)));
        let rate = f32x4::from_array(core::array::from_fn(|i| lane(i, |x| x.rate)));
        let maturity = f32x4::from_array(core::array::from_fn(|i| lane(i, |x| x.maturity)));
        let volatility =
            f32x4::from_array(core::array::from_fn(|i| lane(i, |x| x.volatility)));

        let (calls, puts) = price_four(spot, strike, rate, maturity, volatility);
        let calls = calls.to_array();
        let puts = puts.to_array();
        for (call, put) in calls.into_iter().zip(puts).take(chunk.len()) {
            prices.push(OptionPrice { call, put });
        }
    }
    prices
}

#[cfg(test)]
fn normal_cdf_scalar(x: f32) -> f32 {
    let magnitude = x.abs();
    let t = 1.0 / (1.0 + CDF_P * magnitude);
    let polynomial = CDF_B5 * t + CDF_B4;
    let polynomial = polynomial * t + CDF_B3;
    let polynomial = polynomial * t + CDF_B2;
    let polynomial = (polynomial * t + CDF_B1) * t;
    let tail = (-0.5 * magnitude * magnitude).exp() * INV_SQRT_2PI * polynomial;
    if x < 0.0 {
        tail
    } else {
        1.0 - tail
    }
}

#[cfg(test)]
fn price_scalar(input: OptionInput) -> OptionPrice {
    let sigma_root_time = input.volatility * input.maturity.sqrt();
    let d1 = ((input.spot / input.strike).ln()
        + (input.rate + 0.5 * input.volatility * input.volatility) * input.maturity)
        / sigma_root_time;
    let d2 = d1 - sigma_root_time;
    let discounted_strike = input.strike * (-input.rate * input.maturity).exp();
    OptionPrice {
        call: input.spot * normal_cdf_scalar(d1)
            - discounted_strike * normal_cdf_scalar(d2),
        put: discounted_strike * normal_cdf_scalar(-d2)
            - input.spot * normal_cdf_scalar(-d1),
    }
}

fn main() {
    let contracts = [
        OptionInput {
            spot: 100.0,
            strike: 100.0,
            rate: 0.05,
            maturity: 1.0,
            volatility: 0.2,
        },
        OptionInput {
            spot: 100.0,
            strike: 110.0,
            rate: 0.03,
            maturity: 0.5,
            volatility: 0.25,
        },
        OptionInput {
            spot: 80.0,
            strike: 75.0,
            rate: 0.04,
            maturity: 2.0,
            volatility: 0.3,
        },
        OptionInput {
            spot: 120.0,
            strike: 125.0,
            rate: 0.02,
            maturity: 1.5,
            volatility: 0.18,
        },
    ];
    for price in price_batch(&contracts) {
        println!("call: {:.4}, put: {:.4}", price.call, price.put);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() <= 2.0e-5,
            "{actual} != {expected}",
        );
    }

    #[test]
    fn four_lane_prices_match_scalar_reference() {
        let contracts = [
            OptionInput {
                spot: 100.0,
                strike: 100.0,
                rate: 0.05,
                maturity: 1.0,
                volatility: 0.2,
            },
            OptionInput {
                spot: 100.0,
                strike: 110.0,
                rate: 0.03,
                maturity: 0.5,
                volatility: 0.25,
            },
            OptionInput {
                spot: 80.0,
                strike: 75.0,
                rate: 0.04,
                maturity: 2.0,
                volatility: 0.3,
            },
            OptionInput {
                spot: 120.0,
                strike: 125.0,
                rate: 0.02,
                maturity: 1.5,
                volatility: 0.18,
            },
        ];
        let actual = price_batch(&contracts);
        for (actual, input) in actual.into_iter().zip(contracts) {
            let expected = price_scalar(input);
            assert_close(actual.call, expected.call);
            assert_close(actual.put, expected.put);
            assert_close(
                actual.call - actual.put,
                input.spot - input.strike * (-input.rate * input.maturity).exp(),
            );
        }
    }

    #[test]
    fn arbitrary_batch_lengths_preserve_tail_and_empty_input() {
        let source = OptionInput {
            spot: 100.0,
            strike: 95.0,
            rate: 0.025,
            maturity: 0.75,
            volatility: 0.22,
        };
        for length in 0..=13 {
            let contracts = vec![source; length];
            let actual = price_batch(&contracts);
            assert_eq!(actual.len(), length);
            for price in actual {
                let expected = price_scalar(source);
                assert_close(price.call, expected.call);
                assert_close(price.put, expected.put);
            }
        }
    }

    #[test]
    fn at_the_money_reference_price_is_reasonable() {
        let price = price_batch(&[OptionInput {
            spot: 100.0,
            strike: 100.0,
            rate: 0.05,
            maturity: 1.0,
            volatility: 0.2,
        }])[0];
        assert!((price.call - 10.4506).abs() < 0.002);
        assert!((price.put - 5.5735).abs() < 0.002);
    }

    #[test]
    #[should_panic(expected = "must be finite")]
    fn rejects_non_finite_rate() {
        price_batch(&[OptionInput {
            spot: 100.0,
            strike: 100.0,
            rate: f32::INFINITY,
            maturity: 1.0,
            volatility: 0.2,
        }]);
    }

    #[test]
    #[should_panic(expected = "must be positive")]
    fn rejects_zero_volatility() {
        price_batch(&[OptionInput {
            spot: 100.0,
            strike: 100.0,
            rate: 0.05,
            maturity: 1.0,
            volatility: 0.0,
        }]);
    }
}
