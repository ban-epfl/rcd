//! The F-test of a linear regression, with p-values that do not underflow.

use std::f64::consts::PI;

/// The logarithm of the p-value for whether predictors help to predict responses. `log_unexplained` is the logarithm of
/// the share of the (generalized) variance of the responses that the predictors do not explain.
///
/// For more than one response, this is Rao's approximation of the distribution of Wilks' lambda.
pub fn log_p_value(log_unexplained: f64, num_predictors: usize, num_responses: usize, dof: f64) -> f64 {
    let (p, q) = (num_predictors as f64, num_responses as f64);
    // With fewer than p + q, predictors and responses overlap even if they are independent. With only a few more, the
    // approximation finds far too many dependencies.
    if dof < 1.5 * (p + q) {
        return 0.0;
    }
    let root = if p * p + q * q > 5.0 { ((p * p * q * q - 4.0) / (p * p + q * q - 5.0)).sqrt() } else { 1.0 };
    let dof = root * (dof - (p + q + 1.0) / 2.0) - p * q / 2.0 + 1.0;
    log_beta_cdf((log_unexplained / root).min(-1e-16), dof / 2.0, p * q / 2.0)
}

/// Combine p-values that may depend on each other with the Cauchy combination test (Liu and Xie 2020).
pub fn combine(log_p_values: &[f64]) -> f64 {
    let num = log_p_values.len() as f64;
    // a p-value of 1 would outweigh all others, and for small p-values the test is their harmonic mean
    let smallest = log_p_values.iter().copied().fold(f64::INFINITY, f64::min);
    let log_harmonic_mean = num.ln() + smallest - log_p_values.iter().map(|p| (smallest - p).exp()).sum::<f64>().ln();
    if log_harmonic_mean < -40.0 {
        return log_harmonic_mean;
    }
    let cotangent = |log_p: &f64| 1.0 / (PI * log_p.clamp(-50.0, 0.99_f64.ln()).exp()).tan();
    let mean = log_p_values.iter().map(cotangent).sum::<f64>() / num;
    (1.0_f64.atan2(mean) / PI).ln()
}

/// The logarithm of the distribution function of the beta distribution at `exp(log_x)`.
fn log_beta_cdf(log_x: f64, a: f64, b: f64) -> f64 {
    let (x, rest) = (log_x.exp(), -log_x.exp_m1());
    let log_factor = a * log_x + b * rest.ln() - ln_beta(a, b);
    if x < (a + 1.0) / (a + b + 2.0) {
        log_factor + (continued_fraction(x, a, b) / a).ln()
    } else {
        (-log_factor.exp() * continued_fraction(rest, b, a) / b).ln_1p()
    }
}

/// The continued fraction of the incomplete beta function (DLMF 8.17.22), by the method of Lentz.
fn continued_fraction(x: f64, a: f64, b: f64) -> f64 {
    let (mut c, mut d) = (1.0, 1.0 / (1.0 - (a + b) * x / (a + 1.0)));
    let mut value = d;
    for m in 1..10_000 {
        let m = m as f64;
        let even = m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
        let odd = -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
        let before = value;
        for coefficient in [even, odd] {
            d = 1.0 / (1.0 + coefficient * d);
            c = 1.0 + coefficient / c;
            value *= c * d;
        }
        if (value - before).abs() < 1e-15 * value.abs() {
            break;
        }
    }
    value
}

/// The logarithm of the beta function, where `b` is a multiple of 1/2.
fn ln_beta(mut a: f64, b: f64) -> f64 {
    // gamma(b), from gamma(1/2) or gamma(1)
    let first = if b.fract() == 0.0 { 1.0 } else { 0.5 };
    let mut sum = if first == 1.0 { 0.0 } else { 0.5 * PI.ln() };
    sum += (0..(b - first) as usize).map(|i| (first + i as f64).ln()).sum::<f64>();
    // gamma(a) / gamma(a + b), which is the difference of two huge logarithms for large a
    while a < 15.0 {
        sum += ((a + b) / a).ln();
        a += 1.0;
    }
    let stirling =
        |x: f64| (1.0 / 12.0 - (1.0 / 360.0 - (1.0 / 1260.0 - 1.0 / 1680.0 / (x * x)) / (x * x)) / (x * x)) / x;
    sum - (a - 0.5) * (b / a).ln_1p() - b * (a + b).ln() + b + stirling(a) - stirling(a + b)
}
