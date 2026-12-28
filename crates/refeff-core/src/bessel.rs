//! FEFF spherical Bessel and Hankel helpers.
//!
//! This module ports `MATH/bjnser.f90`, `MATH/besjn.f90`, `MATH/besjh.f90`,
//! and `MATH/exjlnl.f90`. FEFF combines a power series for small arguments,
//! upward/downward recursion for intermediate arguments, and asymptotic
//! Abramowitz-Stegun forms for larger arguments. The Rust API returns typed
//! errors instead of terminating the process.

use ndarray::Array1;
use thiserror::Error;

use crate::{Complex, ComplexVec, Real};

const SERIES_ITERATIONS: usize = 160;
const SERIES_TOLERANCE: Real = 1.0e-15;
const SMALL_CUT: Real = 1.0;
const MEDIUM_CUT: Real = 7.51;
const NEUMANN_SERIES_CUT: Real = 5.01;
const EXACT_SERIES_CUT: Real = 0.3;
const EXACT_MAX_L: usize = 9;

/// Spherical Bessel `j_l` and Neumann `y_l` values for `l = 0..=max_l`.
#[derive(Debug, Clone, PartialEq)]
pub struct SphericalBessel {
    /// Abramowitz-Stegun spherical Bessel values `j_l(x)`.
    pub j: ComplexVec,
    /// Abramowitz-Stegun spherical Neumann values `y_l(x)`.
    pub y: ComplexVec,
}

/// Spherical Bessel `j_l` and FEFF/Messiah Hankel values for `l = 0..=max_l`.
#[derive(Debug, Clone, PartialEq)]
pub struct SphericalHankel {
    /// Abramowitz-Stegun spherical Bessel values `j_l(x)`.
    pub j: ComplexVec,
    /// FEFF spherical Hankel values.
    ///
    /// FEFF uses `h_l^+` when `Im(x) >= 0` and `h_l^-` when `Im(x) < 0`.
    pub h: ComplexVec,
}

/// Single spherical Bessel/Neumann pair for one angular momentum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SphericalBesselValue {
    /// Abramowitz-Stegun spherical Bessel value `j_l(x)`.
    pub j: Complex,
    /// Abramowitz-Stegun spherical Neumann value `y_l(x)`.
    pub y: Complex,
}

/// Error returned by spherical Bessel helpers.
#[derive(Debug, Clone, Copy, PartialEq, Error)]
#[non_exhaustive]
pub enum BesselError {
    /// FEFF `besjn` requires a positive real argument.
    #[error("besjn requires Re(x) > 0, got {real}")]
    NonPositiveRealArgument { real: Real },
    /// FEFF `besjh` rejects negative real arguments.
    #[error("besjh requires Re(x) >= 0, got {real}")]
    NegativeRealArgument { real: Real },
    /// Bessel arguments must be finite.
    #[error("Bessel argument must be finite, got ({real}, {imaginary})")]
    NonFiniteArgument { real: Real, imaginary: Real },
    /// Neumann and Hankel values are singular at exactly zero.
    #[error("spherical Neumann/Hankel values are singular at x = 0")]
    ZeroArgument,
    /// FEFF `exjlnl` supports only the explicitly tabulated orders.
    #[error("exjlnl order {order} exceeds FEFF maximum {max_order}")]
    ExactOrderOutOfRange { order: usize, max_order: usize },
    /// FEFF `exjlnl` falls back to `bjnser`, which rejects negative real parts.
    #[error("exjlnl series branch requires Re(x) >= 0, got {real}")]
    NegativeSeriesRealArgument { real: Real },
    /// A series expansion did not converge within the FEFF iteration limit.
    #[error("{function} series for l={l} did not converge in {iterations} iterations")]
    SeriesDidNotConverge {
        function: &'static str,
        l: usize,
        iterations: usize,
    },
}

/// Port of FEFF `besjn`: compute `j_l(x)` and `y_l(x)` for `l = 0..=max_l`.
pub fn besjn(x: Complex, max_l: usize) -> Result<SphericalBessel, BesselError> {
    spherical_bessel_j_y(x, max_l)
}

/// Compute FEFF spherical Bessel `j_l(x)` and Neumann `y_l(x)` values.
pub fn spherical_bessel_j_y(x: Complex, max_l: usize) -> Result<SphericalBessel, BesselError> {
    validate_besjn_argument(x)?;
    let (j, y) = spherical_j_y_values(x, max_l)?;
    Ok(SphericalBessel {
        j: Array1::from_vec(j),
        y: Array1::from_vec(y),
    })
}

/// Port of FEFF `besjh`: compute `j_l(x)` and FEFF Hankel values.
pub fn besjh(x: Complex, max_l: usize) -> Result<SphericalHankel, BesselError> {
    spherical_bessel_j_h(x, max_l)
}

/// Compute FEFF spherical Bessel `j_l(x)` and Hankel values.
pub fn spherical_bessel_j_h(x: Complex, max_l: usize) -> Result<SphericalHankel, BesselError> {
    validate_besjh_argument(x)?;
    hankel_tables(x, max_l, None)
}

/// SCREEN and flat-potential propagation need all three tables at the
/// same argument. BESJN has the stricter domain, so check it once.
pub(crate) fn besjnh(
    x: Complex,
    max_l: usize,
) -> Result<(SphericalHankel, Vec<Complex>), BesselError> {
    validate_besjn_argument(x)?;
    let mut y = Vec::with_capacity(max_l + 1);
    let hankel = hankel_tables(x, max_l, Some(&mut y))?;
    Ok((hankel, y))
}

fn hankel_tables(
    x: Complex,
    max_l: usize,
    neumann: Option<&mut Vec<Complex>>,
) -> Result<SphericalHankel, BesselError> {
    let (j, h) = if is_large_argument(x) {
        spherical_j_h_asymptotic(x, max_l, neumann)
    } else {
        let (j, y) = spherical_j_y_values(x, max_l)?;
        if let Some(values) = neumann {
            values.extend_from_slice(&y);
        }
        let imaginary_unit = Complex::new(0.0, 1.0);
        let mut h = y;
        for (value, &j_value) in h.iter_mut().zip(&j) {
            *value = -*value + imaginary_unit * j_value;
        }
        (j, h)
    };

    Ok(SphericalHankel {
        j: Array1::from_vec(j),
        h: Array1::from_vec(h),
    })
}

/// Port of FEFF `exjlnl`: single exact spherical `j_l(x)` and `y_l(x)`.
///
/// FEFF uses analytic Abramowitz-Stegun expressions for `l = 0..=9`, but
/// switches to the `bjnser` power series for `|x| < 0.3` because the exact
/// forms are unstable near zero.
pub fn exjlnl(x: Complex, l: usize) -> Result<SphericalBesselValue, BesselError> {
    validate_finite(x)?;
    validate_nonzero(x)?;
    if l > EXACT_MAX_L {
        return Err(BesselError::ExactOrderOutOfRange {
            order: l,
            max_order: EXACT_MAX_L,
        });
    }

    if x.norm() < EXACT_SERIES_CUT {
        if x.re < 0.0 {
            return Err(BesselError::NegativeSeriesRealArgument { real: x.re });
        }
        return bjnser(x, l, SeriesMode::Both);
    }

    let (sjl, cjl) = asymptotic_j_tables(x, l);
    let sin_x = x.sin();
    let cos_x = x.cos();
    Ok(SphericalBesselValue {
        j: sin_x * sjl[l] + cos_x * cjl[l],
        y: sin_x * cjl[l] - cos_x * sjl[l],
    })
}

fn spherical_j_y_values(
    x: Complex,
    max_l: usize,
) -> Result<(Vec<Complex>, Vec<Complex>), BesselError> {
    if is_small_argument(x) {
        return spherical_j_y_series_range(x, max_l);
    }
    if is_large_argument(x) {
        return Ok(spherical_j_y_asymptotic(x, max_l));
    }
    spherical_j_y_recurrence(x, max_l)
}

fn spherical_j_y_series_range(
    x: Complex,
    max_l: usize,
) -> Result<(Vec<Complex>, Vec<Complex>), BesselError> {
    let mut j = Vec::with_capacity(max_l + 1);
    let mut y = Vec::with_capacity(max_l + 1);
    for l in 0..=max_l {
        let values = bjnser(x, l, SeriesMode::Both)?;
        j.push(values.j);
        y.push(values.y);
    }
    Ok((j, y))
}

fn spherical_j_y_recurrence(
    x: Complex,
    max_l: usize,
) -> Result<(Vec<Complex>, Vec<Complex>), BesselError> {
    let mut j = vec![Complex::new(0.0, 0.0); max_l + 1];
    let mut y = vec![Complex::new(0.0, 0.0); max_l + 1];

    if max_l == 0 {
        let values = bjnser(x, 0, SeriesMode::Both)?;
        j[0] = values.j;
        y[0] = values.y;
        return Ok((j, y));
    }

    let [lower, upper] = recurrence_pair(x, max_l, |l, value| y[l] = value)?;
    j[max_l - 1] = lower.j;
    j[max_l] = upper.j;

    if max_l >= 2 {
        for target_l in (0..=(max_l - 2)).rev() {
            let coefficient = (2 * target_l + 3) as Real;
            j[target_l] = j[target_l + 1] * coefficient / x - j[target_l + 2];
        }
    }

    Ok((j, y))
}

// The Dirac equation selects the two highest orders, in the order
// determined by the sign of kappa. The regular seeds already give both.
// Keep the Neumann recurrence in order, emitting lower terms only for
// callers that need the full table.
fn recurrence_pair(
    x: Complex,
    max_l: usize,
    mut collect: impl FnMut(usize, Complex),
) -> Result<[SphericalBesselValue; 2], BesselError> {
    let high = bjnser(x, max_l, SeriesMode::JOnly)?.j;
    let low = bjnser(x, max_l - 1, SeriesMode::JOnly)?.j;
    let (mut previous, mut current) =
        if x.re < NEUMANN_SERIES_CUT && x.im.abs() < NEUMANN_SERIES_CUT {
            (
                bjnser(x, 0, SeriesMode::YOnly)?.y,
                bjnser(x, 1, SeriesMode::YOnly)?.y,
            )
        } else {
            let xi = Complex::new(1.0, 0.0) / x;
            let sin_x = x.sin();
            let cos_x = x.cos();
            (-cos_x * xi, -cos_x * xi * xi - sin_x * xi)
        };
    collect(0, previous);
    collect(1, current);
    for l in 2..=max_l {
        let next = current * (2 * l - 1) as Real / x - previous;
        previous = current;
        current = next;
        collect(l, next);
    }
    Ok([
        SphericalBesselValue {
            j: low,
            y: previous,
        },
        SphericalBesselValue {
            j: high,
            y: current,
        },
    ])
}

fn adjacent_j_y(
    x: Complex,
    [large, small]: [usize; 2],
) -> Result<[SphericalBesselValue; 2], BesselError> {
    debug_assert_eq!(large.abs_diff(small), 1);
    let order = large.max(small);
    let mut pair = if is_small_argument(x) {
        let series = |l| bjnser(x, l, SeriesMode::Both);
        [series(order - 1)?, series(order)?]
    } else {
        recurrence_pair(x, order, |_, _| {})?
    };
    if large > small {
        pair.swap(0, 1);
    }
    Ok(pair)
}

pub(crate) fn dirac_bessel(
    x: Complex,
    orders: [usize; 2],
) -> Result<[SphericalBesselValue; 2], BesselError> {
    validate_besjn_argument(x)?;
    if is_large_argument(x) {
        let (j, y) = spherical_j_y_asymptotic(x, orders[0].max(orders[1]));
        return Ok(orders.map(|l| SphericalBesselValue { j: j[l], y: y[l] }));
    }
    adjacent_j_y(x, orders)
}

pub(crate) struct HankelValue {
    pub j: Complex,
    pub h: Complex,
}

pub(crate) fn dirac_hankel(
    x: Complex,
    orders: [usize; 2],
) -> Result<[HankelValue; 2], BesselError> {
    validate_besjh_argument(x)?;
    if is_large_argument(x) {
        let (j, h) = spherical_j_h_asymptotic(x, orders[0].max(orders[1]), None);
        return Ok(orders.map(|l| HankelValue { j: j[l], h: h[l] }));
    }
    let pair = adjacent_j_y(x, orders)?;
    Ok(pair.map(|v| HankelValue {
        j: v.j,
        h: -v.y + Complex::new(0., 1.) * v.j,
    }))
}

fn spherical_j_y_asymptotic(x: Complex, max_l: usize) -> (Vec<Complex>, Vec<Complex>) {
    let (mut j, mut y) = asymptotic_j_tables(x, max_l);
    let sin_x = x.sin();
    let cos_x = x.cos();

    for (j, y) in j.iter_mut().zip(&mut y) {
        let (s, c) = (*j, *y);
        *j = sin_x * s + cos_x * c;
        *y = sin_x * c - cos_x * s;
    }
    (j, y)
}

fn spherical_j_h_asymptotic(
    x: Complex,
    max_l: usize,
    mut neumann: Option<&mut Vec<Complex>>,
) -> (Vec<Complex>, Vec<Complex>) {
    let (mut j, mut h) = asymptotic_j_tables(x, max_l);
    let sin_x = x.sin();
    let cos_x = x.cos();
    let imaginary_unit = Complex::new(0.0, 1.0);
    let outgoing = x.im >= 0.0;
    let phase = if outgoing {
        (imaginary_unit * x).exp()
    } else {
        (-imaginary_unit * x).exp()
    };

    for (j, h) in j.iter_mut().zip(&mut h) {
        let (s, c) = (*j, *h);
        let hankel_factor = if outgoing {
            s + imaginary_unit * c
        } else {
            s - imaginary_unit * c
        };
        *j = sin_x * s + cos_x * c;
        // Form the decaying solution directly. Reconstructing it from j
        // and y would lose precision for a large imaginary argument.
        *h = hankel_factor * phase;
        if let Some(values) = neumann.as_mut() {
            values.push(sin_x * c - cos_x * s);
        }
    }
    (j, h)
}

fn asymptotic_j_tables(x: Complex, max_l: usize) -> (Vec<Complex>, Vec<Complex>) {
    let xi = Complex::new(1.0, 0.0) / x;
    let mut powers = [Complex::new(1.0, 0.0); 12];
    for power in 1..powers.len() {
        powers[power] = powers[power - 1] * xi;
    }
    let zero = Complex::new(0.0, 0.0);

    let s_seed = [
        powers[1],
        powers[2],
        powers[3] * 3.0 - powers[1],
        powers[4] * 15.0 - powers[2] * 6.0,
        powers[5] * 105.0 - powers[3] * 45.0 + powers[1],
        powers[6] * 945.0 - powers[4] * 420.0 + powers[2] * 15.0,
        powers[7] * 10395.0 - powers[5] * 4725.0 + powers[3] * 210.0 - powers[1],
        powers[8] * 135135.0 - powers[6] * 62370.0 + powers[4] * 3150.0 - powers[2] * 28.0,
        powers[9] * 2027025.0 - powers[7] * 945945.0 + powers[5] * 51975.0 - powers[3] * 630.0
            + powers[1],
        powers[10] * 34459425.0 - powers[8] * 16216200.0 + powers[6] * 945945.0
            - powers[4] * 13860.0
            + powers[2] * 45.0,
        powers[11] * 654729075.0 - powers[9] * 310134825.0 + powers[7] * 18918900.0
            - powers[5] * 315315.0
            + powers[3] * 1485.0
            - powers[1],
    ];
    let c_seed = [
        zero,
        -powers[1],
        -powers[2] * 3.0,
        -powers[3] * 15.0 + powers[1],
        -powers[4] * 105.0 + powers[2] * 10.0,
        -powers[5] * 945.0 + powers[3] * 105.0 - powers[1],
        -powers[6] * 10395.0 + powers[4] * 1260.0 - powers[2] * 21.0,
        -powers[7] * 135135.0 + powers[5] * 17325.0 - powers[3] * 378.0 + powers[1],
        -powers[8] * 2027025.0 + powers[6] * 270270.0 - powers[4] * 6930.0 + powers[2] * 36.0,
        -powers[9] * 34459425.0 + powers[7] * 4729725.0 - powers[5] * 135135.0 + powers[3] * 990.0
            - powers[1],
        -powers[10] * 654729075.0 + powers[8] * 91891800.0 - powers[6] * 2837835.0
            + powers[4] * 25740.0
            - powers[2] * 55.0,
    ];

    let mut sjl = vec![zero; max_l + 1];
    let mut cjl = vec![zero; max_l + 1];
    let seed_count = (max_l + 1).min(s_seed.len());
    sjl[..seed_count].copy_from_slice(&s_seed[..seed_count]);
    cjl[..seed_count].copy_from_slice(&c_seed[..seed_count]);

    for target_l in 11..=max_l {
        let coefficient = (2 * target_l - 1) as Real;
        sjl[target_l] = sjl[target_l - 1] * coefficient * xi - sjl[target_l - 2];
        cjl[target_l] = cjl[target_l - 1] * coefficient * xi - cjl[target_l - 2];
    }

    (sjl, cjl)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SeriesMode {
    Both,
    JOnly,
    YOnly,
}

fn bjnser(x: Complex, l: usize, mode: SeriesMode) -> Result<SphericalBesselValue, BesselError> {
    let u = x * x / 2.0;
    let djl = odd_product_through(2 * l + 1);
    let dnl = djl / (2 * l + 1) as Real;

    let j = if mode == SeriesMode::YOnly {
        Complex::new(0.0, 0.0)
    } else {
        series_sum(u, l, true)? * complex_pow_usize(x, l) / djl
    };

    let y = if mode == SeriesMode::JOnly {
        Complex::new(0.0, 0.0)
    } else {
        -series_sum(u, l, false)? * dnl / complex_pow_usize(x, l + 1)
    };

    Ok(SphericalBesselValue { j, y })
}

fn series_converged(delta: Complex, sum: Complex) -> bool {
    // Compare squared magnitudes to avoid most complex divisions and
    // hypot calls. Keep a wide margin around the threshold for rounding,
    // and use FEFF's original test for borderline or exceptional inputs.
    let limit = sum.norm_sqr() * (SERIES_TOLERANCE * SERIES_TOLERANCE);
    let term = delta.norm_sqr();
    if limit.is_normal() && (term - limit).abs() > Real::EPSILON.sqrt() * limit {
        return term < limit;
    }
    (delta / sum).norm() <= SERIES_TOLERANCE
}

// The BJNSER weights depend on order and series index alone. Advance
// the denominator in the multiplication order of the original recurrence.
struct SeriesWeights {
    odd: Real,
    denominator: Real,
    sign: Real,
    n: Real,
}

impl SeriesWeights {
    const fn new(l: usize, regular: bool) -> Self {
        let odd = if regular {
            (2 * l + 3) as Real
        } else {
            1. - 2. * l as Real
        };
        Self {
            odd,
            denominator: odd,
            sign: -1.,
            n: 1.,
        }
    }

    const fn advance(&mut self) -> Real {
        let weight = self.sign / self.denominator;
        self.sign = -self.sign;
        self.odd += 2.;
        self.n += 1.;
        self.denominator *= self.n * self.odd;
        weight
    }

    const fn table(mut self) -> [Real; SERIES_ITERATIONS] {
        let mut values = [0.; SERIES_ITERATIONS];
        let mut i = 0;
        while i < SERIES_ITERATIONS {
            values[i] = self.advance();
            i += 1;
        }
        values
    }
}

fn series_sum(u: Complex, l: usize, regular: bool) -> Result<Complex, BesselError> {
    const ORDERS: usize = EXACT_MAX_L + 1;
    static TABLE: [[[Real; SERIES_ITERATIONS]; 2]; ORDERS] = {
        let mut result = [[[0.; SERIES_ITERATIONS]; 2]; ORDERS];
        let mut order = 0;
        while order < ORDERS {
            result[order] = [
                SeriesWeights::new(order, false).table(),
                SeriesWeights::new(order, true).table(),
            ];
            order += 1;
        }
        result
    };
    let mut fallback = SeriesWeights::new(l, regular);
    let weights = TABLE.get(l).map(|rows| &rows[usize::from(regular)]);
    let mut sum = Complex::new(1.0, 0.0);
    let mut ux = u;
    // For l <= 9, both series satisfy
    // |sum_k| / |term_k| <= 1 + k(19+2k)/|u| * |sum_(k-1)| / |term_(k-1)|.
    // From a starting ratio of one the prefixes below stay below 2e13,
    // far short of the 1e15 convergence threshold. Preserve all terms in
    // order and only start testing where convergence is possible.
    let prefix = if let Some(row) = weights {
        let norm2 = u.norm_sqr();
        let count = if norm2 >= 9.0 {
            8
        } else if norm2 >= 0.49 * 0.49 {
            6
        } else if norm2 >= 0.03 * 0.03 {
            4
        } else {
            0
        };
        for &weight in &row[..count] {
            sum += ux * weight;
            ux *= u;
        }
        count
    } else {
        0
    };
    for i in prefix..SERIES_ITERATIONS {
        let weight = match weights {
            Some(values) => values[i],
            None => fallback.advance(),
        };
        let delta = ux * weight;
        sum += delta;
        if series_converged(delta, sum) {
            return Ok(sum);
        }
        ux *= u;
    }
    Err(BesselError::SeriesDidNotConverge {
        function: if regular { "jl" } else { "nl" },
        l,
        iterations: SERIES_ITERATIONS,
    })
}

fn odd_product_through(last_odd: usize) -> Real {
    (1..=last_odd)
        .step_by(2)
        .fold(1.0, |product, value| product * value as Real)
}

fn complex_pow_usize(value: Complex, power: usize) -> Complex {
    (0..power).fold(Complex::new(1.0, 0.0), |product, _| product * value)
}

fn is_small_argument(x: Complex) -> bool {
    x.re < SMALL_CUT && x.im.abs() < SMALL_CUT
}

fn is_large_argument(x: Complex) -> bool {
    !(x.re < MEDIUM_CUT && x.im.abs() < MEDIUM_CUT)
}

fn validate_besjn_argument(x: Complex) -> Result<(), BesselError> {
    validate_finite(x)?;
    if x.re <= 0.0 {
        return Err(BesselError::NonPositiveRealArgument { real: x.re });
    }
    validate_nonzero(x)
}

fn validate_besjh_argument(x: Complex) -> Result<(), BesselError> {
    validate_finite(x)?;
    if x.re < 0.0 {
        return Err(BesselError::NegativeRealArgument { real: x.re });
    }
    validate_nonzero(x)
}

fn validate_finite(x: Complex) -> Result<(), BesselError> {
    if !(x.re.is_finite() && x.im.is_finite()) {
        return Err(BesselError::NonFiniteArgument {
            real: x.re,
            imaginary: x.im,
        });
    }
    Ok(())
}

fn validate_nonzero(x: Complex) -> Result<(), BesselError> {
    if x == Complex::new(0.0, 0.0) {
        return Err(BesselError::ZeroArgument);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_complex_close(actual: Complex, expected: Complex) {
        let tolerance = 2.0e-12;
        assert!(
            (actual - expected).norm() < tolerance,
            "actual={actual:?}, expected={expected:?}, diff={}",
            (actual - expected).norm()
        );
    }

    fn assert_first_values(actual: &ComplexVec, expected: &[Complex]) {
        for (actual, expected) in actual.iter().zip(expected.iter()) {
            assert_complex_close(*actual, *expected);
        }
    }

    #[test]
    fn dirac_channels_match_full_tables_across_cutoffs() -> Result<(), BesselError> {
        for cut in [SMALL_CUT, NEUMANN_SERIES_CUT, MEDIUM_CUT] {
            for value in [cut.next_down(), cut, cut.next_up()] {
                for x in [
                    Complex::new(value, 0.1),
                    Complex::new(0.125, value),
                    Complex::new(0.0625, -value),
                ] {
                    for l in 1..=12 {
                        let full = besjn(x, l)?;
                        let radiation = besjh(x, l)?;
                        for orders in [[l - 1, l], [l, l - 1]] {
                            let jy = dirac_bessel(x, orders)?;
                            let jh = dirac_hankel(x, orders)?;
                            for (k, i) in orders.into_iter().enumerate() {
                                assert_eq!(jy[k].j, full.j[i]);
                                assert_eq!(jy[k].y, full.y[i]);
                                assert_eq!(jh[k].j, radiation.j[i]);
                                assert_eq!(jh[k].h, radiation.h[i]);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn series_prefix_preserves_the_first_converged_sum() -> Result<(), BesselError> {
        for threshold in [0.03_f64, 0.49, 3.] {
            for magnitude in [threshold.next_down(), threshold, threshold.next_up()] {
                for unit in [
                    Complex::new(1., 0.),
                    Complex::new(-1., 0.),
                    Complex::new(0.6, -0.8),
                ] {
                    let u = unit * magnitude;
                    for order in 0..=EXACT_MAX_L {
                        for regular in [false, true] {
                            let mut weights = SeriesWeights::new(order, regular);
                            let mut expected = Complex::new(1., 0.);
                            let mut power = u;
                            for _ in 0..SERIES_ITERATIONS {
                                let term = power * weights.advance();
                                expected += term;
                                if (term / expected).norm() <= SERIES_TOLERANCE {
                                    break;
                                }
                                power *= u;
                            }
                            assert_eq!(series_sum(u, order, regular)?, expected);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn series_cutoff_matches_complex_division_at_the_boundary() {
        for scale in [1e-146, 1e-95, 1., 1e95, 1e155] {
            let sum = Complex::new(0.8, -0.6) * scale;
            for multiple in [0., 0.5, 1. - Real::EPSILON, 1., 1. + Real::EPSILON, 2.] {
                let term = Complex::new(-0.6, 0.8) * (scale * SERIES_TOLERANCE * multiple);
                assert_eq!(
                    series_converged(term, sum),
                    (term / sum).norm() <= SERIES_TOLERANCE,
                );
            }
        }
    }

    #[test]
    fn combined_tables_preserve_both_bessel_and_hankel_branches() -> Result<(), BesselError> {
        for order in [0, 1, 3, EXACT_MAX_L, EXACT_MAX_L + 1, 15] {
            for x in [
                Complex::new(0.3, -0.25),
                Complex::new(SMALL_CUT, 0.0),
                Complex::new(2.5, -1.4),
                Complex::new(NEUMANN_SERIES_CUT, 3.),
                Complex::new(MEDIUM_CUT, -0.),
                Complex::new(3., -MEDIUM_CUT),
                Complex::new(3., MEDIUM_CUT),
            ] {
                let bessel = besjn(x, order)?;
                let hankel = besjh(x, order)?;
                let (combined, neumann) = besjnh(x, order)?;
                assert_eq!(combined, hankel);
                assert_eq!(combined.j, bessel.j);
                assert_eq!(neumann.as_slice(), bessel.y.as_slice().unwrap());
            }
        }
        assert_eq!(
            besjnh(Complex::new(0., 1.), 1).unwrap_err(),
            besjn(Complex::new(0., 1.), 1).unwrap_err()
        );
        Ok(())
    }

    #[test]
    fn besjn_matches_feff_small_argument_series() -> Result<(), BesselError> {
        let result = besjn(Complex::new(0.7, 0.2), 5)?;

        assert_first_values(
            &result.j,
            &[
                Complex::new(0.9260369547275705, -0.04459588911838349),
                Complex::new(0.22474428544876177, 0.05737066815224228),
                Complex::new(0.029407196845533484, 0.01748613789282074),
            ],
        );
        assert_first_values(
            &result.y,
            &[
                Complex::new(-0.9814947532033563, 0.465718806507681),
                Complex::new(-2.046_607_833_861_181, 1.030_071_578_167_531),
                Complex::new(-5.961587330207891, 5.932611409470666),
            ],
        );
        Ok(())
    }

    #[test]
    fn besjn_matches_feff_medium_argument_recurrence() -> Result<(), BesselError> {
        let result = besjn(Complex::new(3.5, 0.4), 17)?;

        assert_first_values(
            &result.j,
            &[
                Complex::new(-0.11935035461609986, -0.09626046299195844),
                Complex::new(0.24411415352002147, -0.09656890029317053),
                Complex::new(0.31655550623644, -0.009050611730226591),
                Complex::new(0.20081897586573566, 0.032789954463046014),
                Complex::new(0.08730241328064724, 0.028475329854365797),
                Complex::new(0.029038977866424266, 0.014162841878790623),
            ],
        );
        assert_first_values(
            &result.y,
            &[
                Complex::new(0.280_877_282_154_44, -0.07326741128225883),
                Complex::new(0.1962047883814211, 0.06654355305241916),
                Complex::new(-0.10843549797492152, 0.11059710999238742),
            ],
        );
        Ok(())
    }

    #[test]
    fn besjn_handles_first_order_recurrence_boundary() -> Result<(), BesselError> {
        let x = Complex::new(3.5, 0.4);
        let result = besjn(x, 1)?;
        let inverse = Complex::new(1.0, 0.0) / x;

        assert_eq!(result.j.len(), 2);
        assert_eq!(result.y.len(), 2);
        assert_complex_close(result.j[0], x.sin() * inverse);
        assert_complex_close(result.j[1], x.sin() * inverse * inverse - x.cos() * inverse);
        assert_complex_close(result.y[0], -x.cos() * inverse);
        assert_complex_close(
            result.y[1],
            -x.cos() * inverse * inverse - x.sin() * inverse,
        );
        Ok(())
    }

    #[test]
    fn besjn_matches_feff_large_argument_asymptotic() -> Result<(), BesselError> {
        let result = besjn(Complex::new(12.0, 0.5), 17)?;

        assert_first_values(
            &result.j,
            &[
                Complex::new(-0.04880955623263242, 0.038677759544511026),
                Complex::new(-0.08405406049108705, -0.016575069902921128),
                Complex::new(0.027660101934306482, -0.04194029975781106),
            ],
        );
        assert_first_values(
            &result.y,
            &[
                Complex::new(-0.08012771182544176, -0.019961814392698934),
                Complex::new(0.04207462764267297, -0.040060622052654295),
                Complex::new(0.09021156390209511, 0.009526498376341473),
            ],
        );
        Ok(())
    }

    #[test]
    fn besjh_matches_feff_medium_argument_hankel() -> Result<(), BesselError> {
        let result = besjh(Complex::new(3.5, 0.4), 5)?;

        assert_first_values(
            &result.h,
            &[
                Complex::new(-0.18461681916248157, -0.046082943333841025),
                Complex::new(-0.09963588808825058, 0.1775706004676023),
                Complex::new(0.11748610970514811, 0.20595839624405254),
                Complex::new(0.2985016183322633, 0.09392816785315697),
            ],
        );
        Ok(())
    }

    #[test]
    fn besjh_matches_feff_large_argument_outgoing_and_incoming() -> Result<(), BesselError> {
        let outgoing = besjh(Complex::new(12.0, 0.5), 5)?;
        let incoming = besjh(Complex::new(12.0, -0.5), 5)?;

        assert_first_values(
            &outgoing.h,
            &[
                Complex::new(0.04144995228093075, -0.028847741839933494),
                Complex::new(-0.025499557739751846, -0.04399343843843277),
                Complex::new(-0.04827126414428406, 0.018133603557965016),
            ],
        );
        assert_first_values(
            &incoming.h,
            &[
                Complex::new(0.04144995228093075, 0.028847741839933494),
                Complex::new(-0.025499557739751846, 0.04399343843843277),
                Complex::new(-0.04827126414428406, -0.018133603557965016),
            ],
        );
        Ok(())
    }

    #[test]
    fn exjlnl_matches_feff_small_argument_series() -> Result<(), BesselError> {
        let result = exjlnl(Complex::new(0.2, 0.05), 2)?;

        assert_complex_close(
            result.j,
            Complex::new(0.0024952093588768336, 0.0013262005726553242),
        );
        assert_complex_close(
            result.y,
            Complex::new(-256.39775294861295, 230.1770595538504),
        );
        Ok(())
    }

    #[test]
    fn exjlnl_matches_feff_analytic_values() -> Result<(), BesselError> {
        let l0 = exjlnl(Complex::new(2.4, 0.3), 0)?;
        assert_complex_close(
            l0.j,
            Complex::new(0.27816154202082344, -0.12833325552039412),
        );
        assert_complex_close(
            l0.y,
            Complex::new(0.32678464889276604, 0.044857021369311245),
        );

        let l4 = exjlnl(Complex::new(2.4, 0.3), 4)?;
        assert_complex_close(
            l4.j,
            Complex::new(0.025322060510749367, 0.01158815297338267),
        );
        assert_complex_close(l4.y, Complex::new(-1.747489180363917, 0.9417600516801223));

        let l7 = exjlnl(Complex::new(4.2, -0.6), 7)?;
        assert_complex_close(
            l7.j,
            Complex::new(0.004857266393820892, -0.005378520504424333),
        );
        assert_complex_close(l7.y, Complex::new(-1.6152638310354417, -2.0593520300745824));

        let l9 = exjlnl(Complex::new(6.1, 0.8), 9)?;
        assert_complex_close(
            l9.j,
            Complex::new(0.004726327425428778, 0.006217427979769763),
        );
        assert_complex_close(l9.y, Complex::new(-0.8298601968008159, 1.1577619300012052));
        Ok(())
    }

    #[test]
    fn rejects_invalid_arguments() {
        assert!(matches!(
            besjn(Complex::new(0.0, 0.1), 2),
            Err(BesselError::NonPositiveRealArgument { .. })
        ));
        assert!(matches!(
            besjh(Complex::new(-0.1, 0.0), 2),
            Err(BesselError::NegativeRealArgument { .. })
        ));
        assert!(matches!(
            besjh(Complex::new(0.0, 0.0), 2),
            Err(BesselError::ZeroArgument)
        ));
        assert!(matches!(
            exjlnl(Complex::new(1.0, 0.0), 10),
            Err(BesselError::ExactOrderOutOfRange { .. })
        ));
        assert!(matches!(
            exjlnl(Complex::new(-0.2, 0.0), 2),
            Err(BesselError::NegativeSeriesRealArgument { .. })
        ));
    }
}
