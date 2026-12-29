//! Common layout and verification for accelerated single-spin LU systems.
use super::{Array2, Array3, ArrayView2, FmsError, FmsRealSpacePlan, ShapeBuilder};
use num_complex::{Complex32 as C, Complex64};
use refeff_linalg::{Complex32InPlaceLu, complex32_matmul, complex32_solve_disposable};
use std::sync::atomic::{AtomicUsize, Ordering};

/// One counter pair per accelerator and calculation. The final report reads
/// them after the worker tasks have joined.
#[derive(Default)]
pub(super) struct SolveCounts {
    accepted: AtomicUsize,
    retries: AtomicUsize,
}

impl SolveCounts {
    pub fn record(&self, accepted: bool) {
        if accepted {
            self.accepted.fetch_add(1, Ordering::Relaxed);
        } else {
            self.retry(1);
        }
    }

    pub fn retry(&self, count: usize) {
        self.retries.fetch_add(count, Ordering::Relaxed);
    }

    pub fn totals(&self) -> (usize, usize) {
        (
            self.accepted.load(Ordering::Relaxed),
            self.retries.load(Ordering::Relaxed),
        )
    }
}

struct Residual {
    error: f32,
    limit: f32,
    rhs_norm2: f32,
}

#[derive(Clone, Debug)]
pub(super) struct CompactLu {
    pub columns: Vec<usize>,
    // Potential, first right-hand side, angular channel count.
    sites: Vec<(usize, usize, usize)>,
    output_shape: (usize, usize, usize),
}

impl CompactLu {
    pub fn new(plan: &FmsRealSpacePlan<'_>) -> Option<Self> {
        if plan.minv != 0
            || plan.spin_channels != 1
            || plan.spin_selector != 0
            || plan.full_scattering_matrix_requested
            || plan.retain_system_matrix
        {
            return None;
        }
        let setup = &plan.setup;
        let mut columns = Vec::new();
        let mut sites = Vec::new();
        for potential in setup.potential_start..=setup.potential_end {
            let start = setup.state_kets.representative_offsets[potential]?;
            let width = (setup.potential_lmax[potential] + 1).pow(2);
            sites.push((potential, columns.len(), width));
            columns.extend(start..start + width);
        }
        let channels = (plan.global_lmax + 1).pow(2);
        Some(Self {
            columns,
            sites,
            output_shape: (channels, channels, setup.potential_lmax.len()),
        })
    }

    /// Save the requested right-hand sides before forming I - G0 T.
    fn form_system(&self, g0: &mut Array2<C>, t: ArrayView2<'_, C>) -> Array2<C> {
        let mut rhs = Array2::zeros((g0.nrows(), self.columns.len()).f());
        for (mut dest, &column) in rhs.columns_mut().into_iter().zip(&self.columns) {
            dest.assign(&g0.column(column));
        }
        for (j, mut column) in g0.columns_mut().into_iter().enumerate() {
            let tj = t[(0, j)];
            for z in &mut column {
                *z = -*z * tj;
            }
            column[j].re += 1.;
        }
        rhs
    }

    pub fn solve_dense(
        &self,
        g0: &mut Array2<C>,
        t: ArrayView2<'_, C>,
        blocked: Option<&SolveCounts>,
    ) -> Result<Array3<C>, FmsError> {
        if let Some(counts) = blocked {
            // Keep G0 intact for the residual and any ordinary CPU retry.
            let checked = self.solve_blocked(g0, t);
            counts.record(checked.is_some());
            if let Some(scattering) = checked {
                return Ok(scattering);
            }
        }
        let mut rhs = self.form_system(g0, t);
        complex32_solve_disposable(g0.view_mut(), rhs.view_mut())?;
        // The general propagator builder skips on-site and out-of-range
        // blocks. Restore the zeroes it expects in reused energy scratch.
        g0.fill(C::default());
        Ok(self.pack(rhs.view()))
    }

    fn solve_blocked(&self, g0: &Array2<C>, t: ArrayView2<'_, C>) -> Option<Array3<C>> {
        let mut system = g0.clone();
        let mut solution = self.form_system(&mut system, t);
        let lu = Complex32InPlaceLu::factor_blocked(system.view_mut()).ok()?;
        lu.solve_in_place(solution.view_mut()).ok()?;
        let weighted = Array2::from_shape_fn(solution.raw_dim().f(), |(i, j)| {
            t[(0, i)] * solution[(i, j)]
        });
        let mut residual = complex32_matmul(g0.view(), weighted.view());
        drop(weighted);
        let mut retry = false;
        for (j, &column) in self.columns.iter().enumerate() {
            let test = self.residual(j, solution.view(), residual.view(), &|i, k| g0[(i, k)])?;
            if test.error > test.limit {
                if test.error > 64. * test.limit {
                    return None;
                }
                retry = true;
                for i in 0..g0.nrows() {
                    residual[(i, j)] += g0[(i, column)] - solution[(i, j)];
                }
            } else {
                residual.column_mut(j).fill(C::default());
            }
        }
        if !retry {
            return Some(self.pack(solution.view()));
        }
        // One iterative refinement with the factors already in memory.
        // Recheck all rows and columns with the original G0 and T.
        lu.solve_in_place(residual.view_mut()).ok()?;
        solution += &residual;
        drop(residual);
        self.check(g0.view(), t, solution.view())
    }

    /// Check every column of G0 - (I - G0 T) X in the original FEFF basis.
    /// A failed column sends this energy back to the full CPU solver.
    pub fn check(
        &self,
        g0: ArrayView2<'_, C>,
        t: ArrayView2<'_, C>,
        solution: ArrayView2<'_, C>,
    ) -> Option<Array3<C>> {
        let (n, r) = solution.dim();
        let weighted = Array2::from_shape_fn((n, r).f(), |(i, j)| t[(0, i)] * solution[(i, j)]);
        let product = complex32_matmul(g0, weighted.view());
        self.check_product(solution, product.view(), |i, j| g0[(i, j)])
    }

    fn residual(
        &self,
        j: usize,
        solution: ArrayView2<'_, C>,
        product: ArrayView2<'_, C>,
        entry: &impl Fn(usize, usize) -> C,
    ) -> Option<Residual> {
        const TOLERANCE: f32 = 32. * f32::EPSILON;
        let mut error = 0.;
        let mut scale = 0.;
        let mut rhs_norm2 = 0.;
        for i in 0..solution.nrows() {
            let b = entry(i, self.columns[j]);
            let x = solution[(i, j)];
            error += (product[(i, j)] + (b - x)).norm_sqr();
            rhs_norm2 += b.norm_sqr();
            scale += b.norm_sqr() + x.norm_sqr();
        }
        // Near a pole, a large solution can mask a poor fit to the
        // incident wave. Also bound the residual by 128 eps ||b||.
        let limit = TOLERANCE * TOLERANCE * scale.min(16. * rhs_norm2);
        (error.is_finite() && scale.is_finite()).then_some(Residual {
            error,
            limit,
            rhs_norm2,
        })
    }

    pub(super) fn check_product(
        &self,
        solution: ArrayView2<'_, C>,
        product: ArrayView2<'_, C>,
        entry: impl Fn(usize, usize) -> C,
    ) -> Option<Array3<C>> {
        for j in 0..self.columns.len() {
            let residual = self.residual(j, solution, product, &entry)?;
            if residual.error > residual.limit {
                return None;
            }
        }
        Some(self.pack(solution))
    }

    /// Check a candidate from a symmetry reduction or GPU LU against the
    /// original dense matrix. Use the same correction as the packed path.
    pub(super) fn check_refined(
        &self,
        g0: ArrayView2<'_, C>,
        t: ArrayView2<'_, C>,
        solution: Array2<C>,
    ) -> Option<Array3<C>> {
        self.check_refined_with(
            t,
            solution,
            |rhs| Some(complex32_matmul(g0, rhs)),
            |i, j| g0[(i, j)],
        )
    }

    /// A nearly converged solve can often avoid a full CPU LU with
    /// at most two preconditioned minimum-residual steps in the original basis.
    /// The final check uses a fresh product and the same two tolerances.
    pub(super) fn check_refined_with(
        &self,
        t: ArrayView2<'_, C>,
        mut solution: Array2<C>,
        mut multiply: impl FnMut(ArrayView2<'_, C>) -> Option<Array2<C>>,
        entry: impl Fn(usize, usize) -> C,
    ) -> Option<Array3<C>> {
        let (n, r) = solution.dim();
        let mut apply = |x: &Array2<C>| {
            let weighted = Array2::from_shape_fn((n, r).f(), |(i, j)| t[(0, i)] * x[(i, j)]);
            multiply(weighted.view())
        };
        for _ in 0..2 {
            let mut residual = apply(&solution)?;
            let mut failed = Vec::new();
            for j in 0..r {
                let test = self.residual(j, solution.view(), residual.view(), &entry)?;
                if test.error > test.limit {
                    // Extra products pay off only on large systems close
                    // to convergence. Retry a larger discrepancy directly.
                    if n < 384 || test.error > 4. * test.limit {
                        return None;
                    }
                    failed.push((j, test.rhs_norm2));
                }
            }
            if failed.is_empty() {
                return Some(self.pack(solution.view()));
            }
            let mut direction = Array2::zeros((n, r).f());
            for &(j, rhs_norm2) in &failed {
                for i in 0..n {
                    let v = &mut residual[(i, j)];
                    *v += entry(i, self.columns[j]) - solution[(i, j)];
                    // Scale by an estimate of the squared column norm of
                    // A = I - G0 T, using this incident wave for ||G0[:,i]||.
                    direction[(i, j)] = *v / (1. + rhs_norm2 * t[(0, i)].norm_sqr());
                }
            }
            let product = apply(&direction)?;
            for (j, _) in failed {
                // Minimize ||r - alpha A d||. Accumulate only the two scalar
                // reductions in double precision.
                let widen = |z: C| Complex64::new(f64::from(z.re), f64::from(z.im));
                let mut numerator = Complex64::default();
                let mut denominator = 0.;
                for i in 0..n {
                    let w = widen(direction[(i, j)] - product[(i, j)]);
                    numerator += w.conj() * widen(residual[(i, j)]);
                    denominator += w.norm_sqr();
                }
                if denominator == 0. {
                    return None;
                }
                let alpha = C::new(
                    (numerator.re / denominator) as f32,
                    (numerator.im / denominator) as f32,
                );
                for i in 0..n {
                    solution[(i, j)] += alpha * direction[(i, j)];
                }
            }
        }
        let checked = apply(&solution)?;
        self.check_product(solution.view(), checked.view(), entry)
    }

    fn pack(&self, solution: ArrayView2<'_, C>) -> Array3<C> {
        let mut result = Array3::zeros(self.output_shape.f());
        for &(p, start, width) in &self.sites {
            for j in 0..width {
                for i in 0..width {
                    result[(i, j, p)] = solution[(self.columns[start + i], start + j)];
                }
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocked_lu_checks_the_full_system_and_retries_singular_inputs() -> Result<(), FmsError> {
        let n = 391;
        let layout = CompactLu {
            columns: (0..9).collect(),
            sites: vec![(0, 0, 9)],
            output_shape: (9, 9, 1),
        };
        let mut g0 = Array2::from_shape_fn((n, n).f(), |(i, j)| {
            let x = (i * n + j) as f32;
            C::new(x.sin(), x.cos()) / n as f32
        });
        let mut t = Array2::from_elem((1, n), C::new(0.25, -0.12));
        let counts = SolveCounts::default();
        let reference = layout.solve_dense(&mut g0.clone(), t.view(), None)?;
        let checked = layout.solve_dense(&mut g0, t.view(), Some(&counts))?;
        assert_eq!(counts.totals(), (1, 0));
        for (x, y) in checked.iter().zip(&reference) {
            assert!((*x - *y).norm() < 1e-7);
        }

        // I - G0 T vanishes, so the ordinary LU error must reach the caller.
        g0.fill(C::default());
        g0.diag_mut().fill(C::new(1., 0.));
        t.fill(C::new(1., 0.));
        assert!(
            layout
                .solve_dense(&mut g0, t.view(), Some(&counts))
                .is_err()
        );
        assert_eq!(counts.totals(), (1, 1));
        Ok(())
    }

    #[test]
    fn corrected_columns_must_pass_a_fresh_full_check() {
        let layout = CompactLu {
            columns: vec![0, 1],
            sites: vec![(0, 0, 2)],
            output_shape: (2, 2, 1),
        };
        let n = 384;
        let mut g0 = Array2::zeros((n, n).f());
        g0[(2, 0)] = C::new(1., 0.);
        g0[(3, 1)] = C::new(1., 0.);
        let mut t = Array2::zeros((1, n));
        t[(0, 1)] = C::new(0.6, -0.25);
        let mut x = g0.select(ndarray::Axis(1), &layout.columns);
        // First RHS narrowly fails. Leave the in-tolerance second RHS
        // unchanged even though it has a nonzero residual.
        x[(1, 0)].re = 7e-6;
        x[(1, 1)].re = 1e-6;
        assert!(layout.check(g0.view(), t.view(), x.view()).is_none());
        for perturb in [false, true] {
            let mut calls = 0;
            let result = layout.check_refined_with(
                t.view(),
                x.clone(),
                |rhs| {
                    calls += 1;
                    let mut product = complex32_matmul(g0.view(), rhs);
                    if perturb && calls == 3 {
                        // A fresh error on an originally passing RHS,
                        // outside the packed rows, must trigger full LU.
                        product[(n - 1, 1)].im = 0.01;
                    }
                    Some(product)
                },
                |i, j| g0[(i, j)],
            );
            assert_eq!(calls, 3);
            if perturb {
                assert!(result.is_none());
            } else {
                let rows = result.unwrap();
                // For this two-entry residual, d = (-u, t) and
                // A d = (-u, (1+u)t), in units of the initial error.
                let s = t[(0, 1)].norm_sqr();
                let u = 1. / (1. + s);
                let alpha = (u + s * (1. + u)) / (u * u + s * (1. + u).powi(2));
                let expected = x[(1, 0)] * (1. - u * alpha);
                assert!((rows[(1, 0, 0)] - expected).norm() < 2e-12);
                assert_eq!(rows[(1, 1, 0)], x[(1, 1)]);
            }
        }
        for error in [0.01, f32::NAN] {
            x[(1, 0)].re = error;
            let mut calls = 0;
            let result = layout.check_refined_with(
                t.view(),
                x.clone(),
                |rhs| {
                    calls += 1;
                    Some(complex32_matmul(g0.view(), rhs))
                },
                |i, j| g0[(i, j)],
            );
            assert!(result.is_none());
            assert_eq!(calls, 1);
        }
    }

    #[test]
    fn a_second_correction_can_resolve_a_coupled_residual() {
        let n = 384;
        let layout = CompactLu {
            columns: vec![0, 1],
            sites: vec![(0, 0, 2)],
            output_shape: (2, 2, 1),
        };
        let mut g0 = Array2::zeros((n, n).f());
        g0[(2, 0)] = C::new(1., 0.);
        g0[(3, 1)] = C::new(1., 0.);
        let mut t = Array2::zeros((1, n));
        t[(0, 1)] = C::new(1., 0.);
        let mut x = g0.select(ndarray::Axis(1), &layout.columns);
        // The first step halves the error in row 1, leaving both affected
        // rows with a combined residual of 9e-6 / sqrt(2). The second
        // search direction spans the remaining error exactly.
        x[(1, 0)].re = 9e-6;
        x[(3, 0)].re = 9e-6;
        let mut calls = 0;
        let output = layout
            .check_refined_with(
                t.view(),
                x,
                |rhs| {
                    calls += 1;
                    Some(complex32_matmul(g0.view(), rhs))
                },
                |i, j| g0[(i, j)],
            )
            .unwrap();
        assert_eq!(calls, 5);
        assert!(output[(1, 0, 0)].norm() < 1e-12);
    }

    #[test]
    fn one_bad_column_prevents_packing() {
        let layout = CompactLu {
            columns: (0..9).collect(),
            sites: vec![(0, 0, 9)],
            output_shape: (9, 9, 1),
        };
        let t = Array2::zeros((1, 48));
        let g0 = Array2::eye(48);
        let mut x = g0.select(ndarray::Axis(1), &layout.columns);
        let check = |x: &Array2<C>| layout.check(g0.view(), t.view(), x.view());
        assert!(check(&x).is_some());
        x[(1, 8)].im = 0.01;
        assert!(check(&x).is_none());
        x[(1, 8)].im = f32::NAN;
        assert!(check(&x).is_none());
    }

    #[test]
    fn large_resonant_solution_cannot_hide_an_inaccurate_column() {
        let layout = CompactLu {
            columns: vec![0],
            sites: vec![(0, 0, 1)],
            output_shape: (1, 1, 1),
        };
        let g0 = Array2::eye(1);
        let t = Array2::from_elem((1, 1), C::new(1. - 1. / 256., 0.));
        let mut x = Array2::from_elem((1, 1), C::new(256., 0.));
        assert!(layout.check(g0.view(), t.view(), x.view()).is_some());
        x[(0, 0)].re += 0.125;
        assert!(layout.check(g0.view(), t.view(), x.view()).is_none());
    }
}
