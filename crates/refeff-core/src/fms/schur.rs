//! Eliminate the lower angular channels and solve the Schur complement
//! without forming it. All channels remain in the physical system.
use super::compact::CompactLu;
use super::{Array2, Array3, ArrayView2, FmsRealSpacePlan, ShapeBuilder};
use num_complex::{Complex32 as C, Complex64 as D};
use refeff_linalg::{Complex32InPlaceLu, complex32_matmul as product};

const STEPS: usize = 12;
type Matrix = Array2<C>;

pub(super) struct AngularSplit {
    inner: Vec<usize>,
    outer: Vec<usize>,
    strength_limit: f32,
}

struct Direction {
    image: Matrix,
    outer: Matrix,
    inner: Matrix,
}

fn dot(a: ndarray::ArrayView1<'_, C>, b: ndarray::ArrayView1<'_, C>) -> D {
    let widen = |v: C| D::new(f64::from(v.re), f64::from(v.im));
    a.iter()
        .zip(b)
        .map(|(&a, &b)| widen(a).conj() * widen(b))
        .sum()
}

fn narrow(v: D) -> C {
    C::new(v.re as f32, v.im as f32)
}

impl AngularSplit {
    pub fn new(plan: &FmsRealSpacePlan<'_>, r: usize) -> Option<Self> {
        let n = plan.state_count();
        if n < 720 || r > 16 || !matches!(plan.global_lmax, 2 | 3) {
            return None;
        }
        let states = &plan.setup.state_kets.states;
        let (inner, outer): (Vec<_>, Vec<_>) =
            (0..n).partition(|&i| states[i].angular_momentum < plan.global_lmax);
        if inner.is_empty() || inner.len() * 5 > n * 3 {
            return None;
        }
        // Timings on disordered d and f shells favor short iterations
        // when the outer partial waves scatter weakly. Use ordinary LU
        // directly for stronger scattering. No state is omitted.
        let strength_limit = if plan.global_lmax == 2 { 0.04 } else { 0.125 };
        Some(Self {
            inner,
            outer,
            strength_limit,
        })
    }

    pub fn workspace(&self, n: usize, r: usize) -> usize {
        let inner = self.inner.len();
        let outer = self.outer.len();
        let basis = STEPS * (inner + 2 * outer) * r;
        n * n + (basis + 8 * n * r).max(refeff_linalg::complex32_blocked_lu_workspace(inner))
    }

    pub fn eligible(&self, t: ArrayView2<'_, C>) -> bool {
        let limit = self.strength_limit * self.strength_limit;
        self.outer.iter().all(|&i| t[(0, i)].norm_sqr() <= limit)
    }

    pub fn solve(
        &self,
        layout: &CompactLu,
        g: ArrayView2<'_, C>,
        t: ArrayView2<'_, C>,
    ) -> Option<Array3<C>> {
        let (n, r) = (g.nrows(), layout.columns.len());
        let (s, w) = (self.inner.len(), self.outer.len());
        let inner = &self.inner;
        let outer = &self.outer;
        // For G split into inner and outer rows and columns, factor
        // A = I - G_ii T_i just once. Start with x=A^-1 b_i, y=0.
        let mut a = Matrix::from_shape_fn((s, s).f(), |(i, j)| {
            let mut z = -g[(inner[i], inner[j])] * t[(0, inner[j])];
            if i == j {
                z.re += 1.;
            }
            z
        });
        let lu = Complex32InPlaceLu::factor_blocked(a.view_mut()).ok()?;
        let lower = Matrix::from_shape_fn((w, s).f(), |(i, j)| g[(outer[i], inner[j])]);
        let right = Matrix::from_shape_fn((n, w).f(), |(i, j)| g[(i, outer[j])]);
        let weighted = |v: &Matrix, indices: &[usize]| {
            Matrix::from_shape_fn(v.raw_dim().f(), |(i, j)| t[(0, indices[i])] * v[(i, j)])
        };
        let rhs = |i: usize, j: usize| g[(i, layout.columns[j])];
        let scale = (0..r)
            .map(|j| {
                g.column(layout.columns[j])
                    .iter()
                    .map(|z| z.norm_sqr())
                    .sum::<f32>()
            })
            .collect::<Vec<_>>();
        let mut x = Matrix::from_shape_fn((s, r).f(), |(i, j)| rhs(inner[i], j));
        lu.solve_in_place(x.view_mut()).ok()?;
        let mut residual = product(lower.view(), weighted(&x, inner).view());
        for ((i, j), z) in residual.indexed_iter_mut() {
            *z += rhs(outer[i], j);
        }
        let mut y = Matrix::zeros((w, r).f());
        let mut directions = Vec::<Direction>::with_capacity(STEPS);
        for _ in 0..STEPS {
            // If q is a direction in the outer channels, the corresponding
            // inner direction is h = A^-1 G_io T_o q. Its image in the
            // remaining equations is v = q - G_oo T_o q - G_oi T_i h.
            let mut q = residual.clone();
            let right_q = product(right.view(), weighted(&q, outer).view());
            let mut h = Matrix::from_shape_fn((s, r).f(), |(i, j)| right_q[(inner[i], j)]);
            lu.solve_in_place(h.view_mut()).ok()?;
            let mut v = product(lower.view(), weighted(&h, inner).view());
            for ((i, j), z) in v.indexed_iter_mut() {
                *z = q[(i, j)] - right_q[(outer[i], j)] - *z;
            }
            // Generalized conjugate residuals, with independent coefficients
            // for each incident wave and reorthogonalization of the images.
            for _ in 0..2 {
                for d in &directions {
                    for j in 0..r {
                        let alpha = -narrow(dot(d.image.column(j), v.column(j)));
                        v.column_mut(j).scaled_add(alpha, &d.image.column(j));
                        q.column_mut(j).scaled_add(alpha, &d.outer.column(j));
                        h.column_mut(j).scaled_add(alpha, &d.inner.column(j));
                    }
                }
            }
            let mut worst = 0f32;
            for (j, &norm) in scale.iter().enumerate() {
                let mag = dot(v.column(j), v.column(j)).re.sqrt();
                if !mag.is_finite() || mag == 0. {
                    return None;
                }
                let factor = (1. / mag) as f32;
                for z in v.column_mut(j) {
                    *z *= factor;
                }
                for z in q.column_mut(j) {
                    *z *= factor;
                }
                for z in h.column_mut(j) {
                    *z *= factor;
                }
                let alpha = narrow(dot(v.column(j), residual.column(j)));
                residual.column_mut(j).scaled_add(-alpha, &v.column(j));
                y.column_mut(j).scaled_add(alpha, &q.column(j));
                x.column_mut(j).scaled_add(alpha, &h.column(j));
                let error = residual.column(j).iter().map(|z| z.norm_sqr()).sum::<f32>();
                worst = worst.max(error / norm);
            }
            directions.push(Direction {
                image: v,
                outer: q,
                inner: h,
            });
            if worst <= (16. * f32::EPSILON).powi(2) {
                break;
            }
        }
        let mut solution = Matrix::zeros((n, r).f());
        for (rows, values) in [(inner, x), (outer, y)] {
            for (&i, row) in rows.iter().zip(values.rows()) {
                solution.row_mut(i).assign(&row);
            }
        }
        // The iteration tolerance is a stopping heuristic. Check every
        // original equation, including rows outside the requested sites.
        layout.check(g, t, solution.view())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fms::{
        FmsAtom, FmsRealSpaceEnergyPoint, FmsRealSpacePlanInput, FmsSolver,
        fms_real_space_energy_with_plan, fms_real_space_plan, fms_yprep_geometry,
    };
    use crate::{legendre_normalization_table, spin_orbit_coupling_tables};

    #[test]
    fn angular_elimination_keeps_every_site_and_rejects_unconverged_columns()
    -> Result<(), Box<dyn std::error::Error>> {
        let atoms = (0..81)
            .map(|i| FmsAtom {
                position: [
                    3.1 * (i % 5) as f32 + 0.01 * i as f32,
                    3.3 * ((i / 5) % 5) as f32,
                    3.2 * (i / 25) as f32 + 0.0002 * (i * i) as f32,
                ],
                potential: i32::from(i != 0),
            })
            .collect::<Vec<_>>();
        let geometry = fms_yprep_geometry(2, 2, &atoms)?;
        let spin_orbit = spin_orbit_coupling_tables(2)?;
        let xnlm = legendre_normalization_table(2)?;
        let damping = Array2::zeros((atoms.len(), atoms.len()));
        let mut plan = fms_real_space_plan(FmsRealSpacePlanInput {
            lfms: 1,
            minv: 0,
            spin_channels: 1,
            spin_selector: 0,
            atoms: &atoms,
            max_potential: 1,
            global_lmax: 2,
            raw_potential_lmax: &[1, 2],
            state_capacity: None,
            spin_orbit: &spin_orbit,
            direct_cutoff: 60.,
            mean_square_displacements: damping.view(),
            xnlm: xnlm.view(),
            rotations: geometry.rotations.view(),
            calculated_l: &[true; 3],
            convergence_tolerance: 0.,
            zero_tolerance: 0.,
            full_scattering_matrix_requested: false,
            retain_setup: false,
            retain_pair_tables: false,
            retain_free_propagator: true,
            retain_t_matrix: true,
            retain_system_matrix: true,
        })?;
        let phases = Array3::from_shape_fn((1, 5, 2), |(_, l, p)| {
            C::new(
                if l.abs_diff(2) == 2 {
                    0.015
                } else {
                    0.06 * (p + 1) as f32
                },
                0.001,
            )
        });
        let wave = [C::new(1.4, 0.18)];
        let point = FmsRealSpaceEnergyPoint {
            wave_numbers: &wave,
            phase_shifts: phases.view(),
        };
        let dense = fms_real_space_energy_with_plan(&plan, point)?;
        plan.retain_free_propagator = false;
        plan.retain_t_matrix = false;
        plan.retain_system_matrix = false;
        let layout = CompactLu::new(&plan).unwrap();
        assert_eq!(layout.columns.len(), 13);
        let split = AngularSplit::new(&plan, layout.columns.len()).unwrap();
        let mut g = dense.free_propagator.unwrap();
        let mut t = dense.t_matrix.unwrap();
        assert!(split.eligible(t.view()));
        let result = split.solve(&layout, g.view(), t.view()).unwrap();
        for (x, y) in result.iter().zip(&dense.scattering.scattering) {
            assert!((*x - *y).norm() < 2e-6 * (1. + y.norm()));
        }
        let solver = FmsSolver::default();
        let points = [point];
        let actual = solver
            .spectrum_batched(&plan, &points, Some(1))
            .next()
            .unwrap()?;
        assert_eq!(actual.scattering.scattering, result);
        assert_eq!(solver.schur_counts(), (1, 0));
        t[(0, split.outer[0])] = C::new(0.5, 0.);
        assert!(!split.eligible(t.view()));

        // A weak outer channel alone does not guarantee convergence. Shift
        // all incident waves along a chain beyond the requested site rows.
        g.fill(C::default());
        t.fill(C::default());
        let chain = &split.outer[20..20 + 2 * STEPS];
        for &j in &layout.columns {
            g[(chain[0], j)] = C::new(1., 0.);
        }
        for pair in chain.windows(2) {
            t[(0, pair[0])] = C::new(1. / 32., 0.);
            g[(pair[1], pair[0])] = C::new(32., 0.);
        }
        assert!(split.eligible(t.view()));
        assert!(split.solve(&layout, g.view(), t.view()).is_none());
        Ok(())
    }
}
