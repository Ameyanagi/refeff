//! Large independent compact LU systems on a native compute device.
//!
//! FEFF gglu already uses single-complex arithmetic. Each block-pivoted
//! solution must satisfy the unmodified CPU system before any columns are
//! packed into gg. A rejected energy is retried with full CPU pivoting.
mod device;

use super::compact::{CompactLu, SolveCounts};
use super::driver::PreparedEnergy;
use super::{FmsError, FmsRealSpacePlan};
use ndarray::{Array2, Array3, ArrayView2, ShapeBuilder};
use num_complex::Complex32 as C;
use rayon::prelude::*;

use std::sync::{Arc, OnceLock};

/// Defer device discovery until a sweep can benefit from it. Cloned
/// solvers share the result of discovery and the run's counters.
#[derive(Default)]
pub(super) struct Session {
    state: OnceLock<Result<Arc<Context>, String>>,
}

impl Session {
    pub(super) fn context(&self) -> Result<Arc<Context>, String> {
        self.state
            .get_or_init(|| Context::new().map(Arc::new))
            .clone()
    }

    pub(super) fn summary(&self) -> Option<String> {
        self.state
            .get()?
            .as_ref()
            .ok()
            .map(|context| context.summary())
    }
}

pub(super) struct Context {
    solver: &'static device::Solver,
    counts: SolveCounts,
    products: SolveCounts,
    failure: OnceLock<String>,
}

impl Context {
    fn new() -> Result<Self, String> {
        // Only the device, pipelines and scratch capacity survive a run.
        // No system or solution is reused across calculations.
        static DEVICE: OnceLock<Result<device::Solver, String>> = OnceLock::new();
        let solver = DEVICE
            .get_or_init(device::Solver::new)
            .as_ref()
            .map_err(|err| format!("GPU FMS is unavailable: {err}"))?;
        solver.check_device()?;
        Ok(Self {
            solver,
            counts: SolveCounts::default(),
            products: SolveCounts::default(),
            failure: OnceLock::new(),
        })
    }

    fn summary(&self) -> String {
        let (accepted, retried) = self.counts.totals();
        let mut message = format!(
            "FMS on {} accepted {accepted} GPU systems and retried {retried} on the CPU",
            self.solver.name
        );
        let (checked, repeated) = self.products.totals();
        if checked + repeated != 0 {
            message.push_str(&format!(
                ". Verified {checked} symmetry solves with GPU products and rechecked {repeated} on the CPU"
            ));
        }
        if let Some(error) = self.failure.get() {
            message.push_str(&format!(" ({error})"));
        }
        message
    }
}

/// One per sweep. All energies have the same atom order and block offsets.
pub(super) struct Products {
    context: Arc<Context>,
    offsets: OnceLock<Result<wgpu::Buffer, String>>,
}

impl Products {
    pub(super) fn new(context: Arc<Context>) -> Self {
        Self {
            context,
            offsets: OnceLock::new(),
        }
    }

    pub(super) fn verify(
        &self,
        g0: &super::pairs::RotatedBlocks<'_>,
        weighted: ArrayView2<'_, C>,
        layout: &CompactLu,
        solution: ArrayView2<'_, C>,
    ) -> Option<Array3<C>> {
        if self.context.failure.get().is_some() {
            return None;
        }
        let (n, r) = weighted.dim();
        let result = self.context.solver.product(
            r,
            &self.offsets,
            g0.starts,
            &g0.blocks,
            weighted.as_slice_memory_order()?,
        );
        let verified = match result {
            Ok(data) => {
                let product = Array2::from_shape_vec((n, r).f(), data).ok()?;
                layout.check_product(solution, product.view(), |i, j| g0.entry(i, j, n))
            }
            Err(error) => {
                let _ = self.context.failure.set(error);
                None
            }
        };
        self.context.products.record(verified.is_some());
        verified
    }
}

pub(super) struct Sweep {
    context: Arc<Context>,
    layout: CompactLu,
    capacity: usize,
}

impl Sweep {
    pub(super) fn new(
        context: Arc<Context>,
        plan: &FmsRealSpacePlan<'_>,
        limit: usize,
    ) -> Option<Self> {
        let n = plan.state_count();
        if !(288..=2048).contains(&n) || limit < 2 || context.failure.get().is_some() {
            return None;
        }
        let layout = CompactLu::new(plan)?;
        let capacity = limit
            .min(context.solver.max_batch(n, layout.columns.len()))
            .min(16);
        (capacity > 0).then_some(Self {
            context,
            layout,
            capacity,
        })
    }

    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(super) fn solve(
        &self,
        plan: &FmsRealSpacePlan<'_>,
        energies: &[Result<PreparedEnergy, FmsError>],
        while_running: impl FnOnce(),
    ) -> Vec<Option<Array3<C>>> {
        if self.context.failure.get().is_some() {
            // A previous batch lost the device. Finish the rest on the CPU.
            return vec![None; energies.len()];
        }
        let n = plan.state_count();
        let columns = &self.layout.columns;
        let buffers = energies
            .iter()
            .map(|energy| {
                let prepared = energy.as_ref().ok()?;
                Some((
                    prepared.free_propagator.as_slice_memory_order()?,
                    prepared.t_matrix.as_slice_memory_order()?,
                ))
            })
            .collect::<Option<Vec<_>>>();
        let Some(buffers) = buffers else {
            // The driver reports errors in the same order as a CPU sweep.
            return vec![None; energies.len()];
        };
        // Form [I - G0 T | G0(:, selected)] directly in the mapped buffer.
        // The plan has single-spin kets with a diagonal T and column-major G0.
        let pack = |index: usize, data: &mut [C], m: usize| {
            let (g0, t) = buffers[index];
            for (j, column) in data.chunks_exact_mut(m).take(n).enumerate() {
                let src = &g0[j * n..(j + 1) * n];
                let factor = t[j];
                for (dst, &g) in column[..n].iter_mut().zip(src) {
                    *dst = -g * factor;
                }
                column[j] += C::new(1., 0.);
            }
            for (column, &j) in data[m * m..].chunks_exact_mut(m).zip(columns) {
                column[..n].copy_from_slice(&g0[j * n..(j + 1) * n]);
            }
        };
        let results = match self.context.solver.solve_packed(
            n,
            columns.len(),
            energies.len(),
            pack,
            while_running,
        ) {
            Ok(results) => results,
            Err(error) => {
                self.context.counts.retry(energies.len());
                let _ = self.context.failure.set(error);
                return vec![None; energies.len()];
            }
        };
        energies
            .par_iter()
            .zip(results)
            .map(|(energy, x)| {
                let x = ArrayView2::from_shape((n, columns.len()).f(), &x).ok()?;
                let prepared = energy.as_ref().ok()?;
                let checked =
                    self.layout
                        .check(prepared.free_propagator.view(), prepared.t_matrix.view(), x);
                self.context.counts.record(checked.is_some());
                checked
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use ndarray::Array2;
    use refeff_linalg::complex32_matmul;

    struct System {
        matrix: Array2<C>,
        rhs: Array2<C>,
    }

    impl System {
        fn accepts(&self, x: ArrayView2<'_, C>) -> bool {
            let product = complex32_matmul(self.matrix.view(), x);
            product
                .iter()
                .zip(&self.rhs)
                .all(|(ax, b)| (*ax - *b).norm() <= 1e-5 * (1. + b.norm()))
        }
    }

    #[test]
    fn residual_kernel_uses_every_block_and_refreshes_energy_data() {
        let Ok(context) = Context::new() else {
            return;
        };
        for width in [9, 16] {
            let offsets = OnceLock::new();
            let atoms = 5;
            let n = width * atoms;
            let starts = (0..atoms * atoms)
                .map(|pair| width * ((3 * pair + pair / atoms) % 7))
                .collect::<Vec<_>>();
            // Binary fractions keep every sum exact. Include repeated,
            // nonsymmetric blocks and a zero block for excluded pairs.
            for wave in [1, 3] {
                let blocks = (0..7 * width * width)
                    .map(|i| {
                        if i < width * width {
                            C::default()
                        } else {
                            C::new(((i * wave) % 23) as f32 - 12., (i % 19) as f32 - 8.) / 32.
                        }
                    })
                    .collect::<Vec<_>>();
                let matrix = Array2::from_shape_fn((n, n).f(), |(i, j)| {
                    let offset = starts[i / width + (j / width) * atoms];
                    blocks[width * (offset + j % width) + i % width]
                });
                let weighted = Array2::from_shape_fn((n, width).f(), |(i, j)| {
                    C::new((j * wave) as f32 - 9., (i % 17) as f32 - 7.) / 64.
                });
                let actual = context
                    .solver
                    .product(
                        width,
                        &offsets,
                        &starts,
                        &blocks,
                        weighted.as_slice_memory_order().unwrap(),
                    )
                    .unwrap();
                let expected = complex32_matmul(matrix.view(), weighted.view());
                assert_eq!(actual, expected.as_slice_memory_order().unwrap());
            }
        }
    }

    #[test]
    fn compact_sweep_matches_dense_across_gpu_batches() -> Result<(), Box<dyn std::error::Error>> {
        use crate::fms::{
            FmsAtom, FmsBackend, FmsRealSpaceEnergyPoint, FmsRealSpacePlanInput, FmsSolver,
            fms_real_space_plan, fms_yprep_geometry,
        };
        use crate::{legendre_normalization_table, spin_orbit_coupling_tables};

        let Ok(gpu) = FmsSolver::new(FmsBackend::Gpu) else {
            return Ok(());
        };
        // 33 d-shell sites give 297 states, requiring padding on both axes.
        let atoms = (0..33)
            .map(|i| FmsAtom {
                position: [
                    2. * (i % 4) as f32,
                    2. * (i / 4 % 4) as f32,
                    2. * (i / 16) as f32,
                ],
                potential: if i == 0 { 0 } else { 1 },
            })
            .collect::<Vec<_>>();
        let spin_orbit = spin_orbit_coupling_tables(2)?;
        let xnlm = legendre_normalization_table(2)?;
        let geometry = fms_yprep_geometry(2, 2, &atoms)?;
        let damping = Array2::zeros((atoms.len(), atoms.len()));
        let plan = fms_real_space_plan(FmsRealSpacePlanInput {
            lfms: 1,
            minv: 0,
            spin_channels: 1,
            spin_selector: 0,
            atoms: &atoms,
            max_potential: 1,
            global_lmax: 2,
            raw_potential_lmax: &[2, 2],
            state_capacity: None,
            spin_orbit: &spin_orbit,
            direct_cutoff: 9.,
            mean_square_displacements: damping.view(),
            xnlm: xnlm.view(),
            rotations: geometry.rotations.view(),
            calculated_l: &[true; 3],
            convergence_tolerance: 0.,
            zero_tolerance: 0.,
            full_scattering_matrix_requested: false,
            retain_setup: false,
            retain_pair_tables: false,
            retain_free_propagator: false,
            retain_t_matrix: false,
            retain_system_matrix: false,
        })?;
        let phases = Array3::from_shape_fn((1, 5, 2), |(_, l, p)| {
            C::new(0.02 * (p + 1) as f32 / (l + 1) as f32, 0.001)
        });
        let energies = (0..7)
            .map(|i| [C::new(1.3 + 0.2 * i as f32, 0.16)])
            .collect::<Vec<_>>();
        let points = energies
            .iter()
            .map(|wave| FmsRealSpaceEnergyPoint {
                wave_numbers: wave,
                phase_shifts: phases.view(),
            })
            .collect::<Vec<_>>();
        // Three systems per batch exercise both prefetch and a short final batch.
        let budget = Some(3 * 64 * plan.state_count().pow(2));
        let dense = FmsSolver::new(FmsBackend::Dense)?;
        let reference = dense.spectrum_batched(&plan, &points, budget);
        let actual = gpu.spectrum_batched(&plan, &points, budget);
        for (expected, result) in reference.zip(actual) {
            let expected = expected?.scattering.scattering;
            let result = result?.scattering.scattering;
            assert_eq!(result.dim(), expected.dim());
            for (a, b) in result.iter().zip(&expected) {
                assert!((*a - *b).norm() <= 2e-5 * (1. + b.norm()));
            }
        }
        assert!(
            gpu.gpu_summary()
                .unwrap()
                .contains("accepted 7 GPU systems and retried 0")
        );
        Ok(())
    }

    #[test]
    fn panel_pivots_padding_and_cpu_retry() {
        let Ok(context) = Context::new() else {
            // No hardware adapter on most CI machines. Host-side acceptance
            // and rejection are also tested in the compact LU module.
            return;
        };
        let solver = context.solver;
        for (n, columns) in [(131, 17), (65, 9), (61, 1), (64, 16), (17, 3)] {
            let mut matrix = Array2::from_shape_fn((n, n).f(), |(i, j)| {
                let angle = (i * n + j) as f32;
                C::new(angle.cos(), angle.sin()) / (n as f32)
            });
            for i in 0..n {
                matrix[(i, i)].re += 2.;
            }
            for i in (0..n - 1).step_by(16) {
                for j in 0..n {
                    matrix.swap((i, j), (i + 1, j));
                }
            }
            let expected = Array2::from_shape_fn((n, columns).f(), |(i, j)| {
                C::new(i as f32 / n as f32, (j + 1) as f32 / columns as f32)
            });
            let rhs = complex32_matmul(matrix.view(), expected.view());
            let negative = -&rhs;
            let packed = matrix.as_slice_memory_order().unwrap();
            let answer = solver
                .solve(
                    n,
                    columns,
                    &[
                        (packed, rhs.as_slice_memory_order().unwrap()),
                        (packed, negative.as_slice_memory_order().unwrap()),
                    ],
                )
                .unwrap();
            let system = System { matrix, rhs };
            for (i, values) in answer.iter().enumerate() {
                let mut x = Array2::from_shape_vec((n, columns).f(), values.clone()).unwrap();
                if i == 1 {
                    x = -x;
                }
                assert!(system.accepts(x.view()));
                assert!(
                    x.iter()
                        .zip(&expected)
                        .all(|(a, b)| (*a - *b).norm() < 1e-5)
                );
            }
        }

        // A permutation with no pivot inside the first panel is nonsingular,
        // but only the full CPU pivot search can solve it.
        let mut matrix = Array2::eye(32);
        matrix.swap((0, 0), (16, 0));
        matrix.swap((0, 16), (16, 16));
        let system = System {
            matrix,
            rhs: Array2::from_elem((32, 1).f(), C::new(1., 0.)),
        };
        let answer = solver
            .solve(
                32,
                1,
                &[(
                    system.matrix.as_slice_memory_order().unwrap(),
                    system.rhs.as_slice_memory_order().unwrap(),
                )],
            )
            .unwrap();
        let x = ArrayView2::from_shape((32, 1).f(), &answer[0]).unwrap();
        assert!(!system.accepts(x));
        let lu = refeff_linalg::complex32_faer_lu_factor(system.matrix.view()).unwrap();
        let retry = refeff_linalg::complex32_faer_lu_solve(&lu, system.rhs.view()).unwrap();
        assert!(system.accepts(retry.view()));
    }
}
