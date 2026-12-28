use super::matrices::averaged_t_matrix;
use super::trace::{
    ensure_axis_len, ordinary_path_evaluation_from_setup, validate_ordinary_grid_axes,
};
use super::validation::*;
use super::*;
use ndarray::{Axis, Slice};

/// Electronic inputs shared by all paths of a [`GenfmtOrdinaryPathEvaluator`].
///
/// Supply the same tables as for [`GenfmtOrdinaryPathEnergyGridFromDriverSetupInput`].
/// The driver's header phase shifts may be spin-averaged, so the evaluator
/// needs the original spin-resolved phase shifts even with a checked driver.
#[derive(Debug, Clone, Copy)]
pub struct GenfmtOrdinaryPathEvaluatorInput<'a> {
    /// Source of the active spin count, momenta and wave numbers.
    pub driver_setup: &'a GenfmtDriverSetup,
    /// Inclusive `lmax` indexed by (energy, potential).
    pub angular_limits: ArrayView2<'a, usize>,
    /// FEFF `ph4` indexed by (energy, signed l + offset, spin, potential).
    pub spin_phase_shifts: ArrayView4<'a, Complex>,
    /// Index of l = 0 in the phase table.
    pub signed_angular_offset: usize,
    /// FEFF zero-momentum threshold.
    pub momentum_zero_epsilon: Real,
    /// Associated-Legendre normalization indexed by (m, l).
    pub xnlm: ArrayView2<'a, Real>,
    /// FEFF transition angular momenta `lind`.
    pub transition_angular_momenta: ArrayView1<'a, i32>,
    /// FEFF `rkk2` indexed by (energy, transition, spin).
    pub spin_radial_factors: ArrayView3<'a, Complex>,
}

/// Geometry, transition matrices and output controls for one prepared evaluation.
#[derive(Debug, Clone, Copy)]
pub struct GenfmtOrdinaryPathInput<'a> {
    /// Checked `rdpath`, `setlam` and `rot3i` products for this path.
    pub path_setup: &'a GenfmtPathSetup,
    /// Potential index at the end of each leg, including the absorber.
    pub path_potential_indices: ArrayView1<'a, usize>,
    /// Path-specific `bmati` indexed by (spin, m1 + offset, k1, m2 + offset, k2).
    pub transition_matrices: ArrayView5<'a, Complex>,
    /// Magnetic-axis offset for both transition magnetic indices.
    pub transition_magnetic_offset: usize,
    /// FEFF `ipath`.
    pub path_index: usize,
    /// FEFF `ipr3`/`ipr5`.
    pub print_level: i32,
    /// Requested curved-wave chi amplitude ratio in percent.
    pub curved_wave_criterion_percent: Real,
    /// Zero-based edge index.
    pub edge_start_index: usize,
    /// Number of energy points in the importance integral.
    pub active_energy_count: usize,
    /// Path degeneracy.
    pub degeneracy: Real,
    /// Current path-importance normalization.
    pub current_normalization: Real,
    /// Path positions indexed by (leg, xyz), in bohr.
    pub positions: ArrayView2<'a, Real>,
    /// Small-value threshold used before `atan2`.
    pub phase_epsilon: Real,
}

/// Reusable ordinary GENFMT evaluation for a fixed electronic state.
///
/// Construct once with [`Self::new`] and share immutably across paths. The
/// evaluator owns the spin-selected tables and the j-averaged scattering
/// amplitudes for each (spin, energy, potential, l). It retains no path
/// geometry or output state. Rebuild it when any electronic input changes.
///
/// [`Self::evaluate`] uses the same path kernels and spin accumulation order
/// as [`genfmt_ordinary_path_evaluation_from_driver_setup`].
#[derive(Debug, Clone)]
pub struct GenfmtOrdinaryPathEvaluator {
    angular_limits: Array2<usize>,
    spin_phase_shifts: Array4<Complex>,
    signed_angular_offset: usize,
    spin_radial_factors: Array3<Complex>,
    t_matrices: Array4<Complex>,
    complex_momenta: Array2<Complex>,
    wave_numbers: Array1<Real>,
    momentum_magnitudes: Array1<Real>,
    momentum_zero_epsilon: Real,
    xnlm: Array2<Real>,
    transition_angular_momenta: Array1<i32>,
}

impl GenfmtOrdinaryPathEvaluator {
    /// Select and check active spin channels and precompute the `fmtrxi`
    /// phase exponentials. Entries outside each inclusive `lmax` are ignored.
    pub fn new(input: GenfmtOrdinaryPathEvaluatorInput<'_>) -> Result<Self, GenfmtError> {
        let spins = input.driver_setup.spin_channel_count;
        let grid = &input.driver_setup.spin_momentum_grid;
        let energies = grid.complex_momenta.nrows();
        validate_ordinary_grid_axes(
            spins,
            grid.complex_momenta.view(),
            grid.wave_numbers.view(),
            input.angular_limits,
            input.spin_phase_shifts,
            input.spin_radial_factors,
        )?;
        let transitions = input.transition_angular_momenta.len();
        validate_positive_limit("transition_angular_momenta", transitions)?;
        ensure_axis_len(
            "spin_radial_factors",
            "transition",
            input.spin_radial_factors.shape()[1],
            transitions,
        )?;
        validate_positive_limit("xnlm_rows", input.xnlm.nrows())?;
        validate_positive_limit("xnlm_columns", input.xnlm.ncols())?;

        // Select and validate before sizing the compact tables from lmax.
        let mut selected = Vec::with_capacity(spins);
        for spin in 0..spins {
            let phases = genfmt_spin_phase_shifts(GenfmtSpinPhaseShiftInput {
                spin_phase_shifts: input.spin_phase_shifts,
                angular_limits: input.angular_limits,
                signed_angular_offset: input.signed_angular_offset,
                spin_channel_count: spins,
                mode: GenfmtReferenceEnergyMode::SpinChannel { spin_index: spin },
            })?;
            let radial = genfmt_spin_radial_factors(GenfmtSpinRadialFactorInput {
                spin_radial_factors: input.spin_radial_factors,
                spin_channel_count: spins,
                spin_index: spin,
            })?;
            selected.push((phases.phase_shifts, radial.radial_factors));
        }

        let angular_limits = input
            .angular_limits
            .slice_axis(Axis(0), Slice::from(..energies))
            .to_owned();
        let potentials = angular_limits.ncols();
        let max_l = angular_limits.iter().copied().max().unwrap_or(0);
        let offset = input.signed_angular_offset;
        let mut spin_phase_shifts = Array4::zeros((energies, 2 * max_l + 1, spins, potentials));
        let mut spin_radial_factors = Array3::zeros((energies, transitions, spins));
        // Keep each l series contiguous in the order read by fmtrxi.
        let mut t_matrices = Array4::zeros((spins, energies, potentials, max_l + 1));
        for (spin, (mut phases, mut radial)) in selected.into_iter().enumerate() {
            phases.slice_axis_inplace(Axis(0), Slice::from(..energies));
            phases.slice_axis_inplace(Axis(1), Slice::from(offset - max_l..=offset + max_l));
            spin_phase_shifts
                .index_axis_mut(Axis(2), spin)
                .assign(&phases);
            radial.slice_axis_inplace(Axis(0), Slice::from(..energies));
            radial.slice_axis_inplace(Axis(1), Slice::from(..transitions));
            spin_radial_factors
                .index_axis_mut(Axis(2), spin)
                .assign(&radial);
            for energy in 0..energies {
                let row = phases.index_axis(Axis(0), energy);
                for potential in 0..potentials {
                    let column = row.column(potential);
                    for l in 0..=angular_limits[(energy, potential)] {
                        t_matrices[(spin, energy, potential, l)] =
                            averaged_t_matrix(column, max_l, l)?;
                    }
                }
            }
        }
        Ok(Self {
            angular_limits,
            spin_phase_shifts,
            signed_angular_offset: max_l,
            spin_radial_factors,
            t_matrices,
            complex_momenta: grid.complex_momenta.clone(),
            wave_numbers: grid.wave_numbers.clone(),
            momentum_magnitudes: input
                .driver_setup
                .momentum_grid
                .complex_momentum_magnitudes
                .clone(),
            momentum_zero_epsilon: input.momentum_zero_epsilon,
            xnlm: input.xnlm.to_owned(),
            transition_angular_momenta: input.transition_angular_momenta.to_owned(),
        })
    }

    /// Evaluate a path on the full grid. Supply transition matrices for this
    /// geometry and the same spin and transition ordering used at construction.
    pub fn evaluate(
        &self,
        path: GenfmtOrdinaryPathInput<'_>,
    ) -> Result<GenfmtOrdinaryPathEvaluation, GenfmtError> {
        ordinary_path_evaluation_from_setup(
            GenfmtOrdinaryPathEvaluationFromSetupInput {
                energy_grid: GenfmtOrdinaryPathEnergyGridFromSetupInput {
                    path_setup: path.path_setup,
                    path_potential_indices: path.path_potential_indices,
                    angular_limits: self.angular_limits.view(),
                    spin_phase_shifts: self.spin_phase_shifts.view(),
                    signed_angular_offset: self.signed_angular_offset,
                    complex_momenta: self.complex_momenta.view(),
                    wave_numbers: self.wave_numbers.view(),
                    momentum_zero_epsilon: self.momentum_zero_epsilon,
                    xnlm: self.xnlm.view(),
                    transition_angular_momenta: self.transition_angular_momenta.view(),
                    spin_radial_factors: self.spin_radial_factors.view(),
                    transition_matrices: path.transition_matrices,
                    transition_magnetic_offset: path.transition_magnetic_offset,
                    spin_channel_count: self.t_matrices.shape()[0],
                },
                path_index: path.path_index,
                print_level: path.print_level,
                curved_wave_criterion_percent: path.curved_wave_criterion_percent,
                momentum_magnitudes: self.momentum_magnitudes.view(),
                edge_start_index: path.edge_start_index,
                active_energy_count: path.active_energy_count,
                degeneracy: path.degeneracy,
                current_normalization: path.current_normalization,
                positions: path.positions,
                phase_epsilon: path.phase_epsilon,
            },
            Some(&self.t_matrices),
        )
    }
}
