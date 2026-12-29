use super::*;
use rayon::prelude::*;
use std::sync::Mutex;

pub fn fms_driver_setup(input: FmsDriverSetupInput<'_>) -> Result<FmsDriverSetup, FmsError> {
    ensure_spin_channels(input.spin_channels)?;
    if input.atoms.is_empty() {
        return Err(FmsError::EmptyCluster);
    }
    if input.max_potential >= input.raw_potential_lmax.len() {
        return Err(FmsError::TableIndexOutOfRange {
            table: "lipotx",
            axis: "potential",
            index: input.max_potential,
        });
    }

    let potential_count = input
        .max_potential
        .checked_add(1)
        .ok_or(FmsError::IntegerOverflow {
            field: "max_potential",
            value: input.max_potential,
        })?;
    let potential_lmax = input
        .raw_potential_lmax
        .iter()
        .take(potential_count)
        .map(|&lmax| clamp_fms_lipotx(lmax, input.global_lmax))
        .collect::<Vec<_>>();

    let atom_potentials = input
        .atoms
        .iter()
        .map(|atom| checked_potential(atom.potential, input.max_potential))
        .collect::<Result<Vec<_>, _>>()?;
    let absorber_potential = atom_potentials
        .first()
        .copied()
        .ok_or(FmsError::EmptyCluster)?;
    let (potential_start, potential_end) = if input.lfms == 0 {
        (absorber_potential, absorber_potential)
    } else {
        (0, input.max_potential)
    };

    let state_kets = construct_state_kets_with_limit(
        input.spin_channels,
        &atom_potentials,
        &potential_lmax,
        input.global_lmax,
        input.state_capacity,
    )
    .map_err(fms_state_ket_error)?;

    for potential in potential_start..=potential_end {
        representative_offset(&state_kets.representative_offsets, potential)?;
    }

    Ok(FmsDriverSetup {
        potential_lmax,
        potential_start,
        potential_end,
        state_kets,
    })
}

/// Select the FEFF FMS scattering branch for a raw `minv` value.
///
/// FEFF dispatches `minv=0` to LU, `1` to BiCGStab/VdV, `2` to recursion,
/// `3` to Graves-Morris/Salam, and every other value to TFQMR. When a full
/// scattering matrix is requested, FEFF forces all non-LU choices back to LU.
pub fn fms_scattering_method_selection(
    minv: i32,
    full_scattering_matrix_requested: bool,
) -> FmsScatteringMethodSelection {
    let forced_lu_for_full_scattering = full_scattering_matrix_requested && minv != 0;
    let effective_minv = if forced_lu_for_full_scattering {
        0
    } else {
        minv
    };
    let method = match effective_minv {
        0 => FmsScatteringMethod::Lu,
        1 => FmsScatteringMethod::BiCgStab,
        2 => FmsScatteringMethod::Recursion,
        3 => FmsScatteringMethod::GravesMorris,
        _ => FmsScatteringMethod::Tfqmr,
    };

    FmsScatteringMethodSelection {
        effective_minv,
        method,
        forced_lu_for_full_scattering,
    }
}

/// Build a reusable, `Sync` [`FmsRealSpacePlan`] from every FEFF FMS
/// real-space input that stays fixed across an energy sweep.
///
/// This runs [`fms_driver_setup`] exactly once (state kets, clamped `lipotx`,
/// and the active potential range never depend on energy), so callers that
/// sweep many energy points build the plan a single time and reuse it via
/// [`fms_real_space_energy_with_plan`] or [`fms_real_space_spectrum`] instead
/// of paying `fms_driver_setup`'s cost on every point.
pub fn fms_real_space_plan(
    input: FmsRealSpacePlanInput<'_>,
) -> Result<FmsRealSpacePlan<'_>, FmsError> {
    let setup = fms_driver_setup(FmsDriverSetupInput {
        lfms: input.lfms,
        spin_channels: input.spin_channels,
        atoms: input.atoms,
        max_potential: input.max_potential,
        global_lmax: input.global_lmax,
        raw_potential_lmax: input.raw_potential_lmax,
        state_capacity: input.state_capacity,
    })?;

    Ok(FmsRealSpacePlan {
        setup,
        minv: input.minv,
        spin_channels: input.spin_channels,
        spin_selector: input.spin_selector,
        atoms: std::borrow::Cow::Borrowed(input.atoms),
        global_lmax: input.global_lmax,
        spin_orbit: std::borrow::Cow::Borrowed(input.spin_orbit),
        direct_cutoff: input.direct_cutoff,
        mean_square_displacements: input.mean_square_displacements.into(),
        xnlm: input.xnlm.into(),
        rotations: input.rotations.into(),
        calculated_l: std::borrow::Cow::Borrowed(input.calculated_l),
        convergence_tolerance: input.convergence_tolerance,
        zero_tolerance: input.zero_tolerance,
        full_scattering_matrix_requested: input.full_scattering_matrix_requested,
        retain_setup: input.retain_setup,
        retain_pair_tables: input.retain_pair_tables,
        retain_free_propagator: input.retain_free_propagator,
        retain_t_matrix: input.retain_t_matrix,
        retain_system_matrix: input.retain_system_matrix,
        repeated: Default::default(),
        symmetry: Default::default(),
    })
}

/// Assemble and solve one real-space FEFF FMS energy point against a
/// pre-built [`FmsRealSpacePlan`].
///
/// This wires the top-level `fmspack` sequence for real-space FMS after
/// `xprep` has prepared geometry tables and after [`fms_real_space_plan`] has
/// prepared energy-independent state: build spin-resolved `xrho`/`xclm`,
/// assemble `g0`, build the compact T-matrix, normalize `minv`, and dispatch
/// the selected scattering solver. The function is pure in `plan` and
/// `point`, so it is safe to call from any thread, e.g. via
/// [`fms_real_space_spectrum`].
pub fn fms_real_space_energy_with_plan(
    plan: &FmsRealSpacePlan<'_>,
    point: FmsRealSpaceEnergyPoint<'_>,
) -> Result<FmsRealSpaceEnergyResult, FmsError> {
    let mut scratch = EnergyScratch::default();
    let prepared = prepare_energy(plan, point, &mut scratch)?;
    finish_energy(plan, prepared, &mut scratch, None)
}

#[derive(Default)]
struct EnergyScratch {
    packed_rows: Vec<Complex32>,
    free_propagator: Option<Array2<Complex32>>,
}

pub(super) struct PreparedEnergy {
    pub(super) free_propagator: Array2<Complex32>,
    pub(super) t_matrix: Array2<Complex32>,
    pair_tables: Option<FmsSpinPairTables>,
}

impl PreparedEnergy {
    // A checked projection needs only the T-matrix to finish a compact result.
    fn compact(t_matrix: Array2<Complex32>) -> Self {
        Self {
            free_propagator: Array2::zeros((0, 0)),
            t_matrix,
            pair_tables: None,
        }
    }
}

pub(super) fn validate_energy(
    plan: &FmsRealSpacePlan<'_>,
    point: FmsRealSpaceEnergyPoint<'_>,
) -> Result<(), FmsError> {
    crate::execution::checkpoint()?;
    ensure_spin_channels(plan.spin_channels)?;
    if point.wave_numbers.len() != plan.spin_channels {
        return Err(FmsError::SpinChannelCountMismatch {
            table: "ck",
            expected: plan.spin_channels,
            actual: point.wave_numbers.len(),
        });
    }
    if point.phase_shifts.shape()[0] != plan.spin_channels {
        return Err(FmsError::SpinChannelCountMismatch {
            table: "xphase",
            expected: plan.spin_channels,
            actual: point.phase_shifts.shape()[0],
        });
    }

    Ok(())
}

pub(super) fn energy_t_matrix(
    plan: &FmsRealSpacePlan<'_>,
    point: FmsRealSpaceEnergyPoint<'_>,
) -> Result<Array2<Complex32>, FmsError> {
    fms_t_matrix_table(FmsTMatrixTableInput {
        states: &plan.setup.state_kets.states,
        atoms: &plan.atoms,
        spin_channels: plan.spin_channels,
        spin_selector: plan.spin_selector,
        phase_shifts: point.phase_shifts,
        spin_orbit: &plan.spin_orbit,
    })
}

fn prepare_energy(
    plan: &FmsRealSpacePlan<'_>,
    point: FmsRealSpaceEnergyPoint<'_>,
    scratch: &mut EnergyScratch,
) -> Result<PreparedEnergy, FmsError> {
    validate_energy(plan, point)?;
    let (free_propagator, pair_tables) = super::pairs::fms_plan_free_propagator(
        plan,
        point.wave_numbers,
        scratch
            .free_propagator
            .take()
            .unwrap_or_else(|| Array2::zeros((0, 0).f())),
        (plan.spin_channels == 1).then_some(&plan.repeated),
    )?;
    let t_matrix = energy_t_matrix(plan, point)?;
    Ok(PreparedEnergy {
        free_propagator,
        t_matrix,
        pair_tables,
    })
}

fn finish_energy(
    plan: &FmsRealSpacePlan<'_>,
    prepared: PreparedEnergy,
    scratch: &mut EnergyScratch,
    accelerated: Option<Array3<Complex32>>,
) -> Result<FmsRealSpaceEnergyResult, FmsError> {
    let PreparedEnergy {
        free_propagator,
        t_matrix,
        pair_tables,
    } = prepared;
    let method_selection =
        fms_scattering_method_selection(plan.minv, plan.full_scattering_matrix_requested);
    let mut scattering = if let Some(scattering) = accelerated {
        FmsScatteringResult {
            method: FmsScatteringMethod::Lu,
            system_matrix: None,
            scattering,
            full_scattering: None,
            multiple_scattering_order: None,
        }
    } else {
        fms_scattering(FmsScatteringInput {
            method: method_selection.method,
            calculate_full_scattering: plan.full_scattering_matrix_requested,
            states: &plan.setup.state_kets.states,
            spin_channels: plan.spin_channels,
            global_lmax: plan.global_lmax,
            potential_lmax: &plan.setup.potential_lmax,
            representative_offsets: &plan.setup.state_kets.representative_offsets,
            potential_start: plan.setup.potential_start,
            potential_end: plan.setup.potential_end,
            free_propagator: free_propagator.view(),
            t_matrix: t_matrix.view(),
            calculated_l: &plan.calculated_l,
            convergence_tolerance: plan.convergence_tolerance,
            zero_tolerance: plan.zero_tolerance,
        })?
    };
    if !plan.retain_system_matrix {
        scattering.system_matrix = None;
    }

    let retained_free = if plan.retain_free_propagator {
        Some(free_propagator)
    } else {
        scratch.free_propagator = Some(free_propagator);
        None
    };
    Ok(FmsRealSpaceEnergyResult {
        setup: plan.retain_setup.then(|| plan.setup.clone()),
        method_selection,
        pair_tables,
        free_propagator: retained_free,
        t_matrix: plan.retain_t_matrix.then_some(t_matrix),
        scattering,
    })
}

/// Solve every energy point in `energies` against a shared [`FmsRealSpacePlan`]
/// in parallel, preserving each point's index in the returned `Vec`.
///
/// [`fms_real_space_energy_with_plan`] is a pure function of `plan` and one
/// [`FmsRealSpaceEnergyPoint`], so results do not depend on evaluation order;
/// `rayon`'s indexed `collect` keeps this function's output in the exact
/// order of `energies`, matching a sequential loop bit-for-bit.
pub fn fms_real_space_spectrum(
    plan: &FmsRealSpacePlan<'_>,
    energies: &[FmsRealSpaceEnergyPoint<'_>],
) -> Vec<Result<FmsRealSpaceEnergyResult, FmsError>> {
    energies
        .into_par_iter()
        .map(|&point| fms_real_space_energy_with_plan(plan, point))
        .collect()
}

/// Assemble and solve one real-space FEFF FMS energy point.
///
/// This wires the top-level `fmspack` sequence for real-space FMS after
/// `xprep` has prepared geometry tables: setup state kets, build spin-resolved
/// `xrho`/`xclm`, assemble `g0`, build the compact T-matrix, normalize `minv`,
/// and dispatch the selected scattering solver.
///
/// This is a thin wrapper around [`fms_real_space_plan`] and
/// [`fms_real_space_energy_with_plan`] for callers that only need a single
/// energy point; it always retains every intermediate (matching this
/// function's historical behavior). Callers sweeping many energy points
/// should build a [`FmsRealSpacePlan`] once and call
/// [`fms_real_space_spectrum`] instead.
pub fn fms_real_space_energy(
    input: FmsRealSpaceEnergyInput<'_>,
) -> Result<FmsRealSpaceEnergyResult, FmsError> {
    let plan = fms_real_space_plan(FmsRealSpacePlanInput {
        lfms: input.lfms,
        minv: input.minv,
        spin_channels: input.spin_channels,
        spin_selector: input.spin_selector,
        atoms: input.atoms,
        max_potential: input.max_potential,
        global_lmax: input.global_lmax,
        raw_potential_lmax: input.raw_potential_lmax,
        state_capacity: input.state_capacity,
        spin_orbit: input.spin_orbit,
        direct_cutoff: input.direct_cutoff,
        mean_square_displacements: input.mean_square_displacements,
        xnlm: input.xnlm,
        rotations: input.rotations,
        calculated_l: input.calculated_l,
        convergence_tolerance: input.convergence_tolerance,
        zero_tolerance: input.zero_tolerance,
        full_scattering_matrix_requested: input.full_scattering_matrix_requested,
        retain_setup: true,
        retain_pair_tables: true,
        retain_free_propagator: true,
        retain_t_matrix: true,
        retain_system_matrix: true,
    })?;
    fms_real_space_energy_with_plan(
        &plan,
        FmsRealSpaceEnergyPoint {
            wave_numbers: input.wave_numbers,
            phase_shifts: input.phase_shifts,
        },
    )
}

/// Consume energy results in ordered, bounded batches. At most one worker-sized
/// batch is retained; callers can write each result before requesting the next.
/// `memory_budget_bytes` is a conservative dense-matrix working-set estimate,
/// not a hard allocator limit. A single energy may exceed a smaller budget.
pub fn fms_real_space_spectrum_batched<'a, 'b: 'a, 'c: 'a>(
    plan: &'a FmsRealSpacePlan<'b>,
    energies: &'a [FmsRealSpaceEnergyPoint<'c>],
    memory_budget_bytes: Option<usize>,
) -> impl Iterator<Item = Result<FmsRealSpaceEnergyResult, FmsError>> + 'a {
    FmsSolver::dense().spectrum_batched(plan, energies, memory_budget_bytes)
}

/// Strategy for compact real-space FMS. The original dense solver remains
/// available for reproducible comparisons, unsupported inputs and retries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FmsBackend {
    /// Use symmetry, angular-channel elimination and verified blocked LU where applicable.
    /// A GPU build can check large d- and f-shell systems on the device.
    #[default]
    Auto,
    /// Use full CPU LU for every LU system.
    Dense,
    /// Batch large compact systems on the GPU. Use Auto for small systems.
    Gpu,
}

/// A calculation's FMS solver. Clones share GPU resources and counters,
/// but energies and geometry belong to the caller's plan.
#[derive(Clone, Default)]
pub struct FmsSolver {
    backend: FmsBackend,
    reductions: std::sync::Arc<super::compact::SolveCounts>,
    blocked: std::sync::Arc<super::compact::SolveCounts>,
    schur: std::sync::Arc<super::compact::SolveCounts>,
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    gpu: std::sync::Arc<super::gpu::Session>,
}

impl FmsSolver {
    /// With multiple workers, smaller sweeps always run on the CPU.
    /// Their centers can run concurrently without queuing device work.
    pub const PARALLEL_GPU_MIN_STATES: usize = 288;

    fn dense() -> Self {
        Self {
            backend: FmsBackend::Dense,
            ..Self::default()
        }
    }

    /// Initialize the requested backend. Explicit GPU selection reports
    /// missing build features or hardware before starting the calculation.
    pub fn new(backend: FmsBackend) -> Result<Self, String> {
        let solver = Self {
            backend,
            ..Self::default()
        };
        if backend == FmsBackend::Gpu {
            #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
            solver.gpu.context()?;
            #[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
            return Err("GPU FMS requires a native build with --features gpu".to_owned());
        }
        Ok(solver)
    }

    /// Solver selection used to qualify execution provenance.
    pub fn backend(&self) -> FmsBackend {
        self.backend
    }

    /// Symmetry solves accepted after verification, and full CPU retries.
    /// Includes projections checked on the GPU. Full-size LU solves
    /// without an attempted projection do not contribute.
    pub fn symmetry_counts(&self) -> (usize, usize) {
        self.reductions.totals()
    }

    /// Verified Schur complement solves and retries with full-size LU.
    pub fn schur_counts(&self) -> (usize, usize) {
        self.schur.totals()
    }

    /// Verified full-size blocked LU solves and ordinary CPU retries.
    pub fn blocked_counts(&self) -> (usize, usize) {
        self.blocked.totals()
    }

    /// Counts include only completed systems. The GPU backend checks every
    /// solution against its original equations before accepting it.
    pub fn gpu_summary(&self) -> Option<String> {
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        {
            self.gpu.summary()
        }
        #[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
        {
            None
        }
    }

    /// Solve in bounded batches, retaining energy order and the requested
    /// intermediates. Compact CPU output can queue several waves of work so
    /// faster cores need not wait for slower cores between individual waves.
    pub fn spectrum_batched<'a, 'b: 'a, 'c: 'a>(
        &self,
        plan: &'a FmsRealSpacePlan<'b>,
        energies: &'a [FmsRealSpaceEnergyPoint<'c>],
        memory_budget_bytes: Option<usize>,
    ) -> impl Iterator<Item = Result<FmsRealSpaceEnergyResult, FmsError>> + 'a + use<'a, 'b, 'c>
    {
        let states = plan.state_count();
        let workers = rayon::current_num_threads();
        let compact = !plan.retain_pair_tables
            && !plan.retain_free_propagator
            && !plan.retain_system_matrix
            && !plan.full_scattering_matrix_requested;
        // Packed rotations for disordered d-shell clusters are shared
        // by every worker, including the workers preparing GPU batches.
        let shared = if !plan.retain_pair_tables
            && plan.spin_channels == 1
            && states == 9 * plan.atoms.len()
            && let Some(first) = energies.first()
            && let [wave] = first.wave_numbers
            && let Ok(geometry) = super::pairs::plan_geometry(plan, *wave, &plan.repeated)
        {
            geometry.stream_workspace() * size_of::<Complex32>()
        } else {
            0
        };
        let memory_budget_bytes = memory_budget_bytes.map(|bytes| bytes.saturating_sub(shared));
        let capacity = |elements: usize| {
            let bytes = elements.saturating_mul(size_of::<Complex32>()).max(1);
            memory_budget_bytes.map_or(usize::MAX, |budget| (budget / bytes).max(1))
        };
        // Dense solves and GPU prefetch can hold multiple full matrices.
        let mut limit = capacity(states.saturating_mul(states).saturating_mul(8));
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        let gpu = (self.backend == FmsBackend::Gpu)
            .then(|| self.gpu.context().ok())
            .flatten()
            .and_then(|context| {
                super::gpu::Sweep::new(context, plan, energies, compact, limit, memory_budget_bytes)
            });
        let cpu = self.backend != FmsBackend::Dense && !energies.is_empty();
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        let cpu = cpu && gpu.is_none();
        let symmetry = if cpu {
            plan.symmetry
                .get_or_init(|| super::symmetry::SymmetryPlan::new(plan))
                .as_ref()
        } else {
            None
        };
        let in_place = (cpu && compact)
            .then(|| super::compact::CompactLu::new(plan))
            .flatten();
        let mut packed = None;
        let mut blocked = None;
        let mut split = None;
        if let Some(layout) = &in_place {
            // CPU LU reuses G0 for its factors. Allow a second dense
            // matrix for scratch unless the packed layout gives a tighter
            // bound. Assembly and solving use that scratch at different times.
            let matrix = states * states;
            let rhs = states * layout.columns.len();
            let mut solve = symmetry.map_or(rhs, |projected| projected.workspace().max(rhs));
            // On asymmetric clusters we can keep G0 for an independent
            // check of the angular or blocked solve. A failed symmetry
            // solve always retries with ordinary LU.
            if symmetry.is_none() && states >= 384 {
                let panel = refeff_linalg::complex32_blocked_lu_workspace(states);
                if panel != 0 {
                    // Keep G0 and the LU factors for a possible correction.
                    // The panel scratch and the residual products do not overlap.
                    solve = matrix + (2 * rhs + panel).max(6 * rhs);
                    blocked = Some(self.blocked.clone());
                }
                split = super::schur::AngularSplit::new(plan, layout.columns.len());
                if let Some(channels) = &split {
                    solve = solve.max(channels.workspace(states, layout.columns.len()));
                }
            }
            limit = capacity(matrix + (matrix + rhs).max(solve) + 16 * states);
            // For uniform s/p/d clusters the reduced solve reads only a
            // fraction of G0. Avoid writing and rereading the full matrix
            // even if it would fit in the per-worker memory budget.
            let prefer_panels =
                states >= 9 * 80 && states == 9 * plan.atoms.len() && layout.columns.len() == 9;
            let requested = workers.min(energies.len());
            if (prefer_panels || limit < requested)
                && let Some(solver) = symmetry
                && let [wave] = energies[0].wave_numbers
                && let Ok(geometry) = super::pairs::plan_geometry(plan, *wave, &plan.repeated)
                && let Some(assembly) = geometry.packed_workspace()
            {
                // Include T, pivots and LU scratch in addition to G0.
                let scratch = assembly.max(solve);
                limit = capacity(matrix + scratch + 16 * states);
                if (prefer_panels || limit < requested)
                    && let Some(rows) = solver.seed_rows(states / plan.atoms.len())
                {
                    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
                    let (rows, assembly) = {
                        let mut rows = rows;
                        let mut assembly = assembly;
                        let width = layout.columns.len();
                        if states >= 3072
                            && matches!(width, 9 | 16)
                            && states == width * plan.atoms.len()
                            && let Ok(context) = self.gpu.context()
                        {
                            rows.gpu = Some(super::gpu::Products::new(context));
                            assembly = 2 * assembly + 2 * rhs;
                        }
                        (rows, assembly)
                    };
                    let elements = rows.workspace(states) + assembly + solve + 16 * states;
                    let panel_limit = capacity(elements);
                    if panel_limit > limit || (prefer_panels && panel_limit >= limit.min(requested))
                    {
                        limit = panel_limit;
                        packed = Some((solver, geometry, rows));
                    }
                }
            }
        }
        // Limit live matrices, not the number of energies waiting for a
        // worker. On heterogeneous CPUs a fast core can immediately take
        // the next energy while a slower core finishes its previous one.
        let lanes = workers.min(limit);
        let batch = if self.backend != FmsBackend::Dense && compact {
            6 * lanes
        } else {
            lanes
        };
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        let batch = gpu.as_ref().map_or(batch, super::gpu::Sweep::capacity);
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        let (mut upcoming, mut prefetched) = (energies.chunks(batch).skip(1), None);
        let mut scratch_pool = (0..lanes.min(energies.len()))
            .map(|_| EnergyScratch::default())
            .collect::<Vec<_>>();
        // Fast energies use only panels. Share one full matrix if an
        // energy needs the dense retry, regardless of the panel lane count.
        let retry = Mutex::new(EnergyScratch::default());
        let reductions = self.reductions.clone();
        let schur = self.schur.clone();
        energies.chunks(batch).flat_map(move |points| {
            #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
            if let Some(sweep) = &gpu {
                if let Some(projection) = &sweep.projected {
                    let checked = projection.solve(sweep, plan, points);
                    return points
                        .par_iter()
                        .zip(checked)
                        .map(|(&point, result)| {
                            if let Some(checked) = result? {
                                reductions.record(true);
                                finish_energy(
                                    plan,
                                    PreparedEnergy::compact(checked.t),
                                    &mut EnergyScratch::default(),
                                    Some(checked.scattering),
                                )
                            } else {
                                let mut scratch = retry
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                let mut energy = prepare_energy(plan, point, &mut scratch)?;
                                reductions.record(false);
                                let scattering = sweep.layout.solve_dense(
                                    &mut energy.free_propagator,
                                    energy.t_matrix.view(),
                                    None,
                                )?;
                                finish_energy(plan, energy, &mut scratch, Some(scattering))
                            }
                        })
                        .collect::<Vec<_>>();
                }
                let prepare = |points: &[FmsRealSpaceEnergyPoint<'_>]| {
                    points
                        .par_iter()
                        .map(|&point| prepare_energy(plan, point, &mut EnergyScratch::default()))
                        .collect::<Vec<_>>()
                };
                let prepared = prefetched.take().unwrap_or_else(|| prepare(points));
                let next = upcoming.next();
                let solutions = sweep.solve(plan, &prepared, || {
                    if compact {
                        prefetched = next.map(prepare);
                    }
                });
                return prepared
                    .into_par_iter()
                    .zip(solutions)
                    .map(|(energy, result)| {
                        let mut energy = energy?;
                        let result = if result.is_none() && compact {
                            Some(sweep.layout.solve_dense(
                                &mut energy.free_propagator,
                                energy.t_matrix.view(),
                                None,
                            )?)
                        } else {
                            result
                        };
                        finish_energy(plan, energy, &mut EnergyScratch::default(), result)
                    })
                    .collect::<Vec<_>>();
            }
            let solve = |(_index, point), scratch: &mut EnergyScratch| {
                let mut guard;
                let (scratch, symmetry) = if let Some((solver, geometry, rows)) = &packed {
                    validate_energy(plan, point)?;
                    if let Some(blocks) = geometry.evaluate_blocks(point.wave_numbers[0])? {
                        let t_matrix = energy_t_matrix(plan, point)?;
                        let result = solver.solve_packed(
                            rows,
                            &blocks,
                            t_matrix.view(),
                            &mut scratch.packed_rows,
                            #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
                            _index,
                        );
                        reductions.record(result.is_some());
                        if let Some(scattering) = result {
                            let energy = PreparedEnergy::compact(t_matrix);
                            return finish_energy(plan, energy, scratch, Some(scattering));
                        }
                    }
                    guard = retry
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    (&mut *guard, None)
                } else {
                    (scratch, symmetry)
                };
                let mut prepared = prepare_energy(plan, point, scratch)?;
                let mut reduced = symmetry.and_then(|solver| {
                    let result =
                        solver.solve(prepared.free_propagator.view(), prepared.t_matrix.view());
                    reductions.record(result.is_some());
                    result
                });
                if let (Some(channels), Some(layout)) = (&split, &in_place)
                    && channels.eligible(prepared.t_matrix.view())
                {
                    reduced = channels.solve(
                        layout,
                        prepared.free_propagator.view(),
                        prepared.t_matrix.view(),
                    );
                    schur.record(reduced.is_some());
                }
                if reduced.is_none()
                    && let Some(layout) = &in_place
                {
                    reduced = Some(layout.solve_dense(
                        &mut prepared.free_propagator,
                        prepared.t_matrix.view(),
                        blocked.as_deref(),
                    )?);
                }
                finish_energy(plan, prepared, scratch, reduced)
            };
            if points.len() <= lanes {
                return points
                    .par_iter()
                    .copied()
                    .enumerate()
                    .zip(&mut scratch_pool)
                    .map(|(job, scratch)| solve(job, scratch))
                    .collect();
            }
            // A job owns its result slot, preserving input and error order.
            // Hold the queue lock only long enough to take the next job.
            let mut results = Vec::with_capacity(points.len());
            results.resize_with(points.len(), || None);
            let pending = Mutex::new(points.iter().copied().enumerate().zip(&mut results));
            scratch_pool.par_iter_mut().for_each(|scratch| {
                loop {
                    let job = pending
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .next();
                    let Some((job, slot)) = job else { break };
                    *slot = Some(solve(job, scratch));
                }
            });
            results.into_iter().flatten().collect::<Vec<_>>()
        })
    }
}
