mod uniform;
use std::collections::HashMap;
pub(super) use uniform::RotatedBlocks;

use super::*;
use ndarray::{ArrayViewMut2, ArrayViewMut4};

/// Build FEFF `xrho` and `xclm` pair tables for an FMS cluster.
///
/// This ports the pair loop in `fmspack`: `rho = ck * |R_i - R_j|`, diagonal
/// polynomial entries are zero, and off-diagonal `xclm(m,l,j,i)` values are
/// copied from [`rehr_albers_polynomials`] in FEFF axis order.
pub fn fms_pair_tables(
    lmax: usize,
    wave_number: Complex32,
    atoms: &[FmsAtom],
) -> Result<FmsPairTables, FmsError> {
    validate_pair_inputs(wave_number, atoms)?;
    let angular_len = angular_len(lmax)?;
    let atom_count = atoms.len();
    let mut rho = Array2::zeros((atom_count, atom_count).f());
    let mut polynomials = Array4::zeros((angular_len, angular_len, atom_count, atom_count).f());
    fill_pair_tables(wave_number, atoms, rho.view_mut(), polynomials.view_mut())?;
    Ok(FmsPairTables { rho, polynomials })
}

fn angular_len(lmax: usize) -> Result<usize, FmsError> {
    lmax.checked_add(1).ok_or(FmsError::InvalidAngularLimit {
        name: "lmax",
        value: lmax,
        lx: lmax,
    })
}

fn validate_pair_inputs(wave_number: Complex32, atoms: &[FmsAtom]) -> Result<(), FmsError> {
    if !(wave_number.re.is_finite() && wave_number.im.is_finite()) {
        return Err(FmsError::NonFiniteWaveNumber);
    }
    for (index, atom) in atoms.iter().enumerate() {
        ensure_finite_position(index, atom.position)?;
    }

    Ok(())
}

fn fill_pair_tables(
    wave_number: Complex32,
    atoms: &[FmsAtom],
    mut rho: ArrayViewMut2<'_, Complex32>,
    mut polynomials: ArrayViewMut4<'_, Complex32>,
) -> Result<(), FmsError> {
    let angular_len = polynomials.shape()[0];
    let lmax = angular_len - 1;
    let atom_count = atoms.len();
    // For a fixed wave number, identical f32 distances yield identical clm.
    // Index the first pair in the output and stop caching if the number of
    // distinct distances reaches the atom count (common in disordered systems).
    let mut representatives = HashMap::with_capacity(atom_count);

    for i in 0..atom_count {
        for j in 0..=i {
            let distance = fms_atom_distance(atoms[i].position, atoms[j].position);
            let pair_rho = wave_number * distance;
            rho[(i, j)] = pair_rho;
            rho[(j, i)] = pair_rho;
            if i == j {
                continue;
            }

            if representatives.len() < atom_count {
                let key = distance.to_bits();
                if let Some(&(a, b)) = representatives.get(&key) {
                    for l in 0..angular_len {
                        for m in 0..angular_len {
                            let value = polynomials[(m, l, a, b)];
                            polynomials[(m, l, j, i)] = value;
                            polynomials[(m, l, i, j)] = value;
                        }
                    }
                    continue;
                }
                representatives.insert(key, (j, i));
            }

            let clm = rehr_albers_polynomials(lmax, angular_len, angular_len, pair_rho)?;
            for l in 0..=lmax {
                for m in 0..=lmax {
                    polynomials[(m, l, j, i)] = clm[(l, m)];
                    polynomials[(m, l, i, j)] = clm[(l, m)];
                }
            }
        }
    }

    Ok(())
}

/// Build FEFF spin-resolved `xrho` and `xclm` pair tables.
///
/// FEFF stores these tables with a trailing spin index and evaluates the
/// Rehr-Albers polynomial table separately for each `ck(isp)`. This helper
/// fills each spin slice directly in the final Fortran-order storage.
pub fn fms_spin_pair_tables(
    lmax: usize,
    wave_numbers: &[Complex32],
    atoms: &[FmsAtom],
) -> Result<FmsSpinPairTables, FmsError> {
    ensure_spin_channels(wave_numbers.len())?;
    let angular_len = angular_len(lmax)?;
    let atom_count = atoms.len();
    let mut rho = Array3::zeros((atom_count, atom_count, wave_numbers.len()).f());
    let mut polynomials = Array5::zeros(
        (
            angular_len,
            angular_len,
            atom_count,
            atom_count,
            wave_numbers.len(),
        )
            .f(),
    );

    for (spin, &wave_number) in wave_numbers.iter().enumerate() {
        validate_pair_inputs(wave_number, atoms)?;
        fill_pair_tables(
            wave_number,
            atoms,
            rho.index_axis_mut(Axis(2), spin),
            polynomials.index_axis_mut(Axis(4), spin),
        )?;
    }

    Ok(FmsSpinPairTables { rho, polynomials })
}

/// Port of the off-diagonal FEFF FMS free-propagator element.
///
/// This evaluates the `fmspack` Eq. 9 branch for different atoms with matching
/// spin: the Rehr-Albers angular sum, `exp(i*rho)/rho`, and the correlated
/// Debye damping factor. Same-atom or spin-mismatched states return zero, as in
/// FEFF's `g0` construction.
pub fn fms_free_propagator_element(
    input: FmsFreePropagatorInput<'_>,
) -> Result<Complex32, FmsError> {
    if input.first.atom == input.second.atom || input.first.spin != input.second.spin {
        return Ok(Complex32::new(0.0, 0.0));
    }
    validate_propagator_scalars(input.rho, input.wave_number, input.mean_square_displacement)?;

    let l1 = input.first.angular_momentum;
    let l2 = input.second.angular_momentum;
    let l1_signed = isize::try_from(l1).map_err(|_| FmsError::InvalidAngularLimit {
        name: "l1",
        value: l1,
        lx: l1,
    })?;

    let mut sum = Complex32::new(0.0, 0.0);
    for mu in -l1_signed..=l1_signed {
        let gllmz = rehr_albers_z_axis_propagator(
            mu.unsigned_abs(),
            input.first,
            input.second,
            input.xclm,
            input.xnlm,
        )?;
        let backward = rotation_table_value(
            input.backward_rotation,
            mu,
            input.first.magnetic,
            l1,
            "backward_rotation",
        )?;
        let forward = rotation_table_value(
            input.forward_rotation,
            input.second.magnetic,
            mu,
            l2,
            "forward_rotation",
        )?;
        sum += backward * gllmz * forward;
    }

    let prefactor =
        fms_free_propagator_prefactor(input.rho, input.wave_number, input.mean_square_displacement);
    Ok(prefactor * sum)
}

/// Build the FEFF off-diagonal FMS free-propagator matrix `g0`.
///
/// This ports the `fmspack` state-pair loop for the `G0` part only. Same-atom
/// and spin-mismatched pairs are left zero, and different-atom pairs outside
/// `direct_cutoff` are skipped before evaluating the Rehr-Albers angular sum.
/// The returned matrix is Fortran-order, matching FEFF/LAPACK storage.
pub fn fms_free_propagator_matrix(
    input: FmsFreePropagatorMatrixInput<'_>,
) -> Result<Array2<Complex32>, FmsError> {
    // A spin-independent table still couples only kets with matching spin,
    // but every spin label uses the same table.
    assemble_free_propagator(
        FmsSpinFreePropagatorMatrixInput {
            states: input.states,
            atoms: input.atoms,
            direct_cutoff: input.direct_cutoff,
            rho: input.rho.insert_axis(Axis(2)),
            wave_numbers: std::slice::from_ref(&input.wave_number),
            mean_square_displacements: input.mean_square_displacements,
            xclm: input.xclm.insert_axis(Axis(4)),
            xnlm: input.xnlm,
            rotations: input.rotations,
        },
        None,
        Array2::zeros((0, 0).f()),
        None,
    )
}

/// Build FEFF's spin-resolved off-diagonal FMS free-propagator matrix `g0`.
///
/// This is the spin-aware form of [`fms_free_propagator_matrix`]. It matches
/// FEFF's `fmspack` loop by selecting `ck(isp)` and `xclm(...,isp)` from the
/// row state's spin channel when same-spin states are coupled.
pub fn fms_spin_free_propagator_matrix(
    input: FmsSpinFreePropagatorMatrixInput<'_>,
) -> Result<Array2<Complex32>, FmsError> {
    fms_spin_free_propagator_matrix_with_buffer(input, Array2::zeros((0, 0).f()), None)
}

pub(super) fn fms_spin_free_propagator_matrix_with_buffer(
    input: FmsSpinFreePropagatorMatrixInput<'_>,
    matrix: Array2<Complex32>,
    repeated: Option<&RepeatedBlocks>,
) -> Result<Array2<Complex32>, FmsError> {
    let spin_channels = input.wave_numbers.len();
    ensure_spin_channels(spin_channels)?;
    assemble_free_propagator(input, Some(spin_channels), matrix, repeated)
}

pub(super) fn fms_plan_free_propagator(
    plan: &FmsRealSpacePlan<'_>,
    wave_numbers: &[Complex32],
    matrix: Array2<Complex32>,
    repeated: Option<&RepeatedBlocks>,
) -> Result<(Array2<Complex32>, Option<FmsSpinPairTables>), FmsError> {
    // Only the plan's fixed geometry is needed to find the radial shells.
    // Fall through to the dense path on invalid input so the original pair
    // validation (including pairs beyond the cutoff) keeps error precedence.
    if !plan.retain_pair_tables
        && let Some(cache) = repeated
        && let &[wave] = wave_numbers
        && let Ok(geometry) = plan_geometry(plan, wave, cache)
        && geometry.valid_radii(wave)
    {
        if let Some(radial) = &geometry.radial {
            let matrix =
                radial.assemble(&geometry.offsets, plan.rotations.view(), wave, matrix, None)?;
            return Ok((matrix, None));
        }
        if let Some(stream) = &geometry.stream_d {
            let matrix = stream.assemble(wave, plan.setup.state_kets.states.len(), matrix)?;
            return Ok((matrix, None));
        }
    }
    let pair_tables = fms_spin_pair_tables(plan.global_lmax, wave_numbers, &plan.atoms)?;
    let matrix = fms_spin_free_propagator_matrix_with_buffer(
        FmsSpinFreePropagatorMatrixInput {
            states: &plan.setup.state_kets.states,
            atoms: &plan.atoms,
            direct_cutoff: plan.direct_cutoff,
            rho: pair_tables.rho.view(),
            wave_numbers,
            mean_square_displacements: plan.mean_square_displacements.view(),
            xclm: pair_tables.polynomials.view(),
            xnlm: plan.xnlm.view(),
            rotations: plan.rotations.view(),
        },
        matrix,
        repeated,
    )?;
    Ok((matrix, plan.retain_pair_tables.then_some(pair_tables)))
}

/// Geometry for a single-spin sweep with plan-generated kets and pair
/// tables. Recompute radial values and blocks at each wave number.
pub(super) type RepeatedBlocks = std::sync::OnceLock<RepeatedGeometry>;

#[derive(Debug)]
pub(super) struct RepeatedGeometry {
    pub(super) offsets: Array2<Option<usize>>,
    radial: Option<RadialGeometry>,
    stream_d: Option<uniform::PairSchedule>,
    distance_range: [f32; 2],
}

#[derive(Debug)]
struct RadialGeometry {
    schedule: Option<uniform::BlockSchedule>,
    // A dynamical matrix can assign a different displacement to almost
    // every pair. In that case the schedule contains angular blocks only.
    pair_damping: Option<Array2<f32>>,
    shells: Array2<usize>,
    representatives: Vec<RadialShell>,
    sites: Vec<Site>,
    states: Vec<CachedPropagatorState>,
    normalization: NormalizationTable,
}

#[derive(Debug)]
struct RadialShell {
    pair: (usize, usize),
    distance: f32,
    displacement: f32,
}

#[derive(Debug)]
struct Site {
    start: usize,
    max_l: usize,
}

pub(super) fn plan_geometry<'a>(
    plan: &FmsRealSpacePlan<'_>,
    wave: Complex32,
    cache: &'a RepeatedBlocks,
) -> Result<&'a RepeatedGeometry, FmsError> {
    if let Some(geometry) = cache.get() {
        return Ok(geometry);
    }
    validate_pair_inputs(wave, &plan.atoms)?;
    if !plan.direct_cutoff.is_finite() || plan.direct_cutoff < 0.0 {
        return Err(FmsError::InvalidDirectCutoff);
    }
    let count = plan.atoms.len();
    let states = &plan.setup.state_kets.states;
    let limits = propagator_state_limits(states, count, Some(1))?;
    let angular_len = angular_len(plan.global_lmax)?;
    // The generated rho and polynomial dimensions are known before allocation.
    validate_free_propagator_tables(
        limits,
        &[count, count],
        plan.mean_square_displacements.shape(),
        &[angular_len, angular_len, count, count],
        plan.xnlm.shape(),
    )?;
    let rotation_lmax = validate_rotation_matrix_tables(plan.rotations.view(), limits)?;
    let states = cache_propagator_states(states, rotation_lmax)?;
    let normalization = validated_normalization_table(plan.xnlm.view(), limits.max_l)?;
    Ok(cache.get_or_init(|| {
        let mut geometry = repeated_geometry(
            &plan.atoms,
            plan.direct_cutoff,
            plan.mean_square_displacements.view(),
            plan.rotations.view(),
            &states,
            &normalization,
        );
        // Plan-generated single-spin kets have at most nine channels per
        // atom at lmax=2, so equality requires complete s, p and d shells.
        if geometry.radial.is_none()
            && !plan.retain_pair_tables
            && normalization.stride == 3
            && states.len() == 9 * count
            && plan.rotations.shape() == [5, 5, 3, 2, count, count]
            && plan.rotations.t().is_standard_layout()
            && let Some(values) = plan.rotations.as_slice_memory_order()
        {
            geometry.stream_d = uniform::PairSchedule::new(
                &plan.atoms,
                plan.direct_cutoff,
                plan.mean_square_displacements.view(),
                values,
                normalization,
            );
        }
        geometry
    }))
}

fn repeated_geometry(
    atoms: &[FmsAtom],
    direct_cutoff: f32,
    displacements: ArrayView2<'_, f32>,
    rotations: ArrayView6<'_, Complex32>,
    states: &[CachedPropagatorState],
    normalization: &NormalizationTable,
) -> RepeatedGeometry {
    let mut geometry = shell_geometry(
        atoms,
        direct_cutoff,
        displacements,
        rotations,
        states,
        normalization,
    );
    // If the combined (distance, displacement) table exceeded its bound,
    // try sharing only the part through the magnetic sum. Preserve the
    // original duplicate offsets for the general assembler.
    if geometry.radial.is_none() && displacements.iter().any(|&d| d != 0.) {
        let zero = Array2::zeros((atoms.len(), atoms.len()));
        let angular = shell_geometry(
            atoms,
            direct_cutoff,
            zero.view(),
            rotations,
            states,
            normalization,
        );
        if let Some(mut radial) = angular.radial
            && radial.schedule.is_some()
        {
            radial.pair_damping = Some(displacements.to_owned());
            geometry.radial = Some(radial);
        }
    }
    geometry
}

fn shell_geometry(
    atoms: &[FmsAtom],
    direct_cutoff: f32,
    displacements: ArrayView2<'_, f32>,
    rotations: ArrayView6<'_, Complex32>,
    states: &[CachedPropagatorState],
    normalization: &NormalizationTable,
) -> RepeatedGeometry {
    let count = atoms.len();
    let mut offsets = Array2::from_elem((count, count), None);
    let mut first = HashMap::with_capacity(count);
    let mut shells = Array2::from_elem((count, count), usize::MAX);
    let mut distance_range = [f32::INFINITY, 0.0f32];
    // Moving one site can introduce a different radius to every other
    // atom. Leave room for three such sites beyond the crystal's shells
    // while keeping the radial tables linear in the cluster size.
    let shell_limit = 4 * count;
    let mut shell_indices = Some(HashMap::with_capacity(count));
    let mut representatives = Vec::with_capacity(count);
    let cutoff_squared = direct_cutoff * direct_cutoff;
    let rotation_for = |i, j| rotations.index_axis(Axis(5), i).index_axis_move(Axis(4), j);
    let sites = states
        .chunk_by(|a, b| a.atom_index == b.atom_index)
        .collect::<Vec<_>>();
    for (i, rows) in sites.iter().enumerate() {
        for (j, columns) in sites.iter().enumerate() {
            if i == j {
                continue;
            }
            let squared = fms_atom_distance_squared(atoms[i].position, atoms[j].position);
            let distance = squared.sqrt();
            distance_range[0] = distance_range[0].min(distance);
            distance_range[1] = distance_range[1].max(distance);
            if squared > cutoff_squared {
                continue;
            }
            // A shell shares the complete z-axis table and damping factor,
            // even when the rotations or site angular limits are distinct.
            let displacement = displacements[(j, i)];
            let shell = (distance.to_bits(), displacement.to_bits());
            if let Some(lookup) = &mut shell_indices {
                if lookup.len() == shell_limit && !lookup.contains_key(&shell) {
                    shell_indices = None;
                } else {
                    shells[(i, j)] = *lookup.entry(shell).or_insert_with(|| {
                        representatives.push(RadialShell {
                            pair: (i, j),
                            distance,
                            displacement,
                        });
                        representatives.len() - 1
                    });
                }
            }
            // The p-shell diagonal contains both the polar and azimuthal
            // rotation. Use it only to find candidates. The exact comparison
            // below includes all shells, custom rotations and signed zeros.
            let rotation = rotation_for(i, j);
            let center = rotation.shape()[0] / 2;
            let l = usize::from(rows.len() > 1 || columns.len() > 1);
            let diagonal = rotation[(center + l, center + l, l, 0)];
            let key = (
                shell,
                diagonal.re.to_bits(),
                diagonal.im.to_bits(),
                rotation[(center, center, l, 0)].re.to_bits(),
                rows.len(),
                columns.len(),
            );
            let (a, b) = *first.entry(key).or_insert((i, j));
            if (a, b) == (i, j) {
                continue;
            }
            let other = rotation_for(a, b);
            let difference = |(x, y): (&Complex32, &Complex32)| {
                (x.re.to_bits() ^ y.re.to_bits()) | (x.im.to_bits() ^ y.im.to_bits())
            };
            let equal = match (
                rotation.as_slice_memory_order(),
                other.as_slice_memory_order(),
            ) {
                // Most candidates match. A branchless bit reduction lets
                // LLVM compare contiguous rotations several values at once.
                (Some(x), Some(y)) => x.iter().zip(y).map(difference).fold(0, |a, b| a | b) == 0,
                _ => rotation.iter().zip(other).all(|pair| difference(pair) == 0),
            };
            if equal {
                offsets[(i, j)] = Some(sites[a][0].index + sites[b][0].index * states.len());
            }
        }
    }
    if shell_indices.is_none() {
        // Dense assembly can still reuse the rotation matches.
        return RepeatedGeometry {
            offsets,
            radial: None,
            distance_range,
            stream_d: None,
        };
    }
    let stride = normalization.stride;
    let width = 2 * stride - 1;

    let schedule = if (2..=4).contains(&stride)
        && sites.iter().all(|s| s.len() == stride * stride)
        && rotations.shape() == [width, width, stride, 2, count, count]
        && rotations.t().is_standard_layout()
        && let Some(values) = rotations.as_slice_memory_order()
    {
        Some(uniform::BlockSchedule::new(
            &shells,
            &offsets,
            stride,
            values,
            representatives.len(),
        ))
    } else {
        None
    };
    let radial = RadialGeometry {
        schedule,
        pair_damping: None,
        shells,
        representatives,
        sites: sites
            .iter()
            .map(|site| Site {
                start: site[0].index,
                max_l: site[site.len() - 1].l,
            })
            .collect(),
        states: states.to_vec(),
        normalization: normalization.clone(),
    };
    RepeatedGeometry {
        offsets,
        radial: Some(radial),
        distance_range,
        stream_d: None,
    }
}

impl RepeatedGeometry {
    /// Packed disordered rotations shared by all workers, in Complex32 elements.
    pub(super) fn stream_workspace(&self) -> usize {
        self.stream_d
            .as_ref()
            .map_or(0, uniform::PairSchedule::workspace)
    }

    #[cfg(test)]
    pub(super) fn uses_pair_damping(&self) -> bool {
        self.radial
            .as_ref()
            .is_some_and(|r| r.pair_damping.is_some())
    }

    // Number of single-complex elements allocated beyond G0 by the
    // packed assembler. A general layout keeps the dense estimate.
    pub(super) fn packed_workspace(&self) -> Option<usize> {
        let radial = self.radial.as_ref()?;
        if radial.pair_damping.is_some() {
            return None;
        }
        let stride = radial.normalization.stride;
        let blocks = radial.schedule.as_ref()?.block_count() * stride.pow(4);
        Some(blocks + radial.representatives.len() * (1 + stride.pow(3)))
    }

    pub(super) fn evaluate_blocks(
        &self,
        wave: Complex32,
    ) -> Result<Option<RotatedBlocks<'_>>, FmsError> {
        let Some(radial) = &self.radial else {
            return Ok(None);
        };
        let Some(schedule) = &radial.schedule else {
            return Ok(None);
        };
        if radial.pair_damping.is_some() || !self.valid_radii(wave) {
            return Ok(None);
        }
        let (terms, prefactors) = radial.radial_terms(wave, None)?;
        Ok(Some(schedule.evaluate(
            radial.normalization.stride,
            &terms,
            Some(&prefactors),
        )))
    }

    // The full pair tables also validate distances outside the cutoff. Scaling
    // by a positive radius is monotone in magnitude, so testing both extrema
    // suffices. Let the dense builder report errors in FEFF's original order.
    fn valid_radii(&self, wave: Complex32) -> bool {
        self.distance_range
            .into_iter()
            .all(|distance| validate_propagator_scalars(wave * distance, wave, 0.0).is_ok())
    }
}

impl RadialGeometry {
    fn radial_terms(
        &self,
        wave: Complex32,
        tables: Option<&FmsSpinFreePropagatorMatrixInput<'_>>,
    ) -> Result<(Vec<Complex32>, Vec<Complex32>), FmsError> {
        let stride = self.normalization.stride;
        // Reuse retained polynomials, or evaluate just one table per shell.
        let mut terms = Vec::with_capacity(self.representatives.len() * stride.pow(3));
        let mut prefactors = Vec::with_capacity(self.representatives.len());
        for &RadialShell {
            pair: (i, j),
            distance,
            displacement,
        } in &self.representatives
        {
            let rho = wave * distance;
            validate_propagator_scalars(rho, wave, displacement)?;
            if self.pair_damping.is_none() {
                prefactors.push(fms_free_propagator_prefactor(rho, wave, displacement));
            }
            let clm;
            let xclm = if let Some(input) = tables {
                input
                    .xclm
                    .index_axis(Axis(4), 0)
                    .index_axis_move(Axis(3), i)
                    .index_axis_move(Axis(2), j)
            } else {
                clm = rehr_albers_polynomials(stride - 1, stride, stride, rho)?;
                clm.t()
            };
            for l1 in 0..stride {
                for l2 in 0..stride {
                    for mu in 0..stride {
                        terms.push(if mu <= l1 {
                            z_axis_term(mu, l1, l2, xclm, &self.normalization)
                        } else {
                            Complex32::default()
                        });
                    }
                }
            }
        }
        Ok((terms, prefactors))
    }

    fn assemble(
        &self,
        offsets: &Array2<Option<usize>>,
        rotations: ArrayView6<'_, Complex32>,
        wave: Complex32,
        mut matrix: Array2<Complex32>,
        tables: Option<&FmsSpinFreePropagatorMatrixInput<'_>>,
    ) -> Result<Array2<Complex32>, FmsError> {
        let n = self.states.len();
        if matrix.dim() != (n, n) || !matrix.t().is_standard_layout() {
            matrix = Array2::zeros((n, n).f());
        }
        let stride = self.normalization.stride;
        let center = rotations.shape()[0] / 2;
        let (terms, prefactors) = self.radial_terms(wave, tables)?;
        if let Some(schedule) = &self.schedule {
            let Some(data) = matrix.as_slice_memory_order_mut() else {
                unreachable!("a column-major matrix is contiguous");
            };
            if let Some(damping) = &self.pair_damping {
                let count = self.shells.nrows();
                let mut factors = vec![Complex32::default(); count * count];
                for ((i, j), &shell) in self.shells.indexed_iter() {
                    if shell == usize::MAX {
                        continue;
                    }
                    let rho = wave * self.representatives[shell].distance;
                    let msd = damping[(j, i)];
                    validate_propagator_scalars(rho, wave, msd)?;
                    factors[j * count + i] = fms_free_propagator_prefactor(rho, wave, msd);
                }
                schedule
                    .evaluate(stride, &terms, None)
                    .expand_damped(n, &factors, data);
            } else {
                schedule
                    .evaluate(stride, &terms, Some(&prefactors))
                    .expand(n, 0, &[], data);
            }
            return Ok(matrix);
        }
        for (i, rows) in self.sites.iter().enumerate() {
            for (j, columns) in self.sites.iter().enumerate() {
                let shell = self.shells[(i, j)];
                if shell == usize::MAX {
                    continue;
                }
                let start = rows.start + n * columns.start;
                if let Some(source) = offsets[(i, j)]
                    && let Some(data) = matrix.as_slice_memory_order_mut()
                {
                    let count = (rows.max_l + 1).pow(2);
                    for c in 0..(columns.max_l + 1).pow(2) {
                        let from = source + c * n;
                        let to = start + c * n;
                        match count {
                            9 => data.copy_within(from..from + 9, to),
                            16 => data.copy_within(from..from + 16, to),
                            _ => data.copy_within(from..from + count, to),
                        }
                    }
                    continue;
                }
                let pair = rotations.index_axis(Axis(5), i).index_axis_move(Axis(4), j);
                let backward = pair.index_axis(Axis(3), 1);
                let forward = pair.index_axis(Axis(3), 0);
                for l1 in 0..=rows.max_l {
                    for l2 in 0..=columns.max_l {
                        let offset = ((shell * stride + l1) * stride + l2) * stride;
                        let rotation = ShellRotation {
                            backward,
                            forward,
                            z_axis: &terms[offset..=offset + l1],
                            rotation_lmax: center,
                            prefactor: prefactors[shell],
                        };
                        // Plan-generated one-spin kets are contiguous and each
                        // shell l occupies local indices l²..(l+1)².
                        let bra = &self.states[rows.start + l1 * l1..rows.start + (l1 + 1).pow(2)];
                        let ket =
                            &self.states[columns.start + l2 * l2..columns.start + (l2 + 1).pow(2)];
                        rotation.apply(bra, ket, &mut matrix);
                    }
                }
            }
        }
        Ok(matrix)
    }
}

fn assemble_free_propagator(
    input: FmsSpinFreePropagatorMatrixInput<'_>,
    spin_channels: Option<usize>,
    mut matrix: Array2<Complex32>,
    repeated: Option<&RepeatedBlocks>,
) -> Result<Array2<Complex32>, FmsError> {
    if !input.direct_cutoff.is_finite() || input.direct_cutoff < 0.0 {
        return Err(FmsError::InvalidDirectCutoff);
    }
    for (spin, &wave_number) in input.wave_numbers.iter().enumerate() {
        if !(wave_number.re.is_finite() && wave_number.im.is_finite()) {
            return Err(FmsError::NonFiniteWaveNumber);
        }
        ensure_axis_len("xrho", "spin", input.rho.shape()[2], spin)?;
        ensure_axis_len("xclm", "spin", input.xclm.shape()[4], spin)?;
    }
    for (index, atom) in input.atoms.iter().enumerate() {
        ensure_finite_position(index, atom.position)?;
    }

    let state_count = input.states.len();
    if state_count == 0 {
        return Ok(Array2::zeros((0, 0).f()));
    }
    let limits = propagator_state_limits(input.states, input.atoms.len(), spin_channels)?;
    validate_free_propagator_tables(
        limits,
        input.rho.shape(),
        input.mean_square_displacements.shape(),
        input.xclm.shape(),
        input.xnlm.shape(),
    )?;
    let rotation_lmax = validate_rotation_matrix_tables(input.rotations, limits)?;
    let mut states = cache_propagator_states(input.states, rotation_lmax)?;
    // FEFF interleaves the two spin channels. Keep the first spin encountered
    // for each atom first, so pair validation follows the original row order.
    if spin_channels == Some(2) {
        for atom in states.chunk_by_mut(|a, b| a.atom_index == b.atom_index) {
            let first_spin = atom[0].spin;
            atom.sort_by_key(|s| s.spin != first_spin);
        }
    }
    let xnlm = validated_normalization_table(input.xnlm, limits.max_l)?;
    let cutoff_squared = input.direct_cutoff * input.direct_cutoff;
    if matrix.dim() != (state_count, state_count) {
        matrix = Array2::zeros((state_count, state_count).f());
    } else if repeated.is_none() {
        // A batched plan never changes cutoff or site membership. Its scratch
        // buffer already has zeros in every untouched block.
        matrix.fill(Complex32::new(0.0, 0.0));
    }
    let geometry = repeated.map(|cache| {
        cache.get_or_init(|| {
            repeated_geometry(
                input.atoms,
                input.direct_cutoff,
                input.mean_square_displacements,
                input.rotations,
                &states,
                &xnlm,
            )
        })
    });
    if let Some(geometry) = geometry
        && let Some(radial) = &geometry.radial
    {
        return radial.assemble(
            &geometry.offsets,
            input.rotations,
            input.wave_numbers[0],
            matrix,
            Some(&input),
        );
    }
    // The radial prefactor depends only on the directed atom pair and spin.
    // Within that pair the z-axis terms depend on l1, l2 and |mu|, never m.
    let mut z_axis = vec![Complex32::default(); limits.max_l + 1];
    let same_site = |a: &CachedPropagatorState, b: &CachedPropagatorState| {
        a.atom_index == b.atom_index && a.spin == b.spin
    };
    let sites = states.chunk_by(same_site).collect::<Vec<_>>();
    for &rows in &sites {
        let i = rows[0].atom_index;
        let spin = spin_channels.map_or(0, |_| rows[0].spin - 1);
        for &columns in &sites {
            let j = columns[0].atom_index;
            if i == j || rows[0].spin != columns[0].spin {
                continue;
            }
            if fms_atom_distance_squared(input.atoms[i].position, input.atoms[j].position)
                > cutoff_squared
            {
                continue;
            }

            if let Some(source) = geometry.and_then(|g| g.offsets[(i, j)])
                && let Some(data) = matrix.as_slice_memory_order_mut()
            {
                // The source pair has already passed scalar validation in
                // this energy. Copy contiguous rows in Fortran column order.
                for (column, state) in columns.iter().enumerate() {
                    let start = source + column * state_count;
                    data.copy_within(
                        start..start + rows.len(),
                        rows[0].index + state.index * state_count,
                    );
                }
                continue;
            }
            let rho = input.rho[(j, i, spin)];
            let wave_number = input.wave_numbers[spin];
            let displacement = input.mean_square_displacements[(j, i)];
            validate_propagator_scalars(rho, wave_number, displacement)?;
            let prefactor = fms_free_propagator_prefactor(rho, wave_number, displacement);
            let xclm = input
                .xclm
                .index_axis(Axis(4), spin)
                .index_axis_move(Axis(3), i)
                .index_axis_move(Axis(2), j);
            let rotations = input
                .rotations
                .index_axis(Axis(5), i)
                .index_axis_move(Axis(4), j);
            let backward = rotations.index_axis(Axis(3), 1);
            let forward = rotations.index_axis(Axis(3), 0);
            for bra in rows.chunk_by(|a, b| a.l == b.l) {
                let l1 = bra[0].l;
                for ket in columns.chunk_by(|a, b| a.l == b.l) {
                    let l2 = ket[0].l;
                    for (mu, term) in z_axis[..=l1].iter_mut().enumerate() {
                        *term = z_axis_term(mu, l1, l2, xclm, &xnlm);
                    }
                    let rotation = ShellRotation {
                        backward,
                        forward,
                        z_axis: &z_axis[..=l1],
                        rotation_lmax,
                        prefactor,
                    };
                    rotation.apply(bra, ket, &mut matrix);
                }
            }
        }
    }
    Ok(matrix)
}

struct ShellRotation<'a> {
    backward: ArrayView3<'a, Complex32>,
    forward: ArrayView3<'a, Complex32>,
    z_axis: &'a [Complex32],
    rotation_lmax: usize,
    prefactor: Complex32,
}

impl ShellRotation<'_> {
    #[inline(always)]
    fn apply(
        &self,
        bra: &[CachedPropagatorState],
        ket: &[CachedPropagatorState],
        matrix: &mut Array2<Complex32>,
    ) {
        match ket.len() {
            1 => self.accumulate::<1>(bra, ket, matrix),
            3 => self.accumulate::<3>(bra, ket, matrix),
            5 => self.accumulate::<5>(bra, ket, matrix),
            7 => self.accumulate::<7>(bra, ket, matrix),
            _ => self.accumulate::<8>(bra, ket, matrix),
        }
    }

    // The p, d and f ket shells contain 3, 5 and 7 magnetic states.
    // Fixed-width accumulators let the compiler vectorize independent columns
    // without changing FEFF's signed -l1..=l1 reduction order in any column.
    #[inline(always)]
    fn accumulate<const N: usize>(
        &self,
        bra: &[CachedPropagatorState],
        ket: &[CachedPropagatorState],
        matrix: &mut Array2<Complex32>,
    ) {
        let l1 = bra[0].l;
        let l2 = ket[0].l;
        let center = self.rotation_lmax;
        for block in ket.chunks(N) {
            for first in bra {
                let mut sums = [Complex32::default(); N];
                for k in center - l1..=center + l1 {
                    let weighted = self.backward[(k, first.magnetic_index, l1)]
                        * self.z_axis[k.abs_diff(center)];
                    for (sum, second) in sums.iter_mut().zip(block) {
                        *sum += weighted * self.forward[(second.magnetic_index, k, l2)];
                    }
                }
                for (sum, second) in sums.iter().zip(block) {
                    matrix[(first.index, second.index)] = self.prefactor * *sum;
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CachedPropagatorState {
    index: usize,
    atom_index: usize,
    spin: usize,
    l: usize,
    magnetic_index: usize,
}

#[derive(Clone, Copy)]
struct PropagatorStateLimits {
    max_l: usize,
    max_atom: usize,
}

fn validate_propagator_scalars(
    rho: Complex32,
    wave_number: Complex32,
    mean_square_displacement: f32,
) -> Result<(), FmsError> {
    if !(rho.re.is_finite() && rho.im.is_finite()) {
        return Err(FmsError::NonFiniteRho);
    }
    if rho == Complex32::new(0.0, 0.0) {
        return Err(FmsError::ZeroRho);
    }
    if !(wave_number.re.is_finite() && wave_number.im.is_finite()) {
        return Err(FmsError::NonFiniteWaveNumber);
    }
    if !mean_square_displacement.is_finite() {
        return Err(FmsError::NonFiniteMeanSquareDisplacement);
    }
    Ok(())
}

fn z_axis_term(
    mu: usize,
    l1: usize,
    l2: usize,
    xclm: ArrayView2<'_, Complex32>,
    xnlm: &NormalizationTable,
) -> Complex32 {
    if mu > l2 {
        return Complex32::default();
    }
    let norm_l1 = xnlm.get(mu, l1);
    let norm_l2 = xnlm.get(mu, l2);
    let angular_weight = xnlm.angular_weight(l1);
    let sign = if mu.is_multiple_of(2) { 1.0 } else { -1.0 };
    let mut sum = Complex32::default();
    for nu in 0..=l1.min(l2 - mu) {
        let gamtl = angular_weight * xclm[(nu, l1)] / norm_l1;
        let gam = xclm[(mu + nu, l2)] * (sign * norm_l2);
        sum += gamtl * gam;
    }
    sum
}

#[derive(Debug, Clone)]
struct NormalizationTable {
    values: Vec<f32>,
    angular_weights: Vec<Complex32>,
    stride: usize,
}

impl NormalizationTable {
    #[inline(always)]
    fn get(&self, mu: usize, angular_momentum: usize) -> f32 {
        self.values[mu * self.stride + angular_momentum]
    }

    #[inline(always)]
    fn angular_weight(&self, angular_momentum: usize) -> Complex32 {
        self.angular_weights[angular_momentum]
    }
}

fn validated_normalization_table(
    xnlm: ArrayView2<'_, Real>,
    max_l: usize,
) -> Result<NormalizationTable, FmsError> {
    let stride = angular_len(max_l)?;
    let mut values = Vec::with_capacity(stride * stride);
    let mut angular_weights = Vec::with_capacity(stride);
    for angular_momentum in 0..=max_l {
        let weight = angular_momentum
            .checked_mul(2)
            .and_then(|value| value.checked_add(1))
            .ok_or(FmsError::InvalidAngularLimit {
                name: "angular_momentum",
                value: angular_momentum,
                lx: max_l,
            })?;
        angular_weights.push(Complex32::new(weight as f32, 0.0));
    }
    for mu in 0..=max_l {
        for angular_momentum in 0..=max_l {
            let value = xnlm[(mu, angular_momentum)] as f32;
            if mu <= angular_momentum && (!value.is_finite() || value == 0.0) {
                return Err(FmsError::InvalidNormalization {
                    mu,
                    angular_momentum,
                });
            }
            values.push(value);
        }
    }
    Ok(NormalizationTable {
        values,
        angular_weights,
        stride,
    })
}

fn propagator_state_limits(
    states: &[StateKet],
    atom_count: usize,
    spin_channels: Option<usize>,
) -> Result<PropagatorStateLimits, FmsError> {
    let mut max_l = 0;
    let mut max_atom = 0;
    for &state in states {
        if let Some(spin_channels) = spin_channels {
            ensure_state_spin(state.spin, spin_channels)?;
        }
        let atom_index = checked_atom_index(state.atom)?;
        ensure_atom_table_index(atom_index, atom_count)?;
        max_l = max_l.max(state.angular_momentum);
        max_atom = max_atom.max(atom_index);
    }
    Ok(PropagatorStateLimits { max_l, max_atom })
}

fn validate_free_propagator_tables(
    limits: PropagatorStateLimits,
    rho_shape: &[usize],
    sigsqr_shape: &[usize],
    xclm_shape: &[usize],
    xnlm_shape: &[usize],
) -> Result<(), FmsError> {
    ensure_axis_len("xrho", "atom2", rho_shape[0], limits.max_atom)?;
    ensure_axis_len("xrho", "atom1", rho_shape[1], limits.max_atom)?;
    ensure_axis_len("sigsqr", "atom2", sigsqr_shape[0], limits.max_atom)?;
    ensure_axis_len("sigsqr", "atom1", sigsqr_shape[1], limits.max_atom)?;
    ensure_axis_len("xclm", "m", xclm_shape[0], limits.max_l)?;
    ensure_axis_len("xclm", "l", xclm_shape[1], limits.max_l)?;
    ensure_axis_len("xclm", "atom2", xclm_shape[2], limits.max_atom)?;
    ensure_axis_len("xclm", "atom1", xclm_shape[3], limits.max_atom)?;
    ensure_axis_len("xnlm", "mu", xnlm_shape[0], limits.max_l)?;
    ensure_axis_len("xnlm", "l", xnlm_shape[1], limits.max_l)?;
    Ok(())
}

fn validate_rotation_matrix_tables(
    rotations: ArrayView6<'_, Complex32>,
    limits: PropagatorStateLimits,
) -> Result<usize, FmsError> {
    let shape = rotations.shape();
    if shape[0] == 0 || shape[0] != shape[1] || shape[0].is_multiple_of(2) {
        return Err(FmsError::InvalidAngularLimit {
            name: "rotations",
            value: shape[0],
            lx: shape[0],
        });
    }
    let rotation_lmax = (shape[0] - 1) / 2;
    if limits.max_l > rotation_lmax {
        return Err(FmsError::InvalidAngularLimit {
            name: "rotations",
            value: shape[0],
            lx: limits.max_l,
        });
    }
    ensure_axis_len("rotations", "l", shape[2], limits.max_l)?;
    ensure_axis_len("rotations", "k", shape[3], 1)?;
    ensure_axis_len("rotations", "atom2", shape[4], limits.max_atom)?;
    ensure_axis_len("rotations", "atom1", shape[5], limits.max_atom)?;
    Ok(rotation_lmax)
}

fn cache_propagator_states(
    states: &[StateKet],
    rotation_lmax: usize,
) -> Result<Vec<CachedPropagatorState>, FmsError> {
    let rotation_axis_len = 2 * rotation_lmax + 1;
    let mut cached = Vec::with_capacity(states.len());
    for (index, &state) in states.iter().enumerate() {
        let magnetic_index = signed_magnetic_index(state.magnetic, rotation_lmax)?;
        ensure_axis_len("rotations", "m", rotation_axis_len, magnetic_index)?;
        cached.push(CachedPropagatorState {
            index,
            atom_index: state.atom - 1,
            spin: state.spin,
            l: state.angular_momentum,
            magnetic_index,
        });
    }
    Ok(cached)
}
