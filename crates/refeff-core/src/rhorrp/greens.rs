use ndarray::{ArrayView2, ArrayView3};

use crate::angular::{legendre_polynomials_into, spherical_harmonics};
use crate::{Complex, ComplexMat, ComplexVec, Real, Vector3};

use super::constants::{
    FEFF_FINE_STRUCTURE_ALPHA, RHORRP_MIN_TEMPERATURE_HARTREE, RHORRP_ORIGIN_EPSILON,
};
use super::integration::rhorrp_integrate_density;
use super::radial::{rhorrp_interpolate_wavefunction, rhorrp_radial_interpolation_location};
use super::types::{
    RhorrpDensityIntegrationInput, RhorrpEnergyDensityInput, RhorrpEnergyPrefactorInput,
    RhorrpError, RhorrpPairDensityInput, RhorrpPairEnergyDensityInput,
    RhorrpRadialInterpolationInput, RhorrpRadialInterpolationLocation, RhorrpSameSiteGreenInput,
    RhorrpScatteringGreenInput, RhorrpWavefunctionInterpolationInput,
};
use super::validation::{
    validate_energy_density_input, validate_energy_prefactor_input,
    validate_pair_energy_density_input, validate_same_site_green_input, validate_scalar,
    validate_scattering_green_input, validate_vector,
};

/// Port of FEFF `rhoerrp` final per-energy prefactor.
///
/// FEFF converts `p2 = E - eref0` to the relativistic wave number `ck`, derives
/// the small-component ratio `pu`, and multiplies the accumulated Green's
/// function by `4 * ck / (pi * (1 + pu^2))`.
pub fn rhorrp_energy_prefactor(input: RhorrpEnergyPrefactorInput) -> Result<Complex, RhorrpError> {
    validate_energy_prefactor_input(input)?;

    let one = Complex::new(1.0, 0.0);
    let p2 = input.energy_hartree - input.reference_energy_hartree;
    let alpha_p2 = p2 * FEFF_FINE_STRUCTURE_ALPHA;
    let ck = (p2 * 2.0 + alpha_p2 * alpha_p2).sqrt();
    let scaled_ck = ck * FEFF_FINE_STRUCTURE_ALPHA;
    let pu = -scaled_ck / (one + (one + scaled_ck * scaled_ck).sqrt());
    Ok(ck * (4.0 / std::f64::consts::PI) / (one + pu * pu))
}

/// Port of FEFF `rhoerrp` final energy-density scaling loop.
///
/// After local/scattering contributions are accumulated in `Ge`, FEFF applies
/// the relativistic per-energy prefactor and divides by `r * r'` to produce
/// `rhoe(ie)`.
pub fn rhorrp_finish_energy_density(
    input: RhorrpEnergyDensityInput<'_>,
) -> Result<ComplexVec, RhorrpError> {
    validate_energy_density_input(input)?;
    let radius_scale = input.radius * input.prime_radius;
    let mut density = ComplexVec::zeros(input.energies_hartree.len());
    for (index, (&energy, &green)) in input
        .energies_hartree
        .iter()
        .zip(input.green_function.iter())
        .enumerate()
    {
        let prefactor = rhorrp_energy_prefactor(RhorrpEnergyPrefactorInput {
            energy_hartree: energy,
            reference_energy_hartree: input.reference_energy_hartree,
        })?;
        density[index] = green * prefactor / radius_scale;
    }
    Ok(density)
}

/// Port of FEFF `rhorrp` electronic-temperature floor.
///
/// FEFF converts `scf_temperature` to Hartree and then uses at least `0.001`
/// Hartree for the occupied-contour integration. The raw lower-level
/// integration helper does not apply this policy; composed RHORRP density
/// evaluation does.
pub fn rhorrp_effective_temperature_hartree(
    temperature_hartree: Real,
) -> Result<Real, RhorrpError> {
    validate_scalar("rhorrp_temperature_hartree", 0, temperature_hartree)?;
    Ok(temperature_hartree.max(RHORRP_MIN_TEMPERATURE_HARTREE))
}

/// Port of FEFF `rhoerrp` after atom and FMS-slice selection.
///
/// The caller supplies wavefunction/phase views for the selected potentials and
/// the already-selected scattering matrix for this point pair. The helper keeps
/// FEFF's near-origin displacement adjustment, logarithmic radial-grid lookup,
/// optional same-site local term, optional scattering term, and final
/// relativistic energy scaling in one composable operation.
pub fn rhorrp_pair_energy_density(
    input: RhorrpPairEnergyDensityInput<'_>,
) -> Result<ComplexVec, RhorrpError> {
    validate_pair_energy_density_input(input)?;
    pair_energy_density(input, None)
}

/// Only the central-point grid has invariant, prevalidated phase tables.
/// The scalar interface still accepts arbitrary pairs of potentials.
pub(super) struct PairFactors<'a> {
    pub prefactor: &'a [Complex],
    pub phases: &'a [Complex],
    pub column: Option<&'a mut Option<ScatteringColumn>>,
}

pub(super) fn pair_energy_density(
    input: RhorrpPairEnergyDensityInput<'_>,
    mut factors: Option<PairFactors<'_>>,
) -> Result<ComplexVec, RhorrpError> {
    let energy_count = input.first_regular_large.dim().0;
    let (first_displacement, first_radius) =
        regularize_density_displacement("first_displacement", input.first_displacement)?;
    let (second_displacement, second_radius) =
        regularize_density_displacement("second_displacement", input.second_displacement)?;
    let first_location = rhorrp_radial_interpolation_location(RhorrpRadialInterpolationInput {
        radius: first_radius,
        x0: input.radial_x0,
        dx: input.radial_dx,
        radial_count: input.radial_count,
    })?;
    let second_location = rhorrp_radial_interpolation_location(RhorrpRadialInterpolationInput {
        radius: second_radius,
        x0: input.radial_x0,
        dx: input.radial_dx,
        radial_count: input.radial_count,
    })?;

    let mut green = ComplexVec::zeros(energy_count);
    if input.same_atom {
        let same_site = rhorrp_same_site_green(RhorrpSameSiteGreenInput {
            regular_large: input.first_regular_large,
            irregular_large: input.first_irregular_large,
            regular_small: input.first_regular_small,
            irregular_small: input.first_irregular_small,
            first_location,
            second_location,
            cosine_between: cosine_between_vectors(first_displacement, second_displacement)?,
        })?;
        for (total, contribution) in green.iter_mut().zip(same_site.iter()) {
            *total += *contribution;
        }
    }
    if let Some(scattering_matrix) = input.scattering_matrix {
        let scattering = RhorrpScatteringGreenInput {
            first_regular_large: input.first_regular_large,
            first_regular_small: input.first_regular_small,
            second_regular_large: input.second_regular_large,
            second_regular_small: input.second_regular_small,
            first_phase: input.first_phase,
            second_phase: input.second_phase,
            scattering_matrix,
            first_location,
            second_location,
            first_displacement,
            second_displacement,
        };
        let scattering = match &mut factors {
            Some(factors) => match factors.column.as_deref_mut() {
                Some(column) => {
                    let column = match column {
                        Some(ready) => ready,
                        None => column.insert(ScatteringColumn::new(scattering, factors.phases)?),
                    };
                    column.apply(scattering)?
                }
                None => scattering_green(scattering, factors.phases)?,
            },
            None => rhorrp_scattering_green(scattering)?,
        };
        for (total, contribution) in green.iter_mut().zip(scattering.iter()) {
            *total += *contribution;
        }
    }

    let scale = RhorrpEnergyDensityInput {
        energies_hartree: input.energies_hartree,
        green_function: green.view(),
        reference_energy_hartree: input.reference_energy_hartree,
        radius: first_radius,
        prime_radius: second_radius,
    };
    if let Some(factors) = factors {
        validate_energy_density_input(scale)?;
        let denominator = first_radius * second_radius;
        for (value, &prefactor) in green.iter_mut().zip(factors.prefactor) {
            *value = *value * prefactor / denominator;
        }
        Ok(green)
    } else {
        rhorrp_finish_energy_density(scale)
    }
}

/// Port of FEFF `rhorrp` after point-pair setup.
///
/// This helper evaluates the energy-dependent density matrix with
/// [`rhorrp_pair_energy_density`] and immediately integrates it over the FEFF
/// occupied-state contour with [`rhorrp_integrate_density`].
pub fn rhorrp_pair_density(input: RhorrpPairDensityInput<'_>) -> Result<Real, RhorrpError> {
    let energy_density = rhorrp_pair_energy_density(input.pair_energy)?;
    let temperature_hartree = rhorrp_effective_temperature_hartree(input.temperature_hartree)?;
    rhorrp_integrate_density(RhorrpDensityIntegrationInput {
        energies_hartree: input.pair_energy.energies_hartree,
        energy_density: energy_density.view(),
        real_axis_count: input.real_axis_count,
        chemical_potential_hartree: input.chemical_potential_hartree,
        temperature_hartree,
        chemical_potential_override_hartree: input.chemical_potential_override_hartree,
    })
}

/// Port of FEFF `rhoerrp` same-site local Green's-function term.
///
/// This evaluates the branch used when `r` and `r'` are nearest to the same
/// atom. FEFF orders the two radial interpolation locations by lower radial
/// index, uses regular solutions at the lesser radius and irregular-minus-iR
/// solutions at the greater radius, then sums over `l` with `P_l(cos theta)`.
pub fn rhorrp_same_site_green(
    input: RhorrpSameSiteGreenInput<'_>,
) -> Result<ComplexVec, RhorrpError> {
    let (energy_count, angular_count, _) = validate_same_site_green_input(input)?;
    let (lesser, greater) = ordered_radial_locations(input.first_location, input.second_location);

    let regular_large_lesser = interpolate_component(input.regular_large, lesser)?;
    let regular_large_greater = interpolate_component(input.regular_large, greater)?;
    let irregular_large_greater = interpolate_component(input.irregular_large, greater)?;
    let regular_small_lesser = interpolate_component(input.regular_small, lesser)?;
    let regular_small_greater = interpolate_component(input.regular_small, greater)?;
    let irregular_small_greater = interpolate_component(input.irregular_small, greater)?;

    let mut legendre = vec![0.0; angular_count];
    legendre_polynomials_into(input.cosine_between, &mut legendre);

    let imaginary = Complex::new(0.0, 1.0);
    let mut green = ComplexVec::zeros(energy_count);
    for energy in 0..energy_count {
        for angular in 0..angular_count {
            let rho_l = -regular_large_lesser[(energy, angular)]
                * (irregular_large_greater[(energy, angular)]
                    - imaginary * regular_large_greater[(energy, angular)])
                - regular_small_lesser[(energy, angular)]
                    * (irregular_small_greater[(energy, angular)]
                        - imaginary * regular_small_greater[(energy, angular)]);
            let angular_factor =
                legendre[angular] * (2 * angular + 1) as Real / (4.0 * std::f64::consts::PI);
            green[energy] += rho_l * angular_factor;
        }
    }
    Ok(green)
}

/// Port of FEFF `rhoerrp` scattering Green's-function term.
///
/// This evaluates the branch below `call ylm` in FEFF. The `L`/`L'` state axes
/// use FEFF spherical-harmonic order, while the radial components are indexed
/// by their corresponding angular momentum `l`.
pub fn rhorrp_scattering_green(
    input: RhorrpScatteringGreenInput<'_>,
) -> Result<ComplexVec, RhorrpError> {
    validate_scattering_green_input(input)?;
    let phases = scattering_phases(input.first_phase, input.second_phase);
    scattering_green(input, &phases)
}

pub(super) fn scattering_phases(
    first: ArrayView2<'_, Complex>,
    second: ArrayView2<'_, Complex>,
) -> Vec<Complex> {
    let (energies, angular) = first.dim();
    let mut phases = Vec::with_capacity(angular * angular * energies);
    for first_l in 0..angular {
        for second_l in 0..angular {
            for energy in 0..energies {
                phases.push(
                    (Complex::new(0., 1.)
                        * (first[(energy, first_l)] + second[(energy, second_l)]))
                        .exp(),
                );
            }
        }
    }
    phases
}

/// At fixed r', contract G(L,L') with the two regular radial components
/// and the angular factor of r' once. COMPTON can then sum over L for
/// each central r along the same line, retaining both spinor components.
pub(super) struct ScatteringColumn {
    large: Vec<Complex>,
    small: Vec<Complex>,
}

// Interpolation produces a new Fortran-order table. Its energy columns
// are contiguous, starting at offset zero.
fn radial_columns(
    input: ArrayView3<'_, Complex>,
    location: RhorrpRadialInterpolationLocation,
) -> Result<Vec<Complex>, RhorrpError> {
    Ok(interpolate_component(input, location)?
        .into_raw_vec_and_offset()
        .0)
}

impl ScatteringColumn {
    fn new(input: RhorrpScatteringGreenInput<'_>, phases: &[Complex]) -> Result<Self, RhorrpError> {
        let (energies, angular) = input.second_phase.dim();
        let large = radial_columns(input.second_regular_large, input.second_location)?;
        let small = radial_columns(input.second_regular_small, input.second_location)?;
        let harmonics = spherical_harmonics(input.second_displacement, angular - 1)?;
        let mut column = Self {
            large: vec![Complex::default(); energies * angular * angular],
            small: vec![Complex::default(); energies * angular * angular],
        };
        for (l, phases) in phases.chunks_exact(angular * energies).enumerate() {
            for state in l * l..(l + 1).pow(2) {
                let row = input.scattering_matrix.index_axis(ndarray::Axis(1), state);
                let a = &mut column.large[state * energies..(state + 1) * energies];
                let b = &mut column.small[state * energies..(state + 1) * energies];
                for (lp, phase) in phases.chunks_exact(energies).enumerate() {
                    let p = &large[lp * energies..(lp + 1) * energies];
                    let q = &small[lp * energies..(lp + 1) * energies];
                    for source in lp * lp..(lp + 1).pow(2) {
                        let y = harmonics[source].conj() * negative_imaginary_power(lp);
                        let gg = row.column(source);
                        if let Some(values) = gg.as_slice() {
                            for e in 0..energies {
                                let factor = y * phase[e] * values[e];
                                a[e] += p[e] * factor;
                                b[e] += q[e] * factor;
                            }
                        } else {
                            for (e, &g) in gg.iter().enumerate() {
                                let factor = y * phase[e] * g;
                                a[e] += p[e] * factor;
                                b[e] += q[e] * factor;
                            }
                        }
                    }
                }
            }
        }
        Ok(column)
    }

    fn apply(&self, input: RhorrpScatteringGreenInput<'_>) -> Result<ComplexVec, RhorrpError> {
        let (energies, angular) = input.first_phase.dim();
        let large = radial_columns(input.first_regular_large, input.first_location)?;
        let small = radial_columns(input.first_regular_small, input.first_location)?;
        let harmonics = spherical_harmonics(input.first_displacement, angular - 1)?;
        let mut result = vec![Complex::default(); energies];
        for l in 0..angular {
            let p = &large[l * energies..(l + 1) * energies];
            let q = &small[l * energies..(l + 1) * energies];
            for state in l * l..(l + 1).pow(2) {
                let y = harmonics[state] * imaginary_power(l);
                let a = &self.large[state * energies..(state + 1) * energies];
                let b = &self.small[state * energies..(state + 1) * energies];
                for e in 0..energies {
                    result[e] += (p[e] * a[e] + q[e] * b[e]) * y;
                }
            }
        }
        Ok(ComplexVec::from_vec(result))
    }
}

fn scattering_green(
    input: RhorrpScatteringGreenInput<'_>,
    phases: &[Complex],
) -> Result<ComplexVec, RhorrpError> {
    let (energy_count, angular_count) = input.first_phase.dim();
    let first_large = interpolate_component(input.first_regular_large, input.first_location)?;
    let first_small = interpolate_component(input.first_regular_small, input.first_location)?;
    let second_large = interpolate_component(input.second_regular_large, input.second_location)?;
    let second_small = interpolate_component(input.second_regular_small, input.second_location)?;
    let lmax = angular_count - 1;
    let first_harmonics = spherical_harmonics(input.first_displacement, lmax)?;
    let second_harmonics = spherical_harmonics(input.second_displacement, lmax)?;

    let mut green = vec![Complex::default(); energy_count];
    // All 2l+1 magnetic states share the same radial and phase terms.
    // Keep energies adjacent and retain FEFF's state-by-state summation order.
    let mut terms = vec![Complex::default(); angular_count * energy_count];
    for (first_l, phases) in phases.chunks_exact(terms.len()).enumerate() {
        for (second_l, block) in terms.chunks_exact_mut(energy_count).enumerate() {
            for (energy, radial) in block.iter_mut().enumerate() {
                *radial = first_large[(energy, first_l)] * second_large[(energy, second_l)]
                    + first_small[(energy, first_l)] * second_small[(energy, second_l)];
            }
        }
        for first_state in first_l.pow(2)..(first_l + 1).pow(2) {
            let row = input
                .scattering_matrix
                .index_axis(ndarray::Axis(1), first_state);
            let first_factor = first_harmonics[first_state] * imaginary_power(first_l);
            for (second_l, (radial, phase)) in terms
                .chunks_exact(energy_count)
                .zip(phases.chunks_exact(energy_count))
                .enumerate()
            {
                for second_state in second_l.pow(2)..(second_l + 1).pow(2) {
                    let angular_factor = first_factor
                        * second_harmonics[second_state].conj()
                        * negative_imaginary_power(second_l);
                    let column = row.index_axis(ndarray::Axis(1), second_state);
                    if let Some(values) = column.as_slice() {
                        accumulate_scattering(&mut green, radial, angular_factor, phase, values);
                    } else {
                        accumulate_scattering(&mut green, radial, angular_factor, phase, column);
                    }
                }
            }
        }
    }
    Ok(ComplexVec::from_vec(green))
}

fn accumulate_scattering<'a>(
    green: &mut [Complex],
    radial: &[Complex],
    angular: Complex,
    phase: &[Complex],
    column: impl IntoIterator<Item = &'a Complex>,
) {
    for (((total, &r), &p), &g) in green.iter_mut().zip(radial).zip(phase).zip(column) {
        *total += r * angular * p * g;
    }
}

fn ordered_radial_locations(
    first: RhorrpRadialInterpolationLocation,
    second: RhorrpRadialInterpolationLocation,
) -> (
    RhorrpRadialInterpolationLocation,
    RhorrpRadialInterpolationLocation,
) {
    if first.index_below_1based > second.index_below_1based {
        (second, first)
    } else {
        (first, second)
    }
}

fn interpolate_component(
    wavefunctions: ArrayView3<'_, Complex>,
    location: RhorrpRadialInterpolationLocation,
) -> Result<ComplexMat, RhorrpError> {
    rhorrp_interpolate_wavefunction(RhorrpWavefunctionInterpolationInput {
        wavefunctions,
        index_below_1based: location.index_below_1based,
        fraction: location.fraction,
    })
}

fn regularize_density_displacement(
    name: &'static str,
    displacement: Vector3,
) -> Result<(Vector3, Real), RhorrpError> {
    validate_vector(name, displacement)?;
    let radius_squared: Real = displacement.iter().map(|value| value * value).sum();
    let radius = radius_squared.sqrt();
    if radius < RHORRP_ORIGIN_EPSILON {
        let mut adjusted = displacement;
        adjusted[2] += RHORRP_ORIGIN_EPSILON;
        Ok((adjusted, RHORRP_ORIGIN_EPSILON))
    } else {
        Ok((displacement, radius))
    }
}

fn cosine_between_vectors(first: Vector3, second: Vector3) -> Result<Real, RhorrpError> {
    let dot: Real = first
        .iter()
        .zip(second.iter())
        .map(|(left, right)| left * right)
        .sum();
    let first_norm = first.iter().map(|value| value * value).sum::<Real>().sqrt();
    let second_norm = second
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt();
    let cosine = dot / (first_norm * second_norm);
    validate_scalar("cosine_between", 0, cosine)?;
    Ok(cosine)
}

fn imaginary_power(exponent: usize) -> Complex {
    match exponent % 4 {
        0 => Complex::new(1.0, 0.0),
        1 => Complex::new(0.0, 1.0),
        2 => Complex::new(-1.0, 0.0),
        _ => Complex::new(0.0, -1.0),
    }
}

fn negative_imaginary_power(exponent: usize) -> Complex {
    match exponent % 4 {
        0 => Complex::new(1.0, 0.0),
        1 => Complex::new(0.0, -1.0),
        2 => Complex::new(-1.0, 0.0),
        _ => Complex::new(0.0, 1.0),
    }
}
