use ndarray::ArrayView1;

use crate::interpolation::InterpolationWindow;
use crate::{Complex, Real};

use super::constants::{
    DENSITY_INTEGRATION_HORIZONTAL_EPSILON, DENSITY_INTEGRATION_INTERPOLATION_ORDER,
    DENSITY_INTEGRATION_SUBDIVISIONS,
};
use super::radial::rhorrp_fermi_distribution;
use super::types::{RhorrpDensityIntegrationInput, RhorrpError, RhorrpFermiDistributionInput};
use super::validation::{validate_density_integration_input, validate_scalar};

/// Port of FEFF `rhorrp` energy-contour integration.
///
/// This helper starts after `rhoerrp` has produced the energy-dependent density
/// matrix. It preserves FEFF's vertical trapezoid leg, hard-coded ten-way
/// horizontal subdivision with quadratic `terpc`, Matsubara pole sum, and final
/// imaginary-part extraction.
pub fn rhorrp_integrate_density(
    input: RhorrpDensityIntegrationInput<'_>,
) -> Result<Real, RhorrpError> {
    validate_density_integration_input(input)?;
    let contour = DensityContour::new(
        input.energies_hartree,
        input.real_axis_count,
        input.chemical_potential_hartree,
        input.temperature_hartree,
        input.chemical_potential_override_hartree,
    )?;
    contour.integrate(input.energy_density)
}

/// The contour, interpolation coordinates and occupations are identical
/// for all point pairs, even though their density values differ.
pub(super) struct DensityContour {
    first: Complex,
    first_fermi: Complex,
    vertical: Vec<(Complex, Complex)>,
    horizontal: Vec<(Complex, Complex, InterpolationWindow<3>)>,
    real_axis_count: usize,
    pole: Complex,
}

impl DensityContour {
    pub(super) fn new(
        energies: ArrayView1<'_, Complex>,
        real_axis_count: usize,
        chemical_potential_hartree: Real,
        temperature_hartree: Real,
        chemical_potential_override_hartree: Option<Real>,
    ) -> Result<Self, RhorrpError> {
        let occupation = |energy_hartree| {
            rhorrp_fermi_distribution(RhorrpFermiDistributionInput {
                energy_hartree,
                chemical_potential_hartree,
                temperature_hartree,
                chemical_potential_override_hartree,
            })
        };
        let first = energies[0];
        let first_fermi = occupation(first)?;
        let mut vertical = Vec::new();
        for i in 1..real_axis_count {
            let delta = energies[i] - energies[i - 1];
            if delta.re > DENSITY_INTEGRATION_HORIZONTAL_EPSILON {
                break;
            }
            vertical.push((delta, occupation(energies[i])?));
        }

        let corner = vertical.len();
        if corner + 1 == real_axis_count {
            return Err(RhorrpError::MissingDensityIntegrationCorner);
        }
        let points = real_axis_count - corner;
        let required = DENSITY_INTEGRATION_INTERPOLATION_ORDER + 1;
        if points < required {
            return Err(RhorrpError::InsufficientDensityIntegrationPoints { points, required });
        }
        let axis: Vec<_> = (corner..real_axis_count).map(|i| energies[i].re).collect();
        let mut horizontal = Vec::with_capacity((points - 1) * DENSITY_INTEGRATION_SUBDIVISIONS);
        for i in corner + 1..real_axis_count {
            let delta = (energies[i] - energies[i - 1]) / DENSITY_INTEGRATION_SUBDIVISIONS as Real;
            for step in 1..=DENSITY_INTEGRATION_SUBDIVISIONS {
                let energy = energies[i - 1] + delta * step as Real;
                let fermi = occupation(energy)?;
                let window = InterpolationWindow::new(&axis, energy.re)
                    .map_err(|source| RhorrpError::DensityIntegrationInterpolation { source })?;
                horizontal.push((delta, fermi, window));
            }
        }
        Ok(Self {
            first,
            first_fermi,
            vertical,
            horizontal,
            real_axis_count,
            pole: Complex::new(0.0, -std::f64::consts::TAU * temperature_hartree),
        })
    }

    /// Fold each trapezoid's half-width into the occupation at both
    /// endpoints. COMPTON evaluates many independent densities on this
    /// contour, so the horizontal interpolation can be projected once.
    pub(super) fn weights(&self, energy_count: usize) -> Vec<Complex> {
        let mut weights = vec![Complex::default(); self.real_axis_count];
        weights[0] = self.first * self.first_fermi;
        let mut previous = self.first_fermi;
        for (i, &(delta, fermi)) in self.vertical.iter().enumerate() {
            weights[i] += previous * 0.5 * delta;
            weights[i + 1] += fermi * 0.5 * delta;
            previous = fermi;
        }

        let corner = self.vertical.len();
        weights[corner] += previous * 0.5 * self.horizontal[0].0;
        let mut horizontal = self.horizontal.iter().peekable();
        while let Some(&(delta, fermi, ref window)) = horizontal.next() {
            let width = horizontal.peek().map_or(delta, |next| delta + next.0);
            window.add_weights(&mut weights[corner..], fermi * 0.5 * width);
        }
        weights.resize(energy_count, self.pole);
        weights
    }

    pub(super) fn integrate(&self, values: ArrayView1<'_, Complex>) -> Result<Real, RhorrpError> {
        let owned;
        let density = if let Some(slice) = values.as_slice() {
            slice
        } else {
            owned = values.to_vec();
            &owned
        };
        let mut sum = self.first * density[0] * self.first_fermi;
        let mut previous = density[0] * self.first_fermi;
        for (&(delta, fermi), &value) in self.vertical.iter().zip(&density[1..]) {
            let current = value * fermi;
            sum += (previous + current) * 0.5 * delta;
            previous = current;
        }
        let axis = &density[self.vertical.len()..self.real_axis_count];
        for (delta, fermi, window) in &self.horizontal {
            let current = window.value(axis) * *fermi;
            sum += (previous + current) * 0.5 * *delta;
            previous = current;
        }
        for &value in &density[self.real_axis_count..] {
            sum += self.pole * value;
        }
        validate_scalar("integrated_density", 0, sum.im)?;
        Ok(sum.im)
    }
}
