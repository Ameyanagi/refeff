use super::super::radial::{
    feff_legacy_loucks_index_below, feff_legacy_loucks_x, fortran_truncated_index, sumax_literal_x,
};
use super::super::validation::*;
use super::super::*;

/// Add one FEFF `sumax` spherical overlap contribution on the Loucks grid.
///
/// This ports `POT/sumax.f90`, used by FEFF's overlapped potential/density
/// setup. The input and accumulated arrays use the fixed Loucks spacing
/// `delta = 0.05`; only grid points through the neighbor distance are updated,
/// matching FEFF's `jtop = ii(rn)` behavior.
pub fn sum_loucks_spherical_overlap(
    input: LoucksSphericalOverlapInput<'_>,
) -> Result<LoucksSphericalOverlap, GridError> {
    if !(input.neighbor_distance.is_finite() && input.neighbor_distance > 0.0) {
        return Err(GridError::InvalidRadius {
            radius: input.neighbor_distance,
        });
    }
    validate_finite_scalar("multiplicity", input.multiplicity)?;

    let source_len = input.source.len();
    let accumulated_len = input.accumulated.len();
    if source_len != accumulated_len {
        return Err(GridError::OverlapLengthMismatch {
            source_len,
            accumulated_len,
        });
    }
    validate_positive_grid_length("source", source_len)?;
    validate_component_values("source", input.source)?;
    let terms = LoucksOverlapTerms::new(input.source, input.neighbor_distance, input.multiplicity)?;
    let mut accumulated = input.accumulated.to_owned();
    terms.add_to(&mut accumulated)?;
    Ok(LoucksSphericalOverlap {
        accumulated,
        active_len: terms.0.len(),
    })
}

/// The active prefix of one neighbor's contribution, independent of the
/// destination. The caller supplies a validated source column and multiplicity.
pub(crate) struct LoucksOverlapTerms(Vec<Real>);

impl LoucksOverlapTerms {
    pub(crate) fn new(
        source: ArrayView1<'_, Real>,
        distance: Real,
        multiplicity: Real,
    ) -> Result<Self, GridError> {
        // COMMON/xx.f90 promotes its single-precision parameter literals to double.
        // The integration radii and the cap interpolation must use the same grid.
        let cutoff_index = feff_legacy_loucks_index_below(SUMAX_WIGNER_SEITZ_RADIUS)?;
        let active_len = feff_legacy_loucks_index_below(distance)?;
        ensure_source_length("source", cutoff_index, source.len())?;
        ensure_source_length("accumulated", active_len, source.len())?;
        let source = source.to_vec();
        let top_x = feff_legacy_loucks_x(cutoff_index);
        let mut terms = Vec::with_capacity(active_len);
        for index in 1..=active_len {
            let radius = feff_legacy_loucks_x(index).exp();
            terms.push(sumax_integral_contribution(
                distance,
                multiplicity,
                &source,
                top_x,
                radius,
            )?);
        }
        Ok(Self(terms))
    }

    pub(crate) fn add_to(&self, accumulated: &mut Array1<Real>) -> Result<(), GridError> {
        validate_component_values("accumulated", accumulated.view())?;
        for (value, &term) in accumulated.iter_mut().zip(&self.0) {
            *value += term;
        }
        Ok(())
    }
}

fn sumax_integral_contribution(
    neighbor_distance: Real,
    multiplicity: Real,
    source: &[Real],
    top_x: Real,
    radius: Real,
) -> Result<Real, GridError> {
    let lower_radius = neighbor_distance - radius;
    if lower_radius <= 0.0 {
        return Ok(0.0);
    }

    let lower_x = lower_radius.ln();
    if lower_x >= top_x {
        return Ok(0.0);
    }

    let mut integral = 0.0;
    let mut lower_index =
        fortran_truncated_index(2.0 + 20.0 * (lower_x + SUMAX_LITERAL_OFFSET)).max(1);
    let mut lower_grid_x = sumax_literal_x(lower_index);
    if lower_index >= 2 {
        let cap_width = lower_grid_x - lower_x;
        let lower_value = source_value(source, lower_index, "source")?;
        let previous_value = source_value(source, lower_index - 1, "source")?;
        integral += 0.5
            * cap_width
            * (lower_value * (2.0 - 20.0 * cap_width) * (2.0 * lower_grid_x).exp()
                + 20.0
                    * cap_width
                    * previous_value
                    * (2.0 * (lower_grid_x - SUMAX_LITERAL_DELTA)).exp());
    }

    let upper_x = (neighbor_distance + radius).ln();
    let upper_index = if upper_x >= top_x {
        feff_legacy_loucks_index_below(SUMAX_WIGNER_SEITZ_RADIUS)?
    } else {
        let index = fortran_truncated_index(1.0 + 20.0 * (upper_x + SUMAX_LITERAL_OFFSET));
        if index < lower_index {
            let near_zero = source_value(source, index, "source")?
                * (2.0 * (lower_grid_x - SUMAX_LITERAL_DELTA)).exp();
            let lower_value =
                source_value(source, lower_index, "source")? * (2.0 * lower_grid_x).exp();
            let upper_interp = near_zero
                + 20.0 * (lower_value - near_zero) * (upper_x - lower_grid_x + SUMAX_LITERAL_DELTA);
            let lower_interp = near_zero
                + 20.0 * (lower_value - near_zero) * (lower_x - lower_grid_x + SUMAX_LITERAL_DELTA);
            integral = 0.5 * (lower_interp + upper_interp) * (upper_x - lower_x);
            return Ok(0.5 * integral * multiplicity / (neighbor_distance * radius));
        }

        let upper_grid_x = sumax_literal_x(index);
        let cap_width = upper_x - upper_grid_x;
        let upper_value = source_value(source, index, "source")?;
        let next_value = source_value(source, index + 1, "source")?;
        integral += 0.5
            * cap_width
            * (upper_value * (2.0 - 20.0 * cap_width) * (2.0 * upper_grid_x).exp()
                + next_value
                    * 20.0
                    * cap_width
                    * (2.0 * (upper_grid_x + SUMAX_LITERAL_DELTA)).exp());
        index
    };

    while upper_index > lower_index {
        let current = source_value(source, lower_index, "source")? * (2.0 * lower_grid_x).exp();
        let next = source_value(source, lower_index + 1, "source")?
            * (2.0 * (lower_grid_x + SUMAX_LITERAL_DELTA)).exp();
        integral += 0.5 * (current + next) * SUMAX_LITERAL_DELTA;
        lower_index += 1;
        if lower_index < upper_index {
            lower_grid_x += SUMAX_LITERAL_DELTA;
        }
    }

    Ok(0.5 * integral * multiplicity / (neighbor_distance * radius))
}
