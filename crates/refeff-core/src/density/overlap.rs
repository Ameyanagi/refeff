use std::collections::HashMap;

use rayon::prelude::*;

use super::*;
use crate::grid::LoucksOverlapTerms;

/// Overlap one FEFF potential's free-atom Coulomb potential and densities.
///
/// This ports `POT/ovrlp.f90` for a single `iph`. The routine starts from the
/// current free-atom columns, applies either explicit `OVERLAP`-style neighbor
/// specifications or all geometry neighbors within 12 Bohr, computes the Norman
/// radius from the overlapped electron density, and converts the current
/// spin-density column into FEFF's `dmag / edens` ratio. FEFF initializes
/// `edenvl` from `rhoval(:,iph)` but adds source `rho` during overlaps; this
/// port preserves that behavior.
pub fn overlap_potential_density(
    input: PotentialOverlapInput<'_>,
) -> Result<PotentialOverlap, DensityError> {
    validate_potential_overlap_input(input)?;

    let potential = input.potential_index;
    let mut coulomb_potential = table_column_prefix(input.coulomb_potential, potential);
    let mut electron_density = table_column_prefix(input.electron_density, potential);
    let mut valence_density = table_column_prefix(input.valence_density, potential);

    let neighbors = overlap_neighbors(input)?;
    // SUMAX depends only on the free-atom source and the exact shell
    // parameters. Bound temporary storage even for disordered geometries.
    for batch in neighbors.chunks(256) {
        let mut shells = Vec::new();
        let mut indices = HashMap::new();
        let order = batch
            .iter()
            .map(|&neighbor| {
                let key = (
                    neighbor.source_potential,
                    neighbor.distance.to_bits(),
                    neighbor.multiplicity.to_bits(),
                );
                *indices.entry(key).or_insert_with(|| {
                    shells.push(neighbor);
                    shells.len() - 1
                })
            })
            .collect::<Vec<_>>();

        let terms = shells
            .par_iter()
            .map(|neighbor| {
                let integrate = |values: ArrayView2<'_, Real>| {
                    LoucksOverlapTerms::new(
                        values.column(neighbor.source_potential).slice_axis(
                            ndarray::Axis(0),
                            ndarray::Slice::from(..OVRLP_DENSITY_POINTS),
                        ),
                        neighbor.distance,
                        neighbor.multiplicity,
                    )
                };
                Ok::<_, GridError>((
                    integrate(input.coulomb_potential)?,
                    integrate(input.electron_density)?,
                ))
            })
            .collect::<Vec<_>>();

        // Keep FEFF's addition order, including repeated atoms. Both edens
        // and edenvl receive the same rho term from different starting values.
        for index in order {
            let (coulomb, density) = terms[index].as_ref().map_err(|&error| error)?;
            coulomb.add_to(&mut coulomb_potential)?;
            density.add_to(&mut electron_density)?;
            density.add_to(&mut valence_density)?;
        }
    }

    let norman_atomic_number = input.atomic_numbers[potential].max(1);
    let norman_radius = norman_radius_from_density(NormanRadiusInput {
        overlapped_density: electron_density.view(),
        atomic_number: norman_atomic_number,
    })?;
    let spin_density_ratio = table_column_prefix(input.spin_density, potential)
        .iter()
        .zip(electron_density.iter())
        .map(|(&spin, &density)| if density > 0.0 { spin / density } else { 0.0 })
        .collect::<Array1<_>>();

    Ok(PotentialOverlap {
        coulomb_potential,
        electron_density,
        valence_density,
        spin_density_ratio,
        norman_radius,
    })
}
fn validate_potential_overlap_input(input: PotentialOverlapInput<'_>) -> Result<(), DensityError> {
    ensure_len(
        "atomic_numbers",
        input.atomic_numbers.len(),
        input.potential_index + 1,
    )?;
    ensure_len(
        "representative_atoms",
        input.representative_atoms.len(),
        input.potential_index + 1,
    )?;
    validate_position_table(input.atom_positions)?;
    if input.atom_potentials.len() != input.atom_positions.nrows() {
        return Err(DensityError::AtomPotentialLengthMismatch {
            potentials: input.atom_potentials.len(),
            positions: input.atom_positions.nrows(),
        });
    }
    validate_usize_potential_values(
        "atom_potentials",
        input.atom_potentials,
        input.atomic_numbers.len(),
    )?;
    validate_usize_potential_values(
        "representative_atoms",
        input.representative_atoms,
        input.atom_positions.nrows(),
    )?;

    let potential_count = input.atomic_numbers.len();
    ensure_shape(
        "electron_density",
        input.electron_density.shape(),
        OVRLP_DENSITY_POINTS,
        potential_count,
    )?;
    ensure_shape(
        "spin_density",
        input.spin_density.shape(),
        OVRLP_DENSITY_POINTS,
        potential_count,
    )?;
    ensure_shape(
        "valence_density",
        input.valence_density.shape(),
        OVRLP_DENSITY_POINTS,
        potential_count,
    )?;
    ensure_shape(
        "coulomb_potential",
        input.coulomb_potential.shape(),
        OVRLP_DENSITY_POINTS,
        potential_count,
    )?;
    validate_real_table_values("electron_density", input.electron_density)?;
    validate_real_table_values("spin_density", input.spin_density)?;
    validate_real_table_values("valence_density", input.valence_density)?;
    validate_real_table_values("coulomb_potential", input.coulomb_potential)?;

    for neighbor in input.explicit_overlaps {
        if neighbor.source_potential >= potential_count {
            return Err(DensityError::InvalidPotentialIndex {
                name: "explicit_overlaps.source_potential",
                index: neighbor.source_potential,
                available: potential_count,
            });
        }
        validate_positive_real_scalar("explicit_overlaps.distance", neighbor.distance)?;
        validate_real_scalar("explicit_overlaps.multiplicity", neighbor.multiplicity)?;
    }

    Ok(())
}
fn overlap_neighbors(
    input: PotentialOverlapInput<'_>,
) -> Result<Vec<PotentialOverlapNeighbor>, DensityError> {
    if !input.explicit_overlaps.is_empty() {
        return Ok(input.explicit_overlaps.to_vec());
    }

    let representative = input.representative_atoms[input.potential_index];
    let center = [
        input.atom_positions[(representative, 0)],
        input.atom_positions[(representative, 1)],
        input.atom_positions[(representative, 2)],
    ];
    let mut neighbors = Vec::new();
    for atom in 0..input.atom_positions.nrows() {
        if atom == representative {
            continue;
        }
        let position = [
            input.atom_positions[(atom, 0)],
            input.atom_positions[(atom, 1)],
            input.atom_positions[(atom, 2)],
        ];
        let distance = distance_between(position, center);
        if distance <= OVRLP_GEOMETRY_CUTOFF {
            neighbors.push(PotentialOverlapNeighbor {
                source_potential: input.atom_potentials[atom],
                multiplicity: 1.0,
                distance,
            });
        }
    }
    Ok(neighbors)
}
