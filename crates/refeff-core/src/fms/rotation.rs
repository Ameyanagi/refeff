use super::*;

/// Build FEFF `yprep` pair azimuths and FMS rotation tables.
///
/// For each ordered atom pair, this runs the same `getang`/`rotxan` sequence as
/// `FMS/yprep.f90`: `xphi(i,j)` is recorded for all pairs, while `rotxan`
/// stores the corresponding rotation at `drix(...,j,i)`. Diagonal rotations
/// remain zero, and off-diagonal pairs receive forward (`k=0`) and backward
/// (`k=1`) rotation tables.
pub fn fms_yprep_geometry(
    lmax: usize,
    mmax: usize,
    atoms: &[FmsAtom],
) -> Result<FmsYprepGeometry, FmsError> {
    validate_rotation_limits(lmax, mmax)?;
    if atoms.is_empty() {
        return Err(FmsError::AtomIndexOutOfRange { index: 0, len: 0 });
    }

    let mut positions = Vec::with_capacity(atoms.len());
    for (index, atom) in atoms.iter().enumerate() {
        ensure_finite_position(index, atom.position)?;
        positions.push(atom.position);
    }

    let atom_count = atoms.len();
    let magnetic_count = lmax
        .checked_mul(2)
        .and_then(|value| value.checked_add(1))
        .ok_or(FmsError::InvalidAngularLimit {
            name: "lmax",
            value: lmax,
            lx: FMS_ROTATION_LMAX,
        })?;
    let angular_count = lmax.checked_add(1).ok_or(FmsError::InvalidAngularLimit {
        name: "lmax",
        value: lmax,
        lx: FMS_ROTATION_LMAX,
    })?;
    let mut phi = Array2::zeros((atom_count, atom_count).f());
    let mut rotations = Array6::zeros(
        (
            magnetic_count,
            magnetic_count,
            angular_count,
            2,
            atom_count,
            atom_count,
        )
            .f(),
    );

    let mut small_d = rotation_workspace(lmax);
    // Indexed by the actual FEFF angles, including signed zero. Lattice
    // translations often repeat a direction at several different distances.
    let mut directions = std::collections::HashMap::new();
    let pair_len = magnetic_count * magnetic_count * angular_count * 2;
    for atom1 in 0..atom_count {
        for atom2 in 0..atom_count {
            let (beta, pair_phi) = pair_polar_angles(&positions, atom1, atom2)?;
            phi[(atom1, atom2)] = pair_phi;
            if atom1 == atom2 {
                continue;
            }
            let offset = (atom1 * atom_count + atom2) * pair_len;
            let key = (beta.to_bits(), pair_phi.to_bits());
            if let Some(&first) = directions.get(&key)
                && let Some(values) = rotations.as_slice_memory_order_mut()
            {
                values.copy_within(first..first + pair_len, offset);
                continue;
            }
            directions.insert(key, offset);
            let mut pair = rotations
                .index_axis_mut(Axis(5), atom1)
                .index_axis_move(Axis(4), atom2);
            for (branch, (angle, direction)) in [
                (beta, FmsRotationDirection::Forward),
                (-beta, FmsRotationDirection::Backward),
            ]
            .into_iter()
            .enumerate()
            {
                fill_rotation_matrix(
                    lmax,
                    mmax,
                    angle,
                    pair_phi,
                    direction,
                    &mut small_d,
                    pair.index_axis_mut(Axis(3), branch),
                )?;
            }
        }
    }

    Ok(FmsYprepGeometry { phi, rotations })
}

/// Port of FEFF `rotxan`: build a phased FMS rotation table.
///
/// The returned array is indexed as `drix(m2, m1, l)` with signed magnetic
/// indices shifted by `lmax`, so FEFF `drix(m2,m1,l,k,j,i)` is
/// `table[(m2 + lmax, m1 + lmax, l)]`.
pub fn fms_rotation_matrix(
    lmax: usize,
    mmax: usize,
    beta: f32,
    phi: f32,
    direction: FmsRotationDirection,
) -> Result<Array3<Complex32>, FmsError> {
    validate_rotation_limits(lmax, mmax)?;
    let mut drix = Array3::zeros((2 * lmax + 1, 2 * lmax + 1, lmax + 1).f());
    fill_rotation_matrix(
        lmax,
        mmax,
        beta,
        phi,
        direction,
        &mut rotation_workspace(lmax),
        drix.view_mut(),
    )?;
    Ok(drix)
}

// ROTXAN uses one-based indices through lmax + 1 and 2*lmax + 1.
fn rotation_workspace(lmax: usize) -> Array3<f32> {
    Array3::zeros((lmax + 2, 2 * lmax + 2, 2 * lmax + 2).f())
}

fn fill_rotation_matrix(
    lmax: usize,
    mmax: usize,
    beta: f32,
    phi: f32,
    direction: FmsRotationDirection,
    small_d: &mut Array3<f32>,
    mut drix: ndarray::ArrayViewMut3<'_, Complex32>,
) -> Result<(), FmsError> {
    if !beta.is_finite() {
        return Err(FmsError::NonFiniteRotationAngle { name: "beta" });
    }
    if !phi.is_finite() {
        return Err(FmsError::NonFiniteRotationAngle { name: "phi" });
    }

    // The recurrence reads zero padding beyond the previous angular shell.
    small_d.fill(0.0);
    fill_rotxan_small_d(lmax, mmax, beta, small_d);
    copy_rotxan_small_d(lmax, mmax, &small_d.view(), &mut drix)?;
    apply_rotxan_phase(lmax, phi, direction, &mut drix)
}
