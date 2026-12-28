use super::polynomial::alternating_sign;
use super::validation::*;
use super::*;
use ndarray::{ArrayViewMut3, Axis, Slice};
use std::sync::OnceLock;

/// Build FEFF `rot3i` real rotation matrices for a single path leg.
///
/// The recursion is the Edmonds small-`d` rotation used by FEFF before GENFMT
/// matrix assembly. FEFF writes into a globally padded `dri` array; this helper
/// returns only the active magnetic range `-(mxp1-1)..=(mxp1-1)` for each
/// `il`, with zeroes retained where FEFF would not fill entries.
pub fn initial_state_rotation(
    input: InitialStateRotationInput,
) -> Result<InitialStateRotation, GenfmtError> {
    validate_positive_limit("lmaxp1", input.lmaxp1)?;
    validate_positive_limit("mmaxp1", input.mmaxp1)?;
    if !input.beta_angle.is_finite() {
        return Err(GenfmtError::NonFiniteRotationAngle);
    }

    let magnetic_offset = input.mmaxp1 - 1;
    let m_dim = checked_double_plus_one("mmaxp1", magnetic_offset)?;
    let mut matrix = Array3::<Real>::zeros((input.lmaxp1, m_dim, m_dim).f());

    RotationWork::new(input.lmaxp1).fill(input, matrix.view_mut());

    Ok(InitialStateRotation {
        matrix,
        magnetic_offset,
    })
}

/// Build FEFF `rot3i` rotation tables for the GENFMT path setup loop.
///
/// FEFF calls `rot3i` once for each real path leg and, when polarization is
/// active, once more for the extra `nleg + 1` pseudo-leg produced by `rdpath`.
pub fn genfmt_path_rotation_tables(
    input: GenfmtPathRotationTablesInput<'_>,
) -> Result<GenfmtPathRotationTables, GenfmtError> {
    validate_positive_limit("leg_count", input.leg_count)?;
    validate_positive_limit("lmaxp1", input.lmaxp1)?;
    validate_positive_limit("mmaxp1", input.mmaxp1)?;
    if let Some((lmaxp1, mmaxp1)) = input.polarized_extra {
        validate_positive_limit("polarized_lmaxp1", lmaxp1)?;
        validate_positive_limit("polarized_mmaxp1", mmaxp1)?;
    }

    let rotation_count = input.leg_count + usize::from(input.polarized_extra.is_some());
    ensure_rotation_axis_len(
        "beta_angles",
        "leg",
        input.beta_angles.len(),
        rotation_count,
    )?;

    if input
        .beta_angles
        .iter()
        .take(rotation_count)
        .any(|angle| !angle.is_finite())
    {
        return Err(GenfmtError::NonFiniteRotationAngle);
    }

    let extra_lmaxp1 = input
        .polarized_extra
        .map(|(lmaxp1, _)| lmaxp1)
        .unwrap_or(input.lmaxp1);
    let extra_mmaxp1 = input
        .polarized_extra
        .map(|(_, mmaxp1)| mmaxp1)
        .unwrap_or(input.mmaxp1);
    let rotation_lmaxp1 = input.lmaxp1.max(extra_lmaxp1);
    let rotation_mmaxp1 = input.mmaxp1.max(extra_mmaxp1);
    let rotation_magnetic_offset = rotation_mmaxp1 - 1;
    let magnetic_dim = checked_double_plus_one("rotation_mmaxp1", rotation_magnetic_offset)?;
    let mut rotations =
        Array4::<Real>::zeros((rotation_count, rotation_lmaxp1, magnetic_dim, magnetic_dim).f());

    let mut work = RotationWork::new(rotation_lmaxp1);
    for index in 0..rotation_count {
        let beta_angle = input.beta_angles[index];
        let (lmaxp1, mmaxp1) = if index == input.leg_count {
            (extra_lmaxp1, extra_mmaxp1)
        } else {
            (input.lmaxp1, input.mmaxp1)
        };
        let (prior, mut remaining) = rotations.view_mut().split_at(Axis(0), index);
        let mut matrix = remaining.index_axis_mut(Axis(0), 0);
        // Equal beta angles recur on two-leg and other symmetric paths.
        // A polarized pseudo-leg can use a different padded angular range.
        if (lmaxp1, mmaxp1) == (input.lmaxp1, input.mmaxp1)
            && let Some(leg) =
                (0..index).find(|&leg| input.beta_angles[leg].to_bits() == beta_angle.to_bits())
        {
            matrix.assign(&prior.index_axis(Axis(0), leg));
            continue;
        }
        work.fill(
            InitialStateRotationInput {
                lmaxp1,
                mmaxp1,
                beta_angle,
            },
            matrix,
        );
    }

    Ok(GenfmtPathRotationTables {
        rotations,
        real_leg_count: input.leg_count,
        rotation_magnetic_offset,
    })
}

impl GenfmtPathRotationTables {
    /// Total number of FEFF `rot3i` tables stored in call order.
    pub fn len(&self) -> usize {
        self.rotations.shape()[0]
    }

    /// Whether no FEFF `rot3i` tables are stored.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Rotation tables for FEFF's real path legs, excluding the pseudo-leg.
    pub fn real_leg_rotations(&self) -> Result<ArrayView4<'_, Real>, GenfmtError> {
        validate_positive_limit("real_leg_count", self.real_leg_count)?;
        ensure_rotation_axis_len(
            "rotations",
            "leg",
            self.rotations.shape()[0],
            self.real_leg_count,
        )?;
        Ok(self
            .rotations
            .slice_axis(Axis(0), Slice::from(..self.real_leg_count)))
    }

    /// Optional polarized pseudo-leg rotation at FEFF `nleg + 1`.
    pub fn polarized_extra_rotation(&self) -> Result<Option<ArrayView3<'_, Real>>, GenfmtError> {
        validate_positive_limit("real_leg_count", self.real_leg_count)?;
        let extra_index = self.real_leg_count;
        if self.rotations.shape()[0] <= extra_index {
            return Ok(None);
        }
        Ok(Some(self.rotations.index_axis(Axis(0), extra_index)))
    }

    /// Select the FEFF rotations consumed by `mmtr`, `mmtrjas`, and `mmtrjas0`.
    ///
    /// Unpolarized paths use FEFF `dri(:,:,:,nleg)`. Polarized paths use the
    /// pseudo-leg `dri(:,:,:,nleg+1)` for the first side and the real final-leg
    /// `dri(:,:,:,nleg)` for the second side, plus `eta(0)` and `eta(nleg+1)`.
    pub fn transition_rotations<'a>(
        &'a self,
        eta_values: ArrayView1<'a, Real>,
        polarized: bool,
    ) -> Result<TransitionRotationInput<'a>, GenfmtError> {
        validate_positive_limit("real_leg_count", self.real_leg_count)?;
        ensure_rotation_axis_len(
            "rotations",
            "leg",
            self.rotations.shape()[0],
            self.real_leg_count,
        )?;

        let last_leg_rotation = self.rotations.index_axis(Axis(0), self.real_leg_count - 1);
        if !polarized {
            return Ok(TransitionRotationInput::Unpolarized {
                combined_rotation: last_leg_rotation,
            });
        }

        let eta_last_index =
            self.real_leg_count
                .checked_add(1)
                .ok_or(GenfmtError::InvalidAngularLimit {
                    name: "real_leg_count",
                    value: self.real_leg_count,
                })?;
        ensure_rotation_axis_len("eta_values", "leg", eta_values.len(), eta_last_index + 1)?;
        let first_eta = finite_eta_value(eta_values, 0)?;
        let last_eta = finite_eta_value(eta_values, eta_last_index)?;
        let Some(first_rotation) = self.polarized_extra_rotation()? else {
            return Err(GenfmtError::TableAxisTooShort {
                table: "rotations",
                axis: "leg",
                length: self.rotations.shape()[0],
                required: self.real_leg_count + 1,
            });
        };

        Ok(TransitionRotationInput::Polarized {
            first_rotation,
            last_rotation: last_leg_rotation,
            first_eta,
            last_eta,
        })
    }
}

// The recurrence reads only the preceding angular order. Keep m contiguous
// in these private planes while writing the public tables in FEFF order.
struct RotationWork {
    side: usize,
    previous: Vec<Real>,
    current: Vec<Real>,
}

impl RotationWork {
    fn new(lmaxp1: usize) -> Self {
        // One-based indices through 2*l - 1, including the l=2 seed.
        let side = 2 * lmaxp1.max(2);
        Self {
            side,
            previous: vec![0.; side * side],
            current: vec![0.; side * side],
        }
    }

    fn fill(&mut self, input: InitialStateRotationInput, mut output: ArrayViewMut3<'_, Real>) {
        let offset = output.shape()[1] / 2;
        output[(0, offset, offset)] = 1.0;
        if input.lmaxp1 == 1 {
            return;
        }

        // Outside the preceding order's square the recurrence reads zeros.
        // Orders grow monotonically, so clearing once per leg suffices.
        let mut previous = &mut self.previous;
        let mut current = &mut self.current;
        let side = self.side;
        let at = |row: usize, column: usize| row * side + column;
        previous.fill(0.0);
        current.fill(0.0);
        let beta = input.beta_angle;
        let half_beta = beta / 2.0;
        let xc = half_beta.cos();
        let xs = half_beta.sin();
        let s = beta.sin();
        previous[at(1, 1)] = xc * xc;
        previous[at(1, 2)] = s / 2.0_f64.sqrt();
        previous[at(1, 3)] = xs * xs;
        previous[at(2, 1)] = -previous[at(1, 2)];
        previous[at(2, 2)] = beta.cos();
        previous[at(2, 3)] = previous[at(1, 2)];
        previous[at(3, 1)] = previous[at(1, 3)];
        previous[at(3, 2)] = -previous[at(2, 3)];
        previous[at(3, 3)] = previous[at(1, 1)];

        let ndm = input.lmaxp1 + input.mmaxp1 - 1;
        for l in 2..=input.lmaxp1 {
            if l > 2 {
                let last = 2 * l - 1;
                let ln = last.min(ndm);
                let lm = (last - 2).min(ndm);
                // FEFF's ltot=24 covers orders through 25. Higher orders
                // accepted by the standalone API use a temporary table.
                static COEFFICIENTS: [OnceLock<Vec<[Real; 3]>>; 26] =
                    [const { OnceLock::new() }; 26];
                let temporary = OnceLock::new();
                let factors = COEFFICIENTS.get(l).unwrap_or(&temporary).get_or_init(|| {
                    (0..last * (last - 2))
                        .map(|index| {
                            let row = index / (last - 2);
                            let column = index % (last - 2);
                            let a = (last - 1 - row) as isize;
                            let b = (last - 1 - column) as isize;
                            let r = row as isize;
                            let t = (b * (b - 1)) as Real;
                            [
                                ((a * (a - 1)) as Real / t).sqrt(),
                                ((a * r) as Real / t).sqrt(),
                                ((r * (r - 1)) as Real / t).sqrt(),
                            ]
                        })
                        .collect()
                });

                // At order L the first requested row and column are L - (M - 1).
                // Going backwards one order can lower the row by at most two.
                // Reflection exchanges the indices. Entries with either
                // index below 2*l - (L + M - 1) cannot affect the result.
                let first = (2 * l).saturating_sub(ndm).max(1);
                let len = lm + 1 - first;
                for n in first..=ln {
                    let start = at(n, first);
                    let dst = &mut current[start..start + len];
                    let high = &previous[start..start + len];
                    let middle = &previous[start - side..start - side + len];
                    let low_start = at(n.saturating_sub(2), first);
                    let low = &previous[low_start..low_start + len];
                    let k = (n - 1) * (last - 2) + first - 1;
                    let weights = &factors[k..k + len];
                    for i in 0..len {
                        let [f1, f2, f3] = weights[i];
                        let mut value = f1 * xc * xc * high[i];
                        if n > 1 {
                            value -= f2 * s * middle[i];
                        }
                        if n > 2 {
                            value += f3 * xs * xs * low[i];
                        }
                        dst[i] = value;
                    }
                    if n > last - 2 {
                        for m in first..=lm {
                            current[m * side + n] = alternating_sign(n - m) * current[n * side + m];
                        }
                    }
                }
                if ln > last - 2 {
                    current[at(last - 1, last - 1)] = current[at(2, 2)];
                }
                if ln == last {
                    current[at(last, last - 1)] = -current[at(1, 2)];
                    current[at(last - 1, last)] = -current[at(2, 1)];
                    current[at(last, last)] = current[at(1, 1)];
                }
                std::mem::swap(&mut previous, &mut current);
            }

            // The preceding plane is centered at l. The result is centered
            // at the common magnetic offset, including any pseudo-leg padding.
            let mx = (l - 1).min(input.mmaxp1 - 1);
            for i in 0..=2 * mx {
                for j in 0..=2 * mx {
                    output[(l - 1, offset - mx + i, offset - mx + j)] =
                        previous[at(l - mx + i, l - mx + j)];
                }
            }
        }
    }
}

fn finite_eta_value(eta_values: ArrayView1<'_, Real>, index: usize) -> Result<Real, GenfmtError> {
    let value = eta_values[index];
    if value.is_finite() {
        Ok(value)
    } else {
        Err(GenfmtError::NonFiniteVector {
            field: "eta_values",
            index,
            value,
        })
    }
}

fn ensure_rotation_axis_len(
    table: &'static str,
    axis: &'static str,
    length: usize,
    required: usize,
) -> Result<(), GenfmtError> {
    if length < required {
        Err(GenfmtError::TableAxisTooShort {
            table,
            axis,
            length,
            required,
        })
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padded_legs_match_centered_full_rotations_bit_for_bit() -> Result<(), GenfmtError> {
        let angles = Array1::from_vec(vec![0.71, -0.0, std::f64::consts::PI, -0.38]);
        for (lmaxp1, mmaxp1, extra) in [
            (1, 1, (2, 3)),
            (2, 1, (5, 4)),
            (5, 2, (2, 2)),
            (20, 3, (2, 2)),
            (25, 5, (1, 1)),
            (26, 1, (4, 4)),
        ] {
            let tables = genfmt_path_rotation_tables(GenfmtPathRotationTablesInput {
                beta_angles: angles.view(),
                leg_count: 3,
                lmaxp1,
                mmaxp1,
                polarized_extra: Some(extra),
            })?;
            let offset = mmaxp1.max(extra.1) - 1;
            assert_eq!(tables.rotation_magnetic_offset, offset);
            for (leg, matrix) in tables.rotations.axis_iter(Axis(0)).enumerate() {
                let (l_count, m_count) = if leg == 3 { extra } else { (lmaxp1, mmaxp1) };
                let full = initial_state_rotation(InitialStateRotationInput {
                    lmaxp1: l_count,
                    mmaxp1: l_count,
                    beta_angle: angles[leg],
                })?;
                for ((l, i, j), value) in matrix.indexed_iter() {
                    let radius = (m_count - 1).min(l);
                    let expected = if l < l_count
                        && i.abs_diff(offset) <= radius
                        && j.abs_diff(offset) <= radius
                    {
                        full.matrix[(l, l_count - 1 + i - offset, l_count - 1 + j - offset)]
                    } else {
                        0.0
                    };
                    assert_eq!(
                        value.to_bits(),
                        expected.to_bits(),
                        "leg={leg} l={l} i={i} j={j}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn repeated_angles_preserve_signed_zero_and_extra_leg_limits() -> Result<(), GenfmtError> {
        let beta = std::f64::consts::PI;
        let angles = Array1::from_vec(vec![beta, 0.0, -0.0, beta, beta]);
        let tables = genfmt_path_rotation_tables(GenfmtPathRotationTablesInput {
            beta_angles: angles.view(),
            leg_count: 4,
            lmaxp1: 8,
            mmaxp1: 3,
            polarized_extra: Some((3, 3)),
        })?;
        for (leg, matrix) in tables.rotations.axis_iter(Axis(0)).enumerate() {
            let lmaxp1 = if leg == 4 { 3 } else { 8 };
            let expected = initial_state_rotation(InitialStateRotationInput {
                beta_angle: angles[leg],
                lmaxp1,
                mmaxp1: 3,
            })?;
            for ((l, i, j), value) in matrix.indexed_iter() {
                let reference = if l < lmaxp1 {
                    expected.matrix[(l, i, j)]
                } else {
                    0.
                };
                assert_eq!(value.to_bits(), reference.to_bits());
            }
        }
        Ok(())
    }

    #[test]
    fn nonfinite_pseudo_leg_is_rejected_but_unused_angles_are_ignored() -> Result<(), GenfmtError> {
        let angles = Array1::from_vec(vec![0.0, 0.75, Real::NAN]);
        let input = GenfmtPathRotationTablesInput {
            beta_angles: angles.view(),
            leg_count: 2,
            lmaxp1: 4,
            mmaxp1: 2,
            polarized_extra: None,
        };
        assert_eq!(genfmt_path_rotation_tables(input)?.len(), 2);
        assert_eq!(
            genfmt_path_rotation_tables(GenfmtPathRotationTablesInput {
                polarized_extra: Some((2, 2)),
                ..input
            }),
            Err(GenfmtError::NonFiniteRotationAngle)
        );
        Ok(())
    }
}
