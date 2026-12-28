//! Common DMDW path damping for FMS atom pairs and FF2X scattering paths.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ndarray::{Array1, Array2};
use refeff_core::{
    DmdwLanczosPlan, Real, dmdw_debye_waller_factors_from_poles,
    dmdw_mass_weighted_dynamical_matrix, dmdw_path_motion, dmdw_project_seed_vector,
    dmdw_rigid_body_projection_modes,
};
use refeff_io::{DmdwInput, fs::WorkspacePath as _, read_dym};

fn read_optional_input(work_dir: &Path) -> Result<DmdwInput> {
    let path = work_dir.join("dmdw.inp");
    if !path.is_artifact() {
        return Ok(DmdwInput::Disabled);
    }
    let text = refeff_io::fs::read_to_string(&path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    DmdwInput::parse_str(&path, &text)
        .with_context(|| format!("failed to parse {}", path.display()))
}

/// Absolute sources remain absolute in a staged dmdw.inp. Keep relative
/// matrix files at the same path inside the calculation's private directory.
pub(super) fn scratch_matrix(work_dir: &Path) -> Result<Option<PathBuf>> {
    let DmdwInput::Enabled(calculation) = read_optional_input(work_dir)? else {
        return Ok(None);
    };
    let path = PathBuf::from(calculation.dym_file);
    if path.is_absolute() {
        return Ok(None);
    }
    ensure!(
        path.components()
            .all(|part| matches!(part, std::path::Component::Normal(_))),
        "DMDW scratch dependency must not escape the workspace: {}",
        path.display()
    );
    Ok(Some(path))
}

pub(super) struct DmdwPathInput {
    pub(super) matrix_path: PathBuf,
    pole_count: usize,
    temperature_count: usize,
    temperatures: [Real; 2],
}

impl DmdwPathInput {
    pub(super) fn read(work_dir: &Path, stage: &str) -> Result<Option<Self>> {
        let DmdwInput::Enabled(calculation) = read_optional_input(work_dir)? else {
            return Ok(None);
        };
        ensure!(
            calculation.order > 0,
            "{stage} idwopt=5 requires a positive DMDW Lanczos order, got {}",
            calculation.order
        );
        ensure!(
            calculation.temperature_flag > 0,
            "{stage} idwopt=5 requires a positive DMDW temperature count, got {}",
            calculation.temperature_flag
        );
        let temperature = calculation.temperature;
        ensure!(
            temperature.is_finite(),
            "{stage} idwopt=5 requires a finite DMDW temperature"
        );
        let mut temperatures = [temperature; 2];
        if calculation.temperature_flag > 1 {
            let upper = calculation.temperature_max.with_context(|| {
                format!(
                    "{stage} idwopt=5 DMDW multi-temperature input requires an upper temperature"
                )
            })?;
            ensure!(
                upper.is_finite(),
                "{stage} idwopt=5 requires a finite DMDW upper temperature"
            );
            temperatures[1] = upper;
            if upper < temperature {
                temperatures.swap(0, 1);
            }
        }
        ensure!(
            !calculation.dym_file.trim().is_empty(),
            "{stage} idwopt=5 requires a DMDW dynamical-matrix filename"
        );
        Ok(Some(Self {
            matrix_path: work_dir.join(&calculation.dym_file),
            pole_count: usize::try_from(calculation.order).context("invalid DMDW Lanczos order")?,
            temperature_count: usize::try_from(calculation.temperature_flag)
                .context("invalid DMDW temperature count")?,
            temperatures,
        }))
    }

    pub(super) fn prepare(self) -> Result<DmdwPathPlan> {
        let dym = read_dym(&self.matrix_path)
            .with_context(|| format!("failed to read {}", self.matrix_path.display()))?;
        let positions = dym.coordinates.cartesian_positions();
        let matrix = dmdw_mass_weighted_dynamical_matrix(
            dym.force_constants.view(),
            dym.atomic_masses.view(),
        )
        .context("failed to build DMDW mass-weighted dynamical matrix")?;
        let rigid = dmdw_rigid_body_projection_modes(positions.view(), dym.atomic_masses.view())
            .context("failed to build DMDW rigid-body modes")?;
        let [start, end] = self.temperatures;
        Ok(DmdwPathPlan {
            positions,
            masses: dym.atomic_masses,
            lanczos: DmdwLanczosPlan::new(matrix.matrix, self.pole_count)?,
            rigid_body_modes: rigid.projection_modes,
            temperatures: if self.temperature_count == 1 {
                Array1::from_vec(vec![start])
            } else {
                Array1::linspace(start, end, self.temperature_count)
            },
        })
    }
}

pub(super) struct DmdwPathPlan {
    positions: Array2<Real>,
    masses: Array1<Real>,
    lanczos: DmdwLanczosPlan,
    rigid_body_modes: Array2<Real>,
    temperatures: Array1<Real>,
}

impl DmdwPathPlan {
    pub(super) fn atom_index(&self, position_bohr: [Real; 3]) -> Result<usize> {
        let mut matched = None;
        for (index, row) in self.positions.outer_iter().enumerate() {
            let distance = ((row[0] - position_bohr[0]).powi(2)
                + (row[1] - position_bohr[1]).powi(2)
                + (row[2] - position_bohr[2]).powi(2))
            .sqrt();
            if distance < 0.01 {
                if matched.is_some() {
                    bail!("DMDW atom match is ambiguous for position {position_bohr:?} in Bohr");
                }
                matched = Some(index);
            }
        }
        matched.with_context(|| format!(
            "DMDW could not match atom position {position_bohr:?} in Bohr to the dynamical matrix"
        ))
    }

    pub(super) fn sigma2(&self, path_atoms: &[usize]) -> Result<Real> {
        let motion = dmdw_path_motion(self.positions.view(), self.masses.view(), path_atoms)
            .context("failed to build DMDW path motion")?;
        let seed =
            dmdw_project_seed_vector(motion.initial_vector.view(), self.rigid_body_modes.view())
                .context("failed to project DMDW path seed")?;
        let (_, spectrum) = self
            .lanczos
            .solve(seed.view())
            .context("failed to compute DMDW Lanczos pole spectrum")?;
        let sigma2 = dmdw_debye_waller_factors_from_poles(
            self.temperatures.view(),
            motion.reduced_mass,
            spectrum.angular_frequencies.view(),
            spectrum.weights.view(),
        )
        .context("failed to compute DMDW Debye-Waller factor")?;
        sigma2
            .get(0)
            .copied()
            .context("DMDW Debye-Waller calculation produced no sigma2 values")
    }
}
