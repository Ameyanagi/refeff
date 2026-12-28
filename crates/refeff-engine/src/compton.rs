use refeff_io::fs::WorkspacePath as _;
use std::path::Path;

use anyhow::{Context, Result, bail};
use ndarray::Array1;
use refeff_core::{
    ComptonGrid as CoreComptonGrid, ComptonGridInput as CoreComptonGridInput, ComptonRhoZzpInput,
    ComptonWindow as CoreComptonWindow, FEFF_HARTREE_EV, compton_build_grid,
    compton_jzzp_from_rhorrp, compton_profiles, compton_rhozzp_slice_from_rhorrp,
};
use refeff_io::{
    ComptonDatData, ComptonInput, JzzpDatData, ModuleLogData, RhozzpDatData, jzzp_dat_string,
    read_jzzp_dat, read_module_log_dat, read_rhozzp_dat, rhozzp_dat_string, write_compton_dat,
    write_jzzp_dat, write_module_log_dat, write_rhozzp_dat,
};

use crate::{rhorrp, work_dir_for_input};

const CACHE_GRID_TOLERANCE: f64 = 1.0e-6;
const RHOZZP_SAMPLE_COUNT: usize = 1000;
const RHOZZP_BASE_Z_BOHR: f64 = 0.01;

/// Run the supported FEFF COMPTON profile stage beside the requested input.
pub(crate) fn run_for_input(input: &Path) -> Result<usize> {
    run_in_dir(work_dir_for_input(input))
}

/// Keep the validated handoffs shared between discovery, the diagnostic
/// slice and the profile. Building a source solves the radial equations.
pub(crate) struct ComptonRun {
    input: ComptonInput,
    source: Option<rhorrp::TableDensitySource>,
}

impl ComptonRun {
    fn read(work_dir: &Path) -> Result<Self> {
        let input = read_input(work_dir)?;
        let source = if input.run && (input.switches.jpq || input.switches.rhozzp) {
            rhorrp::density_callback_source(work_dir)?
        } else {
            None
        };
        Ok(Self { input, source })
    }

    pub(crate) fn supported(work_dir: &Path) -> Option<Self> {
        if !work_dir.join("compton.inp").is_artifact() {
            return None;
        }
        // An explicit invocation via run_in_dir reports malformed inputs.
        let run = Self::read(work_dir).ok()?;
        let input = &run.input;
        if !input.run || !(input.switches.jpq || input.switches.rhozzp) {
            return None;
        }
        if run.source.is_none() {
            if input.switches.jpq
                && (input.switches.force_recalc_jzzp || !has_compatible_jzzp_cache(work_dir, input))
            {
                return None;
            }
            if input.switches.rhozzp && !has_parseable_rhozzp_cache(work_dir) {
                return None;
            }
        }
        Some(run)
    }
}

fn has_compatible_jzzp_cache(work_dir: &Path, input: &ComptonInput) -> bool {
    let path = work_dir.join("jzzp.dat");
    if !path.is_artifact() {
        return false;
    }
    match read_jzzp_dat(&path) {
        Ok(cache) => validate_cache_matches_input(input, &cache).is_ok(),
        Err(_) => false,
    }
}

fn has_parseable_rhozzp_cache(work_dir: &Path) -> bool {
    let path = work_dir.join("rhozzp.dat");
    path.is_artifact() && read_rhozzp_dat(&path).is_ok()
}

/// Run the FEFF COMPTON output path from caches or RHORRP handoff files.
///
/// Profile output is generated from an existing `jzzp.dat` cache. The `jzzp.dat`
/// cache and requested `rhozzp.dat` diagnostics are validated and re-rendered
/// from cached text outputs when present, along with `logcompton.dat`. Missing,
/// malformed, forced, or readable-but-stale COMPTON caches are generated from
/// the ported RHORRP density callback when the required handoff files are
/// present.
pub(crate) fn run_in_dir(work_dir: &Path) -> Result<usize> {
    ComptonRun::read(work_dir)?.execute(work_dir)
}

impl ComptonRun {
    pub(crate) fn execute(self, work_dir: &Path) -> Result<usize> {
        let Self { input, source } = self;
        if !input.run {
            return Ok(0);
        }
        let source = source.as_ref();
        let mut jzzp_log_mode = JzzpLogMode::None;
        let rhozzp_rows = if input.switches.rhozzp {
            let rhozzp = match source {
                None => read_cached_rhozzp(work_dir)?,
                Some(source) if !work_dir.join("rhozzp.dat").is_artifact() => {
                    generate_rhozzp(&input, source)?
                }
                Some(source) => {
                    let (data, _) = refresh_output(
                        "rhozzp.dat",
                        read_cached_rhozzp(work_dir),
                        generate_rhozzp(&input, source),
                        rhozzp_dat_string,
                    )?;
                    data
                }
            };
            let point_count = rhozzp.point_count();
            write_cached_rhozzp(work_dir, &rhozzp)?;
            point_count
        } else {
            0
        };

        let row_count = if input.switches.jpq {
            let (cache, generated) = read_or_generate_jzzp(work_dir, &input, source)?;
            jzzp_log_mode = if generated {
                JzzpLogMode::Saved
            } else {
                JzzpLogMode::Reused
            };
            let profile = calculate_profile(&input, &cache)?;
            write_cached_jzzp(work_dir, &cache)?;
            let point_count = profile.point_count();
            let output_path = work_dir.join("compton.dat");
            write_compton_dat(&output_path, &profile)
                .with_context(|| format!("failed to write {}", output_path.display()))?;
            point_count + rhozzp_rows
        } else {
            rhozzp_rows
        };

        write_or_generate_module_log(&work_dir.join("logcompton.dat"), &input, jzzp_log_mode)?;
        Ok(row_count)
    }
}

fn read_input(work_dir: &Path) -> Result<ComptonInput> {
    let input_path = work_dir.join("compton.inp");
    let input_text = refeff_io::fs::read_to_string(&input_path)
        .with_context(|| format!("failed to read {}", input_path.display()))?;
    ComptonInput::parse_str(&input_path, &input_text)
        .with_context(|| format!("failed to parse {}", input_path.display()))
}

fn calculate_profile(input: &ComptonInput, cache: &JzzpDatData) -> Result<ComptonDatData> {
    validate_cache_matches_input(input, cache)?;
    let grid = native_compton_grid(CoreComptonGridInput {
        ns: cache.ns,
        nphi: cache.nphi,
        nz: cache.nz,
        nzp: cache.nzp,
        smax: cache.smax,
        phimax: cache.phimax,
        zmax: cache.zmax,
        zpmax: cache.zpmax,
        norman_radius: 0.0,
        qhat: input.qhat,
    })
    .context("failed to build COMPTON integration grid from jzzp.dat")?;
    let window = profile_window(input.window.window_type);
    let momentum = compton_momentum_grid(input)?;
    let profile = compton_profiles(
        &grid,
        cache.values.view(),
        momentum.view(),
        window,
        input.window.cutoff,
    )
    .context("failed to evaluate COMPTON profile")?;

    Ok(ComptonDatData {
        header_lines: compton_dat_header(input, cache),
        ns: Some(cache.ns),
        nphi: Some(cache.nphi),
        nz: Some(cache.nz),
        nzp: Some(cache.nzp),
        zpmax: Some(cache.zpmax),
        temperature_ev: Some(input.temperature),
        momentum,
        profile,
    })
}

// Compare the actual FEFF representations. Keep a valid cache if optional
// regeneration fails, but require a successful repair for an invalid cache.
fn refresh_output<T>(
    name: &str,
    cached: Result<T>,
    generated: Result<T>,
    render: fn(&T) -> refeff_io::Result<String>,
) -> Result<(T, bool)> {
    match cached {
        Err(error) => {
            let data = generated.with_context(|| format!(
                "failed to recover malformed {name} from RHORRP source handoff after cache read failed: {error:#}"
            ))?;
            Ok((data, true))
        }
        Ok(cache) => match generated {
            Ok(data) if render(&cache)? != render(&data)? => Ok((data, true)),
            _ => Ok((cache, false)),
        },
    }
}

fn read_or_generate_jzzp(
    work_dir: &Path,
    input: &ComptonInput,
    source: Option<&rhorrp::TableDensitySource>,
) -> Result<(JzzpDatData, bool)> {
    if input.switches.force_recalc_jzzp || !work_dir.join("jzzp.dat").is_artifact() {
        if let Some(source) = source {
            return Ok((generate_jzzp(input, source)?, true));
        }
        if input.switches.force_recalc_jzzp {
            bail!(
                "COMPTON forced jzzp.dat recalculation requires RHORRP density callback handoff files"
            );
        }
    }
    let cache = read_cached_jzzp(work_dir).and_then(|cache| {
        validate_cache_matches_input(input, &cache)?;
        Ok(cache)
    });
    match source {
        None => Ok((cache?, false)),
        Some(source) => refresh_output(
            "jzzp.dat",
            cache,
            generate_jzzp(input, source),
            jzzp_dat_string,
        ),
    }
}

fn generate_jzzp(input: &ComptonInput, source: &rhorrp::TableDensitySource) -> Result<JzzpDatData> {
    let grid = build_compton_grid(input, source.central_norman_radius_bohr())?;
    let values = compton_jzzp_from_rhorrp(
        &grid,
        source.compton_density_input(chemical_potential_override_hartree(input)?)?,
    )
    .context("failed to generate COMPTON jzzp.dat from RHORRP density callback")?;

    Ok(JzzpDatData {
        ns: grid.ns(),
        nphi: grid.nphi(),
        nz: grid.nz(),
        nzp: grid.nzp(),
        smax: native_compton_extent(input.limits.smax, source.central_norman_radius_bohr()),
        phimax: f64::from(input.limits.phimax as f32),
        zmax: native_compton_extent(input.limits.zmax, source.central_norman_radius_bohr()),
        zpmax: f64::from(input.limits.zpmax as f32),
        values,
    })
}

fn generate_rhozzp(
    input: &ComptonInput,
    source: &rhorrp::TableDensitySource,
) -> Result<RhozzpDatData> {
    let grid = build_compton_grid(input, source.central_norman_radius_bohr())?;
    let slice = compton_rhozzp_slice_from_rhorrp(
        &grid,
        ComptonRhoZzpInput {
            sample_count: RHOZZP_SAMPLE_COUNT,
            base_z: RHOZZP_BASE_Z_BOHR,
        },
        source.compton_density_input(chemical_potential_override_hartree(input)?)?,
    )
    .context("failed to generate COMPTON rhozzp.dat from RHORRP density callback")?;

    Ok(RhozzpDatData {
        header_lines: Vec::new(),
        z_prime: slice.z_prime,
        density: slice.rho,
    })
}

fn build_compton_grid(input: &ComptonInput, norman_radius: f64) -> Result<CoreComptonGrid> {
    native_compton_grid(CoreComptonGridInput {
        ns: positive_i32_to_usize("ns", input.grid.ns)?,
        nphi: positive_i32_to_usize("nphi", input.grid.nphi)?,
        nz: positive_i32_to_usize("nz", input.grid.nz)?,
        nzp: positive_i32_to_usize("nzp", input.grid.nzp)?,
        smax: input.limits.smax,
        phimax: input.limits.phimax,
        zmax: input.limits.zmax,
        zpmax: input.limits.zpmax,
        norman_radius,
        qhat: input.qhat,
    })
    .context("failed to build COMPTON integration grid from compton.inp")
}

fn native_compton_grid(input: CoreComptonGridInput) -> Result<CoreComptonGrid> {
    let mut grid = compton_build_grid(input)?;
    // m_compton evaluates these REAL expressions before assigning the axes
    // to REAL*8 arrays. The pinned native build contracts the symmetric-axis
    // multiply/add; linked compton_build_grid oracles cover interior points.
    for (axis, extent, symmetric) in [
        (
            &mut grid.s,
            if input.smax == 0.0 {
                input.norman_radius
            } else {
                input.smax
            },
            false,
        ),
        (&mut grid.phi, input.phimax, false),
        (
            &mut grid.z,
            if input.zmax == 0.0 {
                input.norman_radius
            } else {
                input.zmax
            },
            true,
        ),
        (&mut grid.zp, input.zpmax, true),
    ] {
        let extent = extent as f32;
        let start = if symmetric { -extent } else { 0.0 };
        let width = if symmetric { 2.0 * extent } else { extent };
        let step = width / (axis.len() - 1) as f32;
        if !step.is_finite() {
            bail!("COMPTON grid extent is outside the native single-precision range");
        }
        for (index, value) in axis.iter_mut().enumerate() {
            *value = f64::from(step.mul_add(index as f32, start));
            if !value.is_finite() {
                bail!("COMPTON grid point is outside the native single-precision range");
            }
        }
    }
    Ok(grid)
}

fn chemical_potential_override_hartree(input: &ComptonInput) -> Result<Option<f64>> {
    if !input.chemical_potential.enabled {
        return Ok(None);
    }
    if !input.chemical_potential.value.is_finite() {
        bail!(
            "COMPTON chemical potential must be finite, got {}",
            input.chemical_potential.value
        );
    }
    Ok(Some(input.chemical_potential.value / FEFF_HARTREE_EV))
}

fn native_compton_extent(requested: f64, norman_radius: f64) -> f64 {
    f64::from(if requested == 0.0 {
        norman_radius
    } else {
        requested
    } as f32)
}

fn read_cached_jzzp(work_dir: &Path) -> Result<JzzpDatData> {
    let path = work_dir.join("jzzp.dat");
    read_jzzp_dat(&path).with_context(|| format!("failed to read {}", path.display()))
}

fn write_cached_jzzp(work_dir: &Path, data: &JzzpDatData) -> Result<()> {
    let path = work_dir.join("jzzp.dat");
    write_jzzp_dat(&path, data).with_context(|| format!("failed to write {}", path.display()))
}

fn read_cached_rhozzp(work_dir: &Path) -> Result<RhozzpDatData> {
    let path = work_dir.join("rhozzp.dat");
    read_rhozzp_dat(&path).with_context(|| format!("failed to read {}", path.display()))
}

fn write_cached_rhozzp(work_dir: &Path, data: &RhozzpDatData) -> Result<()> {
    let path = work_dir.join("rhozzp.dat");
    write_rhozzp_dat(&path, data).with_context(|| format!("failed to write {}", path.display()))
}

fn write_or_generate_module_log(
    path: &Path,
    input: &ComptonInput,
    jzzp_log_mode: JzzpLogMode,
) -> Result<()> {
    if path.is_artifact() {
        return write_optional_module_log(path);
    }
    write_module_log(path, &generated_compton_module_log(input, jzzp_log_mode))
}

fn write_optional_module_log(path: &Path) -> Result<()> {
    let data =
        read_module_log_dat(path).with_context(|| format!("failed to read {}", path.display()))?;
    write_module_log(path, &data)
}

fn write_module_log(path: &Path, data: &ModuleLogData) -> Result<()> {
    write_module_log_dat(path, data).with_context(|| format!("failed to write {}", path.display()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JzzpLogMode {
    None,
    Reused,
    Saved,
}

fn generated_compton_module_log(input: &ComptonInput, jzzp_log_mode: JzzpLogMode) -> ModuleLogData {
    let mut lines = vec![
        "Calculating Compton scattering ...".to_string(),
        "FEFF-serial using 1 thread.".to_string(),
    ];

    if input.switches.rhozzp {
        lines.push("Calculating rho(z,z')".to_string());
    }

    if input.switches.jpq {
        lines.push("Calculating Compton profile".to_string());
        match jzzp_log_mode {
            JzzpLogMode::None => {}
            JzzpLogMode::Reused => {
                lines.push("Reusing previously calculated j(z,z')".to_string());
            }
            JzzpLogMode::Saved => {
                lines.push("Saving j(z,z')".to_string());
            }
        }
        lines.push("Calculate j(pq)".to_string());
    }

    lines.push("Done with module: Compton scattering.".to_string());
    let line_terminators = vec!["\n".to_string(); lines.len()];
    ModuleLogData {
        lines,
        line_terminators,
    }
}

fn validate_cache_matches_input(input: &ComptonInput, cache: &JzzpDatData) -> Result<()> {
    let ns = positive_i32_to_usize("ns", input.grid.ns)?;
    let nphi = positive_i32_to_usize("nphi", input.grid.nphi)?;
    let nz = positive_i32_to_usize("nz", input.grid.nz)?;
    let nzp = positive_i32_to_usize("nzp", input.grid.nzp)?;
    if (ns, nphi, nz, nzp) != (cache.ns, cache.nphi, cache.nz, cache.nzp) {
        bail!(
            "COMPTON jzzp.dat grid ({}, {}, {}, {}) does not match compton.inp grid ({ns}, {nphi}, {nz}, {nzp})",
            cache.ns,
            cache.nphi,
            cache.nz,
            cache.nzp
        );
    }
    validate_cache_limit_matches_input("smax", input.limits.smax, cache.smax)?;
    validate_cache_limit_matches_input("phimax", input.limits.phimax, cache.phimax)?;
    validate_cache_limit_matches_input("zmax", input.limits.zmax, cache.zmax)?;
    validate_cache_limit_matches_input("zpmax", input.limits.zpmax, cache.zpmax)?;
    Ok(())
}

fn validate_cache_limit_matches_input(name: &'static str, input: f64, cache: f64) -> Result<()> {
    let input = f64::from(input as f32);
    if input == 0.0 {
        return Ok(());
    }
    if (input - cache).abs() >= CACHE_GRID_TOLERANCE {
        return Err(anyhow::anyhow!(
            "COMPTON cached jzzp.dat {name} ({cache}) differs from compton.inp {name} ({input}); recalculation requires RHORRP density callback handoff files"
        ));
    }
    Ok(())
}

fn positive_i32_to_usize(name: &'static str, value: i32) -> Result<usize> {
    if value <= 0 {
        bail!("COMPTON {name} must be positive, got {value}");
    }
    usize::try_from(value).with_context(|| format!("COMPTON {name} is out of range: {value}"))
}

fn compton_momentum_grid(input: &ComptonInput) -> Result<Array1<f64>> {
    if !input.momentum.pqmax.is_finite() || input.momentum.pqmax < 0.0 {
        bail!(
            "COMPTON pqmax must be finite and nonnegative, got {}",
            input.momentum.pqmax
        );
    }
    let npq = positive_i32_to_usize("npq", input.momentum.npq)?;
    if npq < 2 {
        bail!("COMPTON npq must be at least 2, got {npq}");
    }
    // COMPTON stores pqmax as REAL and evaluates both operations before
    // assigning to double precision pq. This grid also enters the Fourier
    // phase, so rounding only the printed momentum leaves the profile wrong.
    let scale = input.momentum.pqmax as f32 / (npq - 1) as f32;
    if !scale.is_finite() {
        bail!("COMPTON pqmax is outside the native single-precision range");
    }
    Ok(Array1::from_iter(
        (0..npq).map(|index| f64::from(index as f32 * scale)),
    ))
}

fn profile_window(window_type: i32) -> CoreComptonWindow {
    match window_type {
        0 => CoreComptonWindow::Rectangular,
        1 => CoreComptonWindow::CosineSquared,
        _ => CoreComptonWindow::Unwindowed,
    }
}

fn compton_dat_header(input: &ComptonInput, cache: &JzzpDatData) -> Vec<String> {
    vec![
        " # Compton profile, J(pq)".to_string(),
        format!(" # ns:          {:4}", cache.ns),
        format!(" # nphi:        {:4}", cache.nphi),
        format!(" # nz:          {:4}", cache.nz),
        format!(" # nzp:         {:4}", cache.nzp),
        format!(" # zpmax:   {:17.13}", cache.zpmax),
        format!(" # temperature (eV): {:14.7E}", input.temperature),
        " #----------------------------".to_string(),
        " # pq               J".to_string(),
    ]
}

#[cfg(test)]
mod tests;
