//! Evaluate ordinary EXAFS paths against one set of electronic inputs.
//! Usage: ordinary_paths DIRECTORY [main|full] [REPETITIONS]
use anyhow::{Context, Result, bail};
use ndarray::ArrayView1;
use refeff_core::{
    GenfmtOrdinaryPathEnergyGridFromDriverSetupInput,
    GenfmtOrdinaryPathEvaluationFromDriverSetupInput,
    genfmt_ordinary_path_evaluation_from_driver_setup,
    genfmt_ordinary_path_evaluation_prefix_from_driver_setup,
};
use refeff_io::{
    GenfmtInput, GenfmtOrdinaryPathPlan, GlobalInput,
    genfmt_core_legendre_normalization_from_feff_dims, genfmt_driver_setup_from_handoffs,
    genfmt_edge_start_index_from_phase, genfmt_ordinary_spin_radial_factors_from_phase,
    read_paths_dat, read_phase_bin,
};
use std::{fs, hint::black_box, num::NonZeroUsize, path::PathBuf, time::Instant};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(
        args.next()
            .context("expected a directory with GENFMT inputs")?,
    );
    let prefix = match args.next().as_deref() {
        None | Some("main") => true,
        Some("full") => false,
        _ => bail!("expected main or full"),
    };
    let repeats = args
        .next()
        .map(|n| n.parse::<NonZeroUsize>())
        .transpose()?
        .map_or(1, NonZeroUsize::get);
    if args.next().is_some() {
        bail!("expected DIRECTORY [main|full] [REPETITIONS]");
    }

    let control = dir.join("genfmt.inp");
    let genfmt = GenfmtInput::parse_str(&control, &fs::read_to_string(&control)?)?;
    let global = dir.join("global.inp");
    let global = GlobalInput::parse_str(&global, &fs::read_to_string(&global)?)?;
    let phase = read_phase_bin(dir.join("phase.bin"))?;
    let paths =
        read_paths_dat(dir.join("paths.dat"))?.to_genfmt_paths(phase.potential_count() - 1)?;
    let tables = phase.to_genfmt_data()?;
    let driver = genfmt_driver_setup_from_handoffs("refeff-rust", &genfmt, &global, &phase)?;
    let plan = GenfmtOrdinaryPathPlan::new(&genfmt, &global, &phase)?;
    let radial = genfmt_ordinary_spin_radial_factors_from_phase(&phase)?;
    let edge_start_index = genfmt_edge_start_index_from_phase(&phase)?;
    let xnlm = genfmt_core_legendre_normalization_from_feff_dims()?;
    let momenta = ArrayView1::from(&plan.transition_b_matrix().orbital_momenta[..]);
    let rows = if prefix {
        phase.main_energy_count
    } else {
        phase.energy_count
    };

    let start = Instant::now();
    let mut retained = 0;
    for _ in 0..repeats {
        let mut normalization = -1.0;
        for path in &paths {
            // A caller changing geometry can replace the positions here.
            let positions = path.positions_bohr.view();
            let setup = plan.path_setup(positions)?;
            let transitions = plan.transition_matrices(&setup)?;
            let input = GenfmtOrdinaryPathEvaluationFromDriverSetupInput {
                energy_grid: GenfmtOrdinaryPathEnergyGridFromDriverSetupInput {
                    driver_setup: &driver,
                    path_setup: &setup,
                    path_potential_indices: path.potential_indices.view(),
                    angular_limits: tables.angular_limits.view(),
                    spin_phase_shifts: tables.spin_phase_shifts.view(),
                    signed_angular_offset: tables.signed_angular_offset,
                    momentum_zero_epsilon: 1e-16,
                    xnlm: xnlm.view(),
                    transition_angular_momenta: momenta,
                    spin_radial_factors: radial.view(),
                    transition_matrices: transitions.matrices.view(),
                    transition_magnetic_offset: transitions.matrices.shape()[1] / 2,
                },
                path_index: path.index,
                print_level: genfmt.control.ipr5,
                curved_wave_criterion_percent: genfmt.control.critcw,
                edge_start_index,
                active_energy_count: phase.main_energy_count,
                degeneracy: path.degeneracy,
                current_normalization: normalization,
                positions,
                phase_epsilon: 1e-16,
            };
            let result = if prefix {
                genfmt_ordinary_path_evaluation_prefix_from_driver_setup(input, rows)?
            } else {
                genfmt_ordinary_path_evaluation_from_driver_setup(input)?
            };
            // Discarded paths also participate in FEFF's importance normalization.
            let decision = &result.finalization.output_decision;
            normalization = decision.importance.normalization;
            retained += usize::from(decision.retained_output.is_some());
            black_box(result);
        }
    }
    println!(
        "{} evaluations, {rows} energies, {retained} retained, {:.6} s",
        paths.len() * repeats,
        start.elapsed().as_secs_f64()
    );
    Ok(())
}
