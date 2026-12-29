use super::*;
use crate::fms::{
    FmsAtom, FmsRealSpaceEnergyPoint, FmsRealSpacePlanInput, fms_real_space_energy_with_plan,
    fms_real_space_plan, fms_yprep_geometry,
};
use crate::{legendre_normalization_table, spin_orbit_coupling_tables};

#[test]
fn grouped_projection_accumulates_inversion_in_column_order() {
    let height = 5;
    let storage = (0..16 * height)
        .map(|i| C::new((i as f32 + 0.5).sin(), (i as f32 * 1.5).cos()))
        .collect::<Vec<_>>();
    let seeds = [0, 2, 4];
    let phases = [ONE, -ONE, -ONE, ONE, I, -I, I, -I];
    let images: [(usize, C); 16] = std::array::from_fn(|i| {
        let phase = if i < 8 { phases[i] } else { -phases[i - 8] };
        (15 - i, phase)
    });
    let mut values = [C::default(); 3];
    SymmetryPlan::project_images::<4>(
        &storage,
        height,
        images[..4].try_into().unwrap(),
        &mut values,
        &seeds,
        true,
    );
    let check = |values: &[C], count| {
        for (&actual, row) in values.iter().zip(seeds) {
            let expected = images[..count]
                .iter()
                .fold(C::default(), |sum, &(col, phase)| {
                    sum + storage[col * height + row] * phase
                });
            assert_eq!(actual, expected);
        }
    };
    check(&values, 4);
    for (i, group) in images.as_chunks::<8>().0.iter().enumerate() {
        SymmetryPlan::project_images(&storage, height, group, &mut values, &seeds, i == 0);
        check(&values, 8 * (i + 1));
    }
}

#[test]
fn panel_sweep_checks_non_seed_rows_and_retries_in_full() -> Result<(), Box<dyn std::error::Error>>
{
    let mut atoms = vec![FmsAtom {
        position: [0.; 3],
        potential: 0,
    }];
    for x in -2..=2 {
        for y in -2..=2 {
            for z in -2..=2 {
                if (x + y + z) % 2 == 0 && (1..=8).contains(&(x * x + y * y + z * z)) {
                    atoms.push(FmsAtom {
                        position: [x as f32, y as f32, z as f32],
                        potential: 1,
                    });
                }
            }
        }
    }
    let last_core = atoms.len() - 1;
    let spin_orbit = spin_orbit_coupling_tables(2)?;
    let xnlm = legendre_normalization_table(2)?;
    let phases = Array3::from_elem((1, 5, 2), C::new(0.01, 0.001));
    let point = FmsRealSpaceEnergyPoint {
        wave_numbers: &[C::new(2., 0.15)],
        phase_shifts: phases.view(),
    };
    #[cfg(not(target_arch = "wasm32"))]
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    // A single inversion pair is too sparse to complete. Both its
    // actual columns and rows must be included by the border solve.
    let mut border = atoms.clone();
    for position in [[1., 2., 3.], [-1., -2., -3.]] {
        border.push(FmsAtom {
            position,
            potential: 1,
        });
    }
    // Leave four sites out of a twelve-site tetrahedral shell.
    // Some pairs have no common real image until the x/z swap.
    let mut clipped = atoms.clone();
    for axis in 0..3 {
        for x in [-1., 1.] {
            for y in [-1., 1.] {
                let mut position = [x, y, x * y];
                position[axis] *= 3.;
                if position[0] != 3. && position[1] != 3. {
                    clipped.push(FmsAtom {
                        position,
                        potential: 1,
                    });
                }
            }
        }
    }
    for (atoms, exterior, missing) in [(atoms, 0, 0), (border, 18, 0), (clipped, 0, 36)] {
        for perturb in [false, true] {
            let count = atoms.len();
            let damping = Array2::zeros((count, count));
            let mut geometry = fms_yprep_geometry(2, 2, &atoms)?;
            if perturb {
                // Change only the last core atom's incident s wave. This atom
                // has no seed row, so only the unreduced check can see it.
                geometry.rotations[(2, 2, 0, 0, 0, last_core)].re += 0.25;
            }
            let plan = fms_real_space_plan(FmsRealSpacePlanInput {
                lfms: 0,
                minv: 0,
                spin_channels: 1,
                spin_selector: 0,
                atoms: &atoms,
                max_potential: 1,
                global_lmax: 2,
                raw_potential_lmax: &[2, 2],
                state_capacity: None,
                spin_orbit: &spin_orbit,
                direct_cutoff: 10.,
                mean_square_displacements: damping.view(),
                xnlm: xnlm.view(),
                rotations: geometry.rotations.view(),
                calculated_l: &[true; 3],
                convergence_tolerance: 0.,
                zero_tolerance: 0.,
                full_scattering_matrix_requested: false,
                retain_setup: false,
                retain_pair_tables: false,
                retain_free_propagator: false,
                retain_t_matrix: true,
                retain_system_matrix: false,
            })?;
            let symmetry = SymmetryPlan::new(&plan).unwrap();
            assert_eq!(symmetry.exterior_count, exterior);
            assert_eq!(symmetry.auxiliary.len(), missing);
            if missing > 0 && !perturb {
                assert!(
                    symmetry
                        .auxiliary
                        .iter()
                        .any(|column| column.windows(2).any(|p| p[0].row == p[1].row))
                );
                let mut damped = plan.clone();
                damped.mean_square_displacements[(0, 1)] = 0.001;
                assert!(SymmetryPlan::new(&damped).is_none_or(|s| s.auxiliary.is_empty()));
            }
            assert!(symmetry.blocks.iter().any(|b| b.spaces.len() >= 2));
            let rows = symmetry.seed_rows(9).unwrap();
            assert!(!rows.atoms.contains(&last_core));
            if exterior > 0 {
                assert!(rows.atoms.ends_with(&[count - 2, count - 1]));
            }
            let geometry =
                super::super::pairs::plan_geometry(&plan, point.wave_numbers[0], &plan.repeated)?;
            let n = 9 * count;
            let lane = rows.workspace(n)
                + geometry.packed_workspace().unwrap()
                + symmetry.workspace()
                + 16 * n;
            assert!(lane < n * n);
            let mut dense_input = None;
            if !perturb {
                let blocks = geometry.evaluate_blocks(point.wave_numbers[0])?.unwrap();
                let mut full = Array2::zeros((n, n).f());
                blocks.expand(n, 0, &[], full.as_slice_memory_order_mut().unwrap());
                let mut column = vec![C::default(); n];
                for &state in &symmetry.defects[..exterior] {
                    blocks.copy_column(state, &mut column);
                    assert_eq!(column, full.column(state).as_slice().unwrap());
                }
                dense_input = Some(full);
            }
            let solver = crate::fms::FmsSolver::default();
            let solve = || {
                solver
                    .spectrum_batched(&plan, &[point; 3], Some(2 * lane * size_of::<C>()))
                    .collect::<Result<Vec<_>, _>>()
            };
            #[cfg(not(target_arch = "wasm32"))]
            let results = pool.install(solve)?;
            #[cfg(target_arch = "wasm32")]
            let results = solve()?;
            assert_eq!(
                solver.symmetry_counts(),
                if perturb { (0, 3) } else { (3, 0) }
            );
            let reference = fms_real_space_energy_with_plan(&plan, point)?;
            #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
            if let Ok(gpu) = crate::fms::FmsSolver::new(crate::fms::FmsBackend::Gpu) {
                let budget = 2 * 8 * n * n * size_of::<C>();
                let checked = gpu
                    .spectrum_batched(&plan, &[point; 3], Some(budget))
                    .collect::<Result<Vec<_>, _>>()?;
                assert_eq!(gpu.symmetry_counts(), solver.symmetry_counts());
                let expected = if perturb {
                    "Verified 0 symmetry solves with GPU products and rechecked 1"
                } else {
                    "Verified 1 symmetry solves with GPU products and rechecked 0"
                };
                let summary = gpu.gpu_summary().unwrap();
                assert!(summary.contains(expected), "{summary}");
                for (result, cpu) in checked.iter().zip(&results) {
                    assert_eq!(result.t_matrix, cpu.t_matrix);
                    assert_eq!(result.scattering.scattering, cpu.scattering.scattering);
                }
                if !perturb && exterior == 0 && missing == 0 {
                    // The first six energies contain errors on a GPU job
                    // and a CPU neighbor. Submission must be skipped without
                    // losing the good jobs or the final two-energy batch.
                    let waves: [_; 8] =
                        std::array::from_fn(|i| [C::new(2. + 0.15 * i as f32, 0.15)]);
                    let mut points = waves.each_ref().map(|wave| FmsRealSpaceEnergyPoint {
                        wave_numbers: wave,
                        phase_shifts: phases.view(),
                    });
                    points[3].wave_numbers = &[];
                    let invalid = [C::default()];
                    points[4].wave_numbers = &invalid;
                    let actual = gpu
                        .spectrum_batched(&plan, &points, Some(budget))
                        .collect::<Vec<_>>();
                    assert_eq!(actual.len(), points.len());
                    for (point, output) in points.iter().zip(actual) {
                        let dense = fms_real_space_energy_with_plan(&plan, *point);
                        if point.wave_numbers.is_empty() || point.wave_numbers == invalid {
                            assert_eq!(output.unwrap_err(), dense.unwrap_err());
                            continue;
                        }
                        let dense = dense?;
                        let output = output?;
                        assert_eq!(output.t_matrix, dense.t_matrix);
                        for (got, want) in output
                            .scattering
                            .scattering
                            .iter()
                            .zip(&dense.scattering.scattering)
                        {
                            assert!((*got - *want).norm() < 2e-5 * (1. + want.norm()));
                        }
                    }
                    assert_eq!(gpu.symmetry_counts(), (9, 0));
                    let summary = gpu.gpu_summary().unwrap();
                    assert!(summary.contains("Verified 2 symmetry solves"), "{summary}");
                }
            }
            if let Some(full) = dense_input {
                let from_full = symmetry
                    .solve(full.view(), reference.t_matrix.as_ref().unwrap().view())
                    .unwrap();
                assert_eq!(from_full, results[0].scattering.scattering);
            }
            for result in results {
                assert_eq!(result.t_matrix, reference.t_matrix);
                assert!(result.free_propagator.is_none());
                for (value, expected) in result
                    .scattering
                    .scattering
                    .iter()
                    .zip(&reference.scattering.scattering)
                {
                    assert!((*value - *expected).norm() < 2e-5 * (1. + expected.norm()));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn e_partner_covers_body_diagonal_but_not_face_diagonal_defects()
-> Result<(), Box<dyn std::error::Error>> {
    let mut atoms = vec![FmsAtom {
        position: [0.; 3],
        potential: 2,
    }];
    for x in -2..=2 {
        for y in -2..=2 {
            for z in -2..=2 {
                if (1..=5).contains(&(x * x + y * y + z * z)) {
                    atoms.push(FmsAtom {
                        position: [x as f32, y as f32, z as f32],
                        potential: 1,
                    });
                }
            }
        }
    }
    let geometry = fms_yprep_geometry(2, 2, &atoms)?;
    let spin_orbit = spin_orbit_coupling_tables(2)?;
    let xnlm = legendre_normalization_table(2)?;
    let damping = Array2::zeros((atoms.len(), atoms.len()));
    let phases = Array3::from_shape_fn((1, 5, 3), |(_, l, p)| {
        C::new(0.05 * (p + 1) as f32 / (l + 1) as f32, 0.003)
    });
    let point = FmsRealSpaceEnergyPoint {
        wave_numbers: &[C::new(1.8, 0.2)],
        phase_shifts: phases.view(),
    };
    for (position, share) in [([1., -1., 1.], true), ([1., 1., 0.], false)] {
        for atom in &mut atoms[1..] {
            atom.potential = i32::from(atom.position != position);
        }
        let plan = fms_real_space_plan(FmsRealSpacePlanInput {
            lfms: 0,
            minv: 0,
            spin_channels: 1,
            spin_selector: 0,
            atoms: &atoms,
            max_potential: 2,
            global_lmax: 2,
            raw_potential_lmax: &[2, 2, 2],
            state_capacity: None,
            spin_orbit: &spin_orbit,
            direct_cutoff: 10.,
            mean_square_displacements: damping.view(),
            xnlm: xnlm.view(),
            rotations: geometry.rotations.view(),
            calculated_l: &[true; 3],
            convergence_tolerance: 0.,
            zero_tolerance: 0.,
            full_scattering_matrix_requested: false,
            retain_setup: false,
            retain_pair_tables: false,
            retain_free_propagator: true,
            retain_t_matrix: true,
            retain_system_matrix: false,
        })?;
        let symmetry = SymmetryPlan::new(&plan).unwrap();
        assert_eq!(symmetry.defects.len(), 9);
        assert_eq!(symmetry.blocks.iter().any(|b| b.spaces.len() == 2), share);
        let dense = fms_real_space_energy_with_plan(&plan, point)?;
        let result = symmetry
            .solve(
                dense.free_propagator.as_ref().unwrap().view(),
                dense.t_matrix.as_ref().unwrap().view(),
            )
            .unwrap();
        for (&value, &reference) in result.iter().zip(&dense.scattering.scattering) {
            assert!((value - reference).norm() < 2e-5 * (1. + reference.norm()));
        }
    }
    Ok(())
}

#[test]
fn symmetry_matches_dense_lu_for_off_center_defect_and_mixed_shells()
-> Result<(), Box<dyn std::error::Error>> {
    let mut atoms = vec![FmsAtom {
        position: [0.; 3],
        potential: 2,
    }];
    for axis in 0..3 {
        for position_on_axis in [-2., 2., -4., 4.] {
            let mut position = [0.; 3];
            position[axis] = position_on_axis;
            atoms.push(FmsAtom {
                position,
                potential: 1,
            });
        }
    }
    // Break the potential symmetry while retaining the geometry.
    atoms[1].potential = 0;
    let spin_orbit = spin_orbit_coupling_tables(3)?;
    let xnlm = legendre_normalization_table(3)?;
    let mut cases = Vec::new();
    for sign in [1., -1.] {
        // Four tetrahedral corners give D2d. Adding their opposites
        // gives inversion as well, testing both decompositions.
        for x in [-1., 1.] {
            for y in [-1., 1.] {
                atoms.push(FmsAtom {
                    position: [x, y, sign * x * y],
                    potential: 1,
                });
            }
        }
        cases.push((atoms.clone(), if sign > 0. { 3 } else { 2 }, 0, 0));
    }
    // The requested sites include the d-shell center and a real f-shell
    // defect. Complete one missing f-shell corner beyond all physical rows.
    let mut clipped = atoms.clone();
    for scale in [2., 3.] {
        for x in [-1., 1.] {
            for y in [-1., 1.] {
                if scale == 3. && x == 1. && y == 1. {
                    continue;
                }
                clipped.push(FmsAtom {
                    position: [scale * x, scale * y, scale * x * y],
                    potential: 1,
                });
            }
        }
    }
    cases.push((clipped, 3, 0, 16));
    // Break the x/y interchange, retaining D2h. Adding an off-axis
    // pair then leaves only inversion, or only a diagonal mirror.
    for atom in &mut atoms {
        atom.position[0] *= 1.125;
    }
    cases.push((atoms.clone(), 1, 0, 0));
    for image in [[-1., -2., -3.], [2., 1., 3.]] {
        let mut lower = cases[1].0.clone();
        for position in [[1., 2., 3.], image] {
            lower.push(FmsAtom {
                position,
                potential: 1,
            });
        }
        cases.push((lower, 1, 0, 0));
    }
    // An extra site has arbitrary coupling to the symmetric core.
    let mut extra = cases[0].0.clone();
    extra.push(FmsAtom {
        position: [1.75, -1.375, 2.125],
        potential: 1,
    });
    cases.push((extra, 3, 16, 0));
    // Move the central absorber, then center the cluster on its new
    // position as YPREP does. Its nine columns are both requested and
    // exterior. The off-center potential defect is still present.
    let mut shifted = cases[0].0.clone();
    for atom in &mut shifted[1..] {
        atom.position[0] -= 0.0625;
        atom.position[1] += 0.03125;
        atom.position[2] -= 0.015625;
    }
    cases.push((shifted, 3, 9, 0));
    for (atoms, copies, exterior, missing) in cases {
        let geometry = fms_yprep_geometry(3, 3, &atoms)?;
        let damping = Array2::zeros((atoms.len(), atoms.len()));
        let mut plan = fms_real_space_plan(FmsRealSpacePlanInput {
            lfms: 1,
            minv: 0,
            spin_channels: 1,
            spin_selector: 0,
            atoms: &atoms,
            max_potential: 2,
            global_lmax: 3,
            raw_potential_lmax: &[3, 3, 2],
            state_capacity: None,
            spin_orbit: &spin_orbit,
            direct_cutoff: 5.,
            mean_square_displacements: damping.view(),
            xnlm: xnlm.view(),
            rotations: geometry.rotations.view(),
            calculated_l: &[true; 4],
            convergence_tolerance: 0.,
            zero_tolerance: 0.,
            full_scattering_matrix_requested: false,
            retain_setup: false,
            retain_pair_tables: false,
            retain_free_propagator: true,
            retain_t_matrix: true,
            retain_system_matrix: true,
        })?;
        let phases = Array3::from_shape_fn((1, 7, 3), |(_, l, p)| {
            C::new(0.01 * (p + 1) as f32 / (l + 1) as f32, 0.001)
        });
        let point = FmsRealSpaceEnergyPoint {
            wave_numbers: &[C::new(2., 0.15)],
            phase_shifts: phases.view(),
        };
        let dense = fms_real_space_energy_with_plan(&plan, point)?;
        assert!(SymmetryPlan::new(&plan).is_none());
        plan.retain_system_matrix = false;
        let symmetry = SymmetryPlan::new(&plan).unwrap();
        assert_eq!(symmetry.exterior_count, exterior);
        assert_eq!(symmetry.auxiliary.len(), missing);
        assert_eq!(symmetry.defects.len(), 16 + exterior + missing);
        assert_eq!(
            symmetry.blocks.iter().map(|block| block.spaces.len()).max(),
            Some(copies)
        );
        let mut g0 = dense.free_propagator.unwrap();
        let t = dense.t_matrix.unwrap();
        let reduced = symmetry.solve(g0.view(), t.view()).unwrap();
        let solver = crate::fms::FmsSolver::default();
        let worker = solver.clone();
        for result in worker.spectrum_batched(&plan, &[point; 2], None) {
            assert_eq!(result?.scattering.scattering, reduced);
        }
        assert_eq!(solver.symmetry_counts(), (2, 0));
        assert_eq!(crate::fms::FmsSolver::default().symmetry_counts(), (0, 0));
        let expected = dense.scattering.scattering;
        let mut scratch = g0.clone();
        let retry = symmetry.layout.solve_dense(&mut scratch, t.view(), None)?;
        assert!(scratch.iter().all(|&v| v == C::default()));
        assert_eq!(retry.dim(), expected.dim());
        for (a, b) in retry.iter().zip(&expected) {
            assert!((*a - *b).norm() < 2e-6 * (1. + b.norm()));
        }
        assert_eq!(reduced.dim(), expected.dim());
        for (a, b) in reduced.iter().zip(expected.iter()) {
            assert!((*a - *b).norm() < 2e-5 * (1. + b.norm()));
        }
        // A supplied G0 can violate symmetry despite symmetric positions.
        // Reject a large perturbation via the full-system residual.
        let other = if exterior == 9 { 25 } else { 0 };
        g0[(9, other)] += C::new(200., 0.);
        g0[(other, 9)] += C::new(200., 0.);
        assert!(symmetry.solve(g0.view(), t.view()).is_none());
        let mut anisotropic = damping.clone();
        // Distinct damping within the core breaks every remaining
        // operation, including inversion and single mirrors.
        for i in 0..atoms.len() {
            anisotropic[(i, 1)] = i as f32 * 0.05;
        }
        plan.mean_square_displacements = anisotropic.view().into();
        assert!(SymmetryPlan::new(&plan).is_none());
    }
    Ok(())
}
