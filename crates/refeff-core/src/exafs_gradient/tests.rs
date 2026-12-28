use super::*;

fn pair(absorber: usize, scatterer: usize, table: usize, weight: f64) -> ScatteringPair {
    ScatteringPair {
        absorber,
        scatterer,
        table,
        weight,
        offset: [0.0; 3],
    }
}

fn polynomial(radius: f64) -> Vec<f64> {
    vec![radius.powi(3), 1.0 - radius + 2.0 * radius.powi(2)]
}

fn polynomial_table() -> RadialTable {
    RadialTable::new(
        1.0,
        4.0,
        (0..=6)
            .map(|i| polynomial(1.0 + 0.5 * f64::from(i)))
            .collect(),
    )
    .unwrap()
}

#[test]
fn cubic_values_and_derivatives_include_both_one_sided_intervals() {
    let model =
        SingleScatteringModel::new(2, vec![polynomial_table()], vec![pair(0, 1, 0, 0.25)]).unwrap();
    for radius in [1.0, 1.125, 1.5, 2.0, 2.375, 3.875, 4.0] {
        let positions = [[0.0; 3], [radius, 0.0, 0.0]];
        let prediction = model.predict(&positions).unwrap();
        let expected = polynomial(radius);
        for (actual, sample) in prediction.iter().zip(&expected) {
            assert!((actual - 0.25 * sample).abs() < 1e-12);
        }
        let (loss, gradient) = model.loss_gradient(&positions, &[1.0, -2.0]).unwrap();
        let a = 0.25 * expected[0] - 1.0;
        let b = 0.25 * expected[1] + 2.0;
        let slope = 0.5 * (a * 3.0 * radius.powi(2) + b * (4.0 * radius - 1.0));
        assert!((loss - (a * a + b * b)).abs() < 1e-12);
        assert!((gradient[1][0] - slope).abs() < 1e-10);
        assert_eq!(gradient[0][0], -gradient[1][0]);
        assert_eq!(&gradient[0][1..], &[0.0, 0.0]);
    }
    let outside = [[0.0; 3], [4.001, 0.0, 0.0]];
    assert_eq!(model.predict(&outside).unwrap(), vec![0.0; 2]);
    assert_eq!(
        model.loss_gradient(&outside, &[1.0, -2.0]).unwrap(),
        (5.0, vec![[0.0; 3]; 2])
    );
    let below = [[0.0; 3], [0.999, 0.0, 0.0]];
    assert!(matches!(
        model.predict(&below),
        Err(GradientError::BelowMinimum { pair: 0, .. })
    ));
}

#[test]
fn exact_knot_uses_the_selected_cubic_even_when_neighbor_weights_vanish() {
    let rows = (1..=5).map(|i| vec![f64::from(i).powi(4)]).collect();
    let table = RadialTable::new(1.0, 5.0, rows).unwrap();
    let model = SingleScatteringModel::new(2, vec![table], vec![pair(0, 1, 0, 1.0)]).unwrap();
    // At r = 3 the right polynomial is r⁴ − (r−2)(r−3)(r−4)(r−5).
    // Its value is 81 and its derivative is 106.
    let (loss, g) = model
        .loss_gradient(&[[0.0; 3], [3.0, 0.0, 0.0]], &[80.0])
        .unwrap();
    assert_eq!(loss, 1.0);
    assert_eq!(g, vec![[-212.0, 0.0, 0.0], [212.0, 0.0, 0.0]]);
}

#[test]
fn independent_tables_weights_and_opposite_periodic_images_add_before_squaring() {
    let a = RadialTable::new(
        1.0,
        3.0,
        (0..=4)
            .map(|i| vec![1.0 + 0.5 * f64::from(i), 2.0])
            .collect(),
    )
    .unwrap();
    let b = RadialTable::new(
        0.5,
        3.5,
        (0..=3)
            .map(|i| vec![3.0, (0.5 + f64::from(i)).powi(2)])
            .collect(),
    )
    .unwrap();
    let pairs = vec![
        ScatteringPair {
            offset: [-9.0, 0.0, 0.0],
            ..pair(0, 1, 0, 0.5)
        },
        ScatteringPair {
            offset: [9.0, 0.0, 0.0],
            ..pair(1, 0, 1, 0.25)
        },
        pair(0, 1, 0, 1.0), // outside the cutoff without translation
    ];
    let model = SingleScatteringModel::new(2, vec![a, b], pairs).unwrap();
    let positions = [[0.0; 3], [9.0, 2.0, 0.0]];
    assert_eq!(model.predict(&positions).unwrap(), vec![1.75, 2.0]);
    let (loss, g) = model.loss_gradient(&positions, &[0.0, 0.0]).unwrap();
    assert_eq!(loss, 7.0625);
    assert_eq!(g, vec![[0.0, -5.75, 0.0], [0.0, 5.75, 0.0]]);
}

#[test]
fn self_image_has_constant_signal_and_zero_gradient() {
    let image = ScatteringPair {
        offset: [0.0, 0.0, 2.0],
        ..pair(0, 0, 0, 1.0)
    };
    let model = SingleScatteringModel::new(1, vec![polynomial_table()], vec![image]).unwrap();
    for positions in [[[0.0; 3]], [[2.0, -5.0, 0.3]]] {
        assert_eq!(model.predict(&positions).unwrap(), polynomial(2.0));
        let (loss, g) = model.loss_gradient(&positions, &[0.0, 0.0]).unwrap();
        assert_eq!(loss, 113.0);
        assert_eq!(g, vec![[0.0; 3]]);
    }
}

#[test]
fn cartesian_gradient_matches_finite_differences_and_is_translation_invariant() {
    let other = RadialTable::new(
        0.5,
        4.5,
        (0..=10)
            .map(|i| {
                let r = 0.5 + 0.4 * f64::from(i);
                vec![r.cos(), (2.0 * r).sin()]
            })
            .collect(),
    )
    .unwrap();
    let pairs = vec![
        pair(0, 1, 0, 0.25),
        pair(1, 0, 0, 0.125),
        ScatteringPair {
            offset: [2.0, -1.0, 0.0],
            ..pair(0, 2, 1, 0.4)
        },
        pair(2, 1, 1, 0.8),
        ScatteringPair {
            offset: [0.0, 0.0, 1.0],
            ..pair(2, 2, 1, 0.2)
        },
        pair(1, 2, 0, 0.0),
    ];
    let model = SingleScatteringModel::new(3, vec![polynomial_table(), other], pairs).unwrap();
    let x = [[0.2, -0.1, 0.3], [1.6, 0.7, 0.4], [-0.4, 0.0, 1.8]];
    let target = [-0.1, 0.8];
    let (loss, g) = model.loss_gradient(&x, &target).unwrap();
    let translated = x.map(|p| [p[0] + 3.0, p[1] - 2.0, p[2] + 0.25]);
    let (shifted_loss, shifted_g) = model.loss_gradient(&translated, &target).unwrap();
    assert!((loss - shifted_loss).abs() < 1e-12);
    for axis in 0..3 {
        assert!(g.iter().map(|row| row[axis]).sum::<f64>().abs() < 1e-12);
        for i in 0..x.len() {
            assert!((g[i][axis] - shifted_g[i][axis]).abs() < 1e-12);
            let trial_loss = |step| {
                let mut y = x;
                y[i][axis] += step;
                model
                    .predict(&y)
                    .unwrap()
                    .into_iter()
                    .zip(target)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
            };
            let h = 1e-6;
            let fd = (trial_loss(h) - trial_loss(-h)) / (2.0 * h);
            assert!(
                (fd - g[i][axis]).abs() < 1e-7,
                "atom {i}, axis {axis}: {fd} vs {}",
                g[i][axis]
            );
        }
    }
}

#[test]
fn malformed_grid_table_and_catalogue_are_rejected_at_construction() {
    for (lo, hi) in [
        (-1.0, 2.0),
        (2.0, 2.0),
        (2.0, 1.0),
        (f64::NAN, 2.0),
        (0.0, f64::INFINITY),
    ] {
        assert!(matches!(
            RadialTable::new(lo, hi, vec![vec![0.0]; 4]),
            Err(GradientError::InvalidRadii)
        ));
    }
    assert!(RadialTable::new(1.0, 2.0, vec![vec![1.0]; 3]).is_err());
    assert!(RadialTable::new(1.0, 2.0, vec![vec![]; 4]).is_err());
    assert!(RadialTable::new(1.0, 2.0, vec![vec![f64::NAN]; 4]).is_err());
    let mut ragged = vec![vec![1.0]; 4];
    ragged[2].push(2.0);
    assert!(RadialTable::new(1.0, 2.0, ragged).is_err());
    let scalar = RadialTable::new(1.0, 2.0, vec![vec![0.0]; 4]).unwrap();
    assert!(SingleScatteringModel::new(2, vec![polynomial_table(), scalar], vec![]).is_err());
    assert!(SingleScatteringModel::new(2, vec![], vec![]).is_err());
    assert!(SingleScatteringModel::new(0, vec![polynomial_table()], vec![]).is_err());
    for bad in [
        pair(2, 0, 0, 1.0),
        pair(0, 2, 0, 1.0),
        pair(0, 1, 1, 1.0),
        pair(0, 1, 0, -1.0),
        pair(0, 1, 0, f64::INFINITY),
        ScatteringPair {
            offset: [0.0, f64::NAN, 0.0],
            ..pair(0, 1, 0, 1.0)
        },
    ] {
        assert!(SingleScatteringModel::new(2, vec![polynomial_table()], vec![bad]).is_err());
    }
}

#[test]
fn invalid_positions_targets_and_undefined_directions_return_errors() {
    let table = RadialTable::new(0.0, 3.0, vec![vec![1.0]; 4]).unwrap();
    let model =
        SingleScatteringModel::new(2, vec![table.clone()], vec![pair(0, 1, 0, 1.0)]).unwrap();
    let x = [[0.0; 3]; 2];
    assert!(model.predict(&x[..1]).is_err());
    assert!(model.predict(&[[0.0; 3], [f64::NAN, 0.0, 0.0]]).is_err());
    assert!(model.loss_gradient(&x, &[0.0, 0.0]).is_err());
    assert!(model.loss_gradient(&x, &[f64::INFINITY]).is_err());
    assert_eq!(model.predict(&x).unwrap(), vec![1.0]);
    assert!(matches!(
        model.loss_gradient(&x, &[0.0]),
        Err(GradientError::CoincidentPair { pair: 0 })
    ));
    let empty = SingleScatteringModel::new(2, vec![table], vec![]).unwrap();
    assert_eq!(
        empty.loss_gradient(&x, &[3.0]).unwrap(),
        (9.0, vec![[0.0; 3]; 2])
    );
}

fn linear_dimer() -> SingleScatteringModel {
    let table =
        RadialTable::new(1.0, 4.0, vec![vec![1.0], vec![2.0], vec![3.0], vec![4.0]]).unwrap();
    SingleScatteringModel::new(2, vec![table], vec![pair(0, 1, 0, 1.0)]).unwrap()
}

#[test]
fn joint_spectra_skip_the_other_datasets_columns() {
    let linear = RadialTable::new(1., 4., (1..=4).map(|r| vec![f64::from(r)]).collect()).unwrap();
    assert!(linear.clone().with_output_columns(3, 3).is_err());
    assert!(polynomial_table().with_output_columns(2, 3).is_err());
    let tables = vec![
        polynomial_table().with_output_columns(0, 3).unwrap(),
        linear.with_output_columns(2, 3).unwrap(),
    ];
    let pairs = vec![pair(0, 1, 0, 1.), pair(0, 2, 1, 0.5)];
    let model = SingleScatteringModel::new(3, tables, pairs).unwrap();
    let points = [[0.; 3], [2., 0., 0.], [0., 3., 0.]];
    assert_eq!(model.predict(&points).unwrap(), [8., 7., 1.5]);
    let (loss, g) = model.loss_gradient(&points, &[8., 7., 1.]).unwrap();
    assert_eq!(loss, 0.25);
    assert_eq!(g, [[0., -0.5, 0.], [0.; 3], [0., 0.5, 0.]]);
}

#[test]
fn diagonal_projection_respects_the_cartesian_displacement_limit() {
    let model = linear_dimer();
    let reference = [[0.; 3], [1.4, 1.7, 1.1]];
    let options = GradientOptions {
        step_size: 0.25,
        max_steps: 1,
        target_loss: None,
    };
    let fit = model
        .refine(
            &reference,
            &reference,
            &[false, true],
            0.04,
            &[3.],
            &options,
        )
        .unwrap();
    let [x, y, z] = fit.positions[1];
    let r = (x - 1.4).hypot(y - 1.7).hypot(z - 1.1);
    assert!(r <= 0.04 && r > 0.039999);
    assert_eq!(fit.accepted_steps, 1);
}

#[test]
fn refinement_counts_backtracking_and_stops_at_target() {
    let model = linear_dimer();
    let reference = [[0.0; 3], [2.0, 0.0, 0.0]];
    let options = GradientOptions {
        max_steps: usize::MAX,
        step_size: 0.5,
        target_loss: Some(0.001),
    };
    let fit = model
        .refine(
            &reference,
            &reference,
            &[false, true],
            1.0,
            &[2.1],
            &options,
        )
        .unwrap();
    // 0.5 and 0.25 overshoot, 0.125 meets the target loss.
    assert_eq!(fit.steps, 3);
    assert_eq!(fit.accepted_steps, 1);
    assert_eq!(fit.positions, vec![[0.0; 3], [2.125, 0.0, 0.0]]);
    assert!((fit.loss - 0.000625).abs() < 1e-14);
    assert_eq!(
        fit.loss,
        model.loss_gradient(&fit.positions, &[2.1]).unwrap().0
    );

    let short = GradientOptions {
        max_steps: 2,
        ..options
    };
    let rejected = model
        .refine(&reference, &reference, &[false, true], 1.0, &[2.1], &short)
        .unwrap();
    assert_eq!(rejected.steps, 2);
    assert_eq!(rejected.accepted_steps, 0);
    assert_eq!(rejected.positions, reference);
}

#[test]
fn refinement_projects_relative_to_the_original_and_keeps_fixed_atoms() {
    let model = linear_dimer();
    let reference = [[0.0; 3], [2.0, 0.0, 0.0]];
    let start = [[0.0; 3], [2.25, 0.0, 0.0]];
    let options = GradientOptions {
        max_steps: 1,
        step_size: 0.125,
        target_loss: None,
    };
    let fit = model
        .refine(&reference, &start, &[false, true], 0.5, &[3.0], &options)
        .unwrap();
    // The starting position is halfway to the limit, hence a 3/4 step.
    assert_eq!(fit.positions, vec![[0.0; 3], [2.34375, 0.0, 0.0]]);
    let big = GradientOptions {
        step_size: 5.0,
        max_steps: 10,
        ..options
    };
    let capped = model
        .refine(&reference, &start, &[false, true], 0.5, &[3.0], &big)
        .unwrap();
    assert_eq!(capped.positions, vec![[0.0; 3], [2.5, 0.0, 0.0]]);
    assert_eq!(capped.steps, 1);
    let tiny = GradientOptions {
        step_size: 1e-8,
        ..options
    };
    let small = model
        .refine(&reference, &start, &[false, true], 0.5, &[3.0], &tiny)
        .unwrap();
    assert_eq!(small.accepted_steps, 1);
    assert!(small.positions[1][0] > start[1][0]);
}

#[test]
fn refinement_can_leave_the_displacement_boundary() {
    let model = linear_dimer();
    let reference = [[0.; 3], [2., 0., 0.]];
    let at_limit = [[0.; 3], [2.25, 0., 0.]];
    let options = GradientOptions {
        step_size: 0.25,
        target_loss: Some(1e-18),
        ..Default::default()
    };
    for (start, goal) in [(reference, 2.15625), (at_limit, 2.)] {
        let fit = model
            .refine(&reference, &start, &[false, true], 0.25, &[goal], &options)
            .unwrap();
        assert_eq!(fit.positions[1], [goal, 0., 0.]);
        assert!(fit.loss < 1e-18);
    }
}

#[test]
fn a_projected_atom_can_slide_along_a_curved_boundary() {
    let linear = RadialTable::new(1., 4., (1..=4).map(|r| vec![f64::from(r)]).collect()).unwrap();
    let tables = vec![
        linear.clone().with_output_columns(0, 2).unwrap(),
        linear.with_output_columns(1, 2).unwrap(),
    ];
    let model =
        SingleScatteringModel::new(3, tables, vec![pair(0, 2, 0, 1.), pair(1, 2, 1, 1.)]).unwrap();
    let reference = [
        [0., 2.659488542385738, 0.],
        [2.509243589662629, 0., 0.],
        [2.509243589662629, 2.659488542385738, 0.],
    ];
    let start = [
        reference[0],
        reference[1],
        [2.4716889115870058, 2.7062821974538807, 0.],
    ];
    let target = [2.5762624090940296, 2.903789009935587];
    let fit = model
        .refine(
            &reference,
            &start,
            &[false, false, true],
            0.1,
            &target,
            &GradientOptions::default(),
        )
        .unwrap();
    // Compare to feasible points on the circle, independently of the optimizer.
    let best = (0..3600)
        .map(|i| {
            let angle = (f64::from(i) / 10.).to_radians();
            let x = reference[2][0] + 0.1 * angle.cos();
            let y = reference[2][1] + 0.1 * angle.sin();
            (x.hypot(y - reference[0][1]) - target[0]).powi(2)
                + ((x - reference[1][0]).hypot(y) - target[1]).powi(2)
        })
        .fold(f64::INFINITY, f64::min);
    assert!(fit.loss < 1.001 * best, "{} vs {best}", fit.loss);
}

#[test]
fn a_blocked_bond_cannot_set_the_step_scale_for_a_weaker_pair() {
    let linear = RadialTable::new(1., 4., (1..=4).map(|r| vec![f64::from(r)]).collect()).unwrap();
    let tables = vec![
        linear.clone().with_output_columns(0, 2).unwrap(),
        linear.with_output_columns(1, 2).unwrap(),
    ];
    let model = SingleScatteringModel::new(3, tables, vec![pair(0, 1, 0, 1.), pair(0, 2, 1, 0.03)])
        .unwrap();
    let reference = [[0.; 3], [2., 0., 0.], [0., 2., 0.]];
    let start = [reference[0], [2.125, 0., 0.], reference[2]];
    let fit = model
        .refine(
            &reference,
            &start,
            &[false, true, true],
            0.125,
            &[2.425, 0.03 * 2.05],
            &GradientOptions::default(),
        )
        .unwrap();
    assert_eq!(fit.positions[1], start[1]);
    assert!(
        (fit.positions[2][1] - 2.05).abs() < 1e-5,
        "{:?}",
        fit.positions[2]
    );
}

#[test]
fn curvature_step_and_rejection_progress_are_observable() {
    let model = linear_dimer();
    let reference = [[0.; 3], [2., 0., 0.]];
    let mut trace = Vec::new();
    let fit = model
        .refine_with_progress(
            &reference,
            &reference,
            &[false, true],
            0.5,
            &[2.09375],
            &GradientOptions {
                step_size: 0.25,
                target_loss: Some(1e-18),
                max_steps: 3,
            },
            |s| trace.push(s.clone()),
        )
        .unwrap();
    assert_eq!(trace.len(), 4);
    assert_eq!(trace[0].positions, reference);
    assert_eq!(trace[1].positions, reference);
    assert_eq!(trace[2].positions[1][0], 2.125);
    // The curvature of this quadratic gives the exact inward step.
    assert_eq!(fit.positions[1][0], 2.09375);
    assert_eq!(fit.accepted_steps, 2);
    assert_eq!(trace[3], fit);
    for (step, observed) in trace.iter().enumerate() {
        assert_eq!(observed.steps, step);
        assert_eq!(
            observed.loss,
            model
                .loss_gradient(&observed.positions, &[2.09375])
                .unwrap()
                .0
        );
    }
}

#[test]
fn first_step_scales_by_the_largest_free_atom_gradient() {
    let linear = RadialTable::new(1., 4., (1..=4).map(|r| vec![f64::from(r)]).collect()).unwrap();
    let tables = vec![
        linear.clone().with_output_columns(0, 2).unwrap(),
        linear.with_output_columns(1, 2).unwrap(),
    ];
    let model =
        SingleScatteringModel::new(3, tables, vec![pair(0, 1, 0, 1.), pair(0, 2, 1, 1.)]).unwrap();
    let x = [[0.; 3], [2., 0., 0.], [0., 3., 0.]];
    let fit = model
        .refine(
            &x,
            &x,
            &[false, true, true],
            0.5,
            &[2.25, 3.125],
            &GradientOptions {
                max_steps: 1,
                step_size: 0.125,
                target_loss: None,
            },
        )
        .unwrap();
    assert_eq!(fit.positions, [[0.; 3], [2.125, 0., 0.], [0., 3.0625, 0.]]);
}

#[test]
fn periodic_fit_improves_the_direct_signal_and_is_invariant_to_rescaling() {
    // Three finite distances and one image across a 5 Å periodic cell.
    let pairs = vec![
        pair(0, 1, 0, 0.5),
        pair(0, 2, 0, 0.5),
        pair(1, 2, 0, 0.5),
        ScatteringPair {
            offset: [-5., 0., 0.],
            ..pair(0, 1, 0, 0.5)
        },
    ];
    let reference = [[0.; 3], [2.4, 0., 0.], [1.2, 2.25, 0.]];
    let truth = [[0.; 3], [2.44, 0., 0.], [1.22, 2.22, 0.]];
    let response = |r: f64| -> Vec<_> {
        (2..=14)
            .map(|k| (2. * f64::from(k) * r).sin() / r.powi(2))
            .collect()
    };
    let direct = |x: &[[f64; 3]]| {
        let mut y = vec![0.; 13];
        for p in &pairs {
            let r = (0..3)
                .map(|i| (x[p.scatterer][i] + p.offset[i] - x[p.absorber][i]).powi(2))
                .sum::<f64>()
                .sqrt();
            for (v, f) in y.iter_mut().zip(response(r)) {
                *v += p.weight * f;
            }
        }
        y
    };
    let target = direct(&truth);
    let check_loss = |x: &[[f64; 3]]| {
        direct(x)
            .iter()
            .zip(&target)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
    };
    let run = |scale: f64| {
        let rows = (0..=400)
            .map(|i| {
                response(2.1 + 0.002 * f64::from(i))
                    .into_iter()
                    .map(|y| scale * y)
                    .collect()
            })
            .collect();
        let table = RadialTable::new(2.1, 2.9, rows).unwrap();
        let model = SingleScatteringModel::new(3, vec![table], pairs.clone()).unwrap();
        let scaled: Vec<_> = target.iter().map(|y| scale * y).collect();
        model
            .refine(
                &reference,
                &reference,
                &[false, true, true],
                0.1,
                &scaled,
                &GradientOptions::default(),
            )
            .unwrap()
    };
    let fit = run(1.);
    let scaled = run(8.);
    assert_eq!(fit.positions, scaled.positions);
    assert_eq!(fit.steps, scaled.steps);
    assert_eq!(fit.positions[0], reference[0]);
    for (x, x0) in fit.positions.iter().zip(reference) {
        assert!(x.iter().zip(x0).map(|(a, b)| (a - b).powi(2)).sum::<f64>() <= 0.1_f64.powi(2));
    }
    assert!(check_loss(&fit.positions) < 0.05 * check_loss(&reference));
}

#[test]
fn refinement_backtracks_out_of_table_trials_but_rejects_an_invalid_start() {
    let model = linear_dimer();
    let reference = [[0.0; 3], [1.125, 0.0, 0.0]];
    let options = GradientOptions {
        max_steps: 2,
        step_size: 0.25,
        target_loss: None,
    };
    let fit = model
        .refine(
            &reference,
            &reference,
            &[false, true],
            0.5,
            &[1.0],
            &options,
        )
        .unwrap();
    assert_eq!(fit.steps, 2);
    assert_eq!(fit.accepted_steps, 1);
    assert_eq!(fit.positions[1], [1.0, 0.0, 0.0]);
    let invalid = [[0.0; 3], [0.875, 0.0, 0.0]];
    assert!(matches!(
        model.refine(&reference, &invalid, &[false, true], 0.5, &[1.0], &options),
        Err(GradientError::BelowMinimum { .. })
    ));
}

#[test]
fn refinement_stops_without_trials_for_stationary_fixed_or_completed_inputs() {
    let model = linear_dimer();
    let x = [[0.0; 3], [2.0, 0.0, 0.0]];
    let defaults = GradientOptions::default();
    assert_eq!(
        defaults,
        GradientOptions {
            max_steps: 16,
            step_size: 0.048,
            target_loss: None
        }
    );
    for (movable, radius, goal, options) in [
        ([true, true], 0.25, 2.0, defaults),
        ([false, false], 0.25, 3.0, defaults),
        ([true, true], 0.0, 3.0, defaults),
        (
            [true, true],
            0.25,
            3.0,
            GradientOptions {
                max_steps: 0,
                ..defaults
            },
        ),
        (
            [true, true],
            0.25,
            3.0,
            GradientOptions {
                target_loss: Some(1.0),
                ..defaults
            },
        ),
    ] {
        let fit = model
            .refine(&x, &x, &movable, radius, &[goal], &options)
            .unwrap();
        assert_eq!(fit.positions, x);
        assert_eq!((fit.steps, fit.accepted_steps), (0, 0));
        assert_eq!(fit.loss, (2.0 - goal).powi(2));
    }
}

#[test]
fn refinement_validates_geometry_options_and_cooperative_controls() {
    let model = linear_dimer();
    let x = [[0.0; 3], [2.0, 0.0, 0.0]];
    let y = [[0.0; 3], [2.25, 0.0, 0.0]];
    let options = GradientOptions::default();
    let run = |start: &[[f64; 3]], movable: &[bool], bound: f64, settings: &GradientOptions| {
        model.refine(&x, start, movable, bound, &[3.0], settings)
    };
    assert!(matches!(
        run(&y, &[true, false], 0.5, &options),
        Err(GradientError::FixedAtomMoved { atom: 1 })
    ));
    assert!(matches!(
        run(&y, &[false, true], 0.2, &options),
        Err(GradientError::StartOutsideBound { atom: 1, .. })
    ));
    assert!(run(&x, &[true], 0.5, &options).is_err());
    assert!(run(&x[..1], &[true, true], 0.5, &options).is_err());
    assert!(run(&x, &[true, true], -0.1, &options).is_err());
    assert!(run(&x, &[true, true], f64::NAN, &options).is_err());
    for bad in [
        GradientOptions {
            step_size: 0.0,
            ..options
        },
        GradientOptions {
            step_size: f64::INFINITY,
            ..options
        },
        GradientOptions {
            target_loss: Some(f64::NAN),
            ..options
        },
        GradientOptions {
            target_loss: Some(-1.0),
            ..options
        },
    ] {
        assert!(run(&x, &[true, true], 0.5, &bad).is_err());
    }
    let control = crate::execution::Control::default();
    control.cancellation.cancel();
    let result = crate::execution::with_control(control, || run(&x, &[true, true], 0.5, &options));
    assert_eq!(
        result,
        Err(GradientError::Interrupted(
            crate::execution::Interrupted::Cancelled
        ))
    );
}
