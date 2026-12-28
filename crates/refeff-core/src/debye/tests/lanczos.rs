use super::{support::*, *};

#[test]
fn dmdw_mass_weighted_dynamical_matrix_matches_feff_make_dm() -> Result<(), DebyeError> {
    let mut blocks = ndarray::Array4::<Real>::zeros((2, 2, 3, 3));
    blocks[(0, 0, 0, 0)] = 2.0;
    blocks[(0, 1, 0, 1)] = 3.0;
    blocks[(1, 0, 1, 0)] = 6.0;
    blocks[(1, 1, 2, 2)] = 18.0;
    let masses = ndarray::arr1(&[4.0, 9.0]);
    let scale = 1_556.892_791_61 * 602.214_198_280;

    let result = dmdw_mass_weighted_dynamical_matrix(blocks.view(), masses.view())?;

    assert_eq!(result.matrix.shape(), &[6, 6]);
    assert_dmdw_close(result.matrix[(0, 0)], 0.5 * scale);
    assert_dmdw_close(result.matrix[(0, 3)], 0.5 * scale);
    assert_dmdw_close(result.matrix[(3, 0)], scale);
    assert_dmdw_close(result.matrix[(5, 5)], 2.0 * scale);
    assert_dmdw_close(result.average_value, scale / 9.0);
    assert_dmdw_close(result.average_asymmetry, scale / 36.0);
    assert_dmdw_close(result.asymmetry_percent_average, 25.0);
    assert_dmdw_close(result.asymmetry_percent_max, 100.0 / 72.0);
    assert!(result.passes_feff_symmetry_check());
    Ok(())
}

#[test]
fn dmdw_mass_weighted_dynamical_matrix_reports_feff_asymmetry_warning() -> Result<(), DebyeError> {
    let mut blocks = ndarray::Array4::<Real>::zeros((2, 2, 3, 3));
    blocks[(0, 1, 0, 1)] = 6.0;
    let masses = ndarray::arr1(&[4.0, 9.0]);

    let result = dmdw_mass_weighted_dynamical_matrix(blocks.view(), masses.view())?;

    assert_dmdw_close(result.asymmetry_percent_average, 200.0);
    assert_dmdw_close(result.asymmetry_percent_max, 100.0 / 18.0);
    assert!(!result.passes_feff_symmetry_check());
    Ok(())
}

#[test]
fn dmdw_mass_weighted_dynamical_matrix_rejects_invalid_inputs() {
    let masses = ndarray::arr1(&[4.0, 9.0]);
    let bad_shape = ndarray::Array4::<Real>::zeros((1, 2, 3, 3));
    assert!(matches!(
        dmdw_mass_weighted_dynamical_matrix(bad_shape.view(), masses.view()),
        Err(DebyeError::InvalidDmdwBlockShape { .. })
    ));

    let empty_blocks = ndarray::Array4::<Real>::zeros((0, 0, 3, 3));
    let empty_masses = ndarray::Array1::<Real>::zeros(0);
    assert!(matches!(
        dmdw_mass_weighted_dynamical_matrix(empty_blocks.view(), empty_masses.view()),
        Err(DebyeError::EmptyDmdwAtomTable)
    ));

    let bad_masses = ndarray::arr1(&[4.0, 0.0]);
    let blocks = ndarray::Array4::<Real>::zeros((2, 2, 3, 3));
    assert!(matches!(
        dmdw_mass_weighted_dynamical_matrix(blocks.view(), bad_masses.view()),
        Err(DebyeError::NonPositive {
            name: "DMDW atom mass",
            ..
        })
    ));
}

#[test]
fn dmdw_lanczos_coefficients_match_feff_recurrence() -> Result<(), DebyeError> {
    let matrix = ndarray::arr2(&[[1.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 9.0]]);
    let seed = ndarray::arr1(&[1.0, 1.0, 1.0]);

    let coefficients = dmdw_lanczos_coefficients(matrix.view(), seed.view(), 1)?;

    assert_vector_close(
        &coefficients.alpha,
        &[4.666_666_666_666_667, 5.639_455_782_312_925],
    );
    assert_vector_close(
        &coefficients.beta,
        &[0.0, 3.299_831_645_537_221_6, 2.120_878_539_880_258],
    );
    assert_dmdw_close(coefficients.single_pole_frequency, 0.343_813_972_349_477_75);
    Ok(())
}

#[test]
fn dmdw_lanczos_coefficients_preserve_feff_column_product() -> Result<(), DebyeError> {
    let matrix = ndarray::arr2(&[[1.0, 10.0], [0.0, 2.0]]);
    let seed = ndarray::arr1(&[1.0, 0.0]);

    let coefficients = dmdw_lanczos_coefficients(matrix.view(), seed.view(), 1)?;

    assert_vector_close(&coefficients.alpha, &[1.0, 2.0]);
    assert_vector_close(&coefficients.beta, &[0.0, 10.0, 10.0]);
    Ok(())
}

#[test]
fn dmdw_lanczos_coefficients_reject_invalid_inputs() {
    let matrix = ndarray::arr2(&[[1.0, 0.0], [0.0, 2.0]]);
    let seed = ndarray::arr1(&[1.0, 0.0]);
    assert!(matches!(
        dmdw_lanczos_coefficients(matrix.view(), seed.view(), 0),
        Err(DebyeError::NonPositive {
            name: "DMDW Lanczos pole count",
            ..
        })
    ));

    let bad_matrix = ndarray::Array2::<Real>::zeros((2, 3));
    assert!(matches!(
        dmdw_lanczos_coefficients(bad_matrix.view(), seed.view(), 1),
        Err(DebyeError::InvalidDmdwLanczosShape { .. })
    ));

    let eigen_seed = ndarray::arr1(&[1.0, 0.0]);
    assert!(matches!(
        dmdw_lanczos_coefficients(matrix.view(), eigen_seed.view(), 1),
        Err(DebyeError::DmdwLanczosBreakdown { iteration: 1 })
    ));
}

#[test]
fn dmdw_lanczos_polynomials_match_feff_recurrences() -> Result<(), DebyeError> {
    let alpha = ndarray::arr1(&[4.666_666_666_666_667, 5.639_455_782_312_925]);
    let beta = ndarray::arr1(&[0.0, 3.299_831_645_537_221_6]);

    assert_dmdw_close(
        dmdw_lanczos_s_polynomial(2, 7.0, alpha.view(), beta.view())?,
        -7.714_285_714_285_713_5,
    );
    assert_dmdw_close(
        dmdw_lanczos_r_polynomial(2, 7.0, alpha.view(), beta.view())?,
        1.360_544_217_687_074_6,
    );
    assert_dmdw_close(
        dmdw_lanczos_s_polynomial_derivative(2, 7.0, alpha.view(), beta.view())?,
        3.693_877_551_020_406_7,
    );
    assert_dmdw_close(
        dmdw_lanczos_s_polynomial(1, 7.0, alpha.view(), beta.view())?,
        2.333_333_333_333_333,
    );
    assert_dmdw_close(
        dmdw_lanczos_r_polynomial(1, 7.0, alpha.view(), beta.view())?,
        1.0,
    );
    assert_dmdw_close(
        dmdw_lanczos_s_polynomial_derivative(1, 7.0, alpha.view(), beta.view())?,
        1.0,
    );
    Ok(())
}

#[test]
fn dmdw_lanczos_polynomials_reject_invalid_inputs() {
    let alpha = ndarray::arr1(&[1.0]);
    let beta = ndarray::arr1(&[0.0]);
    assert!(matches!(
        dmdw_lanczos_s_polynomial(0, 1.0, alpha.view(), beta.view()),
        Err(DebyeError::NonPositive {
            name: "DMDW Lanczos polynomial order",
            ..
        })
    ));
    assert!(matches!(
        dmdw_lanczos_s_polynomial(2, 1.0, alpha.view(), beta.view()),
        Err(DebyeError::InvalidDmdwLanczosPolynomialShape { .. })
    ));
    assert!(matches!(
        dmdw_lanczos_s_polynomial(1, Real::NAN, alpha.view(), beta.view()),
        Err(DebyeError::NonFinite {
            name: "DMDW Lanczos polynomial x",
            ..
        })
    ));
}

#[test]
fn lanczos_scan_detects_sign_changes_across_a_partial_batch() -> Result<(), DebyeError> {
    // The single root falls between points 16 and 17, across a batch boundary.
    let alpha = ndarray::arr1(&[16.0]);
    let beta = ndarray::arr1(&[0.0]);
    let spectrum = dmdw_lanczos_pole_spectrum_with_search(1, alpha.view(), beta.view(), 17.0, 17)?;
    assert_eq!(spectrum.squared_angular_frequencies, ndarray::arr1(&[16.0]));
    Ok(())
}

#[test]
fn dmdw_lanczos_pole_spectrum_matches_feff_scan() -> Result<(), DebyeError> {
    let alpha = ndarray::arr1(&[16.0, 16.0]);
    let beta = ndarray::arr1(&[0.0, 8.0]);
    let spectrum =
        dmdw_lanczos_pole_spectrum_with_search(2, alpha.view(), beta.view(), 32.0, 8192)?;

    assert!(spectrum.has_expected_pole_count());
    assert_vector_close(&spectrum.squared_angular_frequencies, &[8.0, 24.0]);
    assert_vector_close(
        &spectrum.angular_frequencies,
        &[8.0_f64.sqrt(), 24.0_f64.sqrt()],
    );
    assert_vector_close(
        &spectrum.frequencies,
        &[
            8.0_f64.sqrt() / (2.0 * std::f64::consts::PI),
            24.0_f64.sqrt() / (2.0 * std::f64::consts::PI),
        ],
    );
    assert_vector_close(&spectrum.weights, &[0.5, 0.5]);
    assert!(spectrum.imaginary_warnings.is_empty());
    Ok(())
}

#[test]
fn dmdw_lanczos_pole_spectrum_reports_imaginary_weight_warnings() -> Result<(), DebyeError> {
    let alpha = ndarray::arr1(&[-16.0, -16.0]);
    let beta = ndarray::arr1(&[0.0, 8.0]);
    let spectrum =
        dmdw_lanczos_pole_spectrum_with_search(2, alpha.view(), beta.view(), 32.0, 8192)?;

    assert!(spectrum.has_expected_pole_count());
    assert_vector_close(&spectrum.squared_angular_frequencies, &[-24.0, -8.0]);
    assert_vector_close(
        &spectrum.angular_frequencies,
        &[-24.0_f64.sqrt(), -8.0_f64.sqrt()],
    );
    assert_vector_close(&spectrum.weights, &[0.5, 0.5]);
    assert_eq!(spectrum.imaginary_warnings.len(), 2);
    assert_eq!(
        spectrum.imaginary_warnings[0].severity,
        DmdwImaginaryPoleSeverity::LargeWeight
    );
    assert_eq!(spectrum.imaginary_warnings[0].pole_index, 0);
    assert_dmdw_close(spectrum.imaginary_warnings[0].weight, 0.5);
    Ok(())
}

#[test]
fn dmdw_lanczos_pole_spectrum_rejects_invalid_inputs() {
    let alpha = ndarray::arr1(&[1.0, 1.0]);
    let beta = ndarray::arr1(&[0.0, 0.0]);
    assert!(matches!(
        dmdw_lanczos_pole_spectrum_with_search(0, alpha.view(), beta.view(), 2.0, 1),
        Err(DebyeError::NonPositive {
            name: "DMDW Lanczos polynomial order",
            ..
        })
    ));
    assert!(matches!(
        dmdw_lanczos_pole_spectrum_with_search(1, alpha.view(), beta.view(), 0.0, 1),
        Err(DebyeError::NonPositive {
            name: "DMDW Lanczos pole search limit",
            ..
        })
    ));
    assert!(matches!(
        dmdw_lanczos_pole_spectrum_with_search(1, alpha.view(), beta.view(), 2.0, 0),
        Err(DebyeError::NonPositive {
            name: "DMDW Lanczos pole samples per pole",
            ..
        })
    ));
    assert!(matches!(
        dmdw_lanczos_pole_spectrum_with_search(2, alpha.view(), beta.view(), 2.0, 2),
        Err(DebyeError::ZeroDmdwLanczosPoleDerivative { .. })
    ));
}

#[test]
fn lanczos_plan_matches_strided_column_products_for_multiple_seeds() -> Result<(), DebyeError> {
    let matrix = Array2::from_shape_fn((19, 19), |(i, j)| {
        if i == j {
            (i + 1) as Real * 100.0
        } else {
            (i * 17 + j * 5) as Real / 113.0
        }
    });
    let strided = matrix.t().as_standard_layout().into_owned().reversed_axes();
    assert!(strided.as_slice().is_none());
    let plan = DmdwLanczosPlan::new(matrix, 6)?;
    for shift in [1, 7, 13] {
        let seed = Array1::from_shape_fn(19, |i| ((i + shift) as Real).sin());
        let reference = dmdw_lanczos_coefficients(strided.view(), seed.view(), 6)?;
        let (actual, spectrum) = plan.solve(seed.view())?;
        assert_eq!(
            actual.alpha.mapv(Real::to_bits),
            reference.alpha.mapv(Real::to_bits)
        );
        assert_eq!(
            actual.beta.mapv(Real::to_bits),
            reference.beta.mapv(Real::to_bits)
        );
        assert!(spectrum.has_expected_pole_count());
    }
    assert!(matches!(
        plan.solve(Array1::zeros(18).view()),
        Err(DebyeError::InvalidDmdwLanczosShape { seed_len: 18, .. })
    ));
    assert!(matches!(
        plan.solve(Array1::from_elem(19, Real::NAN).view()),
        Err(DebyeError::NonFinite {
            name: "DMDW seed",
            ..
        })
    ));
    assert!(matches!(
        DmdwLanczosPlan::new(Array2::from_elem((2, 2), Real::INFINITY), 1),
        Err(DebyeError::NonFinite {
            name: "DMDW Lanczos matrix",
            ..
        })
    ));
    Ok(())
}

#[test]
fn lanczos_range_exclusion_matches_every_scalar_grid_transition() -> Result<(), DebyeError> {
    // Include a first-sample root (ignored by FEFF), exact midpoints, a last
    // sample root, two poles in one grid cell, and underflowing sign products.
    let mut cases = vec![
        (vec![-127.0], vec![0.0], 128.0, 256),
        (vec![0.0, 64.0, 128.0], vec![0.0; 3], 128.0, 256),
        (vec![0.125, 0.126], vec![0.0; 2], 128.0, 128),
        (vec![1.0e-180], vec![0.0], 1.0e-179, 389),
    ];
    for order in 1..=12 {
        let alpha = (0..order).map(|i| (i as Real - 4.2) * 3.7).collect();
        let beta = (0..order).map(|i| (i as Real * 0.73).sin()).collect();
        cases.push((alpha, beta, 40.0, 337 + order));
    }
    for (alpha, beta, limit, samples) in cases {
        let order = alpha.len();
        let alpha = Array1::from_vec(alpha);
        let beta = Array1::from_vec(beta);
        let steps = samples * order;
        let step = 2.0 * limit / steps as Real;
        let mut expected = Vec::new();
        let mut last: Option<(Real, Real)> = None;
        for index in 1..=steps {
            let x = -limit + step * index as Real;
            let value = dmdw_lanczos_s_polynomial(order, x, alpha.view(), beta.view())?;
            if let Some((previous_x, previous_value)) = last {
                if value == 0.0 {
                    expected.push(x.to_bits());
                } else if value * previous_value < 0.0 {
                    let ratio = previous_value.abs() / (previous_value.abs() + value.abs());
                    expected.push((ratio * (x - previous_x) + previous_x).to_bits());
                }
            }
            last = Some((x, value));
        }
        let spectrum = dmdw_lanczos_pole_spectrum_with_search(
            order,
            alpha.view(),
            beta.view(),
            limit,
            samples,
        )?;
        assert_eq!(
            spectrum
                .squared_angular_frequencies
                .mapv(Real::to_bits)
                .to_vec(),
            expected,
            "order {order}, limit {limit}"
        );
    }
    Ok(())
}

#[test]
fn lanczos_range_exclusion_preserves_overflow_and_repeated_root_errors() {
    let zeros = ndarray::arr1(&[0.0, 0.0]);
    let search = |alpha: [Real; 2], beta: Real, limit| {
        dmdw_lanczos_pole_spectrum_with_search(
            2,
            ndarray::aview1(&alpha),
            ndarray::aview1(&[0.0, beta]),
            limit,
            512,
        )
    };
    assert!(matches!(
        search([0.0, 0.0], 0.0, 8.0),
        Err(DebyeError::ZeroDmdwLanczosPoleDerivative {
            pole_index: 0,
            x: 0.0
        })
    ));
    for result in [
        search([0.0, 0.0], Real::MAX, 1.0),
        search([1.0e200, -1.0e200], 2.0, 1.0),
    ] {
        assert!(matches!(
            result,
            Err(DebyeError::NonFiniteOutput {
                name: "DMDW Lanczos S polynomial",
                ..
            })
        ));
    }
    assert!(matches!(
        dmdw_lanczos_pole_spectrum_with_search(2, zeros.view(), zeros.view(), Real::MAX, 512),
        Err(DebyeError::NonFinite {
            name: "DMDW Lanczos polynomial x",
            ..
        })
    ));
}
