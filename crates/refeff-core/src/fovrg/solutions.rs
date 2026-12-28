use super::*;

const FOVRG_FLAT_HANKEL_IMAGINARY_CUT: Real = 7.51;

#[derive(Debug, Clone)]
struct FovrgFlatHankelPair {
    decaying: ComplexVec,
    growing: ComplexVec,
}

/// Port of FEFF `FOVRG/dfovrg.f90` `flatv`: exact flat-potential propagation.
///
/// For a constant potential between two radii, FEFF solves the Dirac equation
/// analytically with spherical Bessel and Neumann functions. The returned
/// components are the values at `end_radius` implied by the initial components
/// at `start_radius`.
pub fn fovrg_flat_potential_propagate(
    input: FovrgFlatPotentialInput,
) -> Result<FovrgFlatPotentialPropagation, FovrgError> {
    flat_potential_step(input, &mut None)
}

fn flat_potential_step(
    input: FovrgFlatPotentialInput,
    previous: &mut Option<(Complex, [SphericalBesselValue; 2])>,
) -> Result<FovrgFlatPotentialPropagation, FovrgError> {
    validate_positive_finite("start_radius", input.start_radius)?;
    validate_positive_finite("end_radius", input.end_radius)?;
    validate_complex_input("large_component", 0, input.large_component)?;
    validate_complex_input("small_component", 0, input.small_component)?;
    validate_complex_input("energy", 0, input.energy)?;
    validate_complex_input("average_potential", 0, input.average_potential)?;
    validate_nonzero_kappa("kappa", 0, input.kappa)?;

    let energy_offset = input.energy - input.average_potential;
    let alpha_wave_offset = FEFF_FINE_STRUCTURE_ALPHA * energy_offset;
    let wave_number = (2.0 * energy_offset + alpha_wave_offset * alpha_wave_offset).sqrt();
    let start_argument = wave_number * input.start_radius;

    let (sign, large_l, small_l) = if input.kappa < 0 {
        let large_l = input.kappa.unsigned_abs() as usize - 1;
        (-1.0, large_l, large_l + 1)
    } else {
        let large_l = input.kappa as usize;
        (1.0, large_l, large_l - 1)
    };
    let max_l = large_l.max(small_l);
    let alpha_wave = wave_number * FEFF_FINE_STRUCTURE_ALPHA;
    let factor = sign * alpha_wave / (1.0 + (1.0 + alpha_wave * alpha_wave).sqrt());
    validate_nonzero_complex_denominator("flat_potential_factor", factor)?;

    if start_argument
        .im
        .abs()
        .max((wave_number * input.end_radius).im.abs())
        >= FOVRG_FLAT_HANKEL_IMAGINARY_CUT
    {
        return fovrg_flat_potential_propagate_hankel(
            input,
            wave_number,
            factor,
            large_l,
            small_l,
            max_l,
            start_argument,
        );
    }

    // Adjacent flat steps share a radius and a fixed kappa. Reuse its
    // Bessel table only if the wave argument, including signed zero, agrees.
    let start_bessel = match previous.take() {
        Some((argument, table))
            if argument.re.to_bits() == start_argument.re.to_bits()
                && argument.im.to_bits() == start_argument.im.to_bits() =>
        {
            table
        }
        _ => dirac_bessel(start_argument, [large_l, small_l])
            .map_err(|source| FovrgError::FlatPotentialBessel { source })?,
    };
    let amplitude_j = sign
        * wave_number
        * start_argument
        * (input.large_component * start_bessel[1].y
            - input.small_component * start_bessel[0].y / factor);
    let amplitude_y = sign
        * wave_number
        * start_argument
        * (input.small_component * start_bessel[0].j / factor
            - input.large_component * start_bessel[1].j);

    let end_argument = wave_number * input.end_radius;
    let end_bessel = dirac_bessel(end_argument, [large_l, small_l])
        .map_err(|source| FovrgError::FlatPotentialBessel { source })?;
    let large_component =
        input.end_radius * (end_bessel[0].j * amplitude_j + end_bessel[0].y * amplitude_y);
    let small_component =
        input.end_radius * factor * (end_bessel[1].j * amplitude_j + end_bessel[1].y * amplitude_y);

    *previous = Some((end_argument, end_bessel));
    validate_complex_result("flat_large_component", 0, large_component)?;
    validate_complex_result("flat_small_component", 0, small_component)?;
    Ok(FovrgFlatPotentialPropagation {
        large_component,
        small_component,
    })
}

fn fovrg_flat_potential_propagate_hankel(
    input: FovrgFlatPotentialInput,
    wave_number: Complex,
    factor: Complex,
    large_l: usize,
    small_l: usize,
    max_l: usize,
    start_argument: Complex,
) -> Result<FovrgFlatPotentialPropagation, FovrgError> {
    let start_hankel = fovrg_flat_hankel_pair(start_argument, max_l)?;
    let end_argument = wave_number * input.end_radius;
    let end_hankel = fovrg_flat_hankel_pair(end_argument, max_l)?;

    let scaled_large = input.large_component / input.start_radius;
    let scaled_small = input.small_component / input.start_radius / factor;
    let denominator = start_hankel.decaying[large_l] * start_hankel.growing[small_l]
        - start_hankel.growing[large_l] * start_hankel.decaying[small_l];
    validate_nonzero_complex_denominator("flat_hankel_denominator", denominator)?;

    let decaying_amplitude = (scaled_large * start_hankel.growing[small_l]
        - scaled_small * start_hankel.growing[large_l])
        / denominator;
    let growing_amplitude = (start_hankel.decaying[large_l] * scaled_small
        - start_hankel.decaying[small_l] * scaled_large)
        / denominator;
    validate_complex_result("flat_hankel_decaying_amplitude", 0, decaying_amplitude)?;
    validate_complex_result("flat_hankel_growing_amplitude", 0, growing_amplitude)?;

    let large_component = input.end_radius
        * (decaying_amplitude * end_hankel.decaying[large_l]
            + growing_amplitude * end_hankel.growing[large_l]);
    let small_component = input.end_radius
        * factor
        * (decaying_amplitude * end_hankel.decaying[small_l]
            + growing_amplitude * end_hankel.growing[small_l]);

    validate_complex_result("flat_large_component", 0, large_component)?;
    validate_complex_result("flat_small_component", 0, small_component)?;
    Ok(FovrgFlatPotentialPropagation {
        large_component,
        small_component,
    })
}

fn fovrg_flat_hankel_pair(
    argument: Complex,
    max_l: usize,
) -> Result<FovrgFlatHankelPair, FovrgError> {
    let (hankel, neumann) = crate::bessel::besjnh(argument, max_l)
        .map_err(|source| FovrgError::FlatPotentialBessel { source })?;
    let imaginary = Complex::new(0.0, 1.0);
    let growing = neumann
        .iter()
        .zip(hankel.j.iter())
        .map(|(&neumann, &bessel_j)| {
            if argument.im >= 0.0 {
                -neumann - imaginary * bessel_j
            } else {
                -neumann + imaginary * bessel_j
            }
        })
        .collect::<Vec<_>>();
    for (row, &value) in hankel.h.iter().enumerate() {
        validate_complex_result("flat_hankel_decaying", row, value)?;
    }
    for (row, &value) in growing.iter().enumerate() {
        validate_complex_result("flat_hankel_growing", row, value)?;
    }

    Ok(FovrgFlatHankelPair {
        decaying: hankel.h,
        growing: Array1::from_vec(growing),
    })
}

pub(super) fn correction_failed(corrected: Complex, predicted: Complex) -> bool {
    let change = FOVRG_INT_OUT_TEST * (corrected - predicted);
    let change_l1 = change.re.abs() + change.im.abs();
    let component_max = corrected.re.abs().max(corrected.im.abs());
    // ||z||∞ ≤ ||z||₂ ≤ ||z||₁. In two dimensions each bound is
    // within sqrt(2) of the Euclidean norm. Leave a further factor of
    // two for rounding on rejection and keep FEFF's test near the cutoff.
    if change_l1 <= component_max {
        return false;
    }
    if change_l1 > 4. * component_max {
        return true;
    }
    change.norm() > corrected.norm()
}

/// Port of FEFF `FOVRG/intout.f90`: outward Dirac radial integration.
///
/// FEFF starts with a six-point Runge-Kutta bootstrap, converts those
/// derivatives to Milne history values, then advances the inhomogeneous Dirac
/// system with predictor-corrector iterations. Rows after `last_index` are
/// zero-filled like FEFF's `max0+1:np` cleanup.
pub fn fovrg_outward_integrate(
    input: FovrgOutwardIntegrationInput<'_>,
) -> Result<FovrgOutwardIntegration, FovrgError> {
    validate_outward_integration_input(&input)?;
    outward_integrate_validated(input)
}

fn outward_integrate_validated(
    input: FovrgOutwardIntegrationInput<'_>,
) -> Result<FovrgOutwardIntegration, FovrgError> {
    let ccl = input.speed_of_light + input.speed_of_light;
    let kappa = input.kappa as Real;
    let energy_over_light = input.energy / input.speed_of_light;
    let exp_half_step = (input.step / 2.0).exp();
    let mut large_component = Array1::<Complex>::zeros(input.active_len);
    let mut small_component = Array1::<Complex>::zeros(input.active_len);
    large_component[input.start_index] = input.initial_large_component;
    small_component[input.start_index] = input.initial_small_component;

    let mut large_derivative = [Complex::new(0.0, 0.0); FOVRG_INT_OUT_HISTORY];
    let mut small_derivative = [Complex::new(0.0, 0.0); FOVRG_INT_OUT_HISTORY];
    let grid_terms = |row| fovrg_outward_grid_terms(&input, row, energy_over_light, ccl);
    let mut current = input.start_index;
    let mut history_index = 0usize;
    let mut difficult_iterations = 0usize;

    let (f, g, c3) = grid_terms(current)?;
    large_derivative[history_index] = input.step
        * (g * small_component[current] - kappa * large_component[current]
            + input.small_exchange[current]);
    small_derivative[history_index] = input.step
        * (kappa * small_component[current]
            - (f - c3) * large_component[current]
            - input.large_exchange[current]);

    while current < input.last_index {
        let midpoint =
            fovrg_outward_midpoint_terms(&input, current, energy_over_light, ccl, exp_half_step)?;
        let mut large_trial = large_component[current] + 0.5 * large_derivative[history_index];
        let mut small_trial = small_component[current] + 0.5 * small_derivative[history_index];
        let large_derivative_2 =
            input.step * (midpoint.g * small_trial - kappa * large_trial + midpoint.small_exchange);
        let small_derivative_2 = input.step
            * (kappa * small_trial
                - (midpoint.f - midpoint.c3) * large_trial
                - midpoint.large_exchange);
        large_trial += F77_REAL_HALF * (large_derivative_2 - large_derivative[history_index]);
        small_trial += F77_REAL_HALF * (small_derivative_2 - small_derivative[history_index]);
        let large_derivative_3 =
            input.step * (midpoint.g * small_trial - kappa * large_trial + midpoint.small_exchange);
        let small_derivative_3 = input.step
            * (kappa * small_trial
                - (midpoint.f - midpoint.c3) * large_trial
                - midpoint.large_exchange);
        large_trial += large_derivative_3 - F77_REAL_HALF * large_derivative_2;
        small_trial += small_derivative_3 - F77_REAL_HALF * small_derivative_2;

        current += 1;
        history_index += 1;
        let (f, g, c3) = grid_terms(current)?;
        let large_derivative_4 =
            input.step * (g * small_trial - kappa * large_trial + input.small_exchange[current]);
        let small_derivative_4 = input.step
            * (kappa * small_trial - (f - c3) * large_trial - input.large_exchange[current]);
        large_component[current] = large_component[current - 1]
            + (large_derivative[history_index - 1]
                + F77_REAL_TWO * (large_derivative_2 + large_derivative_3)
                + large_derivative_4)
                / F77_REAL_SIX;
        small_component[current] = small_component[current - 1]
            + (small_derivative[history_index - 1]
                + F77_REAL_TWO * (small_derivative_2 + small_derivative_3)
                + small_derivative_4)
                / F77_REAL_SIX;
        large_derivative[history_index] = input.step
            * (g * small_component[current] - kappa * large_component[current]
                + input.small_exchange[current]);
        small_derivative[history_index] = input.step
            * (kappa * small_component[current]
                - (f - c3) * large_component[current]
                - input.large_exchange[current]);

        if history_index + 1 >= FOVRG_INT_OUT_HISTORY {
            break;
        }
    }

    if current < input.last_index {
        for row in 0..FOVRG_INT_OUT_HISTORY {
            large_derivative[row] /= input.step;
            small_derivative[row] /= input.step;
        }

        let a1 = input.step * F77_REAL_THREE_POINT_THREE;
        let a2 = -input.step * F77_REAL_FOUR_POINT_TWO;
        let a3 = input.step * F77_REAL_SEVEN_POINT_EIGHT;
        let a4 = input.step * F77_REAL_FOURTEEN_OVER_FORTY_FIVE;
        let a5 = input.step * F77_REAL_SIXTY_FOUR_OVER_FORTY_FIVE;
        let a6 = input.step * F77_REAL_TWENTY_FOUR_OVER_FORTY_FIVE;

        for row in (input.start_index + FOVRG_INT_OUT_HISTORY - 1)..input.last_index {
            let mut predicted_large = large_component[row - 5]
                + a1 * (large_derivative[5] + large_derivative[1])
                + a2 * (large_derivative[4] + large_derivative[2])
                + a3 * large_derivative[3];
            let mut predicted_small = small_component[row - 5]
                + a1 * (small_derivative[5] + small_derivative[1])
                + a2 * (small_derivative[4] + small_derivative[2])
                + a3 * small_derivative[3];
            let corrected_large_base = large_component[row - 3]
                + a4 * large_derivative[2]
                + a5 * (large_derivative[5] + large_derivative[3])
                + a6 * large_derivative[4];
            let corrected_small_base = small_component[row - 3]
                + a4 * small_derivative[2]
                + a5 * (small_derivative[5] + small_derivative[3])
                + a6 * small_derivative[4];

            large_derivative.copy_within(1..FOVRG_INT_OUT_HISTORY, 0);
            small_derivative.copy_within(1..FOVRG_INT_OUT_HISTORY, 0);

            let next = row + 1;
            // Only the Runge-Kutta bootstrap uses midpoints. Preserve the interval
            // and C3 denominator checks for the remaining Milne steps.
            if input.c3_scale == 0 {
                validate_nonzero_denominator(
                    "outward_radius_interval",
                    input.radii[next] - input.radii[row],
                )?;
            } else {
                fovrg_outward_midpoint_terms(&input, row, energy_over_light, ccl, exp_half_step)?;
            }
            let (f, g, c3) = grid_terms(next)?;
            let mut retry_count = 0usize;
            loop {
                large_derivative[5] =
                    g * predicted_small - kappa * predicted_large + input.small_exchange[next];
                small_derivative[5] = kappa * predicted_small
                    - (f - c3) * predicted_large
                    - input.large_exchange[next];
                large_component[next] = corrected_large_base + a4 * large_derivative[5];
                small_component[next] = corrected_small_base + a4 * small_derivative[5];

                if correction_failed(large_component[next], predicted_large)
                    || correction_failed(small_component[next], predicted_small)
                {
                    if retry_count < 40 {
                        predicted_large = large_component[next];
                        predicted_small = small_component[next];
                        retry_count += 1;
                    } else {
                        difficult_iterations += 1;
                        break;
                    }
                } else {
                    break;
                }
            }
        }
    }

    for row in 0..input.active_len {
        validate_complex_result("large_component", row, large_component[row])?;
        validate_complex_result("small_component", row, small_component[row])?;
    }

    Ok(FovrgOutwardIntegration {
        large_component,
        small_component,
        difficult_iterations,
    })
}

/// Port of FEFF `FOVRG/solout.f90`: regular solution integrated outward.
///
/// FEFF builds the origin power-series coefficients, integrates from the
/// origin through `min(jri, iwkb)` with `intout`, then uses exact flat-potential
/// propagation to reach `max0`. The returned arrays follow FEFF's zero-fill
/// convention after `last_index`.
pub fn fovrg_outgoing_solution(
    input: FovrgOutgoingSolutionInput<'_>,
) -> Result<FovrgOutgoingSolution, FovrgError> {
    validate_outgoing_solution_input(&input)?;
    outgoing_solution_validated(input)
}

fn outgoing_solution_validated(
    input: FovrgOutgoingSolutionInput<'_>,
) -> Result<FovrgOutgoingSolution, FovrgError> {
    let mut large_coefficients = Array1::<Complex>::zeros(
        input
            .potential_coefficients
            .len()
            .max(input.coefficient_count),
    );
    let mut small_coefficients = Array1::<Complex>::zeros(
        input
            .potential_coefficients
            .len()
            .max(input.coefficient_count),
    );
    let mut initial_small_coefficient = input.initial_small_coefficient;
    if input.potential_coefficients[0].re < 0.0 {
        if input.kappa > 0 {
            validate_nonzero_complex_denominator(
                "solout_point_nucleus_large_denominator",
                input.potential_coefficients[0],
            )?;
            initial_small_coefficient = -input.initial_large_coefficient
                * (input.kappa as Real + input.origin_power)
                / input.potential_coefficients[0];
        } else if input.kappa < 0 {
            let denominator = input.kappa as Real - input.origin_power;
            validate_nonzero_denominator("solout_point_nucleus_small_denominator", denominator)?;
            initial_small_coefficient =
                -input.initial_large_coefficient * input.potential_coefficients[0] / denominator;
        }
    }

    large_coefficients[0] = input.initial_large_coefficient;
    small_coefficients[0] = initial_small_coefficient;
    for coefficient in 1..input.coefficient_count {
        large_coefficients[coefficient] = input.large_exchange_coefficients[coefficient - 1];
        small_coefficients[coefficient] = input.small_exchange_coefficients[coefficient - 1];
    }

    let energy_over_light = input.energy / input.speed_of_light;
    if input.c3_scale == 0 {
        fovrg_desclaux_origin_series(
            input,
            &mut large_coefficients,
            &mut small_coefficients,
            energy_over_light,
        )?;
    } else {
        fovrg_relativistic_origin_series(
            input,
            &mut large_coefficients,
            &mut small_coefficients,
            energy_over_light,
        )?;
    }

    let (initial_large_component, initial_small_component) =
        fovrg_origin_components(input, large_coefficients.view(), small_coefficients.view());
    let flat_start_index = input.radial_match_index.min(input.wkb_index);
    // SOLOUT already checked every shared input, including all radial
    // tables and the integration limits. Only the origin values are new.
    validate_complex_input("initial_large_component", 0, initial_large_component)?;
    validate_complex_input("initial_small_component", 0, initial_small_component)?;
    let integrated = outward_integrate_validated(FovrgOutwardIntegrationInput {
        initial_large_component,
        initial_small_component,
        energy: input.energy,
        potential: input.potential,
        potential_coefficients: input.potential_coefficients,
        large_exchange: input.large_exchange,
        small_exchange: input.small_exchange,
        c3_potential: input.c3_potential,
        radii: input.radii,
        speed_of_light: input.speed_of_light,
        step: input.step,
        kappa: input.kappa,
        c3_scale: input.c3_scale,
        start_index: 0,
        last_index: flat_start_index,
        active_len: input.active_len,
    })?;
    let mut large_component = integrated.large_component;
    let mut small_component = integrated.small_component;

    let mut previous = None;
    for row in flat_start_index..input.last_index {
        let average_potential = fovrg_solout_average_potential(input, row)?;
        let propagated = flat_potential_step(
            FovrgFlatPotentialInput {
                start_radius: input.radii[row],
                end_radius: input.radii[row + 1],
                large_component: large_component[row],
                small_component: small_component[row],
                energy: input.energy,
                average_potential,
                kappa: input.kappa,
            },
            &mut previous,
        )?;
        large_component[row + 1] = propagated.large_component;
        small_component[row + 1] = propagated.small_component;
    }

    // Both integration and flat propagation check their output rows.
    for coefficient in 0..input.coefficient_count {
        validate_complex_result(
            "large_coefficients",
            coefficient,
            large_coefficients[coefficient],
        )?;
        validate_complex_result(
            "small_coefficients",
            coefficient,
            small_coefficients[coefficient],
        )?;
    }

    Ok(FovrgOutgoingSolution {
        large_component,
        small_component,
        large_coefficients,
        small_coefficients,
        difficult_iterations: integrated.difficult_iterations,
    })
}

/// Port of FEFF `FOVRG/solin.f90`: irregular solution integrated inward.
///
/// FEFF seeds the outer region from spherical Hankel functions, propagates
/// through the flat-potential interval, then integrates the inhomogeneous
/// Dirac system inward to the first radial point. Coefficients after the first
/// origin term are zero-filled to match `solin`.
pub fn fovrg_inward_solution(
    input: FovrgInwardSolutionInput<'_>,
) -> Result<FovrgInwardSolution, FovrgError> {
    validate_inward_solution_input(&input)?;
    inward_solution_validated(input)
}

fn inward_solution_validated(
    input: FovrgInwardSolutionInput<'_>,
) -> Result<FovrgInwardSolution, FovrgError> {
    let ccl = input.speed_of_light + input.speed_of_light;
    let flat_start_index = input.radial_match_index.min(input.wkb_index);
    let derivative_energy = input.energy / input.speed_of_light;
    let mut large_component = Array1::<Complex>::zeros(input.active_len);
    let mut small_component = Array1::<Complex>::zeros(input.active_len);
    let mut large_coefficients = Array1::<Complex>::zeros(input.coefficient_count);
    let mut small_coefficients = Array1::<Complex>::zeros(input.coefficient_count);
    let mut large_derivative = [Complex::new(0.0, 0.0); FOVRG_INT_OUT_HISTORY];
    let mut small_derivative = [Complex::new(0.0, 0.0); FOVRG_INT_OUT_HISTORY];

    let match_potential = input.speed_of_light * input.potential[input.radial_match_index + 1];
    let energy_offset = input.energy - match_potential;
    let alpha_wave_offset = FEFF_FINE_STRUCTURE_ALPHA * energy_offset;
    let wave_number = (2.0 * energy_offset + alpha_wave_offset * alpha_wave_offset).sqrt();
    let large_l = if input.kappa < 0 {
        input.kappa.unsigned_abs() as usize - 1
    } else {
        input.kappa as usize
    };
    let small_l = if input.kappa < 0 {
        large_l + 1
    } else {
        large_l - 1
    };
    let sign = if input.kappa > 0 { 1.0 } else { -1.0 };
    let alpha_wave = wave_number * FEFF_FINE_STRUCTURE_ALPHA;
    let factor = sign * alpha_wave / (1.0 + (1.0 + alpha_wave * alpha_wave).sqrt());
    let normalization_denominator = (1.0 + factor * factor).sqrt();
    validate_nonzero_complex_denominator("inward_hankel_normalization", normalization_denominator)?;
    let normalization = Complex::new(1.0, 0.0) / normalization_denominator;
    // C3 needs its denominator checked in increasing radial order. In
    // the ordinary case each term is used once, so compute it in place.
    let terms = |row| fovrg_inward_grid_terms(&input, row, derivative_energy, ccl);
    let prepared = (input.c3_scale != 0)
        .then(|| {
            (0..=input.last_index)
                .map(terms)
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?;
    let grid_terms = |row| match &prepared {
        Some(table) => Ok(table[row]),
        None => terms(row),
    };

    for row in input.radial_match_index..=input.last_index {
        let argument = wave_number * input.radii[row];
        let [large, small] = dirac_hankel(argument, [large_l, small_l])
            .map_err(|source| FovrgError::FlatPotentialBessel { source })?;
        large_component[row] = large.h * input.radii[row] * normalization;
        small_component[row] = small.h * input.radii[row] * normalization * factor;

        if let Some(history_slot) = fovrg_inward_history_slot(flat_start_index, row) {
            let (f, g, c3) = grid_terms(row)?;
            let (large, small) = fovrg_inward_derivatives_from_terms(
                row,
                f,
                g,
                c3,
                input.kappa,
                Complex::new(0.0, 0.0),
                Complex::new(0.0, 0.0),
                large_component[row],
                small_component[row],
            )?;
            large_derivative[history_slot] = large;
            small_derivative[history_slot] = small;
        }
    }

    let mut previous = None;
    for row in (flat_start_index..input.radial_match_index).rev() {
        let mut average_potential = fovrg_solin_average_potential(input, row)?;
        if input.c3_scale > 0 {
            let radius_average = (input.radii[row] + input.radii[row + 1]) / 2.0;
            let denominator = radius_average.powi(3)
                * (ccl + (input.energy - average_potential) / input.speed_of_light).powi(2);
            validate_nonzero_complex_denominator("solin_c3_flat_denominator", denominator)?;
            average_potential += (input.c3_scale as Real) * input.speed_of_light / denominator
                * (input.c3_potential[row] + input.c3_potential[row + 1])
                / 2.0;
        }

        let propagated = flat_potential_step(
            FovrgFlatPotentialInput {
                start_radius: input.radii[row + 1],
                end_radius: input.radii[row],
                large_component: large_component[row + 1],
                small_component: small_component[row + 1],
                energy: input.energy,
                average_potential,
                kappa: input.kappa,
            },
            &mut previous,
        )?;
        large_component[row] = propagated.large_component;
        small_component[row] = propagated.small_component;

        if let Some(history_slot) = fovrg_inward_history_slot(flat_start_index, row) {
            let (f, g, c3) = grid_terms(row)?;
            let (large, small) = fovrg_inward_derivatives_from_terms(
                row,
                f,
                g,
                c3,
                input.kappa,
                input.large_exchange[row],
                input.small_exchange[row],
                large_component[row],
                small_component[row],
            )?;
            large_derivative[history_slot] = large;
            small_derivative[history_slot] = small;
        }
    }

    let a1 = input.step * F77_REAL_THREE_POINT_THREE;
    let a2 = -input.step * F77_REAL_FOUR_POINT_TWO;
    let a3 = input.step * F77_REAL_SEVEN_POINT_EIGHT;
    let a4 = input.step * F77_REAL_FOURTEEN_OVER_FORTY_FIVE;
    let a5 = input.step * F77_REAL_SIXTY_FOUR_OVER_FORTY_FIVE;
    let a6 = input.step * F77_REAL_TWENTY_FOUR_OVER_FORTY_FIVE;
    let mut difficult_iterations = 0usize;

    for row in (1..=flat_start_index).rev() {
        let mut predicted_large = large_component[row + 5]
            + a1 * (large_derivative[5] + large_derivative[1])
            + a2 * (large_derivative[4] + large_derivative[2])
            + a3 * large_derivative[3];
        let mut predicted_small = small_component[row + 5]
            + a1 * (small_derivative[5] + small_derivative[1])
            + a2 * (small_derivative[4] + small_derivative[2])
            + a3 * small_derivative[3];
        let corrected_large_base = large_component[row + 3]
            + a4 * large_derivative[2]
            + a5 * (large_derivative[5] + large_derivative[3])
            + a6 * large_derivative[4];
        let corrected_small_base = small_component[row + 3]
            + a4 * small_derivative[2]
            + a5 * (small_derivative[5] + small_derivative[3])
            + a6 * small_derivative[4];

        large_derivative.copy_within(1..FOVRG_INT_OUT_HISTORY, 0);
        small_derivative.copy_within(1..FOVRG_INT_OUT_HISTORY, 0);

        let next = row - 1;
        let (f, g, c3) = grid_terms(next)?;
        let mut retry_count = 0usize;
        loop {
            let (large, small) = fovrg_inward_derivatives_from_terms(
                next,
                f,
                g,
                c3,
                input.kappa,
                input.large_exchange[next],
                input.small_exchange[next],
                predicted_large,
                predicted_small,
            )?;
            large_derivative[5] = large;
            small_derivative[5] = small;
            large_component[next] = corrected_large_base + a4 * large_derivative[5];
            small_component[next] = corrected_small_base + a4 * small_derivative[5];

            if correction_failed(large_component[next], predicted_large)
                || correction_failed(small_component[next], predicted_small)
            {
                if retry_count < 40 {
                    predicted_large = large_component[next];
                    predicted_small = small_component[next];
                    retry_count += 1;
                } else {
                    difficult_iterations += 1;
                    break;
                }
            } else {
                break;
            }
        }
    }

    let origin_scale = input.radii[0].powf(-input.origin_power);
    large_coefficients[0] = large_component[0] * origin_scale;
    small_coefficients[0] = small_component[0] * origin_scale;

    for row in 0..input.active_len {
        validate_complex_result("large_component", row, large_component[row])?;
        validate_complex_result("small_component", row, small_component[row])?;
    }
    for coefficient in 0..input.coefficient_count {
        validate_complex_result(
            "large_coefficients",
            coefficient,
            large_coefficients[coefficient],
        )?;
        validate_complex_result(
            "small_coefficients",
            coefficient,
            small_coefficients[coefficient],
        )?;
    }

    Ok(FovrgInwardSolution {
        large_component,
        small_component,
        large_coefficients,
        small_coefficients,
        difficult_iterations,
    })
}

/// Port of FEFF `FOVRG/wfirdc.f90`: initial photoelectron orbital assembly.
///
/// FEFF builds the point-nucleus mesh, derives origin powers and normalization
/// factors for the bound orbitals plus the target photoelectron, constructs the
/// direct potential development, then solves the regular or irregular radial
/// Dirac equation through `solout` or `solin`.
pub fn fovrg_initial_photoelectron(
    input: FovrgInitialPhotoelectronInput<'_>,
) -> Result<FovrgInitialPhotoelectron, FovrgError> {
    let setup = prepare_photoelectron(input)?;
    let solution = setup.integrate(
        input.energy,
        input.wkb_index,
        (
            input.initial_large_coefficient,
            input.initial_small_coefficient,
        ),
        input.c3_potential,
    )?;
    Ok(FovrgInitialPhotoelectron {
        large_component: solution.large_component,
        small_component: solution.small_component,
        large_coefficients: solution.large_coefficients,
        small_coefficients: solution.small_coefficients,
        origin_powers: setup.origin_powers,
        normalization: setup.normalization,
        orbital_lengths: setup.orbital_lengths,
        nuclear_potential: setup.nuclear_potential,
        direct_potential: setup.direct_potential,
        potential_coefficients: setup.potential_coefficients,
        retained_len: setup.retained_len,
        target_last_index: setup.target_last_index,
        difficult_iterations: solution.difficult_iterations,
    })
}

struct PhotoelectronSetup {
    origin_powers: Array1<Real>,
    normalization: Array1<Real>,
    orbital_lengths: Array1<usize>,
    nuclear_potential: FovrgNuclearPotential,
    direct_potential: ComplexVec,
    potential_coefficients: ComplexVec,
    retained_len: usize,
    target_last_index: usize,
    zero_exchange: ComplexVec,
    zero_exchange_coefficients: ComplexVec,
    regular_coefficients: Option<(Complex, Complex)>,
    target_kappa: i32,
    muffin_tin_radius: Real,
    speed_of_light: Real,
    step: Real,
    c3_scale: i32,
    radial_match_index: usize,
    coefficient_count: usize,
}

fn prepare_photoelectron(
    input: FovrgInitialPhotoelectronInput<'_>,
) -> Result<PhotoelectronSetup, FovrgError> {
    validate_initial_photoelectron_input(&input)?;

    let nuclear_potential = fovrg_nuclear_potential(FovrgNuclearPotentialInput {
        nuclear_charge: input.nuclear_charge,
        step: input.step,
        // WFIRDC evaluates nz * exp(-8.8) as REAL before assigning dr1.
        first_radius_times_charge: Real::from(input.nuclear_charge as f32 * (-8.8_f32).exp()),
        radial_count: input.active_len,
        coefficient_count: FOVRG_ORIGIN_COEFFICIENTS,
    })?;
    let first_radius = nuclear_potential.radii[0];
    let target_index = input.orbital_count - 1;
    let relativistic_shift = (input.nuclear_charge / input.speed_of_light).powi(2);

    let mut origin_powers = Array1::<Real>::zeros(input.orbital_count);
    let mut normalization = Array1::<Real>::zeros(input.orbital_count);
    for orbital in 0..input.orbital_count {
        let kappa = input.kappa[orbital];
        let mut radicand = (kappa * kappa) as Real - relativistic_shift;
        if orbital == target_index {
            radicand += (kappa + 1) as Real * input.c3_scale as Real;
        }
        if radicand < 0.0 {
            return Err(FovrgError::NegativeRadicand {
                name: "origin_power",
                row: orbital,
                value: radicand,
            });
        }

        origin_powers[orbital] = radicand.sqrt();
        normalization[orbital] =
            first_radius.powf(origin_powers[orbital] - kappa.unsigned_abs() as Real);
    }
    if input.irregular {
        origin_powers[target_index] = -origin_powers[target_index];
        validate_nonzero_finite("target_normalization", normalization[target_index])?;
        normalization[target_index] = 1.0 / normalization[target_index];
    }

    let direct_potential = Array1::from_iter((0..input.active_len).map(|row| {
        if row < input.radial_match_index {
            input.exchange_correlation_potential[row] / input.speed_of_light
        } else {
            input.exchange_correlation_potential[input.radial_match_index + 1]
                / input.speed_of_light
        }
    }));
    for (row, &potential) in direct_potential.iter().enumerate() {
        validate_complex_input("potential", row, potential)?;
    }
    let zero_exchange = Array1::<Complex>::zeros(input.active_len);
    let zero_exchange_coefficients = Array1::<Complex>::zeros(FOVRG_ORIGIN_COEFFICIENTS);
    let potential_development = fovrg_potential_development(FovrgPotentialDevelopmentInput {
        nuclear_coefficients: nuclear_potential.development_coefficients.view(),
        large_coefficients: input.bound_large_coefficients,
        small_coefficients: input.bound_small_coefficients,
        electron_counts: input.electron_counts,
        kappa: input.kappa,
        normalization: normalization.view(),
        radii: nuclear_potential.radii.view(),
        speed_of_light: input.speed_of_light,
        coefficient_count: input.coefficient_count,
        orbital_count: input.orbital_count,
    })?;
    let mut potential_coefficients = potential_development.potential_coefficients;
    let nucleus_row = nuclear_potential.nucleus_index - 1;
    potential_coefficients[1] += (input.exchange_correlation_potential[nucleus_row]
        - nuclear_potential.potential[nucleus_row])
        / input.speed_of_light;

    let retained_len =
        fovrg_photoelectron_retained_len(input.step, input.active_len, input.radial_match_index)?;
    let mut orbital_lengths = input.orbital_lengths.to_owned();
    orbital_lengths[target_index] = orbital_lengths[target_index].min(retained_len);
    let target_last_index = orbital_lengths[target_index] - 1;
    let regular_coefficients = if input.irregular {
        None
    } else {
        // Potential development checked the other coefficients. Only the
        // valence correction changed this one.
        validate_complex_input("potential_coefficients", 1, potential_coefficients[1])?;
        Some(fovrg_regular_initial_coefficients(
            input.nuclear_charge,
            input.speed_of_light,
            input.kappa[target_index],
            origin_powers[target_index],
        )?)
    };
    Ok(PhotoelectronSetup {
        origin_powers,
        normalization,
        orbital_lengths,
        nuclear_potential,
        direct_potential,
        potential_coefficients,
        retained_len,
        target_last_index,
        zero_exchange,
        zero_exchange_coefficients,
        regular_coefficients,
        target_kappa: input.kappa[target_index],
        muffin_tin_radius: input.muffin_tin_radius,
        speed_of_light: input.speed_of_light,
        step: input.step,
        c3_scale: input.c3_scale,
        radial_match_index: input.radial_match_index,
        coefficient_count: input.coefficient_count,
    })
}

impl PhotoelectronSetup {
    fn integrate(
        &self,
        energy: Complex,
        wkb_index: usize,
        boundary: (Complex, Complex),
        c3_potential: ArrayView1<'_, Complex>,
    ) -> Result<FovrgInitialPhotoelectronRadialSolution, FovrgError> {
        let (initial_large_coefficient, initial_small_coefficient) =
            self.regular_coefficients.unwrap_or(boundary);
        let origin_power = self.origin_powers[self.origin_powers.len() - 1];
        let active_len = self.nuclear_potential.radii.len();
        // The prepared grid has checked radii, direct potential, C3
        // and zero exchange. Recheck the energy-dependent WKB range
        // and boundary values for each integration.
        let solution = if self.regular_coefficients.is_none() {
            let input = FovrgInwardSolutionInput {
                initial_large_coefficient,
                initial_small_coefficient,
                energy,
                origin_power,
                kappa: self.target_kappa,
                muffin_tin_radius: self.muffin_tin_radius,
                potential: self.direct_potential.view(),
                large_exchange: self.zero_exchange.view(),
                small_exchange: self.zero_exchange.view(),
                c3_potential,
                radii: self.nuclear_potential.radii.view(),
                speed_of_light: self.speed_of_light,
                step: self.step,
                c3_scale: self.c3_scale,
                radial_match_index: self.radial_match_index,
                last_index: self.target_last_index,
                wkb_index,
                coefficient_count: self.coefficient_count,
                active_len,
            };
            validate_inward_solution_parameters(&input)?;
            let solution = inward_solution_validated(input)?;
            let mut large_coefficients = Array1::<Complex>::zeros(FOVRG_ORIGIN_COEFFICIENTS);
            let mut small_coefficients = Array1::<Complex>::zeros(FOVRG_ORIGIN_COEFFICIENTS);
            for coefficient in 0..solution.large_coefficients.len() {
                large_coefficients[coefficient] = solution.large_coefficients[coefficient];
                small_coefficients[coefficient] = solution.small_coefficients[coefficient];
            }
            FovrgInitialPhotoelectronRadialSolution {
                large_component: solution.large_component,
                small_component: solution.small_component,
                large_coefficients,
                small_coefficients,
                difficult_iterations: solution.difficult_iterations,
            }
        } else {
            let input = FovrgOutgoingSolutionInput {
                initial_large_coefficient,
                initial_small_coefficient,
                energy,
                origin_power,
                kappa: self.target_kappa,
                muffin_tin_radius: self.muffin_tin_radius,
                potential: self.direct_potential.view(),
                potential_coefficients: self.potential_coefficients.view(),
                large_exchange: self.zero_exchange.view(),
                small_exchange: self.zero_exchange.view(),
                large_exchange_coefficients: self.zero_exchange_coefficients.view(),
                small_exchange_coefficients: self.zero_exchange_coefficients.view(),
                c3_potential,
                radii: self.nuclear_potential.radii.view(),
                speed_of_light: self.speed_of_light,
                step: self.step,
                c3_scale: self.c3_scale,
                radial_match_index: self.radial_match_index,
                last_index: self.target_last_index,
                wkb_index,
                coefficient_count: self.coefficient_count,
                active_len,
            };
            validate_outgoing_solution_parameters(&input)?;
            let solution = outgoing_solution_validated(input)?;
            FovrgInitialPhotoelectronRadialSolution {
                large_component: solution.large_component,
                small_component: solution.small_component,
                large_coefficients: solution.large_coefficients,
                small_coefficients: solution.small_coefficients,
                difficult_iterations: solution.difficult_iterations,
            }
        };

        // The inward and outgoing solvers return checked radial components.
        for coefficient in 0..FOVRG_ORIGIN_COEFFICIENTS {
            validate_complex_result(
                "photoelectron_large_coefficients",
                coefficient,
                solution.large_coefficients[coefficient],
            )?;
            validate_complex_result(
                "photoelectron_small_coefficients",
                coefficient,
                solution.small_coefficients[coefficient],
            )?;
        }

        Ok(solution)
    }
}

/// Port of the orbital bookkeeping in FEFF `FOVRG/inmuac.f90`.
///
/// FEFF normally calls `getorb` before this point to obtain occupations and
/// quantum numbers. This helper covers the deterministic `inmuac` work after
/// that: find each bound orbital's last tabulated row, flag open shells, count
/// target-kappa matches, subtract valence occupations for exchange, and append
/// the photoelectron kappa slot.
pub fn fovrg_orbital_setup(
    input: FovrgOrbitalSetupInput<'_>,
) -> Result<FovrgOrbitalSetup, FovrgError> {
    validate_orbital_setup_input(&input)?;
    orbital_setup_from_validated(input)
}

fn orbital_setup_from_validated(
    input: FovrgOrbitalSetupInput<'_>,
) -> Result<FovrgOrbitalSetup, FovrgError> {
    let mut orbital_lengths = Array1::<usize>::zeros(input.bound_orbital_count + 1);
    let mut kappa = Array1::<i32>::zeros(input.bound_orbital_count + 1);
    let mut core_counts = Array1::<Real>::zeros(input.bound_orbital_count);
    let mut open_shell = Array1::<bool>::from_elem(input.bound_orbital_count, false);
    let mut matching_kappa_count = 0usize;

    for orbital in 0..input.bound_orbital_count {
        let length = (0..input.active_len)
            .rev()
            .find(|&row| {
                input.bound_large_components[(row, orbital)].abs() >= FOVRG_BOUND_ORBITAL_THRESHOLD
                    || input.bound_small_components[(row, orbital)].abs()
                        >= FOVRG_BOUND_ORBITAL_THRESHOLD
            })
            .map_or(0, |row| row + 1);
        validate_count_at_least("orbital_length", length, 1)?;
        orbital_lengths[orbital] = length;

        kappa[orbital] = input.kappa[orbital];
        core_counts[orbital] = input.electron_counts[orbital] - input.valence_counts[orbital];
        validate_real_result("core_counts", orbital, core_counts[orbital])?;
        open_shell[orbital] =
            input.electron_counts[orbital] < 2.0 * input.kappa[orbital].unsigned_abs() as Real;
        if input.target_kappa == input.kappa[orbital] {
            matching_kappa_count += 1;
        }
    }
    kappa[input.bound_orbital_count] = input.target_kappa;

    Ok(FovrgOrbitalSetup {
        orbital_lengths,
        kappa,
        core_counts,
        open_shell,
        matching_kappa_count,
    })
}

/// Port of FEFF `FOVRG/dfovrg.f90`: Dirac photoelectron radial solver.
///
/// The solver first flattens the interstitial potentials, computes FEFF's WKB
/// switch point, builds the initial photoelectron orbital through
/// [`fovrg_initial_photoelectron`], and optionally runs the nonlocal exchange
/// update loop before returning the muffin-tin values.
pub fn fovrg_dirac_solver(
    input: FovrgDiracSolverInput<'_>,
) -> Result<FovrgDiracSolution, FovrgError> {
    fovrg_dirac_solver_with_optional_c3_potential(input, None)
}

/// Run [`fovrg_dirac_solver`] with a caller-supplied C3 correction potential.
///
/// This is useful for callers that solve several energies on the same
/// potential, kappa, and radial grid. The C3 vector is independent of the
/// contour energy and can be built once with
/// [`fovrg_dirac_solver_c3_potential`] before repeated regular/irregular
/// solves.
pub fn fovrg_dirac_solver_with_c3_potential(
    input: FovrgDiracSolverInput<'_>,
    c3_potential: ArrayView1<'_, Complex>,
) -> Result<FovrgDiracSolution, FovrgError> {
    fovrg_dirac_solver_with_optional_c3_potential(input, Some(c3_potential))
}

/// Build the C3 correction potential used by [`fovrg_dirac_solver`].
///
/// The returned vector includes the same interstitial flattening and
/// `c3_scale == 0` short-circuit as the solver itself.
pub fn fovrg_dirac_solver_c3_potential(
    input: FovrgDiracSolverInput<'_>,
) -> Result<ComplexVec, FovrgError> {
    let active_len = fovrg_dirac_active_len(input.step, input.radii.len())?;
    validate_dirac_solver_input(&input, active_len)?;
    let exchange_correlation_potential =
        fovrg_dirac_flattened_exchange_correlation_potential(&input);
    fovrg_dirac_solver_c3_potential_from_flattened(
        &input,
        active_len,
        exchange_correlation_potential.view(),
        None,
    )
}

/// Fixed radial tables for one angular channel and integration direction.
/// The energy, WKB cutoff and muffin-tin boundary remain specific to each solve.
pub struct FovrgLocalDirac {
    initial: PhotoelectronSetup,
    c3_potential: ComplexVec,
    target_len: usize,
    match_radius: Real,
    flat_potential: Complex,
}

/// Radial components and diagnostics without the full exchange and orbital tables.
#[derive(Debug, PartialEq)]
pub struct FovrgRadialSolution {
    pub large_component: ComplexVec,
    pub small_component: ComplexVec,
    pub muffin_tin_large_component: Complex,
    pub muffin_tin_small_component: Complex,
    pub wkb_index: usize,
    pub iteration_count: usize,
    pub difficult_iterations: usize,
}

impl From<FovrgDiracSolution> for FovrgRadialSolution {
    fn from(solution: FovrgDiracSolution) -> Self {
        Self {
            large_component: solution.large_component,
            small_component: solution.small_component,
            muffin_tin_large_component: solution.muffin_tin_large_component,
            muffin_tin_small_component: solution.muffin_tin_small_component,
            wkb_index: solution.wkb_index,
            iteration_count: solution.iteration_count,
            difficult_iterations: solution.difficult_iterations,
        }
    }
}

impl FovrgLocalDirac {
    /// Prepare a channel without exchange cycles. Exchange requires the full solver.
    pub fn prepare(input: FovrgDiracSolverInput<'_>) -> Result<Option<Self>, FovrgError> {
        if input.exchange_cycle_count != 0 {
            return Ok(None);
        }
        Ok(Some(prepare_dirac(input, None)?.local))
    }

    /// Prepare the regular (slot 0) and irregular (slot 1) solutions for
    /// a sweep over one angular channel. Exchange uses the full solver.
    pub fn prepare_pair(input: FovrgDiracSolverInput<'_>) -> Result<Option<[Self; 2]>, FovrgError> {
        let Some(regular) = Self::prepare(FovrgDiracSolverInput {
            irregular: false,
            ..input
        })?
        else {
            return Ok(None);
        };
        let irregular = FovrgDiracSolverInput {
            irregular: true,
            ..input
        };
        Ok(Some([regular, prepare_dirac(irregular, None)?.local]))
    }

    /// Integrate at a new energy using the same physical inputs and direction.
    pub fn solve(
        &self,
        energy: Complex,
        large: Complex,
        small: Complex,
    ) -> Result<FovrgRadialSolution, FovrgError> {
        validate_complex_input("energy", 0, energy)?;
        validate_complex_input("muffin_tin_large_component", 0, large)?;
        validate_complex_input("muffin_tin_small_component", 0, small)?;
        let wkb_index = fovrg_dirac_wkb_index(
            energy,
            self.initial.step,
            self.target_len,
            self.initial.nuclear_potential.radii.len(),
        )?;
        let radial =
            self.initial
                .integrate(energy, wkb_index, (large, small), self.c3_potential.view())?;
        let (muffin_tin_large_component, muffin_tin_small_component) = self.boundary(
            energy,
            (large, small),
            &radial.large_component,
            &radial.small_component,
        )?;
        Ok(FovrgRadialSolution {
            large_component: radial.large_component,
            small_component: radial.small_component,
            muffin_tin_large_component,
            muffin_tin_small_component,
            wkb_index,
            iteration_count: 0,
            difficult_iterations: radial.difficult_iterations,
        })
    }

    fn boundary(
        &self,
        energy: Complex,
        supplied: (Complex, Complex),
        large: &ComplexVec,
        small: &ComplexVec,
    ) -> Result<(Complex, Complex), FovrgError> {
        if self.initial.regular_coefficients.is_none() {
            return Ok(supplied);
        }
        let propagated = fovrg_flat_potential_propagate(FovrgFlatPotentialInput {
            start_radius: self.match_radius,
            end_radius: self.initial.muffin_tin_radius,
            large_component: large[self.initial.radial_match_index],
            small_component: small[self.initial.radial_match_index],
            energy,
            average_potential: self.flat_potential,
            kappa: self.initial.target_kappa,
        })?;
        Ok((propagated.large_component, propagated.small_component))
    }
}

struct DiracSetup {
    local: FovrgLocalDirac,
    exchange_correlation_potential: ComplexVec,
    valence_exchange_correlation_potential: ComplexVec,
    core_counts: Array1<Real>,
    wkb_index: usize,
}

fn prepare_dirac(
    input: FovrgDiracSolverInput<'_>,
    prepared_c3_potential: Option<ArrayView1<'_, Complex>>,
) -> Result<DiracSetup, FovrgError> {
    let active_len = fovrg_dirac_active_len(input.step, input.radii.len())?;
    validate_dirac_solver_input(&input, active_len)?;

    let coefficient_count = if input.irregular { 2 } else { 3 };
    let target_len = input
        .target_last_index
        .checked_add(1)
        .ok_or(FovrgError::CountTooLarge {
            name: "target_last_index",
            actual: input.target_last_index,
            maximum: usize::MAX - 1,
        })?;
    let wkb_index = fovrg_dirac_wkb_index(input.energy, input.step, target_len, active_len)?;

    let exchange_correlation_potential =
        fovrg_dirac_flattened_exchange_correlation_potential(&input);
    let mut valence_exchange_correlation_potential =
        input.valence_exchange_correlation_potential.to_owned();
    let flat_potential = exchange_correlation_potential[input.radial_match_index + 1];
    for row in input.radial_match_index + 1..exchange_correlation_potential.len() {
        valence_exchange_correlation_potential[row] = flat_potential;
    }

    // validate_dirac_solver_input already checked the bound orbitals.
    let orbital_setup = orbital_setup_from_validated(FovrgOrbitalSetupInput {
        bound_large_components: input.bound_large_components,
        bound_small_components: input.bound_small_components,
        electron_counts: input.electron_counts,
        valence_counts: input.valence_counts,
        kappa: input.kappa,
        target_kappa: input.target_kappa,
        active_len,
        bound_orbital_count: input.bound_orbital_count,
    })?;
    let mut orbital_lengths = orbital_setup.orbital_lengths;
    orbital_lengths[input.bound_orbital_count] = target_len;

    let c3_potential = fovrg_dirac_solver_c3_potential_from_flattened(
        &input,
        active_len,
        exchange_correlation_potential.view(),
        prepared_c3_potential,
    )?;

    let initial = prepare_photoelectron(FovrgInitialPhotoelectronInput {
        energy: input.energy,
        bound_large_coefficients: input.bound_large_coefficients,
        bound_small_coefficients: input.bound_small_coefficients,
        electron_counts: input.electron_counts,
        kappa: orbital_setup.kappa.view(),
        orbital_lengths: orbital_lengths.view(),
        exchange_correlation_potential: exchange_correlation_potential.view(),
        c3_potential: c3_potential.view(),
        initial_large_coefficient: input.muffin_tin_large_component,
        initial_small_coefficient: input.muffin_tin_small_component,
        nuclear_charge: input.atomic_number,
        muffin_tin_radius: input.muffin_tin_radius,
        step: input.step,
        speed_of_light: FEFF_WFIRDC_SPEED_OF_LIGHT,
        c3_scale: input.c3_scale,
        irregular: input.irregular,
        radial_match_index: input.radial_match_index,
        wkb_index,
        coefficient_count,
        orbital_count: input.bound_orbital_count + 1,
        active_len,
    })?;

    Ok(DiracSetup {
        local: FovrgLocalDirac {
            initial,
            c3_potential,
            target_len,
            match_radius: input.radii[input.radial_match_index],
            flat_potential,
        },
        exchange_correlation_potential,
        valence_exchange_correlation_potential,
        core_counts: orbital_setup.core_counts,
        wkb_index,
    })
}

fn fovrg_dirac_solver_with_optional_c3_potential(
    input: FovrgDiracSolverInput<'_>,
    prepared_c3_potential: Option<ArrayView1<'_, Complex>>,
) -> Result<FovrgDiracSolution, FovrgError> {
    let DiracSetup {
        mut local,
        exchange_correlation_potential,
        valence_exchange_correlation_potential,
        core_counts,
        wkb_index,
    } = prepare_dirac(input, prepared_c3_potential)?;
    let boundary = (
        input.muffin_tin_large_component,
        input.muffin_tin_small_component,
    );
    let initial = &mut local.initial;
    let c3_potential = &local.c3_potential;
    let active_len = initial.nuclear_potential.radii.len();
    let coefficient_count = initial.coefficient_count;
    let radial = initial.integrate(input.energy, wkb_index, boundary, c3_potential.view())?;
    let target_index = input.bound_orbital_count;
    let mut large_component = radial.large_component;
    let mut small_component = radial.small_component;
    // WFIRDC has already extended the two series to the origin table size.
    let mut large_coefficients = radial.large_coefficients;
    let mut small_coefficients = radial.small_coefficients;
    let direct_potential = &mut initial.direct_potential;
    let potential_coefficients = &mut initial.potential_coefficients;
    let mut large_exchange = Array1::<Complex>::zeros(active_len);
    let mut small_exchange = Array1::<Complex>::zeros(active_len);
    let mut large_exchange_coefficients = Array1::<Complex>::zeros(coefficient_count);
    let mut small_exchange_coefficients = Array1::<Complex>::zeros(coefficient_count);
    let mut difficult_iterations = radial.difficult_iterations;
    let mut iteration_count = 0usize;

    if input.exchange_cycle_count != 0 {
        potential_coefficients[1] += (valence_exchange_correlation_potential[0]
            - exchange_correlation_potential[0])
            / FEFF_WFIRDC_SPEED_OF_LIGHT;
        for row in 0..=wkb_index {
            direct_potential[row] =
                valence_exchange_correlation_potential[row] / FEFF_WFIRDC_SPEED_OF_LIGHT;
        }

        let angular_coefficients = fovrg_angular_coefficients(FovrgAngularCoefficientsInput {
            electron_counts: core_counts.view(),
            valence_counts: input.valence_counts,
            kappa: input.kappa,
            target_kappa: input.target_kappa,
            bound_orbital_count: input.bound_orbital_count,
        })?;
        let radial_output_count = (input.radial_match_index + 1).min(wkb_index + 1);

        for _ in 0..=input.exchange_cycle_count {
            iteration_count += 1;
            let exchange = fovrg_exchange_potential(FovrgExchangePotentialInput {
                target_large_component: large_component.view(),
                target_small_component: small_component.view(),
                target_large_coefficients: large_coefficients.view(),
                target_small_coefficients: small_coefficients.view(),
                bound_large_components: input.bound_large_components,
                bound_small_components: input.bound_small_components,
                bound_large_coefficients: input.bound_large_coefficients,
                bound_small_coefficients: input.bound_small_coefficients,
                angular_coefficients: angular_coefficients.view(),
                orbital_powers: initial.origin_powers.view(),
                kappa: input.kappa,
                orbital_lengths: initial.orbital_lengths.view(),
                normalization: initial.normalization.view(),
                radii: initial.nuclear_potential.radii.view(),
                target_power: initial.origin_powers[target_index],
                target_kappa: input.target_kappa,
                target_normalization: initial.normalization[target_index],
                speed_of_light: FEFF_WFIRDC_SPEED_OF_LIGHT,
                step: input.step,
                coefficient_count,
                source_len: initial.retained_len,
                active_len,
                radial_output_count,
                bound_orbital_count: input.bound_orbital_count,
            })?;
            large_exchange = exchange.large_potential;
            small_exchange = exchange.small_potential;
            large_exchange_coefficients = exchange.large_coefficients;
            small_exchange_coefficients = exchange.small_coefficients;

            if input.irregular {
                let solution = fovrg_inward_solution(FovrgInwardSolutionInput {
                    initial_large_coefficient: input.muffin_tin_large_component,
                    initial_small_coefficient: input.muffin_tin_small_component,
                    energy: input.energy,
                    origin_power: initial.origin_powers[target_index],
                    kappa: input.target_kappa,
                    muffin_tin_radius: input.muffin_tin_radius,
                    potential: direct_potential.view(),
                    large_exchange: large_exchange.view(),
                    small_exchange: small_exchange.view(),
                    c3_potential: c3_potential.view(),
                    radii: initial.nuclear_potential.radii.view(),
                    speed_of_light: FEFF_WFIRDC_SPEED_OF_LIGHT,
                    step: input.step,
                    c3_scale: input.c3_scale,
                    radial_match_index: input.radial_match_index,
                    last_index: initial.target_last_index,
                    wkb_index,
                    coefficient_count,
                    active_len,
                })?;
                difficult_iterations += solution.difficult_iterations;
                large_component = solution.large_component;
                small_component = solution.small_component;
                large_coefficients =
                    fovrg_zero_extended_coefficients(solution.large_coefficients.view());
                small_coefficients =
                    fovrg_zero_extended_coefficients(solution.small_coefficients.view());
            } else {
                let solution = fovrg_outgoing_solution(FovrgOutgoingSolutionInput {
                    initial_large_coefficient: large_coefficients[0],
                    initial_small_coefficient: small_coefficients[0],
                    energy: input.energy,
                    origin_power: initial.origin_powers[target_index],
                    kappa: input.target_kappa,
                    muffin_tin_radius: input.muffin_tin_radius,
                    potential: direct_potential.view(),
                    potential_coefficients: potential_coefficients.view(),
                    large_exchange: large_exchange.view(),
                    small_exchange: small_exchange.view(),
                    large_exchange_coefficients: large_exchange_coefficients.view(),
                    small_exchange_coefficients: small_exchange_coefficients.view(),
                    c3_potential: c3_potential.view(),
                    radii: initial.nuclear_potential.radii.view(),
                    speed_of_light: FEFF_WFIRDC_SPEED_OF_LIGHT,
                    step: input.step,
                    c3_scale: input.c3_scale,
                    radial_match_index: input.radial_match_index,
                    last_index: initial.target_last_index,
                    wkb_index,
                    coefficient_count,
                    active_len,
                })?;
                difficult_iterations += solution.difficult_iterations;
                large_component = solution.large_component;
                small_component = solution.small_component;
                large_coefficients =
                    fovrg_zero_extended_coefficients(solution.large_coefficients.view());
                small_coefficients =
                    fovrg_zero_extended_coefficients(solution.small_coefficients.view());
            }
        }
    }

    let (muffin_tin_large_component, muffin_tin_small_component) =
        local.boundary(input.energy, boundary, &large_component, &small_component)?;
    let FovrgLocalDirac {
        initial,
        c3_potential,
        ..
    } = local;
    let direct_potential = initial.direct_potential;
    let potential_coefficients = initial.potential_coefficients;
    // WFIRDC and each exchange iteration have already validated the
    // components, their coefficients, and both potentials at the solve.
    Ok(FovrgDiracSolution {
        large_component,
        small_component,
        large_coefficients,
        small_coefficients,
        muffin_tin_large_component,
        muffin_tin_small_component,
        exchange_correlation_potential,
        valence_exchange_correlation_potential,
        direct_potential,
        potential_coefficients,
        large_exchange,
        small_exchange,
        large_exchange_coefficients,
        small_exchange_coefficients,
        c3_potential,
        origin_powers: initial.origin_powers,
        normalization: initial.normalization,
        orbital_lengths: initial.orbital_lengths,
        active_len,
        retained_len: initial.retained_len,
        wkb_index,
        target_last_index: initial.target_last_index,
        iteration_count,
        difficult_iterations,
    })
}

fn fovrg_dirac_flattened_exchange_correlation_potential(
    input: &FovrgDiracSolverInput<'_>,
) -> ComplexVec {
    let mut exchange_correlation_potential = input.exchange_correlation_potential.to_owned();
    let flat_potential = exchange_correlation_potential[input.radial_match_index + 1];
    for row in input.radial_match_index + 1..exchange_correlation_potential.len() {
        exchange_correlation_potential[row] = flat_potential;
    }
    exchange_correlation_potential
}

fn fovrg_dirac_solver_c3_potential_from_flattened(
    input: &FovrgDiracSolverInput<'_>,
    active_len: usize,
    exchange_correlation_potential: ArrayView1<'_, Complex>,
    prepared_c3_potential: Option<ArrayView1<'_, Complex>>,
) -> Result<ComplexVec, FovrgError> {
    if input.c3_scale == 0 {
        return Ok(Array1::<Complex>::zeros(active_len));
    }
    if let Some(prepared) = prepared_c3_potential {
        validate_active_len("prepared_c3_potential", active_len, prepared.len())?;
        for row in 0..active_len {
            validate_complex_input("prepared_c3_potential", row, prepared[row])?;
        }
        return Ok(prepared.to_owned());
    }
    fovrg_dirac_c3_potential(input, exchange_correlation_potential)
}
