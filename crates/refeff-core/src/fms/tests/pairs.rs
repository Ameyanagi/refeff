use super::*;
use crate::fms::{fms_atom_distance, fms_free_propagator_prefactor};

#[test]
fn fms_pair_tables_match_feff_reference() -> Result<(), FmsError> {
    let atoms = [
        FmsAtom {
            position: [0.0, 0.0, 0.0],
            potential: 0,
        },
        FmsAtom {
            position: [1.0, 2.0, 2.0],
            potential: 1,
        },
        FmsAtom {
            position: [-1.0, 0.0, 0.5],
            potential: 2,
        },
    ];

    let tables = fms_pair_tables(2, Complex32::new(1.2, 0.3), &atoms)?;

    assert_eq!(tables.rho.shape(), &[3, 3]);
    assert_eq!(tables.rho.strides(), &[1, 3]);
    assert_eq!(tables.polynomials.shape(), &[3, 3, 3, 3]);
    assert_eq!(tables.polynomials.strides(), &[1, 3, 9, 27]);
    assert_complex32_close(
        tables.rho[(0, 1)],
        Complex32::new(3.600_000_1, 0.900_000_04),
    );
    assert_complex32_close(tables.rho[(0, 2)], Complex32::new(1.341_640_8, 0.335_410_2));
    assert_complex32_close(tables.rho[(1, 2)], Complex32::new(3.841_874_8, 0.960_468_7));
    assert_complex32_close(
        pair_table_sum(tables.polynomials.view()),
        Complex32::new(8.870_853, 26.772_633),
    );
    assert_eq!(pair_table_nonzero_count(tables.polynomials.view()), 36);
    assert_complex32_close(tables.polynomials[(0, 0, 1, 0)], Complex32::new(1.0, 0.0));
    assert_complex32_close(
        tables.polynomials[(1, 1, 1, 0)],
        Complex32::new(0.065_359_47, 0.261_437_9),
    );
    assert_complex32_close(
        tables.polynomials[(2, 2, 2, 0)],
        Complex32::new(-1.384_083, 0.738_177_6),
    );
    assert_complex32_close(
        tables.polynomials[(1, 2, 2, 1)],
        Complex32::new(-0.153_847_35, 0.914_978_6),
    );
    assert_complex32_close(tables.polynomials[(1, 1, 0, 0)], Complex32::new(0.0, 0.0));
    Ok(())
}

#[test]
fn fms_pair_tables_match_direct_polynomials_bitwise() -> Result<(), FmsError> {
    // Repeated unit distances, a one-ulp difference, then enough distinct
    // distances to exercise the uncached path in the same table.
    let atoms = [0.0, 1.0, -1.0, 1.0_f32.next_up(), 3.25, 10.5].map(|x| FmsAtom {
        position: [x, 0.0, 0.0],
        potential: 0,
    });
    let waves = [Complex32::new(-1.0, -0.0), Complex32::new(1.2, 0.3)];
    let bits = |z: Complex32| (z.re.to_bits(), z.im.to_bits());
    for spin_count in 1..=2 {
        let tables = fms_spin_pair_tables(2, &waves[..spin_count], &atoms)?;
        assert_eq!(tables.rho.strides(), &[1, 6, 36]);
        assert_eq!(tables.polynomials.strides(), &[1, 3, 9, 54, 324]);
        for (spin, &wave) in waves[..spin_count].iter().enumerate() {
            for (i, first) in atoms.iter().enumerate() {
                for (j, second) in atoms.iter().enumerate() {
                    let rho = wave * fms_atom_distance(first.position, second.position);
                    assert_eq!(bits(tables.rho[(i, j, spin)]), bits(rho));
                    let clm = if i == j {
                        Array2::zeros((3, 3))
                    } else {
                        rehr_albers_polynomials(2, 3, 3, rho)?
                    };
                    for l in 0..3 {
                        for m in 0..3 {
                            assert_eq!(
                                bits(tables.polynomials[(m, l, j, i, spin)]),
                                bits(clm[(l, m)]),
                                "spin={spin}, pair=({i},{j}), l={l}, m={m}"
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn fms_pair_tables_reject_invalid_inputs() {
    assert_eq!(
        fms_pair_tables(
            1,
            Complex32::new(f32::NAN, 0.0),
            &[FmsAtom {
                position: [0.0, 0.0, 0.0],
                potential: 0,
            }],
        ),
        Err(FmsError::NonFiniteWaveNumber)
    );
    assert_eq!(
        fms_pair_tables(
            1,
            Complex32::new(1.0, 0.0),
            &[FmsAtom {
                position: [0.0, f32::INFINITY, 0.0],
                potential: 0,
            }],
        ),
        Err(FmsError::NonFiniteCoordinate { atom: 0, axis: 1 })
    );
    let repeated = [0.0, 1.0, -1.0, 1.0].map(|x| FmsAtom {
        position: [x, 0.0, 0.0],
        potential: 0,
    });
    let valid = Complex32::new(1.0, 0.0);
    let invalid = Complex32::new(f32::NAN, 0.0);
    // A coincident off-diagonal pair is still an error, before spin 2.
    assert_eq!(
        fms_spin_pair_tables(1, &[valid, invalid], &repeated),
        Err(FmsError::ZeroRho)
    );
    assert_eq!(
        fms_spin_pair_tables(1, &[valid, invalid], &repeated[..3]),
        Err(FmsError::NonFiniteWaveNumber)
    );
}

#[test]
fn fms_spin_pair_tables_match_feff_spin_axis_layout() -> Result<(), FmsError> {
    let atoms = [
        FmsAtom {
            position: [0.0, 0.0, 0.0],
            potential: 0,
        },
        FmsAtom {
            position: [1.0, 2.0, 2.0],
            potential: 1,
        },
        FmsAtom {
            position: [-1.0, 0.0, 0.5],
            potential: 2,
        },
    ];
    let wave_numbers = [Complex32::new(1.2, 0.3), Complex32::new(0.8, 0.15)];
    let spin_tables = fms_spin_pair_tables(2, &wave_numbers, &atoms)?;
    let first_spin = fms_pair_tables(2, wave_numbers[0], &atoms)?;
    let second_spin = fms_pair_tables(2, wave_numbers[1], &atoms)?;

    assert_eq!(spin_tables.rho.shape(), &[3, 3, 2]);
    assert_eq!(spin_tables.rho.strides(), &[1, 3, 9]);
    assert_eq!(spin_tables.polynomials.shape(), &[3, 3, 3, 3, 2]);
    assert_eq!(spin_tables.polynomials.strides(), &[1, 3, 9, 27, 81]);
    assert_complex32_close(spin_tables.rho[(1, 0, 0)], first_spin.rho[(1, 0)]);
    assert_complex32_close(spin_tables.rho[(1, 0, 1)], second_spin.rho[(1, 0)]);
    assert_complex32_close(
        pair_table_sum(spin_tables.polynomials.index_axis(Axis(4), 0)),
        pair_table_sum(first_spin.polynomials.view()),
    );
    assert_complex32_close(
        pair_table_sum(spin_tables.polynomials.index_axis(Axis(4), 1)),
        pair_table_sum(second_spin.polynomials.view()),
    );
    Ok(())
}

#[test]
fn fms_free_propagator_matches_feff_reference() -> Result<(), Box<dyn Error>> {
    let atoms = [
        FmsAtom {
            position: [0.0, 0.0, 0.0],
            potential: 0,
        },
        FmsAtom {
            position: [1.0, 2.0, 2.0],
            potential: 1,
        },
    ];
    let wave_number = Complex32::new(1.2, 0.3);
    let tables = fms_pair_tables(2, wave_number, &atoms)?;
    let xnlm = legendre_normalization_table(2)?;
    let backward = fms_rotation_matrix(2, 2, 0.7, 1.1, FmsRotationDirection::Backward)?;
    let forward = fms_rotation_matrix(2, 2, 0.7, 1.1, FmsRotationDirection::Forward)?;
    let first = StateKet {
        atom: 1,
        angular_momentum: 2,
        magnetic: 1,
        spin: 1,
    };
    let second = StateKet {
        atom: 2,
        angular_momentum: 2,
        magnetic: -1,
        spin: 1,
    };

    let value = fms_free_propagator_element(FmsFreePropagatorInput {
        first,
        second,
        rho: tables.rho[(0, 1)],
        wave_number,
        mean_square_displacement: 0.05,
        xclm: tables.polynomials.view(),
        xnlm: xnlm.view(),
        backward_rotation: backward.view(),
        forward_rotation: forward.view(),
    })?;

    assert_complex32_close(value, Complex32::new(-0.134_080_86, 0.113_885_55));
    Ok(())
}

#[test]
fn fms_free_propagator_damping_uses_angstrom_units_and_handles_zero_wave_number() {
    let rho = Complex32::new(1.5, 0.0);
    let undamped = fms_free_propagator_prefactor(rho, Complex32::new(2.0, 0.0), 0.0);
    let damped = fms_free_propagator_prefactor(rho, Complex32::new(2.0, 0.0), 0.05);
    let damping_ratio = damped / undamped;

    // sigma^2 = 0.05 Angstrom^2 and k = 2 Angstrom^-1 give
    // exp(-sigma^2 k^2) = exp(-0.2).
    assert_close_f32(damping_ratio.re, (-0.2_f32).exp());
    assert_close_f32(damping_ratio.im, 0.0);

    let zero_wave_undamped = fms_free_propagator_prefactor(rho, Complex32::new(0.0, 0.0), 0.0);
    let zero_wave_damped = fms_free_propagator_prefactor(rho, Complex32::new(0.0, 0.0), 10.0);
    assert_complex32_close(zero_wave_damped, zero_wave_undamped);
}

#[test]
fn fms_free_propagator_returns_zero_for_excluded_state_pairs() -> Result<(), Box<dyn Error>> {
    let atoms = [
        FmsAtom {
            position: [0.0, 0.0, 0.0],
            potential: 0,
        },
        FmsAtom {
            position: [1.0, 2.0, 2.0],
            potential: 1,
        },
    ];
    let wave_number = Complex32::new(1.2, 0.3);
    let tables = fms_pair_tables(2, wave_number, &atoms)?;
    let xnlm = legendre_normalization_table(2)?;
    let backward = fms_rotation_matrix(2, 2, 0.7, 1.1, FmsRotationDirection::Backward)?;
    let forward = fms_rotation_matrix(2, 2, 0.7, 1.1, FmsRotationDirection::Forward)?;
    let first = StateKet {
        atom: 1,
        angular_momentum: 1,
        magnetic: 0,
        spin: 1,
    };
    let second = StateKet {
        atom: 2,
        angular_momentum: 1,
        magnetic: 0,
        spin: 1,
    };

    let same_atom = fms_free_propagator_element(FmsFreePropagatorInput {
        second: StateKet { atom: 1, ..second },
        first,
        rho: Complex32::new(0.0, 0.0),
        wave_number,
        mean_square_displacement: 0.05,
        xclm: tables.polynomials.view(),
        xnlm: xnlm.view(),
        backward_rotation: backward.view(),
        forward_rotation: forward.view(),
    })?;
    let spin_mismatch = fms_free_propagator_element(FmsFreePropagatorInput {
        second: StateKet { spin: 2, ..second },
        first,
        rho: tables.rho[(0, 1)],
        wave_number,
        mean_square_displacement: 0.05,
        xclm: tables.polynomials.view(),
        xnlm: xnlm.view(),
        backward_rotation: backward.view(),
        forward_rotation: forward.view(),
    })?;

    assert_complex32_close(same_atom, Complex32::new(0.0, 0.0));
    assert_complex32_close(spin_mismatch, Complex32::new(0.0, 0.0));
    Ok(())
}

#[test]
fn fms_free_propagator_rejects_invalid_inputs() -> Result<(), Box<dyn Error>> {
    let atoms = [
        FmsAtom {
            position: [0.0, 0.0, 0.0],
            potential: 0,
        },
        FmsAtom {
            position: [1.0, 2.0, 2.0],
            potential: 1,
        },
    ];
    let wave_number = Complex32::new(1.2, 0.3);
    let tables = fms_pair_tables(2, wave_number, &atoms)?;
    let xnlm = legendre_normalization_table(2)?;
    let backward = fms_rotation_matrix(2, 2, 0.7, 1.1, FmsRotationDirection::Backward)?;
    let forward = fms_rotation_matrix(2, 2, 0.7, 1.1, FmsRotationDirection::Forward)?;
    let first = StateKet {
        atom: 1,
        angular_momentum: 1,
        magnetic: 0,
        spin: 1,
    };
    let second = StateKet {
        atom: 2,
        angular_momentum: 1,
        magnetic: 0,
        spin: 1,
    };
    let input = |rho, wave_number, mean_square_displacement| FmsFreePropagatorInput {
        first,
        second,
        rho,
        wave_number,
        mean_square_displacement,
        xclm: tables.polynomials.view(),
        xnlm: xnlm.view(),
        backward_rotation: backward.view(),
        forward_rotation: forward.view(),
    };

    assert_eq!(
        fms_free_propagator_element(input(tables.rho[(0, 1)], wave_number, f32::INFINITY,)),
        Err(FmsError::NonFiniteMeanSquareDisplacement)
    );
    assert_eq!(
        fms_free_propagator_element(input(Complex32::new(0.0, 0.0), wave_number, 0.05)),
        Err(FmsError::ZeroRho)
    );
    assert_eq!(
        fms_free_propagator_element(input(
            tables.rho[(0, 1)],
            Complex32::new(f32::NAN, 0.0),
            0.05,
        )),
        Err(FmsError::NonFiniteWaveNumber)
    );
    Ok(())
}

#[test]
fn fms_free_propagator_matrix_matches_feff_reference_element() -> Result<(), Box<dyn Error>> {
    let atoms = [
        FmsAtom {
            position: [0.0, 0.0, 0.0],
            potential: 0,
        },
        FmsAtom {
            position: [1.0, 2.0, 2.0],
            potential: 1,
        },
    ];
    let wave_number = Complex32::new(1.2, 0.3);
    let tables = fms_pair_tables(2, wave_number, &atoms)?;
    let xnlm = legendre_normalization_table(2)?;
    let backward = fms_rotation_matrix(2, 2, 0.7, 1.1, FmsRotationDirection::Backward)?;
    let forward = fms_rotation_matrix(2, 2, 0.7, 1.1, FmsRotationDirection::Forward)?;
    let mut rotations = Array6::zeros((5, 5, 3, 2, 2, 2).f());
    copy_rotation_pair(
        &mut rotations,
        1,
        0,
        FmsRotationDirection::Backward,
        &backward,
    );
    copy_rotation_pair(
        &mut rotations,
        1,
        0,
        FmsRotationDirection::Forward,
        &forward,
    );
    let mut sigsqr = Array2::zeros((2, 2).f());
    sigsqr[(1, 0)] = 0.05;
    sigsqr[(0, 1)] = 0.05;
    let states = [
        StateKet {
            atom: 1,
            angular_momentum: 2,
            magnetic: 1,
            spin: 1,
        },
        StateKet {
            atom: 2,
            angular_momentum: 2,
            magnetic: -1,
            spin: 1,
        },
    ];

    let matrix = fms_free_propagator_matrix(FmsFreePropagatorMatrixInput {
        states: &states,
        atoms: &atoms,
        direct_cutoff: 3.0,
        rho: tables.rho.view(),
        wave_number,
        mean_square_displacements: sigsqr.view(),
        xclm: tables.polynomials.view(),
        xnlm: xnlm.view(),
        rotations: rotations.view(),
    })?;

    assert_eq!(matrix.shape(), &[2, 2]);
    assert_eq!(matrix.strides(), &[1, 2]);
    assert_complex32_close(matrix[(0, 0)], Complex32::new(0.0, 0.0));
    assert_complex32_close(matrix[(0, 1)], Complex32::new(-0.134_080_86, 0.113_885_55));
    assert_complex32_close(matrix[(1, 0)], Complex32::new(0.0, 0.0));
    Ok(())
}

#[test]
fn yprep_pair_direction_removes_legacy_odd_even_channel_parity() -> Result<(), Box<dyn Error>> {
    let atoms = [
        FmsAtom {
            position: [0.0, 0.0, 0.0],
            potential: 0,
        },
        FmsAtom {
            position: [1.0, 2.0, 2.0],
            potential: 0,
        },
    ];
    let wave_number = Complex32::new(1.2, 0.3);
    let tables = fms_pair_tables(2, wave_number, &atoms)?;
    let xnlm = legendre_normalization_table(2)?;
    let sigsqr = Array2::zeros((2, 2).f());
    let states = construct_state_kets(1, &[0, 0], &[2], 2)?.states;
    let geometry = fms_yprep_geometry(2, 2, &atoms)?;
    let positions = [atoms[0].position, atoms[1].position];

    let corrected = fms_free_propagator_matrix(FmsFreePropagatorMatrixInput {
        states: &states,
        atoms: &atoms,
        direct_cutoff: 3.0,
        rho: tables.rho.view(),
        wave_number,
        mean_square_displacements: sigsqr.view(),
        xclm: tables.polynomials.view(),
        xnlm: xnlm.view(),
        rotations: geometry.rotations.view(),
    })?;

    let mut reversed_pair_rotations = Array6::zeros((5, 5, 3, 2, 2, 2).f());
    for atom2 in 0..atoms.len() {
        for atom1 in 0..atoms.len() {
            if atom2 == atom1 {
                continue;
            }
            let (beta, phi) = pair_polar_angles(&positions, atom2, atom1)?;
            let forward = fms_rotation_matrix(2, 2, beta, phi, FmsRotationDirection::Forward)?;
            let backward = fms_rotation_matrix(2, 2, -beta, phi, FmsRotationDirection::Backward)?;
            copy_rotation_pair(
                &mut reversed_pair_rotations,
                atom2,
                atom1,
                FmsRotationDirection::Forward,
                &forward,
            );
            copy_rotation_pair(
                &mut reversed_pair_rotations,
                atom2,
                atom1,
                FmsRotationDirection::Backward,
                &backward,
            );
        }
    }
    let reversed = fms_free_propagator_matrix(FmsFreePropagatorMatrixInput {
        states: &states,
        atoms: &atoms,
        direct_cutoff: 3.0,
        rho: tables.rho.view(),
        wave_number,
        mean_square_displacements: sigsqr.view(),
        xclm: tables.polynomials.view(),
        xnlm: xnlm.view(),
        rotations: reversed_pair_rotations.view(),
    })?;

    let mut checked_same_parity = false;
    let mut checked_opposite_parity = false;
    for (row, first) in states.iter().enumerate() {
        for (column, second) in states.iter().enumerate() {
            let legacy = reversed[(row, column)];
            if legacy.norm() < 1.0e-5 {
                continue;
            }
            let parity = if (first.angular_momentum + second.angular_momentum).is_multiple_of(2) {
                checked_same_parity = true;
                1.0
            } else {
                checked_opposite_parity = true;
                -1.0
            };
            let expected = legacy * parity;
            assert!(
                (corrected[(row, column)] - expected).norm() < 2.0e-5,
                "row={row} column={column} corrected={:?} expected={expected:?}",
                corrected[(row, column)]
            );
        }
    }
    assert!(checked_same_parity);
    assert!(checked_opposite_parity);
    Ok(())
}

#[test]
fn fms_spin_free_propagator_matrix_uses_spin_specific_tables() -> Result<(), Box<dyn Error>> {
    let atoms = [
        FmsAtom {
            position: [0.0, 0.0, 0.0],
            potential: 0,
        },
        FmsAtom {
            position: [1.0, 2.0, 2.0],
            potential: 1,
        },
    ];
    let wave_numbers = [Complex32::new(1.2, 0.3), Complex32::new(0.8, 0.15)];
    let spin_tables = fms_spin_pair_tables(2, &wave_numbers, &atoms)?;
    let xnlm = legendre_normalization_table(2)?;
    let backward = fms_rotation_matrix(2, 2, 0.7, 1.1, FmsRotationDirection::Backward)?;
    let forward = fms_rotation_matrix(2, 2, 0.7, 1.1, FmsRotationDirection::Forward)?;
    let mut rotations = Array6::zeros((5, 5, 3, 2, 2, 2).f());
    copy_rotation_pair(
        &mut rotations,
        1,
        0,
        FmsRotationDirection::Backward,
        &backward,
    );
    copy_rotation_pair(
        &mut rotations,
        1,
        0,
        FmsRotationDirection::Forward,
        &forward,
    );
    let mut sigsqr = Array2::zeros((2, 2).f());
    sigsqr[(1, 0)] = 0.05;
    let spin1_states = [
        StateKet {
            atom: 1,
            angular_momentum: 2,
            magnetic: 1,
            spin: 1,
        },
        StateKet {
            atom: 2,
            angular_momentum: 2,
            magnetic: -1,
            spin: 1,
        },
    ];
    let spin2_states = [
        StateKet {
            spin: 2,
            ..spin1_states[0]
        },
        StateKet {
            spin: 2,
            ..spin1_states[1]
        },
    ];
    let states = [
        spin1_states[0],
        spin1_states[1],
        spin2_states[0],
        spin2_states[1],
    ];

    let matrix = fms_spin_free_propagator_matrix(FmsSpinFreePropagatorMatrixInput {
        states: &states,
        atoms: &atoms,
        direct_cutoff: 3.0,
        rho: spin_tables.rho.view(),
        wave_numbers: &wave_numbers,
        mean_square_displacements: sigsqr.view(),
        xclm: spin_tables.polynomials.view(),
        xnlm: xnlm.view(),
        rotations: rotations.view(),
    })?;
    let spin1_tables = fms_pair_tables(2, wave_numbers[0], &atoms)?;
    let spin2_tables = fms_pair_tables(2, wave_numbers[1], &atoms)?;
    let spin1_reference = fms_free_propagator_matrix(FmsFreePropagatorMatrixInput {
        states: &spin1_states,
        atoms: &atoms,
        direct_cutoff: 3.0,
        rho: spin1_tables.rho.view(),
        wave_number: wave_numbers[0],
        mean_square_displacements: sigsqr.view(),
        xclm: spin1_tables.polynomials.view(),
        xnlm: xnlm.view(),
        rotations: rotations.view(),
    })?;
    let spin2_reference = fms_free_propagator_matrix(FmsFreePropagatorMatrixInput {
        states: &spin2_states,
        atoms: &atoms,
        direct_cutoff: 3.0,
        rho: spin2_tables.rho.view(),
        wave_number: wave_numbers[1],
        mean_square_displacements: sigsqr.view(),
        xclm: spin2_tables.polynomials.view(),
        xnlm: xnlm.view(),
        rotations: rotations.view(),
    })?;

    assert_eq!(matrix.shape(), &[4, 4]);
    assert_eq!(matrix.strides(), &[1, 4]);
    assert_complex32_close(matrix[(0, 1)], spin1_reference[(0, 1)]);
    assert_complex32_close(matrix[(2, 3)], spin2_reference[(0, 1)]);
    assert_complex32_close(matrix[(0, 3)], Complex32::new(0.0, 0.0));
    assert_complex32_close(matrix[(2, 1)], Complex32::new(0.0, 0.0));
    Ok(())
}

#[test]
fn propagator_blocks_match_scalar_elements_bit_for_bit() -> Result<(), Box<dyn Error>> {
    let atoms = [
        FmsAtom {
            position: [0.0, 0.0, 0.0],
            potential: 0,
        },
        FmsAtom {
            position: [1.0, 2.0, 2.0],
            potential: 1,
        },
        FmsAtom {
            position: [-1.0, 0.0, 0.5],
            potential: 2,
        },
    ];
    let waves = [Complex32::new(1.2, 0.3), Complex32::new(0.8, 0.15)];
    // The l=4 shell spans a full block of eight columns and a remainder.
    let tables = fms_spin_pair_tables(4, &waves, &atoms)?;
    let xnlm = legendre_normalization_table(4)?;
    let rotations = fms_yprep_geometry(4, 4, &atoms)?.rotations;
    let displacements = array![[0.0, 0.01, 0.02], [0.05, 0.0, 0.03], [0.04, 0.06, 0.0]];

    for spin_count in 1..=2 {
        let states = construct_state_kets(spin_count, &[0, 1, 2], &[2, 4, 1], 4)?.states;
        let mut reordered = states.clone();
        reordered.reverse();
        reordered.rotate_left(3);
        reordered.swap(1, states.len() / 2);
        for states in [&states, &reordered] {
            let matrix = fms_spin_free_propagator_matrix(FmsSpinFreePropagatorMatrixInput {
                states,
                atoms: &atoms,
                direct_cutoff: 3.0,
                rho: tables.rho.view(),
                wave_numbers: &waves[..spin_count],
                mean_square_displacements: displacements.view(),
                xclm: tables.polynomials.view(),
                xnlm: xnlm.view(),
                rotations: rotations.view(),
            })?;
            for (row, &first) in states.iter().enumerate() {
                for (column, &second) in states.iter().enumerate() {
                    let (i, j, spin) = (first.atom - 1, second.atom - 1, first.spin - 1);
                    let pair = rotations.index_axis(Axis(5), i).index_axis_move(Axis(4), j);
                    // Only atoms 2 and 3 are further apart than the cutoff.
                    let expected = if matches!((i, j), (1, 2) | (2, 1)) {
                        Complex32::default()
                    } else {
                        fms_free_propagator_element(FmsFreePropagatorInput {
                            first,
                            second,
                            rho: tables.rho[(j, i, spin)],
                            wave_number: waves[spin],
                            mean_square_displacement: displacements[(j, i)],
                            xclm: tables.polynomials.index_axis(Axis(4), spin),
                            xnlm: xnlm.view(),
                            backward_rotation: pair.index_axis(Axis(3), 1),
                            forward_rotation: pair.index_axis(Axis(3), 0),
                        })?
                    };
                    let bits = |z: Complex32| (z.re.to_bits(), z.im.to_bits());
                    assert_eq!(
                        bits(matrix[(row, column)]),
                        bits(expected),
                        "{first:?} {second:?}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn repeated_blocks_reuse_only_matching_geometry_within_each_energy() -> Result<(), Box<dyn Error>> {
    use crate::fms::{FmsRealSpacePlanInput, fms_real_space_plan, pairs::fms_plan_free_propagator};

    let atoms = (0..6)
        .map(|i| FmsAtom {
            position: [i as f32, 0.0, 0.0],
            potential: i32::from(i == 5),
        })
        .collect::<Vec<_>>();
    let states = construct_state_kets(1, &[0, 0, 0, 0, 0, 1], &[2, 1], 2)?.states;
    let mut rotations = fms_yprep_geometry(2, 2, &atoms)?.rotations;
    // Reversing a displacement normally changes the rotation. Supplying
    // bit-identical rotations should permit reuse even in this case.
    let original = rotations
        .index_axis(Axis(5), 0)
        .index_axis_move(Axis(4), 1)
        .to_owned();
    rotations
        .index_axis_mut(Axis(5), 1)
        .index_axis_move(Axis(4), 0)
        .assign(&original);
    // A matching p-shell fingerprint alone does not establish equality.
    rotations[(2, 2, 0, 0, 3, 2)].re = 0.5;
    let mut displacements = Array2::zeros((6, 6));
    displacements[(4, 3)] = 0.01;
    let xnlm = legendre_normalization_table(2)?;
    let spin_orbit = spin_orbit_coupling_tables(2)?;
    let mut plan = fms_real_space_plan(FmsRealSpacePlanInput {
        lfms: 1,
        minv: 0,
        spin_channels: 1,
        spin_selector: 0,
        atoms: &atoms,
        max_potential: 1,
        global_lmax: 2,
        raw_potential_lmax: &[2, 1],
        state_capacity: None,
        spin_orbit: &spin_orbit,
        direct_cutoff: 3.0,
        mean_square_displacements: displacements.view(),
        xnlm: xnlm.view(),
        rotations: rotations.view(),
        calculated_l: &[true; 3],
        convergence_tolerance: 1.0e-5,
        zero_tolerance: 0.0,
        full_scattering_matrix_requested: false,
        retain_setup: false,
        retain_pair_tables: false,
        retain_free_propagator: false,
        retain_t_matrix: false,
        retain_system_matrix: false,
    })?;
    let mut matrix = Array2::zeros((0, 0).f());
    // Compare both cold and warm compact shells, then request full tables.
    for (wave, retain) in [
        (Complex32::new(1.2, 0.3), false),
        (Complex32::new(0.8, 0.15), false),
        (Complex32::new(0.7, 0.1), true),
    ] {
        plan.retain_pair_tables = retain;
        let waves = [wave];
        let tables = fms_spin_pair_tables(2, &waves, &atoms)?;
        let input = FmsSpinFreePropagatorMatrixInput {
            states: &states,
            atoms: &atoms,
            direct_cutoff: 3.0,
            rho: tables.rho.view(),
            wave_numbers: &waves,
            mean_square_displacements: displacements.view(),
            xclm: tables.polynomials.view(),
            xnlm: xnlm.view(),
            rotations: rotations.view(),
        };
        let expected = fms_spin_free_propagator_matrix(input)?;
        let (actual, retained) =
            fms_plan_free_propagator(&plan, &waves, matrix, Some(&plan.repeated))?;
        assert_eq!(retained, retain.then_some(tables));
        matrix = actual;
        let bits = |z: Complex32| (z.re.to_bits(), z.im.to_bits());
        assert_eq!(matrix.mapv(bits), expected.mapv(bits));
    }
    // Only the excluded pair at distance five overflows. The cold and warm
    // paths must both detect this before validating the scattering inputs.
    plan.retain_pair_tables = false;
    let overflow = [Complex32::new(f32::MAX / 4.0, 0.0)];
    let cold = crate::fms::pairs::RepeatedBlocks::new();
    for cache in [&cold, plan.repeated.as_ref()] {
        assert_eq!(
            fms_plan_free_propagator(&plan, &overflow, Array2::zeros((0, 0).f()), Some(cache)),
            Err(FmsError::NonFiniteRho)
        );
    }
    // A malformed cutoff alone fails, but pair errors retain precedence.
    let mut malformed = plan.clone();
    malformed.direct_cutoff = -1.0;
    let cold = crate::fms::pairs::RepeatedBlocks::new();
    for (waves, error) in [
        (overflow, FmsError::NonFiniteRho),
        ([Complex32::new(1.0, 0.0)], FmsError::InvalidDirectCutoff),
    ] {
        assert_eq!(
            fms_plan_free_propagator(&malformed, &waves, Array2::zeros((0, 0).f()), Some(&cold)),
            Err(error)
        );
    }
    let offsets = &plan.repeated.get().unwrap().offsets;
    assert!(offsets[(1, 0)].is_some());
    assert!(offsets[(1, 2)].is_some());
    assert_eq!(offsets[(2, 3)], None); // custom rotation
    assert_eq!(offsets[(3, 4)], None); // different damping
    assert_eq!(offsets[(4, 5)], None); // different ket count
    Ok(())
}

#[test]
fn propagator_blocks_validate_only_active_pairs_in_row_order() -> Result<(), Box<dyn Error>> {
    let atoms = [
        FmsAtom {
            position: [0.0, 0.0, 0.0],
            potential: 0,
        },
        FmsAtom {
            position: [1.0, 0.0, 0.0],
            potential: 0,
        },
    ];
    let waves = [Complex32::new(1.2, 0.3), Complex32::new(0.8, 0.15)];
    let mut tables = fms_spin_pair_tables(1, &waves, &atoms)?;
    tables.rho[(1, 0, 0)] = Complex32::default();
    tables.rho[(1, 0, 1)].re = f32::NAN;
    let xnlm = legendre_normalization_table(1)?;
    let rotations = fms_yprep_geometry(1, 1, &atoms)?.rotations;
    let displacements = Array2::zeros((2, 2));
    let mut states = construct_state_kets(2, &[0, 0], &[1], 1)?.states;
    let assemble = |states: &[StateKet], direct_cutoff| {
        fms_spin_free_propagator_matrix(FmsSpinFreePropagatorMatrixInput {
            states,
            atoms: &atoms,
            direct_cutoff,
            rho: tables.rho.view(),
            wave_numbers: &waves,
            mean_square_displacements: displacements.view(),
            xclm: tables.polynomials.view(),
            xnlm: xnlm.view(),
            rotations: rotations.view(),
        })
    };
    assert!(
        assemble(&states, 0.5)?
            .iter()
            .all(|&z| z == Complex32::default())
    );
    assert_eq!(assemble(&states, 1.0), Err(FmsError::ZeroRho));
    states.swap(0, 1);
    assert_eq!(assemble(&states, 1.0), Err(FmsError::NonFiniteRho));
    Ok(())
}

#[test]
fn fms_free_propagator_matrix_applies_direct_cutoff() -> Result<(), Box<dyn Error>> {
    let atoms = [
        FmsAtom {
            position: [0.0, 0.0, 0.0],
            potential: 0,
        },
        FmsAtom {
            position: [1.0, 2.0, 2.0],
            potential: 1,
        },
    ];
    let wave_number = Complex32::new(1.2, 0.3);
    let tables = fms_pair_tables(2, wave_number, &atoms)?;
    let xnlm = legendre_normalization_table(2)?;
    let rotations = Array6::zeros((5, 5, 3, 2, 2, 2).f());
    let sigsqr = Array2::zeros((2, 2).f());
    let states = [
        StateKet {
            atom: 1,
            angular_momentum: 2,
            magnetic: 1,
            spin: 1,
        },
        StateKet {
            atom: 2,
            angular_momentum: 2,
            magnetic: -1,
            spin: 1,
        },
    ];

    let matrix = fms_free_propagator_matrix(FmsFreePropagatorMatrixInput {
        states: &states,
        atoms: &atoms,
        direct_cutoff: 2.99,
        rho: tables.rho.view(),
        wave_number,
        mean_square_displacements: sigsqr.view(),
        xclm: tables.polynomials.view(),
        xnlm: xnlm.view(),
        rotations: rotations.view(),
    })?;

    assert_complex32_close(matrix[(0, 1)], Complex32::new(0.0, 0.0));
    Ok(())
}

#[test]
fn fms_free_propagator_matrix_rejects_invalid_inputs() -> Result<(), Box<dyn Error>> {
    let atoms = [
        FmsAtom {
            position: [0.0, 0.0, 0.0],
            potential: 0,
        },
        FmsAtom {
            position: [1.0, 2.0, 2.0],
            potential: 1,
        },
    ];
    let wave_number = Complex32::new(1.2, 0.3);
    let tables = fms_pair_tables(2, wave_number, &atoms)?;
    let xnlm = legendre_normalization_table(2)?;
    let rotations = Array6::zeros((5, 5, 3, 2, 2, 2).f());
    let sigsqr = Array2::zeros((2, 2).f());
    let states = [
        StateKet {
            atom: 1,
            angular_momentum: 1,
            magnetic: 0,
            spin: 1,
        },
        StateKet {
            atom: 2,
            angular_momentum: 1,
            magnetic: 0,
            spin: 1,
        },
    ];

    let result = fms_free_propagator_matrix(FmsFreePropagatorMatrixInput {
        states: &states,
        atoms: &atoms,
        direct_cutoff: f32::NAN,
        rho: tables.rho.view(),
        wave_number,
        mean_square_displacements: sigsqr.view(),
        xclm: tables.polynomials.view(),
        xnlm: xnlm.view(),
        rotations: rotations.view(),
    });

    assert!(matches!(result, Err(FmsError::InvalidDirectCutoff)));
    Ok(())
}

#[test]
fn displaced_shells_and_dense_fallback_match_the_general_rotation() -> Result<(), Box<dyn Error>> {
    // Shifting one site leaves five distances among four atoms. Powers of
    // two give distinct pair distances, so the two larger cutoffs include
    // exactly 40 and 41 shells among ten atoms, straddling the cache limit.
    let powers = [1., 2., 4., 8., 16., 32., 64., 128., 256., 512.];
    for (positions, cutoff, packed) in [
        (&[0., 1., 2., 3.125][..], 4., true),
        (&powers[..], 480., true),
        (&powers[..], 496., false),
    ] {
        let atoms = positions
            .iter()
            .map(|&x| FmsAtom {
                position: [x, 0., 0.],
                potential: 0,
            })
            .collect::<Vec<_>>();
        let count = atoms.len();
        let rotations = fms_yprep_geometry(2, 2, &atoms)?.rotations;
        let displacement = Array2::zeros((count, count).f());
        check_cached_rotation(&atoms, 2, &rotations, &displacement, cutoff, packed)?;
    }
    Ok(())
}

#[test]
fn pair_dependent_damping_preserves_the_general_rotation_bitwise() -> Result<(), Box<dyn Error>> {
    // Even with the cutoff there are more than 4N different (r, sigma²)
    // pairs. Equal directed distances share their angular sums only.
    let atoms = (0..12)
        .map(|i| FmsAtom {
            position: [0.75 * i as f32, -0.5 * i as f32, i as f32],
            potential: 0,
        })
        .collect::<Vec<_>>();
    let displacement =
        Array2::from_shape_fn((12, 12).f(), |(j, i)| 0.0001 * (1 + i * 12 + j) as f32);
    for l in 1..=3 {
        let rotations = fms_yprep_geometry(l, l, &atoms)?.rotations;
        assert!(check_cached_rotation(
            &atoms,
            l,
            &rotations,
            &displacement,
            11.,
            false
        )?);
    }
    Ok(())
}

#[test]
fn uniform_shells_match_the_general_rotation_bitwise() -> Result<(), Box<dyn Error>> {
    let atoms = (0..5)
        .map(|i| FmsAtom {
            position: [0.75 * i as f32, -0.5 * i as f32, i as f32],
            potential: 0,
        })
        .collect::<Vec<_>>();
    for l in 1..=3 {
        let mut rotations = fms_yprep_geometry(l, l, &atoms)?.rotations;
        // This rotation differs only in its highest shell.
        rotations[(l, l, l, 0, 3, 2)] += Complex32::new(0.01, -0.03);
        let mut displacement = Array2::zeros((5, 5).f());
        displacement[(4, 3)] = 0.01;
        check_cached_rotation(&atoms, l, &rotations, &displacement, 4., true)?;
    }
    Ok(())
}

fn check_cached_rotation(
    atoms: &[FmsAtom],
    l: usize,
    rotations: &Array6<Complex32>,
    displacement: &Array2<f32>,
    cutoff: f32,
    packed: bool,
) -> Result<bool, Box<dyn Error>> {
    use crate::fms::pairs::{RepeatedBlocks, fms_spin_free_propagator_matrix_with_buffer};
    let states = construct_state_kets(1, &vec![0; atoms.len()], &[l], l)?.states;
    let xnlm = legendre_normalization_table(l)?;
    let cache = RepeatedBlocks::new();
    let mut scratch = Array2::zeros((0, 0).f());
    for wave in [
        Complex32::new(1.2, 0.3),
        Complex32::new(0.6, 0.04),
        Complex32::new(-1., -0.),
    ] {
        let waves = [wave];
        let tables = fms_spin_pair_tables(l, &waves, atoms)?;
        let input = FmsSpinFreePropagatorMatrixInput {
            states: &states,
            atoms,
            direct_cutoff: cutoff,
            rho: tables.rho.view(),
            wave_numbers: &waves,
            mean_square_displacements: displacement.view(),
            xclm: tables.polynomials.view(),
            xnlm: xnlm.view(),
            rotations: rotations.view(),
        };
        let expected = fms_spin_free_propagator_matrix(input.clone())?;
        scratch = fms_spin_free_propagator_matrix_with_buffer(input, scratch, Some(&cache))?;
        let bits = |v: Complex32| (v.re.to_bits(), v.im.to_bits());
        assert_eq!(scratch.mapv(bits), expected.mapv(bits));
        if packed {
            let blocks = cache.get().unwrap().evaluate_blocks(wave)?.unwrap();
            let width = (l + 1).pow(2);
            let n = states.len();
            let mut panel = vec![Complex32::default(); 2 * width * n];
            // Exercise both the contiguous residual rows and the gather
            // used by the symmetry projection, including a nonzero offset.
            for (first, selected, atoms) in [(1, &[][..], [1, 2]), (0, &[3, 0][..], [3, 0])] {
                blocks.expand(n, first, selected, &mut panel);
                for (j, column) in panel.chunks_exact(2 * width).enumerate() {
                    for (i, &z) in column.iter().enumerate() {
                        let row = atoms[i / width] * width + i % width;
                        assert_eq!(bits(z), bits(expected[(row, j)]));
                        assert_eq!(bits(blocks.entry(row, j, n)), bits(z));
                    }
                }
            }
        }
    }
    assert_eq!(
        cache.get().and_then(|g| g.packed_workspace()).is_some(),
        packed
    );
    Ok(cache.get().unwrap().uses_pair_damping())
}

#[test]
fn streamed_d_pairs_match_general_assembly_bitwise() -> Result<(), Box<dyn Error>> {
    use crate::fms::{FmsRealSpacePlanInput, fms_real_space_plan, pairs::fms_plan_free_propagator};
    // 69 distinct radii inside the cutoff exceed the 4N shell budget and
    // leave a partial batch. Both rotations and damping can be directed.
    let atoms = (0..13)
        .map(|i| FmsAtom {
            position: [
                0.25 * i as f32,
                0.04 * (i * i) as f32,
                0.37 * (i % 3) as f32,
            ],
            potential: 0,
        })
        .collect::<Vec<_>>();
    let mut rotations = fms_yprep_geometry(2, 2, &atoms)?.rotations;
    rotations[(2, 2, 2, 0, 3, 2)] += Complex32::new(0.01, -0.03);
    let mut displacements = Array2::zeros((13, 13).f());
    displacements[(2, 3)] = 0.01;
    let xnlm = legendre_normalization_table(2)?;
    let spin_orbit = spin_orbit_coupling_tables(2)?;
    let plan = fms_real_space_plan(FmsRealSpacePlanInput {
        lfms: 0,
        minv: 0,
        spin_channels: 1,
        spin_selector: 0,
        atoms: &atoms,
        max_potential: 0,
        global_lmax: 2,
        raw_potential_lmax: &[2],
        state_capacity: None,
        spin_orbit: &spin_orbit,
        direct_cutoff: 5.0,
        mean_square_displacements: displacements.view(),
        xnlm: xnlm.view(),
        rotations: rotations.view(),
        calculated_l: &[true; 3],
        convergence_tolerance: 1.0e-5,
        zero_tolerance: 0.0,
        full_scattering_matrix_requested: false,
        retain_setup: false,
        retain_pair_tables: false,
        retain_free_propagator: false,
        retain_t_matrix: false,
        retain_system_matrix: false,
    })?;
    let mut matrix = Array2::zeros((0, 0));
    for wave in [
        Complex32::new(1.2, 0.3),
        Complex32::new(0., 0.21),
        Complex32::new(-1., -0.),
    ] {
        let (expected, _) = fms_plan_free_propagator(&plan, &[wave], Array2::zeros((0, 0)), None)?;
        (matrix, _) = fms_plan_free_propagator(&plan, &[wave], matrix, Some(&plan.repeated))?;
        let bits = |v: Complex32| (v.re.to_bits(), v.im.to_bits());
        assert_eq!(matrix.mapv(bits), expected.mapv(bits));
    }
    assert!(plan.repeated.get().unwrap().stream_workspace() > 0);
    // Invalid radii outside the cutoff must still be reported.
    for (wave, error) in [
        (Complex32::default(), FmsError::ZeroRho),
        (Complex32::new(f32::MAX / 5.5, 0.), FmsError::NonFiniteRho),
    ] {
        assert_eq!(plan.free_propagator(&[wave]), Err(error));
    }
    Ok(())
}
