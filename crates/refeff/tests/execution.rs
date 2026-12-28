#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
use refeff::{CancellationToken, Error, FileRunRequest, ProgressEvent, ProgressSink, Runner};
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};
const INPUT: &str =
    "TITLE contracts\nCONTROL 0 0 0 0 0 0\nPOTENTIALS\n0 29 Cu\nATOMS\n0 0 0 0 Cu\nEND\n";

#[test]
fn execution_controls_reach_checkpoints_and_restore_after_failure() {
    use refeff_engine::execution::{ExecutionOptions, with_execution};
    let token = CancellationToken::default();
    let options = ExecutionOptions {
        control: refeff::core::execution::Control {
            cancellation: token.clone(),
            ..Default::default()
        },
        threads: Some(1),
        ..Default::default()
    };
    let error = with_execution(&options, || {
        token.cancel();
        refeff::core::execution::checkpoint()?;
        Ok(())
    })
    .unwrap_err();
    assert_eq!(
        error.downcast_ref::<refeff::Interrupted>(),
        Some(&refeff::Interrupted::Cancelled)
    );
    // WASI installs controls on the coordinator rather than disposable workers.
    // Failed runs must not leave cancellation attached to the next calculation.
    assert!(refeff::core::execution::checkpoint().is_ok());
    with_execution(&ExecutionOptions::default(), || {
        refeff::core::execution::checkpoint()?;
        Ok(())
    })
    .unwrap();
}

#[test]
fn cancellation_at_the_end_of_the_last_stage_prevents_success() {
    use refeff_engine::execution::{ExecutionOptions, with_execution};
    let token = CancellationToken::default();
    let options = ExecutionOptions {
        control: refeff::core::execution::Control {
            cancellation: token.clone(),
            ..Default::default()
        },
        threads: Some(1),
        ..Default::default()
    };
    let result = with_execution(&options, || {
        token.cancel();
        Ok(())
    });
    assert_eq!(
        result.unwrap_err().downcast_ref::<refeff::Interrupted>(),
        Some(&refeff::Interrupted::Cancelled)
    );
}

#[test]
fn progress_callback_can_run_an_independent_calculation() {
    use refeff::MemoryRunRequest;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct Nested(AtomicBool);
    impl ProgressSink for Nested {
        fn event(&self, event: ProgressEvent<'_>) {
            if let ProgressEvent::StageStarted("rdinp") = event {
                let input = INPUT.replace("contracts", "inner");
                let result = Runner::new()
                    .with_threads(NonZeroUsize::new(2).unwrap())
                    .run_in_memory(MemoryRunRequest::new(input.as_bytes().to_vec()))
                    .unwrap();
                assert_eq!(result.artifacts.get("feff.inp").unwrap(), input.as_bytes());
                self.0.store(true, Ordering::Relaxed);
            }
        }
    }

    let sink = Arc::new(Nested(AtomicBool::new(false)));
    let result = Runner::new()
        .with_threads(NonZeroUsize::new(1).unwrap())
        .with_progress_sink(sink.clone())
        .run_in_memory(MemoryRunRequest::new(INPUT.as_bytes().to_vec()))
        .unwrap();
    assert!(sink.0.load(Ordering::Relaxed));
    assert_eq!(result.artifacts.get("feff.inp").unwrap(), INPUT.as_bytes());
}

struct Sink {
    token: CancellationToken,
    events: Mutex<Vec<String>>,
    cancel_at: &'static str,
}

impl ProgressSink for Sink {
    fn event(&self, event: ProgressEvent<'_>) {
        let name = match event {
            ProgressEvent::RunStarted(_) => "run".to_owned(),
            ProgressEvent::StageStarted(name) => {
                if self.cancel_at == name {
                    self.token.cancel();
                }
                format!("start:{name}")
            }
            ProgressEvent::StageCompleted(stage) => format!("done:{}", stage.name),
            ProgressEvent::RunCompleted(_) => "complete".to_owned(),
            ProgressEvent::RunFailed(_) => "failed".to_owned(),
            ProgressEvent::RunCancelled(_) => "cancelled".to_owned(),
            _ => return,
        };
        self.events.lock().unwrap().push(name);
    }
}
#[test]
fn live_callback_can_cancel_before_stage_writes() {
    let root = refeff_engine::execution::temporary_workspace("refeff-test-").unwrap();
    let input = root.path().join("feff.inp");
    std::fs::write(&input, INPUT).unwrap();
    let output = root.path().join("out");
    let token = CancellationToken::default();
    let sink = Arc::new(Sink {
        token: token.clone(),
        events: Mutex::new(Vec::new()),
        cancel_at: "rdinp",
    });
    let error = Runner::new()
        .with_threads(NonZeroUsize::new(1).unwrap())
        .with_cancellation(token)
        .with_progress_sink(sink.clone())
        .run_files(FileRunRequest::new(input, &output))
        .unwrap_err();
    assert!(matches!(
        error,
        Error::Pipeline {
            code: "interrupted",
            ..
        }
    ));
    assert!(!output.join("pot.inp").exists());
    assert_eq!(
        *sink.events.lock().unwrap(),
        ["run", "start:rdinp", "cancelled"]
    );
}
#[test]
fn deadline_is_checked_before_writes() {
    let root = refeff_engine::execution::temporary_workspace("refeff-test-").unwrap();
    let input = root.path().join("feff.inp");
    std::fs::write(&input, INPUT).unwrap();
    let output = root.path().join("out");
    assert!(
        Runner::new()
            .with_deadline(std::time::Instant::now())
            .run_files(FileRunRequest::new(input, &output))
            .is_err()
    );
    assert!(!output.join("pot.inp").exists());
}

#[cfg(feature = "full")]
#[test]
fn mpse_stages_external_loss_for_separate_file_and_memory_runs() {
    use refeff::MemoryRunRequest;
    use std::fs;

    let root = refeff_engine::execution::temporary_workspace("refeff-mpse-").unwrap();
    let inputs = root.path().join("inputs");
    fs::create_dir(&inputs).unwrap();
    let input = inputs.join("feff.inp");
    let text = INPUT.replace("POTENTIALS", "INCLUDE controls.inp\nPOTENTIALS");
    let controls = "SELF\nMPSE 1 4\n";
    let loss = "5 0.18\n12 0.45\n25 0.32\n60 0.2\n120 0.11\n250 0.05\n500 0.02\n";
    fs::write(&input, &text).unwrap();
    fs::write(inputs.join("controls.inp"), controls).unwrap();
    fs::write(inputs.join("loss.dat"), loss).unwrap();

    let runner = || Runner::new().with_threads(NonZeroUsize::new(1).unwrap());
    runner()
        .run_files(FileRunRequest::new(&input, &inputs))
        .unwrap();
    assert_eq!(fs::read_to_string(inputs.join("loss.dat")).unwrap(), loss);
    let poles = fs::read(inputs.join("exc.dat")).unwrap();
    assert_eq!(
        refeff::io::read_exc_dat(inputs.join("exc.dat"))
            .unwrap()
            .pole_count(),
        4
    );
    for (name, run) in [("disk", runner()), ("ram", runner().with_memory_staging())] {
        let output = root.path().join(name);
        run.run_files(FileRunRequest::new(&input, &output)).unwrap();
        assert_eq!(fs::read_to_string(output.join("loss.dat")).unwrap(), loss);
        assert_eq!(fs::read(output.join("exc.dat")).unwrap(), poles);
    }

    let mut request = MemoryRunRequest::new(text)
        .with_input_name("inputs/feff.inp")
        .unwrap();
    request
        .insert_artifact("inputs/controls.inp", controls)
        .unwrap();
    request.insert_artifact("inputs/loss.dat", loss).unwrap();
    let result = runner().run_in_memory(request).unwrap();
    assert_eq!(result.artifacts.get("exc.dat"), Some(poles.as_slice()));
}

#[test]
fn rdinp_preserves_workspace_loss_and_skips_opcons_or_inactive_mpse() {
    use std::fs;

    let root = refeff_engine::execution::temporary_workspace("refeff-mpse-").unwrap();
    let input = root.path().join("feff.inp");
    let output = root.path().join("out");
    let table = output.join("loss.dat");
    let source = root.path().join("loss.dat");
    fs::write(&source, "external table").unwrap();
    for cards in ["", "MPSE 0\n", "MPSE 2 100\nOPCONS\n"] {
        fs::write(&input, format!("{cards}{INPUT}")).unwrap();
        refeff_engine::execute_rdinp(&input, &output).unwrap();
        assert!(!table.exists(), "unexpected loss table for {cards:?}");
    }

    fs::write(&input, format!("MPSE 1 4\n{INPUT}")).unwrap();
    fs::write(&table, "workspace table").unwrap();
    refeff_engine::execute_rdinp(&input, &output).unwrap();
    assert_eq!(fs::read_to_string(&table).unwrap(), "workspace table");
    fs::remove_file(&source).unwrap();
    fs::remove_file(&table).unwrap();
    // Partial workflows can provide cached excitation poles without a loss table.
    refeff_engine::execute_rdinp(&input, &output).unwrap();
    assert!(!table.exists());
}

#[test]
fn sequential_thread_settings_work_without_global_pool_initialization() {
    for threads in [1, 2, 1] {
        let root = refeff_engine::execution::temporary_workspace("refeff-test-").unwrap();
        let input = root.path().join("feff.inp");
        std::fs::write(&input, INPUT).unwrap();
        let output = root.path().join("out");
        std::fs::create_dir(&output).unwrap();
        std::fs::write(output.join("notes.txt"), "user notes").unwrap();
        let report = Runner::new()
            .with_memory_staging()
            .with_threads(NonZeroUsize::new(threads).unwrap())
            .run_files(FileRunRequest::new(input, &output))
            .unwrap();
        assert_eq!(
            std::fs::read(output.join("notes.txt")).unwrap(),
            b"user notes"
        );
        assert!(
            !report
                .artifacts
                .iter()
                .any(|path| path.ends_with("notes.txt"))
        );
    }
}
#[cfg(unix)]
#[test]
fn artifact_traversal_does_not_follow_symlink_cycles_or_escape() {
    let root = refeff_engine::execution::temporary_workspace("refeff-test-").unwrap();
    let input = root.path().join("feff.inp");
    std::fs::write(&input, INPUT).unwrap();
    let output = root.path().join("out");
    std::fs::create_dir(&output).unwrap();
    std::os::unix::fs::symlink(&output, output.join("cycle")).unwrap();
    std::os::unix::fs::symlink(root.path(), output.join("outside")).unwrap();
    let report = Runner::new()
        .with_threads(NonZeroUsize::new(1).unwrap())
        .run_files(FileRunRequest::new(input, output))
        .unwrap();
    assert!(
        report
            .artifacts
            .iter()
            .all(|path| !path.starts_with("cycle") && !path.starts_with("outside"))
    );
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "full EXAFS parity runs in the release gate"
)]
fn typed_only_exafs_matches_serialized_spectra() {
    use refeff::{ArtifactSelection, MemoryRunRequest};
    let input = include_bytes!("data/znse.inp");
    let runner = || Runner::new().with_threads(NonZeroUsize::new(1).unwrap());
    let file = runner()
        .run_in_memory(MemoryRunRequest::new(input.to_vec()))
        .unwrap();
    let typed = runner()
        .with_artifacts(ArtifactSelection::None)
        .run_in_memory(MemoryRunRequest::new(input.to_vec()))
        .unwrap();
    assert!(typed.artifacts.is_empty());
    assert_eq!(typed.paths, file.paths);
    assert!(!typed.paths.as_ref().unwrap().paths.is_empty());
    let expected = refeff::io::chi_dat::parse_chi_dat(
        std::str::from_utf8(file.artifacts.get("chi.dat").unwrap()).unwrap(),
    )
    .unwrap();
    let actual = typed.spectra.chi.unwrap();
    assert_eq!(actual.point_count(), expected.point_count());
    for (a, b) in actual.chi.iter().zip(expected.chi.iter()) {
        assert!((a - b).abs() <= 5e-8 + b.abs() * 5e-5);
    }
    assert_eq!(
        typed.spectra.xmu.unwrap().photon_energy_ev.len(),
        file.spectra.xmu.unwrap().photon_energy_ev.len()
    );
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "full EXAFS parity runs in the release gate"
)]
fn memory_and_file_runs_preserve_exafs_handoffs() {
    use refeff::{FmsBackend, MemoryRunRequest};
    let root = refeff_engine::execution::temporary_workspace("refeff-exafs-").unwrap();
    let input = root.path().join("feff.inp");
    let output = root.path().join("results");
    let bytes = include_bytes!("data/znse.inp");
    std::fs::write(&input, bytes).unwrap();
    let runner = Runner::new()
        .with_threads(NonZeroUsize::new(2).unwrap())
        .with_fms_backend(FmsBackend::Dense);
    let disk = runner
        .run_files(FileRunRequest::new(&input, &output))
        .unwrap();
    let mut request = MemoryRunRequest::new(b"INCLUDE nested/entry.inp\n".to_vec());
    request
        .insert_artifact("nested/entry.inp", b"INCLUDE ../znse.inp\n".to_vec())
        .unwrap();
    request.insert_artifact("znse.inp", bytes.to_vec()).unwrap();
    let memory = runner.run_in_memory(request).unwrap();
    assert!(memory.artifacts.contains("chi.dat"));
    assert!(memory.artifacts.contains("xmu.dat"));
    for path in disk.artifacts {
        let expected = std::fs::read(output.join(&path)).unwrap();
        assert!(
            memory.artifacts.get(&path) == Some(expected.as_slice()),
            "different bytes in {}",
            path.display()
        );
    }
}

#[cfg(feature = "full")]
fn screened_copper(spectrum: &str) -> String {
    use std::fmt::Write as _;
    let mut copper = format!(
        "TITLE Cu K edge
CONTROL 1 1 1 1 1 1
EXCHANGE 0 0 0 0
SCF 4.0 0
COREHOLE RPA
{spectrum} 8.0 0.07 0.0
FMS 4.0 0
POTENTIALS
0 29 Cu 3 3 0.01
1 29 Cu 3 3 1.0
ATOMS
0 0 0 0
",
    );
    // FCC sites in units of half the Cu lattice constant.
    for i in -3..=3 {
        for j in -3..=3 {
            for k in -3..=3 {
                let radius_squared = i * i + j * j + k * k;
                if (i + j + k) % 2 == 0 && (1..=14).contains(&radius_squared) {
                    let [x, y, z] = [i, j, k].map(|n| 1.805 * f64::from(n));
                    writeln!(copper, "{x:8.4} {y:8.4} {z:8.4} 1").unwrap();
                }
            }
        }
    }
    copper.push_str("END\n");
    copper
}

#[cfg(feature = "full")]
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "full DANES calculation runs in the release gate"
)]
fn anomalous_scattering_preserves_dense_scf_potentials() {
    use refeff::{FmsBackend, MemoryRunRequest};
    let run = |backend| {
        Runner::new()
            .with_threads(NonZeroUsize::new(4).unwrap())
            .with_fms_backend(backend)
            .run_in_memory(MemoryRunRequest::new(screened_copper("DANES").into_bytes()))
            .unwrap()
    };
    let dense = run(FmsBackend::Dense);
    let auto = run(FmsBackend::Auto);
    for name in ["pot.bin", "chemical.dat"] {
        assert!(
            auto.artifacts.get(name).unwrap() == dense.artifacts.get(name).unwrap(),
            "{name}"
        );
    }
    let read =
        |bytes: &[u8]| refeff::io::parse_danes_dat(std::str::from_utf8(bytes).unwrap()).unwrap();
    let expected = read(dense.artifacts.get("danes.dat").unwrap());
    let observed = read(auto.artifacts.get("danes.dat").unwrap());
    for (reference, actual) in [
        (expected.anomalous, observed.anomalous),
        (expected.difference, observed.difference),
    ] {
        let error = &actual - &reference;
        assert!(error.dot(&error).sqrt() <= 5e-5 * reference.dot(&reference).sqrt());
    }
}

#[cfg(feature = "full")]
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "screened XANES backend recovery runs in the release gate"
)]
fn screened_scf_backend_switch_recovers_after_cancellation_and_corrupt_phase() {
    use refeff::{FmsBackend, StageAction};
    use std::{fs, path::Path};

    let root = refeff_engine::execution::temporary_workspace("refeff-screen-").unwrap();
    let input = root.path().join("feff.inp");
    fs::write(&input, screened_copper("XANES")).unwrap();

    let files = ["wscrn.dat", "vtot.dat", "phase.bin", "xmu.dat"];
    let runner = |backend| {
        Runner::new()
            .with_fms_backend(backend)
            .with_threads(NonZeroUsize::new(4).unwrap())
    };
    let run = |backend, output: &Path| {
        runner(backend)
            .run_files(FileRunRequest::new(&input, output))
            .unwrap();
        files.map(|name| fs::read(output.join(name)).unwrap())
    };
    let reused = root.path().join("reused");
    let clean_auto = run(FmsBackend::Auto, &reused);
    let clean_dense = run(FmsBackend::Dense, &root.path().join("dense"));

    // Leave the new POT beside the previous backend's SCREEN and XSPH outputs.
    let token = CancellationToken::default();
    let error = runner(FmsBackend::Dense)
        .with_progress_sink(Arc::new(Sink {
            token: token.clone(),
            events: Mutex::new(Vec::new()),
            cancel_at: "screen",
        }))
        .with_cancellation(token)
        .run_files(FileRunRequest::new(&input, &reused))
        .unwrap_err();
    assert!(
        matches!(
            &error,
            Error::Pipeline { code: "interrupted", module: Some(module), stages, .. }
                if module == "screen" && stages.iter().any(|stage|
                    stage.name == "pot" && stage.action == StageAction::Generated)
        ),
        "{error:?}"
    );
    let resumed = run(FmsBackend::Dense, &reused);

    fs::write(reused.join("phase.bin"), b"corrupt\n").unwrap();
    let repaired = run(FmsBackend::Auto, &reused);
    for (index, name) in files.iter().enumerate() {
        assert!(resumed[index] == clean_dense[index], "resumed dense {name}");
        assert!(repaired[index] == clean_auto[index], "repaired auto {name}");
    }
}

#[cfg(feature = "full")]
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the two-pass Hubbard calculation runs in the release gate"
)]
fn managed_hubbard_refresh_matches_fresh_after_an_interrupted_upgrade() {
    use refeff::{MemoryRunRequest, StageAction, io};
    use std::fs;

    let root = refeff_engine::execution::temporary_workspace("refeff-hubbard-test-").unwrap();
    let input = root.path().join("feff.inp");
    let reused = root.path().join("reused");
    let fresh = root.path().join("fresh");
    let nio = "TITLE Magnetic LDOS cache
EDGE K
S02 1
CONTROL 1 1 1 1 1 1
EXCHANGE 0 -1 0
SCF 3 0 3
XANES 4
FMS 3.3 0
DEBYE 300 315 4
LDOS -18 12 0.1
HUBBARD 8 0 0 2
RPATH 0.1
POTENTIALS
0 8 O 1 1 0.001 0
1 28 Ni 2 2 4 2
2 8 O 1 1 4 0
ATOMS
0 0 0 1
2 0 0 0
-2 0 0 2
0 2 0 2
0 -2 0 2
0 0 2 2
0 0 -2 2
END
";
    let runner = || Runner::new().with_threads(NonZeroUsize::new(4).unwrap());
    // Both magnetic passes need the pair damping table in their own workspace.
    let pairs = (1..=7)
        .flat_map(|i| (i + 1..=7).map(move |j| format!("{i} {j} 0.002 1.4\n")))
        .collect::<String>();
    for dir in [&reused, &fresh] {
        fs::create_dir(dir).unwrap();
        fs::write(dir.join("sig2.dat"), &pairs).unwrap();
    }
    fs::write(&input, nio).unwrap();
    runner()
        .run_files(FileRunRequest::new(&input, &reused))
        .unwrap();

    // A previous calculation left a valid magnetic grid but different values.
    let path = reused.join("lmdos00.dat");
    let mut old = io::read_lmdos_dat(&path).unwrap();
    old.density[(0, 0)] += 1e-5;
    io::write_lmdos_dat(&path, &old).unwrap();
    let previous = fs::read(&path).unwrap();
    let marker = reused.join(".refeff-pot-scf-cache");
    fs::write(&marker, "refeff-pot-scf-cache-v1\n").unwrap();
    fs::write(&input, nio.replace("HUBBARD 8", "HUBBARD 4")).unwrap();
    runner()
        .run_files(FileRunRequest::new(&input, &fresh))
        .unwrap();
    assert!(previous != fs::read(fresh.join("lmdos00.dat")).unwrap());
    assert!(
        fs::read(reused.join("v_hubbard.bin")).unwrap()
            != fs::read(fresh.join("v_hubbard.bin")).unwrap()
    );

    let token = CancellationToken::default();
    let error = runner()
        .with_progress_sink(Arc::new(Sink {
            token: token.clone(),
            events: Mutex::new(Vec::new()),
            cancel_at: "ldos",
        }))
        .with_cancellation(token)
        .run_files(FileRunRequest::new(&input, &reused))
        .unwrap_err();
    assert!(
        matches!(
            &error,
            Error::Pipeline { code: "interrupted", module: Some(module), stages, .. }
                if module == "ldos" && stages.iter().any(|stage| stage.name == "pot")
        ),
        "{error:?}"
    );
    assert_eq!(
        fs::read(&marker).unwrap(),
        fs::read(fresh.join(".refeff-pot-scf-cache")).unwrap()
    );
    assert!(previous == fs::read(&path).unwrap());

    let mut request = MemoryRunRequest::new(fs::read(&input).unwrap());
    for entry in fs::read_dir(&reused).unwrap() {
        let entry = entry.unwrap();
        request
            .insert_artifact(entry.file_name(), fs::read(entry.path()).unwrap())
            .unwrap();
    }
    let memory = runner().run_in_memory(request).unwrap();
    let report = runner()
        .run_files(FileRunRequest::new(&input, &reused))
        .unwrap();
    assert!(
        report
            .stages
            .iter()
            .any(|s| s.name == "pot" && s.action == StageAction::Reused)
    );
    for name in [
        "v_hubbard.bin",
        "transformation_hubbard.bin",
        "aphase_hubbard.bin",
        "gtr_m00.bin",
        "gtr_off00.bin",
        "ldos00.dat",
        "lmdos00.dat",
        "rhocm00.dat",
        "lmdos01.dat",
        "rhocm01.dat",
        "lmdos02.dat",
        "rhocm02.dat",
        "phase.bin",
        "gg.bin",
        "xmu.dat",
    ] {
        let expected = fs::read(fresh.join(name)).unwrap();
        assert!(
            fs::read(reused.join(name)).unwrap() == expected,
            "disk {name}"
        );
        assert!(
            memory.artifacts.get(name).unwrap() == expected,
            "RAM {name}"
        );
    }
}
