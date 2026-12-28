//! Run-scoped worker pools, progress, and cooperative interruption.
use crate::{Result, RunReport, SupportedModuleReport};
use anyhow::Context as _;
pub use refeff_core::execution::{CancellationToken, Control, Interrupted};
use refeff_core::fms::{FmsBackend, FmsSolver};
use refeff_io::fs::WorkspacePath as _;
use std::{
    cell::RefCell,
    path::{Path, PathBuf},
    sync::Arc,
};

/// Create a calculation workspace, honoring WASI's explicitly mounted scratch root.
/// Rust's `std::env::temp_dir` panics on WASI even when `TMPDIR` is set.
#[doc(hidden)]
pub fn temporary_workspace(prefix: &str) -> std::io::Result<tempfile::TempDir> {
    let mut builder = tempfile::Builder::new();
    builder.prefix(prefix);
    #[cfg(target_os = "wasi")]
    {
        let root = std::env::var_os("TMPDIR")
            .filter(|path| !path.is_empty())
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("/tmp"));
        builder.tempdir_in(root)
    }
    #[cfg(not(target_os = "wasi"))]
    builder.tempdir()
}

/// Keep private calculation files in the same filesystem as their inputs.
pub(crate) enum ScratchWorkspace {
    Disk(tempfile::TempDir),
    Memory(refeff_io::fs::Scratch),
}

impl ScratchWorkspace {
    pub(crate) fn new(parent: &Path, prefix: &str) -> std::io::Result<Self> {
        match refeff_io::fs::Scratch::new(parent)? {
            Some(dir) => Ok(Self::Memory(dir)),
            None => temporary_workspace(prefix).map(Self::Disk),
        }
    }

    pub(crate) fn path(&self) -> &Path {
        match self {
            Self::Disk(dir) => dir.path(),
            Self::Memory(dir) => dir.path(),
        }
    }

    pub(crate) fn stage_inputs(&self, work_dir: &Path, mut inputs: Vec<PathBuf>) -> Result<()> {
        inputs.sort();
        inputs.dedup();
        for relative in inputs {
            let source = work_dir.join(&relative);
            if !source.is_artifact() {
                continue;
            }
            let target = self.path().join(relative);
            if let Some(parent) = target.parent() {
                refeff_io::fs::create_dir_all(parent)?;
            }
            refeff_io::fs::copy(&source, &target)
                .with_context(|| format!("failed to stage {}", source.display()))?;
        }
        Ok(())
    }
}

/// An event emitted at an actual scheduler boundary.
#[derive(Clone, Debug)]
pub enum Event {
    /// Files owned by a reused stage, relative to its calculation directory.
    Artifacts {
        root: std::path::PathBuf,
        paths: Vec<std::path::PathBuf>,
    },
    Diagnostic {
        code: &'static str,
        module: &'static str,
        message: String,
    },
    Spectrum(Spectrum),
    Paths(Arc<refeff_io::PathsDatData>),
    /// Preparation or execution of this stage is beginning.
    StageStarted(&'static str),
    /// Completed iterations or energy points within a running stage.
    Advanced {
        name: &'static str,
        completed: usize,
        total: usize,
    },
    /// This stage has finished successfully.
    StageCompleted(SupportedModuleReport),
}
/// Callback invoked synchronously on the calculation's coordinator.
pub type Observer = Arc<dyn Fn(Event) + Send + Sync>;
/// Per-calculation controls. No global Rayon initialization is performed.
#[derive(Clone, Default)]
pub struct ExecutionOptions {
    /// Compact real-space scattering strategy for all stages on this pool.
    pub fms_backend: FmsBackend,
    pub threads: Option<usize>,
    pub control: Control,
    pub observer: Option<Observer>,
    /// Capture final chi/xmu values from this output directory.
    pub spectrum_root: Option<std::path::PathBuf>,
    /// Omit final chi/xmu text only when no later stage consumes it.
    pub omit_final_spectra: bool,
}
thread_local! {
    static FMS_SOLVER: RefCell<FmsSolver> = RefCell::new(FmsSolver::default());
}
pub(crate) fn fms_solver() -> FmsSolver {
    FMS_SOLVER.with(|solver| solver.borrow().clone())
}
thread_local! { static OBSERVER: RefCell<Option<Observer>> = RefCell::new(None); }
pub(crate) fn start(name: &'static str) -> Result<()> {
    refeff_core::execution::checkpoint()?;
    let name = crate::ModuleName::parse(name).map_or(name, crate::ModuleName::as_str);
    emit(Event::StageStarted(name));
    // A callback may itself request cancellation.
    refeff_core::execution::checkpoint()?;
    Ok(())
}
pub(crate) fn emit(event: Event) {
    let observer = OBSERVER.with(|observer| observer.borrow().clone());
    if let Some(observer) = observer {
        observer(event);
    }
}

/// Collect cache-owned files while forwarding every event to the caller.
pub(crate) fn collect_declared_artifacts<T>(
    root: &std::path::Path,
    run: impl FnOnce() -> Result<T>,
) -> Result<(T, Vec<std::path::PathBuf>)> {
    let files = Arc::new(std::sync::Mutex::new(std::collections::BTreeSet::new()));
    let received = files.clone();
    let root = root.to_path_buf();
    let previous = OBSERVER.with(|observer| observer.borrow().clone());
    let forward = previous.clone();
    let observer: Observer = Arc::new(move |event| {
        if let Event::Artifacts {
            root: directory,
            paths,
        } = &event
        {
            if *directory == root {
                received
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .extend(paths.iter().cloned());
            }
        }
        if let Some(forward) = &forward {
            forward(event);
        }
    });
    struct Restore(Option<Observer>);
    impl Drop for Restore {
        fn drop(&mut self) {
            OBSERVER.with(|observer| *observer.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(previous);
    OBSERVER.with(|current| *current.borrow_mut() = Some(observer));
    let result = run()?;
    let files = files
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .cloned()
        .collect();
    Ok((result, files))
}

pub(crate) fn captures_spectra() -> bool {
    SPECTRA.with(|settings| settings.borrow().0.is_some())
}
/// Execute with scoped settings, using an owned worker pool on native targets.
/// WebAssembly runs on the current thread; requested thread counts are clamped to one.
pub fn with_execution<T: Send>(
    options: &ExecutionOptions,
    run: impl FnOnce() -> Result<T> + Send,
) -> Result<T> {
    WorkerPool::default().run(options, run)
}

/// Retain at most one idle pool per runner. Concurrent or recursive calls
/// can acquire their own workers without waiting for another run to finish.
#[doc(hidden)]
#[derive(Default)]
pub struct WorkerPool {
    #[cfg(not(target_arch = "wasm32"))]
    idle: std::sync::Mutex<Option<(Option<usize>, rayon::ThreadPool)>>,
}

impl WorkerPool {
    pub fn execute(
        &self,
        input: &std::path::Path,
        output: &std::path::Path,
        options: &ExecutionOptions,
    ) -> Result<RunReport> {
        self.run(options, || crate::execute_feff(input, output))
    }

    fn run<T: Send>(
        &self,
        options: &ExecutionOptions,
        run: impl FnOnce() -> Result<T> + Send,
    ) -> Result<T> {
        options.control.check()?;
        let solver = FmsSolver::new(options.fms_backend).map_err(anyhow::Error::msg)?;
        #[cfg(not(target_arch = "wasm32"))]
        {
            use refeff_io::fs::Workspace;
            let idle = self
                .idle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            let pool = match idle {
                Some((threads, pool)) if threads == options.threads => pool,
                _ => rayon::ThreadPoolBuilder::new()
                    .num_threads(options.threads.unwrap_or(0))
                    .start_handler(|_| refeff_linalg::install_worker())
                    .build()?,
            };
            let workspace = Workspace::current();
            pool.broadcast(|_| {
                refeff_core::execution::install_worker(options.control.clone());
                FMS_SOLVER.set(solver.clone());
                Workspace::install_on_worker(workspace.clone());
            });
            let result = pool.install(|| with_settings(options, run));
            // Release the complete workspace and all per-run state before
            // returning the workers. On unwind the local pool is dropped.
            pool.broadcast(|_| {
                Workspace::install_on_worker(None);
                refeff_core::execution::install_worker(Control::default());
                FMS_SOLVER.set(FmsSolver::default());
                ACTIONS.with_borrow_mut(|actions| actions.clear());
            });
            let mut idle = self
                .idle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if idle.is_none() {
                *idle = Some((options.threads, pool));
            }
            result
        }
        #[cfg(target_arch = "wasm32")]
        {
            struct Restore(FmsSolver);
            impl Drop for Restore {
                fn drop(&mut self) {
                    FMS_SOLVER.with(|current| current.replace(std::mem::take(&mut self.0)));
                }
            }
            let _solver = Restore(FMS_SOLVER.with(|current| current.replace(solver)));
            refeff_core::execution::with_control(options.control.clone(), || {
                with_settings(options, run)
            })
        }
    }
}

fn with_settings<T>(options: &ExecutionOptions, run: impl FnOnce() -> Result<T>) -> Result<T> {
    struct Restore(Option<Observer>);
    impl Drop for Restore {
        fn drop(&mut self) {
            OBSERVER.with(|current| *current.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(OBSERVER.with(|current| current.replace(options.observer.clone())));
    struct RestoreSpectra((Option<std::path::PathBuf>, bool));
    impl Drop for RestoreSpectra {
        fn drop(&mut self) {
            SPECTRA.with(|settings| *settings.borrow_mut() = self.0.clone());
        }
    }
    let _spectra = RestoreSpectra(SPECTRA.with(|settings| {
        settings.replace((options.spectrum_root.clone(), options.omit_final_spectra))
    }));
    options.control.check()?;
    let result = run()?;
    options.control.check()?;
    let solver = fms_solver();
    let (accepted, retried) = solver.symmetry_counts();
    if accepted != 0 || retried != 0 {
        emit(Event::Diagnostic {
            code: "fms_symmetry",
            module: "fms",
            message: format!(
                "FMS symmetry accepted {accepted} reduced systems and retried {retried} with full CPU LU"
            ),
        });
    }
    let (accepted, retried) = solver.schur_counts();
    if accepted != 0 || retried != 0 {
        emit(Event::Diagnostic {
            code: "fms_schur",
            module: "fms",
            message: format!(
                "FMS accepted {accepted} Schur complement systems and retried {retried} with full-size LU"
            ),
        });
    }
    let (accepted, retried) = solver.blocked_counts();
    if accepted != 0 || retried != 0 {
        emit(Event::Diagnostic {
            code: "fms_blocked_lu",
            module: "fms",
            message: format!(
                "FMS accepted {accepted} full-size blocked LU systems and retried {retried} with ordinary CPU LU"
            ),
        });
    }
    if let Some(message) = solver.gpu_summary() {
        emit(Event::Diagnostic {
            code: "fms_gpu",
            module: "fms",
            message,
        });
    }
    Ok(result)
}
/// Execute the scheduler using isolated settings and live events.
pub fn execute_with_options(
    input: &std::path::Path,
    output: &std::path::Path,
    options: &ExecutionOptions,
) -> Result<RunReport> {
    WorkerPool::default().execute(input, output, options)
}

thread_local! { static ACTIONS: RefCell<std::collections::BTreeMap<&'static str, crate::StageStatus>> = const { RefCell::new(std::collections::BTreeMap::new()) }; }
pub(crate) fn record_action(stage: &'static str, action: crate::StageStatus) {
    ACTIONS.with(|actions| actions.borrow_mut().insert(stage, action));
}
pub(crate) fn take_action(stage: &str) -> Option<crate::StageStatus> {
    ACTIONS.with(|actions| actions.borrow_mut().remove(stage))
}

pub(crate) fn advance(name: &'static str, completed: usize, total: usize) -> Result<()> {
    refeff_core::execution::checkpoint()?;
    emit(Event::Advanced {
        name,
        completed,
        total,
    });
    refeff_core::execution::checkpoint()?;
    Ok(())
}

/// Typed final spectrum transported independently of FEFF text serialization.
#[derive(Clone, Debug)]
pub enum Spectrum {
    Chi(Arc<refeff_io::ChiDatData>),
    Xmu(Arc<refeff_io::XmuDatData>),
}
thread_local! { static SPECTRA: RefCell<(Option<std::path::PathBuf>, bool)> = const { RefCell::new((None, false)) }; }
pub(crate) fn retain_chi(path: &std::path::Path, data: &refeff_io::ChiDatData) -> bool {
    retain_spectrum(path, "chi.dat", || Spectrum::Chi(Arc::new(data.clone())))
}
pub(crate) fn retain_xmu(path: &std::path::Path, data: &refeff_io::XmuDatData) -> bool {
    retain_spectrum(path, "xmu.dat", || Spectrum::Xmu(Arc::new(data.clone())))
}
pub(crate) fn retain_paths(path: &std::path::Path, data: refeff_io::PathsDatData) {
    if SPECTRA.with(|settings| {
        settings
            .borrow()
            .0
            .as_ref()
            .is_some_and(|root| root.join("paths.dat") == path)
    }) {
        emit(Event::Paths(Arc::new(data)));
    }
}
fn retain_spectrum(
    path: &std::path::Path,
    name: &str,
    spectrum: impl FnOnce() -> Spectrum,
) -> bool {
    let (root, omit) = SPECTRA.with(|settings| settings.borrow().clone());
    if root.is_some_and(|root| root.join(name) == path) {
        emit(Event::Spectrum(spectrum()));
        return omit;
    }
    false
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn independent_calculations_share_no_execution_lock() {
    use std::{sync::mpsc::channel, time::Duration};

    let (entered, ready) = channel();
    let (release, wait) = channel();
    let timeout = Duration::from_secs(10);
    let pool = &WorkerPool::default();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let options = ExecutionOptions {
                threads: Some(1),
                ..Default::default()
            };
            pool.run(&options, move || {
                entered.send(())?;
                wait.recv_timeout(timeout)?;
                assert_eq!(rayon::current_num_threads(), 1);
                Ok(())
            })
            .unwrap();
        });
        ready.recv_timeout(timeout).unwrap();
        let options = ExecutionOptions {
            threads: Some(2),
            ..Default::default()
        };
        pool.run(&options, || {
            assert_eq!(rayon::current_num_threads(), 2);
            release.send(())?;
            Ok(())
        })
        .unwrap();
    });
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn reused_worker_has_no_prior_workspace_cancellation_or_actions() {
    use refeff_io::fs::Workspace;
    let pool = WorkerPool::default();
    let mut options = ExecutionOptions {
        threads: Some(1),
        fms_backend: FmsBackend::Dense,
        ..Default::default()
    };
    let mut worker = None;
    let cancelled = Workspace::run(|workspace| {
        pool.run(&options, || {
            assert_eq!(Workspace::current().unwrap().path(), workspace.path());
            worker = Some(std::thread::current().id());
            options.control.cancellation.cancel();
            record_action("fms", crate::StageStatus::Cached);
            assert_eq!(
                refeff_core::execution::checkpoint(),
                Err(Interrupted::Cancelled)
            );
            Ok(())
        })
        .unwrap_err()
    });
    assert_eq!(
        cancelled.downcast_ref::<Interrupted>(),
        Some(&Interrupted::Cancelled)
    );
    options.control = Control::default();
    options.fms_backend = FmsBackend::Auto;
    pool.run(&options, || {
        assert_eq!(worker, Some(std::thread::current().id()));
        assert!(Workspace::current().is_none());
        assert_eq!(fms_solver().backend(), FmsBackend::Auto);
        assert_eq!(take_action("fms"), None);
        refeff_core::execution::checkpoint()?;
        Ok(())
    })
    .unwrap();
}
