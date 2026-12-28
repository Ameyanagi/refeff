#![forbid(unsafe_code)]
#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented
    )
)]

//! Linear algebra bridge for the FEFF10 Rust port.
//!
//! FEFF module state is stored in `ndarray`. This adapter uses `faer` for
//! the solvers and Apple Accelerate for large single-complex residual
//! products and blocked LU updates on Apple Silicon.

mod convert;
mod eigen;
mod error;
mod least_squares;
mod lu;
mod matrix;
mod types;
mod validation;

pub use convert::{
    complex_from_faer, complex_matmul, complex_to_faer, complex32_from_faer, complex32_matmul,
    complex32_matmul_rhs, complex32_to_faer, real_from_faer, real_matmul, real_to_faer,
};
pub use eigen::{
    Real32Symmetric2x2Eigen, Real32SymmetricEigen, Real64SymmetricEigen,
    complex32_general_eigenvalues, real32_symmetric_2x2_eigen, real32_symmetric_2x2_eigenvalues,
    real32_symmetric_eigen, real32_symmetric_eigenvalues, real64_symmetric_eigen,
    real64_symmetric_eigenvalues,
};
pub use error::LinalgError;
pub use least_squares::{complex_least_squares_normal_eq, complex_polyfit, complex_polyval};
pub use lu::{
    Complex32FaerLu, Complex32InPlaceLu, Complex32Lu, ComplexLu, RealLu, complex_lu_factor,
    complex_lu_solve, complex_lu_solve_vector, complex32_blocked_lu_workspace,
    complex32_faer_lu_factor, complex32_faer_lu_solve, complex32_faer_lu_solve_in_place,
    complex32_lu_factor, complex32_lu_solve, complex32_lu_solve_vector, complex32_solve_blocked,
    complex32_solve_disposable, real_lu_factor, real_lu_solve, real_lu_solve_vector,
};
pub use matrix::{feff_determinant, feff_inverse};
pub use types::SymmetricTriangle;

#[cfg(not(target_arch = "wasm32"))]
thread_local! {
    static WORKER_PARALLELISM: std::cell::Cell<Option<faer::Par>> = const { std::cell::Cell::new(None) };
}

/// Bind linear algebra calls on this dedicated worker to its Rayon pool.
/// Called once on worker startup. No process-wide settings are changed.
#[cfg(not(target_arch = "wasm32"))]
#[doc(hidden)]
pub fn install_worker() {
    let pool = faer::Par::rayon(0);
    WORKER_PARALLELISM.set(Some(if pool.degree() == 1 {
        faer::Par::Seq
    } else {
        pool
    }));
}

fn parallelism() -> faer::Par {
    #[cfg(not(target_arch = "wasm32"))]
    {
        WORKER_PARALLELISM
            .get()
            .unwrap_or_else(faer::get_global_parallelism)
    }
    #[cfg(target_arch = "wasm32")]
    {
        faer::Par::Seq
    }
}

/// Bound the number of threads `faer`'s solvers and matrix products use.
///
/// `Some(1)` selects `faer::Par::Seq` for a fully deterministic, single-threaded
/// run (used for golden-output validation and reproducible HPC batch jobs).
/// `Some(n)` for `n > 1` requests up to `n` workers from the current Rayon
/// pool. `None` or `Some(0)` restores faer's default of drawing on however
/// many threads Rayon reports as available.
///
/// This sets `faer`'s *global* parallelism setting and therefore affects every
/// unscoped call that uses faer defaults. Dedicated runner workers pass
/// their own parallelism directly to each numerical kernel.
/// WebAssembly always selects sequential execution, regardless of the bound.
pub fn set_parallelism(threads: Option<usize>) {
    #[cfg(not(target_arch = "wasm32"))]
    let par = match threads {
        Some(1) => faer::Par::Seq,
        Some(n) => faer::Par::rayon(n),
        None => faer::Par::rayon(0),
    };
    #[cfg(target_arch = "wasm32")]
    let par = {
        let _ = threads;
        faer::Par::Seq
    };
    faer::set_global_parallelism(par);
}

#[cfg(test)]
mod tests;

/// Temporarily set faer's global policy for legacy, unscoped callers.
/// Runner-owned pools are independent of this legacy lock.
/// The previous policy is restored on errors and unwinding. Unrelated faer callers
/// must coordinate externally; faer's high-level solver policy is process-global.
pub fn with_parallelism<T>(threads: usize, run: impl FnOnce() -> T) -> T {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _lock = LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct Restore(faer::Par);
    impl Drop for Restore {
        fn drop(&mut self) {
            faer::set_global_parallelism(self.0);
        }
    }
    let _restore = Restore(faer::get_global_parallelism());
    set_parallelism(Some(threads));
    run()
}
