use faer::{Mat, MatRef};
use ndarray::{Array2, ArrayView2, ArrayViewMut2};
use num_complex::{Complex32, Complex64};

/// Returns whether a `(rows, cols)` array with the given `strides` is laid
/// out in column-major order, i.e. the order `faer`'s `MatRef`/`MatMut`
/// `from_column_major_slice` constructors expect and that `ndarray`'s `.f()`
/// shape builder produces.
///
/// A single column (`cols <= 1`) or an empty matrix (`rows == 0 || cols ==
/// 0`) is column-major regardless of the reported column stride, since there
/// is no second column for that stride to separate.
pub(crate) fn is_column_major_2d(rows: usize, cols: usize, strides: &[isize]) -> bool {
    if rows == 0 || cols == 0 {
        return true;
    }
    strides.first().copied() == Some(1)
        && (cols == 1 || strides.get(1).copied() == Some(rows as isize))
}

/// Borrow `view`'s backing storage as a column-major slice without copying,
/// when its memory layout already matches the column-major order `faer`
/// expects (as `ndarray`'s `.f()`-shaped matrices do, e.g. the FMS system and
/// scattering matrices). Returns `None` for row-major or otherwise
/// non-contiguous storage so callers can fall back to a copy.
pub(crate) fn column_major_slice<'a, T>(view: ArrayView2<'a, T>) -> Option<&'a [T]> {
    if !is_column_major_2d(view.nrows(), view.ncols(), view.strides()) {
        return None;
    }
    view.to_slice_memory_order()
}

/// Mutable counterpart to [`column_major_slice`], used to solve directly into
/// a caller-owned buffer without an intervening `faer` copy.
pub(crate) fn column_major_slice_mut<T>(view: ArrayViewMut2<'_, T>) -> Option<&'_ mut [T]> {
    if !is_column_major_2d(view.nrows(), view.ncols(), view.strides()) {
        return None;
    }
    view.into_slice_memory_order()
}

/// A `faer` matrix view borrowed directly from `ndarray` storage when it is
/// already column-major, falling back to an owned element-wise copy
/// otherwise. This avoids the `Mat::from_fn` copy on every call for the
/// column-major matrices FMS builds throughout (`.f()`-shaped system and
/// scattering matrices).
pub(crate) enum FaerView<'a, T> {
    Borrowed(MatRef<'a, T>),
    Owned(Mat<T>),
}

impl<T> FaerView<'_, T> {
    pub(crate) fn as_ref(&self) -> MatRef<'_, T> {
        match self {
            Self::Borrowed(matrix) => *matrix,
            Self::Owned(matrix) => matrix.as_ref(),
        }
    }
}

/// Zero-copy (when column-major) view of a real `ndarray` matrix as `faer`.
pub(crate) fn real_view(view: ArrayView2<'_, f64>) -> FaerView<'_, f64> {
    match column_major_slice(view) {
        Some(slice) => FaerView::Borrowed(MatRef::from_column_major_slice(
            slice,
            view.nrows(),
            view.ncols(),
        )),
        None => FaerView::Owned(real_to_faer(view)),
    }
}

/// Zero-copy (when column-major) view of a complex `ndarray` matrix as `faer`.
pub(crate) fn complex_view(view: ArrayView2<'_, Complex64>) -> FaerView<'_, Complex64> {
    match column_major_slice(view) {
        Some(slice) => FaerView::Borrowed(MatRef::from_column_major_slice(
            slice,
            view.nrows(),
            view.ncols(),
        )),
        None => FaerView::Owned(complex_to_faer(view)),
    }
}

/// Zero-copy (when column-major) view of a single-precision complex
/// `ndarray` matrix as `faer`.
pub(crate) fn complex32_view(view: ArrayView2<'_, Complex32>) -> FaerView<'_, Complex32> {
    match column_major_slice(view) {
        Some(slice) => FaerView::Borrowed(MatRef::from_column_major_slice(
            slice,
            view.nrows(),
            view.ncols(),
        )),
        None => FaerView::Owned(complex32_to_faer(view)),
    }
}

/// Copy a real `ndarray` matrix view into a `faer` matrix.
pub fn real_to_faer(view: ArrayView2<'_, f64>) -> Mat<f64> {
    Mat::from_fn(view.nrows(), view.ncols(), |row, col| view[(row, col)])
}

/// Copy a complex `ndarray` matrix view into a `faer` matrix.
pub fn complex_to_faer(view: ArrayView2<'_, Complex64>) -> Mat<Complex64> {
    Mat::from_fn(view.nrows(), view.ncols(), |row, col| view[(row, col)])
}

/// Copy a single-precision complex `ndarray` matrix view into a `faer` matrix.
pub fn complex32_to_faer(view: ArrayView2<'_, Complex32>) -> Mat<Complex32> {
    Mat::from_fn(view.nrows(), view.ncols(), |row, col| view[(row, col)])
}

/// Copy a real `faer` matrix into row-indexed `ndarray` storage.
pub fn real_from_faer(matrix: &Mat<f64>) -> Array2<f64> {
    Array2::from_shape_fn((matrix.nrows(), matrix.ncols()), |(row, col)| {
        matrix[(row, col)]
    })
}

/// Copy a complex `faer` matrix into row-indexed `ndarray` storage.
pub fn complex_from_faer(matrix: &Mat<Complex64>) -> Array2<Complex64> {
    Array2::from_shape_fn((matrix.nrows(), matrix.ncols()), |(row, col)| {
        matrix[(row, col)]
    })
}

/// Copy a single-precision complex `faer` matrix into row-indexed `ndarray` storage.
pub fn complex32_from_faer(matrix: &Mat<Complex32>) -> Array2<Complex32> {
    Array2::from_shape_fn((matrix.nrows(), matrix.ncols()), |(row, col)| {
        matrix[(row, col)]
    })
}

fn product<T: faer::traits::ComplexField>(
    lhs: MatRef<'_, T>,
    rhs: MatRef<'_, T>,
    one: T,
) -> Mat<T> {
    let mut result = Mat::zeros(lhs.nrows(), rhs.ncols());
    faer::linalg::matmul::matmul(
        result.as_mut(),
        faer::Accum::Replace,
        lhs,
        rhs,
        one,
        crate::parallelism(),
    );
    result
}

/// Multiply two real matrices through the pure-Rust `faer` backend.
///
/// Borrows `lhs`/`rhs` directly into `faer` without an element-wise copy when
/// their storage is already column-major (as `ndarray`'s `.f()`-shaped
/// matrices are), falling back to a copy otherwise.
pub fn real_matmul(lhs: ArrayView2<'_, f64>, rhs: ArrayView2<'_, f64>) -> Array2<f64> {
    let lhs = real_view(lhs);
    let rhs = real_view(rhs);
    real_from_faer(&product(lhs.as_ref(), rhs.as_ref(), 1.))
}

/// Multiply two complex matrices through the pure-Rust `faer` backend.
///
/// Borrows `lhs`/`rhs` directly into `faer` without an element-wise copy when
/// their storage is already column-major (as `ndarray`'s `.f()`-shaped
/// matrices are), falling back to a copy otherwise.
pub fn complex_matmul(
    lhs: ArrayView2<'_, Complex64>,
    rhs: ArrayView2<'_, Complex64>,
) -> Array2<Complex64> {
    let lhs = complex_view(lhs);
    let rhs = complex_view(rhs);
    complex_from_faer(&product(lhs.as_ref(), rhs.as_ref(), Complex64::new(1., 0.)))
}

/// Multiply single-complex FEFF matrices. For FMS residuals on Apple
/// Silicon, view the interleaved complex left operand as twice as many
/// real rows and use one Accelerate SGEMM for both halves of the RHS.
pub fn complex32_matmul(
    lhs: ArrayView2<'_, Complex32>,
    rhs: ArrayView2<'_, Complex32>,
) -> Array2<Complex32> {
    complex32_matmul_rhs(rhs)(lhs)
}

/// Prepare a single-complex right operand once for a series of row panels.
/// Each call uses the full inner dimension of the original multiplication.
pub fn complex32_matmul_rhs<'a>(
    rhs: ArrayView2<'a, Complex32>,
) -> impl Fn(ArrayView2<'_, Complex32>) -> Array2<Complex32> + 'a {
    use ndarray::ShapeBuilder;
    let n = rhs.ncols();
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let packed = if rhs.nrows() >= 48
        && n > 0
        && let Some(b) = column_major_slice(rhs)
    {
        let mut data = Vec::with_capacity(2 * b.len());
        data.extend(b.iter().map(|z| z.re));
        data.extend(b.iter().map(|z| z.im));
        Array2::from_shape_vec((rhs.nrows(), 2 * n).f(), data).ok()
    } else {
        None
    };
    let rhs = complex32_view(rhs);
    move |lhs| {
        let m = lhs.nrows();
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if (m >= 64 || lhs.ncols() >= 1024)
            && let Some(real_rhs) = &packed
            && let Some(a) = column_major_slice(lhs)
            && let Ok(real_lhs) =
                ArrayView2::<f32>::from_shape((2 * m, lhs.ncols()).f(), bytemuck::cast_slice(a))
        {
            use accelerate_src as _;
            let mut product = Array2::<f32>::zeros((2 * m, 2 * n).f());
            ndarray::linalg::general_mat_mul(1., &real_lhs, real_rhs, 0., &mut product);
            // [Ar Br, Ar Bi] and [Ai Br, Ai Bi] occupy alternating rows.
            return Array2::from_shape_fn((m, n).f(), |(i, j)| {
                Complex32::new(
                    product[(2 * i, j)] - product[(2 * i + 1, n + j)],
                    product[(2 * i + 1, j)] + product[(2 * i, n + j)],
                )
            });
        }
        let lhs = complex32_view(lhs);
        let mut output = Array2::zeros((m, n).f());
        let Some(slice) = output.as_slice_memory_order_mut() else {
            unreachable!("a new Fortran-order array is contiguous");
        };
        faer::linalg::matmul::matmul(
            faer::MatMut::from_column_major_slice_mut(slice, m, n),
            faer::Accum::Replace,
            lhs.as_ref(),
            rhs.as_ref(),
            Complex32::new(1.0, 0.0),
            faer::Par::Seq,
        );
        output
    }
}
