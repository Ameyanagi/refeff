//! Blocked single-complex LU on Apple Silicon.
//!
//! Keep the tall panel and its partial pivoting in faer. Multiplying
//! interleaved complex columns as real matrices lets Accelerate update
//! the trailing block in place with one SGEMM.
use accelerate_src as _;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::{lu::partial_pivoting::factor, triangular_solve};
use faer::perm::PermRef;
use faer::{MatMut, Par};
use ndarray::{ArrayView2, ArrayViewMut2, Axis, ShapeBuilder};
use num_complex::Complex32 as C;

pub(super) fn factor<'a>(
    a: &mut [C],
    forward: &'a mut [usize],
    inverse: &'a mut [usize],
    scratch: &mut MemBuffer,
    block: usize,
) -> PermRef<'a, usize> {
    let n = forward.len();
    let mut work = vec![0usize; 2 * n];
    let (order, temp) = work.split_at_mut(n);
    let mut backup = vec![C::default(); n];
    let mut packed = vec![C::default(); 2 * n * block];
    for (i, index) in forward.iter_mut().enumerate() {
        *index = i;
    }
    let mut base = 0;
    while base < n {
        let height = n - base;
        let width = if height < block * 3 / 2 {
            height
        } else {
            block
        };
        let (before, rest) = a.split_at_mut(n * base);
        let (panel, after) = rest.split_at_mut(n * width);
        let mut panel_view =
            MatMut::from_column_major_slice_mut(panel, n, width).subrows_mut(base, height);
        let (info, _) = factor::lu_in_place(
            panel_view.as_mut(),
            &mut order[..height],
            &mut temp[..height],
            Par::Seq,
            MemStack::new(scratch),
            Default::default(),
        );
        if info.transposition_count != 0 {
            // faer applied P to this panel. Apply it once to the rest
            // of A (including earlier L columns) and compose P for B.
            inverse[..height].copy_from_slice(&forward[base..]);
            let mut changes = 0;
            for row in 0..height {
                if order[row] != row {
                    forward[base + row] = inverse[order[row]];
                    temp[changes] = row;
                    changes += 1;
                }
            }
            let moved = &temp[..changes];
            for col in before.chunks_exact_mut(n).chain(after.chunks_exact_mut(n)) {
                for &row in moved {
                    backup[row] = col[base + order[row]];
                }
                for &row in moved {
                    col[base + row] = backup[row];
                }
            }
        }
        let tail = height - width;
        if tail == 0 {
            break;
        }
        let upper = MatMut::from_column_major_slice_mut(after, n, tail).subrows_mut(base, width);
        triangular_solve::solve_unit_lower_triangular_in_place(
            panel_view.as_ref().subrows(0, width),
            upper,
            Par::Seq,
        );
        // For z = x + iy, two columns [x,y] and [-y,x] multiply a
        // complex number stored as two adjacent rows [re,im]. The top
        // and bottom of the trailing columns already have this layout.
        let packed = &mut packed[..tail * 2 * width];
        for (j, cols) in packed.chunks_exact_mut(2 * tail).enumerate() {
            let (real, imag) = cols.split_at_mut(tail);
            let col = &panel[(j + 1) * n - tail..(j + 1) * n];
            real.copy_from_slice(col);
            for (dst, &v) in imag.iter_mut().zip(col) {
                *dst = C::new(-v.im, v.re);
            }
        }
        let Ok(lower) = ArrayView2::from_shape(
            (2 * tail, 2 * width).f(),
            bytemuck::cast_slice::<C, f32>(packed),
        ) else {
            unreachable!("a packed panel is contiguous")
        };
        let Ok(remainder) =
            ArrayViewMut2::from_shape((2 * n, tail).f(), bytemuck::cast_slice_mut::<C, f32>(after))
        else {
            unreachable!("the trailing columns are contiguous")
        };
        let (_, sub) = remainder.split_at(Axis(0), 2 * base);
        let (top, mut bottom) = sub.split_at(Axis(0), 2 * width);
        ndarray::linalg::general_mat_mul(-1., &lower, &top, 1., &mut bottom);
        base += width;
    }
    for (i, &j) in forward.iter().enumerate() {
        inverse[j] = i;
    }
    PermRef::new_checked(forward, inverse, n)
}
