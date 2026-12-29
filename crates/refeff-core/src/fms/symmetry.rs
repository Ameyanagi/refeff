//! Compact scalar LU in a symmetry-adapted basis. The exact FEFF G0 is
//! retained for the residual, including its single-precision angle rounding.
//!
//! The group acts on sites with matching angular cutoffs. A physical site
//! outside the group can be coupled back through a border solve. For a
//! nearly complete orbit the basis can instead add auxiliary states with
//! zero final scattering. Their columns follow the physical ones and never
//! appear in the returned solution. Both constructions use the same Dyson
//! update for the difference between host and actual scattering.
use super::FmsAtom;
use super::compact::CompactLu;
use group::PointGroup;
use ndarray::{Array2, Array3, ArrayView2, Axis, ShapeBuilder, Slice};
use num_complex::Complex32 as C;
use refeff_linalg::{complex32_blocked_lu_workspace, complex32_matmul, complex32_solve_blocked};

mod basis;
mod group;

const ONE: C = C::new(1., 0.);
const I: C = C::new(0., 1.);

// Generators of D2d, with optional inversion extending it to D4h.
// X and Y are half turns. S interchanges the two axes.
const X: usize = 1;
const Y: usize = 2;
const S: usize = 4;
const INVERT: usize = 8;
const SWAP_Z: usize = 16;

type Column = Vec<(usize, C)>;
type Basis = Vec<Column>;

#[derive(Clone, Debug)]
struct Block {
    seeds: Vec<usize>,
    // Distinct columns of the reduced propagator needed by any space.
    selected: Vec<usize>,
    // Space, output column and sparse coordinates in the selected columns.
    projections: Vec<(usize, usize, Column)>,
    // Images carrying the same reduced operator. The first basis is
    // orthogonal. Its E partner also uses the first basis's normalization.
    spaces: Vec<Basis>,
}

#[derive(Clone, Debug)]
pub(super) struct SymmetryPlan {
    blocks: Vec<Block>,
    // Block and basis column, in increasing order of the G0 seed column.
    order: Vec<(usize, usize)>,
    // For each basis state, the physical state supplying its host T.
    host: Vec<usize>,
    // Number of states in the original FEFF cluster.
    physical: usize,
    // Only the missing columns at the rows used in the projection.
    auxiliary: Vec<Vec<AuxiliaryEntry>>,
    // The last exterior_count entries have zero host scattering.
    defects: Vec<usize>,
    exterior_count: usize,
    layout: CompactLu,
}

#[derive(Clone, Debug)]
struct AuxiliaryEntry {
    row: usize,
    source: (usize, usize),
    weight: C,
}

/// Source rows needed to build every active symmetry block. Whole atoms
/// stay contiguous in memory. Reuse the same buffer for the residual check.
pub(super) struct SeedRows {
    atoms: Vec<usize>,
    seeds: Vec<Vec<usize>>,
    offsets: Vec<usize>,
    exterior_count: usize,
    width: usize,
    panel: usize,
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    pub(super) gpu: Option<super::gpu::Products>,
}

impl SeedRows {
    pub(super) fn workspace(&self, n: usize) -> usize {
        n * (self.atoms.len() * self.width + self.exterior_count).max(self.panel)
    }
}

impl SymmetryPlan {
    // Conservative single-complex workspace for the projected matrices,
    // selected columns, defect update and full residual (including packing).
    pub(super) fn workspace(&self) -> usize {
        let n = self.host.len();
        let r = self.layout.columns.len();
        let d = self.defects.len();
        let e = self.exterior_count;
        let mut systems = 0;
        let mut lu = 0;
        for block in &self.blocks {
            let size = block.seeds.len();
            let rhs = size * (block.selected.len() + e * block.spaces.len());
            systems += size * size + rhs;
            // Solve scratch holds an extra copy of the permuted RHS.
            lu = lu.max(rhs + complex32_blocked_lu_workspace(size));
        }
        // All blocks are projected together but factored one at a time.
        systems += lu;
        let border = if e == 0 {
            0
        } else {
            e * n + (n + 3 * e) * (r + d)
        };
        // The solution owns n*(r+d) entries until the final check. The
        // projected systems have been freed before the border and Dyson
        // products, including their temporary real-valued GEMM buffers.
        let correction =
            n * d + d * (d + 2 * r) + (3 * n * r).max(d * r + complex32_blocked_lu_workspace(d));
        n * (r + d + self.auxiliary.len()) + systems.max(border).max(correction).max(7 * n * r)
    }

    pub(super) fn seed_rows(&self, width: usize) -> Option<SeedRows> {
        let n = self.physical;
        let mut offsets = vec![usize::MAX; n / width];
        for block in &self.blocks {
            for &seed in &block.seeds {
                offsets[seed / width] = 0;
            }
        }
        let mut atoms = Vec::new();
        for (atom, offset) in offsets.iter_mut().enumerate() {
            if *offset == 0 {
                *offset = atoms.len() * width;
                atoms.push(atom);
            }
        }
        // Exterior atoms are disjoint from every core seed. Keep their
        // rows at the end, in the same order as the exterior columns.
        let exterior = &self.defects[self.defects.len() - self.exterior_count..];
        atoms.extend(exterior.iter().step_by(width).map(|&state| state / width));
        if self.exterior_count != 0 && atoms.len() * width + self.exterior_count >= n {
            return None;
        }
        let seeds = self
            .blocks
            .iter()
            .map(|block| {
                block
                    .seeds
                    .iter()
                    .map(|&s| offsets[s / width] + s % width)
                    .collect()
            })
            .collect();
        // Keep each expanded panel hot through its residual product.
        // A few more rows amortize the multiply for smaller d shells.
        let panel = match width {
            9 if n >= 1024 => 8 * width,
            9 => 16 * width,
            16 if n >= 1024 => width,
            _ => 256 / width * width,
        }
        .min(n);
        Some(SeedRows {
            atoms,
            seeds,
            offsets,
            exterior_count: self.exterior_count,
            width,
            panel,
            #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
            gpu: None,
        })
    }

    fn auxiliary_columns(
        &self,
        height: usize,
        rows: Option<&SeedRows>,
        entry: impl Fn(usize, usize) -> C,
    ) -> Vec<C> {
        let mut data = vec![C::default(); self.auxiliary.len() * height];
        for (image, column) in self.auxiliary.iter().zip(data.chunks_exact_mut(height)) {
            for &AuxiliaryEntry {
                row,
                source: (i, j),
                weight,
            } in image
            {
                let index = rows.map_or(row, |r| r.offsets[row / r.width] + row % r.width);
                column[index] += weight * entry(i, j);
            }
        }
        data
    }

    pub(super) fn project_packed(
        &self,
        rows: &SeedRows,
        g0: &super::pairs::RotatedBlocks<'_>,
        t: ArrayView2<'_, C>,
        scratch: &mut Vec<C>,
    ) -> Option<Array2<C>> {
        let n = self.physical;
        scratch.resize(rows.workspace(n), C::default());
        let height = rows.atoms.len() * rows.width;
        let (selected, columns) = scratch.split_at_mut(n * height);
        g0.expand(n, 0, &rows.atoms, selected);
        // Projection needs G0[:,E] as well as G0[E,:]. Gather both
        // directly, preserving the original angle and phase rounding.
        let exterior = &self.defects[self.defects.len() - self.exterior_count..];
        for (&state, column) in exterior.iter().zip(columns.chunks_exact_mut(n)) {
            g0.copy_column(state, column);
        }
        let submatrix = ArrayView2::from_shape((height, n).f(), selected).ok()?;
        let auxiliary = self.auxiliary_columns(height, Some(rows), |i, j| g0.entry(i, j, n));
        self.project(submatrix, t, Some((rows, columns)), &auxiliary)
    }

    pub(super) fn solve_packed(
        &self,
        rows: &SeedRows,
        g0: &super::pairs::RotatedBlocks<'_>,
        t: ArrayView2<'_, C>,
        scratch: &mut Vec<C>,
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))] index: usize,
    ) -> Option<Array3<C>> {
        let solution = self.project_packed(rows, g0, t, scratch)?;
        // Every original row participates in the check, including the
        // rotations that differ from their symmetry images after rounding.
        // If the device fails, or the product is inconclusive, check the
        // same solution on the CPU before paying for a full factorization.
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        if let Some(gpu) = &rows.gpu
            // Leave two out of three d-shell checks on the CPU to avoid
            // saturating the device. The batch size is a multiple of three,
            // so scheduling and thread count never choose the arithmetic.
            && (rows.width == 16 || index.is_multiple_of(3))
        {
            let weighted =
                Array2::from_shape_fn(solution.dim().f(), |(i, j)| t[(0, i)] * solution[(i, j)]);
            if let Some(checked) = gpu.verify(g0, weighted.view(), &self.layout, solution.view()) {
                return Some(checked);
            }
        }
        self.check_packed(rows, g0, t, solution, scratch)
    }

    pub(super) fn check_packed(
        &self,
        rows: &SeedRows,
        g0: &super::pairs::RotatedBlocks<'_>,
        t: ArrayView2<'_, C>,
        solution: Array2<C>,
        scratch: &mut Vec<C>,
    ) -> Option<Array3<C>> {
        let (n, r) = solution.dim();
        if scratch.len() < rows.panel * n {
            scratch.resize(rows.panel * n, C::default());
        }
        let product = |weighted: ArrayView2<'_, C>| {
            let multiply = refeff_linalg::complex32_matmul_rhs(weighted);
            let mut product = Array2::zeros((n, r).f());
            for start in (0..n).step_by(rows.panel) {
                let end = (start + rows.panel).min(n);
                let data = &mut scratch[..(end - start) * n];
                g0.expand(n, start / rows.width, &[], data);
                let panel = ArrayView2::from_shape((end - start, n).f(), data).ok()?;
                product
                    .slice_axis_mut(Axis(0), Slice::from(start..end))
                    .assign(&multiply(panel));
            }
            Some(product)
        };
        self.layout
            .check_refined_with(t, solution, product, |i, j| g0.entry(i, j, n))
    }

    pub(super) fn solve(&self, g0: ArrayView2<'_, C>, t: ArrayView2<'_, C>) -> Option<Array3<C>> {
        let auxiliary = self.auxiliary_columns(self.physical, None, |i, j| g0[(i, j)]);
        let solution = self.project(g0, t, None, &auxiliary)?;
        drop(auxiliary);
        self.layout.check_refined(g0, t, solution)
    }

    // Gather the four half turns and, if present, the four images under
    // axis interchange. Only the second set can have quarter-turn phases.
    // Inversion adds a second group, continuing the same ordered sum.
    fn project_images<const N: usize>(
        storage: &[C],
        height: usize,
        orbit: &[(usize, C); N],
        target: &mut [C],
        seeds: &[usize],
        first_group: bool,
    ) {
        let starts = orbit.map(|(i, _)| i * height);
        let phase = orbit.map(|(_, z)| z);
        let quarter_turn = N == 8 && orbit[4].1.im != 0.;
        for (dst, &row) in target.iter_mut().zip(seeds) {
            let first = storage[starts[0] + row];
            let mut sum = if first_group {
                first
            } else {
                *dst + first * phase[0].re
            };
            for i in 1..N {
                let z = storage[starts[i] + row];
                if i >= 4 && quarter_turn {
                    sum += C::new(-z.im, z.re) * phase[i].im;
                } else {
                    sum += z * phase[i].re;
                }
            }
            *dst = sum;
        }
    }

    fn project(
        &self,
        g0: ArrayView2<'_, C>,
        t: ArrayView2<'_, C>,
        rows: Option<(&SeedRows, &[C])>,
        auxiliary: &[C],
    ) -> Option<Array2<C>> {
        let height = g0.nrows();
        let n = self.host.len();
        let r = self.layout.columns.len();
        let d = self.defects.len();
        let exterior = &self.defects[d - self.exterior_count..];
        let by_column = g0.t();
        let storage = by_column.as_slice()?;
        let source = |col: usize| {
            if col < self.physical {
                &storage[col * height..(col + 1) * height]
            } else {
                &auxiliary[(col - self.physical) * height..][..height]
            }
        };
        // All symmetry spaces use the same G0. Project each orbit into
        // every active block while its columns are still in cache.
        let mut systems = self
            .blocks
            .iter()
            .map(|block| {
                let size = block.seeds.len();
                (
                    Array2::<C>::zeros((size, size).f()),
                    Array2::<C>::zeros(
                        (
                            size,
                            block.selected.len() + exterior.len() * block.spaces.len(),
                        )
                            .f(),
                    ),
                    0,
                )
            })
            .collect::<Vec<_>>();
        for &(b, j) in &self.order {
            let block = &self.blocks[b];
            let seeds = rows.map_or(&block.seeds, |(rows, _)| &rows.seeds[b]);
            let column = &block.spaces[0][j];
            let (system, reduced, next) = &mut systems[b];
            let tj = t[(0, self.host[block.seeds[j]])];
            let mut target = system.column_mut(j);
            let target = target.as_slice_mut()?;
            // Disjoint basis columns have unit seed coefficient, so a
            // single seed row gives each reduced matrix element.
            let (groups, rest) = column.as_chunks::<8>();
            let physical = auxiliary.is_empty() || column.iter().all(|&(i, _)| i < self.physical);
            if physical
                && rest.is_empty()
                && groups.iter().all(|orbit| {
                    orbit[..4].iter().all(|(_, z)| z.im == 0.)
                        && orbit[5..]
                            .iter()
                            .all(|(_, z)| z.im.abs() == orbit[4].1.im.abs())
                })
            {
                for (i, group) in groups.iter().enumerate() {
                    Self::project_images(storage, height, group, target, seeds, i == 0);
                }
            } else if physical
                && let Ok(orbit) = <&[(usize, C); 4]>::try_from(column.as_slice())
                && orbit.iter().all(|(_, z)| z.im == 0.)
            {
                Self::project_images(storage, height, orbit, target, seeds, true);
            } else {
                let first = source(block.seeds[j]);
                for (value, &row) in target.iter_mut().zip(seeds) {
                    *value = first[row];
                }
                for &(col, phase) in &column[1..] {
                    let source = source(col);
                    let rows = target.iter_mut().zip(seeds);
                    if phase.re == 1. {
                        for (value, &row) in rows {
                            *value += source[row];
                        }
                    } else if phase.re == -1. {
                        for (value, &row) in rows {
                            *value -= source[row];
                        }
                    } else if phase.im == 1. {
                        for (value, &row) in rows {
                            let z = source[row];
                            value.re -= z.im;
                            value.im += z.re;
                        }
                    } else {
                        for (value, &row) in rows {
                            let z = source[row];
                            value.re += z.im;
                            value.im -= z.re;
                        }
                    }
                }
            }
            // For G0 Q = Q B each RHS is a sparse combination of
            // columns of B. Save each distinct one before forming I - B T.
            if block.selected.get(*next) == Some(&j) {
                reduced
                    .column_mut(*next)
                    .as_slice_mut()?
                    .copy_from_slice(target);
                *next += 1;
            }
            for value in target {
                *value *= -tj;
            }
            system[(j, j)] += ONE;
        }
        let mut solution = Array2::<C>::zeros((n, r + d).f());
        for (block, (mut system, mut reduced, _)) in self.blocks.iter().zip(systems) {
            // Exterior G0 columns are general right-hand sides. Project
            // each onto Q with Q* / ||q||², including rotated cubic copies.
            for (space, cols) in block.spaces.iter().enumerate() {
                for (k, &state) in exterior.iter().enumerate() {
                    let column = match rows {
                        Some((_, columns)) => &columns[k * n..][..n],
                        None => source(state),
                    };
                    let j = block.selected.len() + space * exterior.len() + k;
                    for (i, (dst, col)) in reduced.column_mut(j).iter_mut().zip(cols).enumerate() {
                        let sum: C = col.iter().map(|&(row, z)| z.conj() * column[row]).sum();
                        *dst = sum / block.spaces[0][i].len() as f32;
                    }
                }
            }
            complex32_solve_blocked(system.view_mut(), reduced.view_mut()).ok()?;
            // Recombine in the reduced basis. The LU factors can now be overwritten.
            let mut image = system.column_mut(0);
            let image = image.as_slice_mut()?;
            for (space, j, projection) in &block.projections {
                let basis = &block.spaces[*space];
                let mut dest = solution.column_mut(*j);
                let dest = dest.as_slice_mut()?;
                let (h, scale) = projection[0];
                for (v, &z) in image.iter_mut().zip(reduced.column(h)) {
                    *v = scale * z;
                }
                for &(h, scale) in &projection[1..] {
                    for (v, &z) in image.iter_mut().zip(reduced.column(h)) {
                        *v += scale * z;
                    }
                }
                for (&v, col) in image.iter().zip(basis) {
                    for &(k, z) in col {
                        dest[k] += z * v;
                    }
                }
            }
        }
        if !exterior.is_empty() {
            // The host has T_E = 0. Its exterior rows follow from
            // H[E,J] = G0[E,J] + G0[E,C] T_C H[C,J]. H[E,J] is still
            // zero here, so no column compaction of the product is needed.
            let row = |i: usize| {
                if rows.is_some() {
                    height - exterior.len() + i
                } else {
                    exterior[i]
                }
            };
            let coupling = Array2::from_shape_fn((exterior.len(), n).f(), |(i, j)| {
                g0[(row(i), j)] * t[(0, self.host[j])]
            });
            let border = complex32_matmul(coupling.view(), solution.view());
            for (j, &state) in self.layout.columns.iter().chain(&self.defects).enumerate() {
                for (i, &dest) in exterior.iter().enumerate() {
                    solution[(dest, j)] = g0[(row(i), state)] + border[(i, j)];
                }
            }
        }
        // For a potential change at sites D, apply the exact finite-rank
        // correction H[:,D] ΔT (I - H[D,D] ΔT)^(-1) to each solve.
        if d != 0 {
            let mut hd = Array2::zeros((n, d).f());
            for (j, &k) in self.defects.iter().enumerate() {
                let delta = if k >= self.physical {
                    // The corresponding auxiliary site has zero scattering.
                    -t[(0, self.host[k])]
                } else if j < d - exterior.len() {
                    t[(0, k)] - t[(0, self.host[k])]
                } else {
                    t[(0, k)]
                };
                for row in 0..n {
                    hd[(row, j)] = solution[(row, r + j)] * delta;
                }
            }
            let mut system = Array2::zeros((d, d).f());
            for (i, &k) in self.defects.iter().enumerate() {
                for j in 0..d {
                    system[(i, j)] = -hd[(k, j)];
                }
                system[(i, i)] += ONE;
            }
            solution.slice_axis_inplace(Axis(1), Slice::from(..r));
            let mut small = Array2::zeros((d, r).f());
            for (i, &k) in self.defects.iter().enumerate() {
                small.row_mut(i).assign(&solution.row(k));
            }
            complex32_solve_blocked(system.view_mut(), small.view_mut()).ok()?;
            solution += &complex32_matmul(hd.view(), small.view());
        }
        if n != self.physical {
            solution.slice_axis_inplace(Axis(0), Slice::from(..self.physical));
        }
        Some(solution)
    }
}
#[cfg(test)]
mod tests;
