//! Contiguous single-spin blocks for clusters with one angular cutoff.
//! Other layouts use the general state-ket implementation in `pairs`.
use ndarray::Array2;
use num_complex::Complex32;

/// The complete s, p, d and f shells have fixed widths. Keep a list of
/// unique rotations and exact block copies in the order of the source
/// geometry. Only the radial tables change between energies.
#[derive(Debug)]
pub(super) struct BlockSchedule {
    // Each group has a common radial shell and four packed rotations.
    shells: Vec<usize>,
    rotations: Vec<ComplexLanes>,
    // Offset into the packed blocks, in column-major atom order.
    starts: Vec<usize>,
}

impl BlockSchedule {
    pub(super) fn new(
        shells: &Array2<usize>,
        offsets: &Array2<Option<usize>>,
        stride: usize,
        values: &[Complex32],
        shell_count: usize,
    ) -> Self {
        let count = shells.nrows();
        let channels = stride * stride;
        let n = count * channels;

        let lmax = stride - 1;
        let width = 2 * lmax + 1;
        let pair_len = 2 * stride * width * width;
        let mut batches = Vec::<[usize; 4]>::new();
        let mut radial_shells = Vec::new();
        // Each shell may have one partly filled group.
        let mut next_slot = vec![0; shell_count];
        let mut starts = vec![0; count * count];
        for ((i, j), &shell) in shells.indexed_iter() {
            if shell == usize::MAX {
                continue;
            }
            starts[i + j * count] = if let Some(index) = offsets[(i, j)] {
                // The source precedes this pair in the same row-major
                // traversal that constructed the duplicate offsets.
                let row = index % n / channels;
                let col = index / n / channels;
                starts[row + col * count]
            } else {
                let pair = (i * count + j) * pair_len;
                let mut slot = next_slot[shell];
                if slot % 4 == 0 {
                    // Fill unused lanes with a valid pair. No matrix entry
                    // refers to them until they acquire their own slot.
                    slot = batches.len() * 4;
                    radial_shells.push(shell);
                    batches.push([pair; 4]);
                } else {
                    batches[slot / 4][slot % 4] = pair;
                }
                next_slot[shell] = slot + 1;
                (slot + 1) * channels
            };
        }
        let indices = rotation_indices(lmax);
        let mut rotation = Vec::with_capacity(batches.len() * indices.len());
        for src in batches {
            for &j in &indices {
                rotation.push(ComplexLanes::pack(src.map(|index| values[index + j])));
            }
        }
        Self {
            shells: radial_shells,
            rotations: rotation,
            starts,
        }
    }

    pub(super) fn block_count(&self) -> usize {
        // Include the zero block and the padded lanes of each group.
        1 + 4 * self.shells.len()
    }

    pub(super) fn evaluate(
        &self,
        stride: usize,
        terms: &[Complex32],
        prefactors: Option<&[Complex32]>,
    ) -> RotatedBlocks<'_> {
        // For lmax L a rotation pair contains 2 sum_l (2l+1)² values and
        // each radial shell contains (L+1)³ z-axis terms.
        let blocks = match stride - 1 {
            1 => self.rotate::<1, 20, 8, 4>(terms, prefactors),
            2 => self.rotate::<2, 70, 27, 9>(terms, prefactors),
            3 => self.rotate::<3, 168, 64, 16>(terms, prefactors),
            _ => unreachable!("only p, d and f blocks have fixed-width schedules"),
        };
        RotatedBlocks {
            channels: stride * stride,
            starts: &self.starts,
            blocks,
        }
    }

    fn rotate<const L: usize, const R: usize, const T: usize, const D: usize>(
        &self,
        terms: &[Complex32],
        prefactors: Option<&[Complex32]>,
    ) -> Vec<Complex32> {
        // Keep the optional damping choice outside the magnetic sums.
        // Each instantiation can then fold the per-column prefactor branch.
        match prefactors {
            Some(p) => self.rotate_by::<L, R, T, D>(terms, |shell| Some(p[shell])),
            None => self.rotate_by::<L, R, T, D>(terms, |_| None),
        }
    }

    fn rotate_by<const L: usize, const R: usize, const T: usize, const D: usize>(
        &self,
        terms: &[Complex32],
        prefactor: impl Fn(usize) -> Option<Complex32>,
    ) -> Vec<Complex32> {
        let rotations = self.rotations.as_chunks::<R>().0;
        let terms = terms.as_chunks::<T>().0;
        // Each D×D block is contiguous. Reserve block zero for self pairs
        // and pairs beyond the cutoff, then stream G0 in memory order.
        let mut blocks = vec![[Complex32::default(); D]; self.block_count() * D];
        for (pair, &shell) in self.shells.iter().enumerate() {
            let rotation = BlockRotation::<L, R, T, D> {
                pair: &rotations[pair],
                terms: &terms[shell],
                prefactor: prefactor(shell),
            };
            let block = &mut blocks[(4 * pair + 1) * D..(4 * pair + 5) * D];
            rotation.row::<1>(block);
            if L >= 1 {
                rotation.row::<3>(block);
            }
            if L >= 2 {
                rotation.row::<5>(block);
            }
            if L >= 3 {
                rotation.row::<7>(block);
            }
        }
        blocks.into_flattened()
    }
}

/// Exact, energy-specific G0. The same dictionary can expand the entire
/// matrix, only the orbit representatives, or a panel of consecutive atoms.
pub(in crate::fms) struct RotatedBlocks<'a> {
    channels: usize,
    pub(in crate::fms) starts: &'a [usize],
    pub(in crate::fms) blocks: Vec<Complex32>,
}

impl RotatedBlocks<'_> {
    pub(in crate::fms) fn entry(&self, i: usize, j: usize, n: usize) -> Complex32 {
        let d = self.channels;
        let start = self.starts[(j / d) * (n / d) + i / d];
        self.blocks[(start + j % d) * d + i % d]
    }

    pub(in crate::fms) fn copy_column(&self, j: usize, column: &mut [Complex32]) {
        let width = self.channels;
        let first = (j / width) * (column.len() / width);
        for (dest, &offset) in column.chunks_exact_mut(width).zip(&self.starts[first..]) {
            let start = (offset + j % width) * width;
            dest.copy_from_slice(&self.blocks[start..start + width]);
        }
    }

    pub(in crate::fms) fn expand(
        &self,
        n: usize,
        first_atom: usize,
        selected: &[usize],
        data: &mut [Complex32],
    ) {
        match self.channels {
            4 => self.copy_rows::<4>(n, first_atom, selected, data),
            9 => self.copy_rows::<9>(n, first_atom, selected, data),
            16 => self.copy_rows::<16>(n, first_atom, selected, data),
            _ => unreachable!("only p, d and f blocks have fixed-width schedules"),
        }
    }

    /// The magnetic sum is shared, but each pair still uses its own
    /// unmodified phase and damping in the final complex multiplication.
    pub(super) fn expand_damped(&self, n: usize, factors: &[Complex32], data: &mut [Complex32]) {
        match self.channels {
            4 => self.scale_rows::<4>(n, factors, data),
            9 => self.scale_rows::<9>(n, factors, data),
            16 => self.scale_rows::<16>(n, factors, data),
            _ => unreachable!("only p, d and f blocks have fixed-width schedules"),
        }
    }

    fn scale_rows<const D: usize>(&self, n: usize, factors: &[Complex32], data: &mut [Complex32]) {
        let count = n / D;
        let blocks = self.blocks.as_chunks::<D>().0;
        let cells = data.as_chunks_mut::<D>().0;
        for ((output, starts), weights) in cells
            .chunks_exact_mut(n)
            .zip(self.starts.chunks_exact(count))
            .zip(factors.chunks_exact(count))
        {
            for (j, column) in output.chunks_exact_mut(count).enumerate() {
                for ((cell, &start), &factor) in column.iter_mut().zip(starts).zip(weights) {
                    *cell = if start == 0 {
                        [Complex32::default(); D]
                    } else {
                        blocks[start + j].map(|v| v * factor)
                    };
                }
            }
        }
    }

    fn copy_rows<const D: usize>(
        &self,
        n: usize,
        first_atom: usize,
        selected: &[usize],
        data: &mut [Complex32],
    ) {
        let count = n / D;
        let rows = data.len() / n;
        let height = rows / D;
        let blocks = self.blocks.as_chunks::<D>().0;
        let cells = data.as_chunks_mut::<D>().0;
        if height == 1 && selected.is_empty() {
            for (out, starts) in cells
                .chunks_exact_mut(D)
                .zip(self.starts.chunks_exact(count))
            {
                let start = starts[first_atom];
                out.copy_from_slice(&blocks[start..start + D]);
            }
            return;
        }
        for (columns, starts) in cells
            .chunks_exact_mut(rows)
            .zip(self.starts.chunks_exact(count))
        {
            if selected.is_empty() {
                let starts = &starts[first_atom..first_atom + height];
                for (j, column) in columns.chunks_exact_mut(height).enumerate() {
                    for (cell, &start) in column.iter_mut().zip(starts) {
                        *cell = blocks[start + j];
                    }
                }
            } else {
                for (j, column) in columns.chunks_exact_mut(height).enumerate() {
                    for (cell, &atom) in column.iter_mut().zip(selected) {
                        *cell = blocks[starts[atom] + j];
                    }
                }
            }
        }
    }
}

// Separate real and imaginary lanes let the compiler vectorize across
// directions without changing the order of any magnetic sum.
#[derive(Clone, Copy, Default, Debug)]
struct ComplexLanes {
    re: [f32; 4],
    im: [f32; 4],
}

impl From<Complex32> for ComplexLanes {
    #[inline(always)]
    fn from(value: Complex32) -> Self {
        Self {
            re: [value.re; 4],
            im: [value.im; 4],
        }
    }
}

impl ComplexLanes {
    #[inline(always)]
    fn pack(values: [Complex32; 4]) -> Self {
        Self {
            re: values.map(|z| z.re),
            im: values.map(|z| z.im),
        }
    }
    #[inline(always)]
    fn scale(self, b: impl Into<Self>) -> Self {
        let b = b.into();
        Self {
            re: std::array::from_fn(|i| self.re[i] * b.re[i] - self.im[i] * b.im[i]),
            im: std::array::from_fn(|i| self.re[i] * b.im[i] + self.im[i] * b.re[i]),
        }
    }
}

struct BlockRotation<
    'a,
    const L: usize,
    const R: usize,
    const T: usize,
    const D: usize,
    V = Complex32,
> {
    pair: &'a [ComplexLanes; R],
    terms: &'a [V; T],
    prefactor: Option<V>,
}

impl<const L: usize, const R: usize, const T: usize, const D: usize, V: Copy + Into<ComplexLanes>>
    BlockRotation<'_, L, R, T, D, V>
{
    #[inline(always)]
    fn row<const N: usize>(&self, block: &mut [[Complex32; D]]) {
        self.shell::<N, 1>(block);
        if L >= 1 {
            self.shell::<N, 3>(block);
        }
        if L >= 2 {
            self.shell::<N, 5>(block);
        }
        if L >= 3 {
            self.shell::<N, 7>(block);
        }
    }

    // Finish one bra row at a time. Reuse its weighted value for all
    // ket columns while retaining FEFF's ascending signed magnetic order.
    #[inline(always)]
    fn shell<const N: usize, const M: usize>(&self, block: &mut [[Complex32; D]]) {
        // N = 2a+1, M = 2b+1. Shell a begins at state a², and
        // the compact rotations start at the sum of the smaller
        // shells' squared widths. The second half stores the backward
        // rotation.
        let (a, b) = (N / 2, M / 2);
        const START: [usize; 4] = [0, 1, 10, 35];
        let mut sums = [[ComplexLanes::default(); N]; M];
        for i in 0..N {
            // Terms outside the smaller angular shell are exactly zero.
            let limit = a.min(b);
            for k in a - limit..=a + limit {
                let q = b + k - a;
                let z = self.terms[(a * (L + 1) + b) * (L + 1) + k.abs_diff(a)];
                let value = self.pair[R / 2 + START[a] + k + N * i].scale(z);
                for j in 0..M {
                    let forward = self.pair[START[b] + j + M * q];
                    let sum = &mut sums[j][i];
                    for lane in 0..4 {
                        sum.re[lane] +=
                            value.re[lane] * forward.re[lane] - value.im[lane] * forward.im[lane];
                        sum.im[lane] +=
                            value.re[lane] * forward.im[lane] + value.im[lane] * forward.re[lane];
                    }
                }
            }
        }
        for j in 0..M {
            let ready = self
                .prefactor
                .map_or(sums[j], |p| sums[j].map(|v| v.scale(p)));
            for k in 0..4 {
                let target = &mut block[k * D + b * b + j][a * a..][..N];
                for i in 0..N {
                    target[i] = Complex32::new(ready[i].re[k], ready[i].im[k]);
                }
            }
        }
    }
}

fn rotation_indices(lmax: usize) -> Vec<usize> {
    let width = 2 * lmax + 1;
    let pair_len = 2 * (lmax + 1) * width * width;
    // Pack only the (2l+1)² entries used by each angular shell,
    // dropping the padding in both halves of the FEFF drix table.
    let mut indices = vec![];
    for base in [0, pair_len / 2] {
        for l in 0..=lmax {
            for j in lmax - l..=lmax + l {
                for i in lmax - l..=lmax + l {
                    indices.push(base + i + width * (j + width * l));
                }
            }
        }
    }
    indices
}

// For disordered clusters most radii are distinct. Store four independent
// pairs per batch, without a padded group or a radial table for each radius.
// Opposite directions share the radial terms, but retain both sets of
// rotations and both directed displacements.
#[derive(Debug)]
pub(super) struct PairSchedule {
    batches: Vec<PairBatch>,
    normalization: super::NormalizationTable,
}

#[derive(Debug)]
struct PairBatch {
    pairs: [Pair; 4],
    rotations: [[ComplexLanes; 70]; 2],
}

#[derive(Debug, Clone, Copy)]
struct Pair {
    i: usize,
    j: usize,
    distance: f32,
    displacement: [f32; 2],
}

impl PairSchedule {
    pub(super) fn new(
        atoms: &[super::FmsAtom],
        direct_cutoff: f32,
        displacements: ndarray::ArrayView2<'_, f32>,
        values: &[Complex32],
        normalization: super::NormalizationTable,
    ) -> Option<Self> {
        let count = atoms.len();
        let cutoff = direct_cutoff * direct_cutoff;
        // Limit the persistent allocation even when the cutoff covers
        // a large cluster. The general assembler handles larger plans.
        const MAX_BATCHES: usize = 128 * 1024 * 1024 / size_of::<PairBatch>();
        let mut pairs = Vec::new();
        for j in 1..count {
            for i in 0..j {
                let squared =
                    super::fms_atom_distance_squared(atoms[i].position, atoms[j].position);
                if squared > cutoff {
                    continue;
                }
                let displacement = [displacements[(j, i)], displacements[(i, j)]];
                if pairs.len() == 4 * MAX_BATCHES || !displacement.iter().all(|x| x.is_finite()) {
                    return None;
                }
                pairs.push(Pair {
                    i,
                    j,
                    distance: squared.sqrt(),
                    displacement,
                });
            }
        }
        // The compact magnetic sum omits terms multiplied by zero.
        // Preserve general IEEE behavior for custom nonfinite rotations.
        if values
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return None;
        }
        let rotations = values.as_chunks::<150>().0;
        let indices = rotation_indices(2);
        let batches = pairs
            .chunks(4)
            .map(|chunk| {
                // Only the last group can be short. Repeat one valid pair,
                // so any extra lane writes back exactly the same block.
                let mut pairs = [chunk[0]; 4];
                pairs[..chunk.len()].copy_from_slice(chunk);
                let rotations = std::array::from_fn(|side| {
                    let src = pairs.map(|p| {
                        &rotations[if side == 0 {
                            p.i * count + p.j
                        } else {
                            p.j * count + p.i
                        }]
                    });
                    std::array::from_fn(|k| ComplexLanes::pack(src.map(|r| r[indices[k]])))
                });
                PairBatch { pairs, rotations }
            })
            .collect();
        Some(Self {
            batches,
            normalization,
        })
    }

    pub(super) fn workspace(&self) -> usize {
        self.batches.capacity() * size_of::<PairBatch>() / size_of::<Complex32>()
    }

    pub(super) fn assemble(
        &self,
        wave: Complex32,
        n: usize,
        mut matrix: Array2<Complex32>,
    ) -> Result<Array2<Complex32>, super::FmsError> {
        use ndarray::ShapeBuilder;
        if matrix.dim() != (n, n) || !matrix.t().is_standard_layout() {
            matrix = Array2::zeros((n, n).f());
        }
        let Some(data) = matrix.as_slice_memory_order_mut() else {
            unreachable!("a column-major matrix is contiguous")
        };
        let count = n / 9;
        let cells = data.as_chunks_mut::<9>().0;
        for batch in &self.batches {
            let mut factors = [[Complex32::default(); 4]; 2];
            let mut terms = [ComplexLanes::default(); 27];
            for (lane, pair) in batch.pairs.iter().enumerate() {
                let rho = wave * pair.distance;
                let [d1, d2] = pair.displacement;
                factors[0][lane] = super::fms_free_propagator_prefactor(rho, wave, d1);
                factors[1][lane] = if d1.to_bits() == d2.to_bits() {
                    factors[0][lane]
                } else {
                    super::fms_free_propagator_prefactor(rho, wave, d2)
                };
                let clm = super::rehr_albers_polynomials(2, 3, 3, rho)?;
                for a in 0usize..3 {
                    for b in 0..3 {
                        for mu in 0..=a.min(b) {
                            let z = super::z_axis_term(mu, a, b, clm.t(), &self.normalization);
                            let term = &mut terms[(a * 3 + b) * 3 + mu];
                            term.re[lane] = z.re;
                            term.im[lane] = z.im;
                        }
                    }
                }
            }
            for (side, factors) in factors.into_iter().enumerate() {
                let rotation = BlockRotation::<2, 70, 27, 9, ComplexLanes> {
                    pair: &batch.rotations[side],
                    terms: &terms,
                    prefactor: Some(ComplexLanes::pack(factors)),
                };
                let mut block = [[Complex32::default(); 9]; 36];
                rotation.row::<1>(&mut block);
                rotation.row::<3>(&mut block);
                rotation.row::<5>(&mut block);
                for (lane, p) in batch.pairs.iter().enumerate() {
                    let (row, col) = if side == 0 { (p.i, p.j) } else { (p.j, p.i) };
                    for c in 0..9 {
                        cells[row + col * n + c * count] = block[lane * 9 + c];
                    }
                }
            }
        }
        Ok(matrix)
    }
}
