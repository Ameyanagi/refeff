use super::*;
use std::sync::OnceLock;

/// Geometry shared by all energies on one reciprocal FMS mesh.
///
/// The cache borrows immutable lattice tables. An unrelated lattice or a
/// different k-vector at an existing index takes the ordinary path. Entries
/// are populated only as points are requested. No spectrum or solution is
/// retained.
pub struct KSpaceMeshGeometry<'a> {
    lmax: usize,
    qjltab: &'a Array2<Real>,
    reciprocal_basis: [Vector3; 3],
    reciprocal: &'a KSpaceReciprocalLatticeSetup,
    direct_basis: [Vector3; 3],
    direct: &'a KSpaceDirectLatticeSetup,
    rows: usize,
    points: Box<[OnceLock<Option<MeshPoint>>]>,
}

pub(super) struct MeshPoint {
    k: Vector3,
    pub(super) eta: Real,
    pub(super) lengths_and_factors: Vec<(Real, Real)>,
    pub(super) harmonics: Vec<Real>,
    pub(super) phases: Vec<Complex>,
}

impl<'a> KSpaceMeshGeometry<'a> {
    /// Bind the cache to the fixed tables and angular cutoff of this mesh.
    pub fn new(
        point_count: usize,
        lmax: usize,
        qjltab: &'a Array2<Real>,
        reciprocal_basis: [Vector3; 3],
        reciprocal: &'a KSpaceReciprocalLatticeSetup,
        direct_basis: [Vector3; 3],
        direct: &'a KSpaceDirectLatticeSetup,
    ) -> Self {
        // Share a 128 MiB budget between the slots, direct phases and
        // cached G rows. Skip the allocation if even one row cannot fit.
        // The validated QJLTAB square has one entry per harmonic.
        let budget = (128 * 1024 * 1024 / point_count.max(1))
            .saturating_sub(size_of::<OnceLock<Option<MeshPoint>>>())
            / size_of::<Real>();
        let available = budget.saturating_sub(2 * direct.direct_indices.nrows());
        let rows = reciprocal
            .reciprocal_indices
            .nrows()
            .min(available / (qjltab.len() + 2));
        let slots = if rows == 0 { 0 } else { point_count };
        Self {
            lmax,
            qjltab,
            reciprocal_basis,
            reciprocal,
            direct_basis,
            direct,
            rows,
            points: (0..slots).map(|_| OnceLock::new()).collect(),
        }
    }

    pub(super) fn matches(&self, input: &KSpaceStrbbddInput<'_>) -> bool {
        // All borrowed tables stay alive and immutable for the cache's
        // lifetime. Include strides so transposed views cannot alias a key.
        fn same_view<T>(a: ArrayView2<'_, T>, b: ArrayView2<'_, T>) -> bool {
            a.as_ptr() == b.as_ptr() && a.dim() == b.dim() && a.strides() == b.strides()
        }

        let bits = |basis: [Vector3; 3]| basis.map(|row| row.map(Real::to_bits));
        self.lmax == input.lmax
            && bits(self.reciprocal_basis) == bits(input.reciprocal_basis)
            && bits(self.direct_basis) == bits(input.direct_basis)
            && same_view(self.qjltab.view(), input.qjltab)
            && same_view(
                self.reciprocal.reciprocal_indices.view(),
                input.reciprocal_indices,
            )
            && same_view(self.direct.direct_indices.view(), input.direct_indices)
            && same_view(
                self.direct.direct_index_by_pair.view(),
                input.direct_index_by_pair,
            )
            && std::ptr::eq(self.direct.direct_counts.as_slice(), input.direct_counts)
    }

    pub(super) fn point(&self, index: usize, input: &KSpaceStrbbddInput<'_>) -> Option<&MeshPoint> {
        let slot = self.points.get(index)?;
        let entry = slot
            .get_or_init(|| {
                // FEFF sorts G by length. Its prefix is used at the most energies.
                let rows = self.rows;
                let k = input.k;
                let eta = input.eta;
                let powers = self
                    .reciprocal_basis
                    .map(|b| (-2.0 * dot(b, k) / eta).exp());
                let f0 = (-dot(k, k) / eta).exp();
                let mut lengths_and_factors = Vec::with_capacity(rows);
                let mut harmonics = Vec::with_capacity(rows * self.qjltab.len());
                let mut hp = HarmonicPolynomials::new(input.lmax).ok()?;
                for indices in input.reciprocal_indices.rows().into_iter().take(rows) {
                    let g = [indices[0], indices[1], indices[2]];
                    let kn = shifted_vector(k, self.reciprocal_basis, g);
                    let length = dot(kn, kn);
                    let gaussian =
                        powers[0].powi(g[0]) * powers[1].powi(g[1]) * powers[2].powi(g[2]);
                    lengths_and_factors.push((length, f0 * gaussian));
                    // Precomputation can encounter an invalid vector outside the
                    // active energy cutoff. The ordinary evaluator applies the
                    // cutoff first and reports errors only on active rows.
                    harmonics.extend_from_slice(hp.evaluate(kn, self.qjltab.view()).ok()?);
                }
                let phases = direct_phases(input).ok()?;
                Some(MeshPoint {
                    k,
                    eta,
                    lengths_and_factors,
                    harmonics,
                    phases,
                })
            })
            .as_ref()?;
        (entry.k.map(Real::to_bits) == input.k.map(Real::to_bits)).then_some(entry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array3, ShapeBuilder};

    #[test]
    fn geometry_is_bound_to_the_original_tables_and_point_budget() {
        let direct = KSpaceDirectLatticeSetup {
            direct_indices: Array2::zeros((0, 3)),
            direct_index_by_pair: Array2::zeros((0, 1)),
            direct_counts: vec![0],
            index_radius: 0,
        };
        let reciprocal = KSpaceReciprocalLatticeSetup {
            reciprocal_indices: Array2::zeros((1, 3)),
            gmax_squared: 1.0,
            index_radius: 0,
        };
        let basis = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let qjltab = Array2::ones((5, 5));
        let mesh = |n| KSpaceMeshGeometry::new(n, 4, &qjltab, basis, &reciprocal, basis, &direct);
        let large = mesh(1_000_000);
        assert!(large.points.is_empty());
        let small = mesh(2);
        assert_eq!(small.points.len(), 2);
        assert_eq!(small.rows, 1);
        let phases = Array2::ones((1, 1));
        let d1 = Array1::ones(5);
        let offsets = Array2::zeros((1, 3));
        let terms = Array3::zeros((25, 0, 1));
        let mut input = KSpaceStrbbddInput {
            k: [0.1, 0.2, 0.3],
            lmax: 4,
            eta: 1.,
            energy: Complex::default(),
            gmax_squared: 1.,
            reciprocal_basis: basis,
            reciprocal_indices: reciprocal.reciprocal_indices.view(),
            reciprocal_pair_phases: phases.view(),
            d1term3: d1.view(),
            qjltab: qjltab.view(),
            q_pair_offsets: offsets.view(),
            direct_basis: basis,
            direct_indices: direct.direct_indices.view(),
            direct_index_by_pair: direct.direct_index_by_pair.view(),
            direct_counts: &direct.direct_counts,
            direct_terms: terms.view(),
            d300: Complex::default(),
        };
        assert!(small.matches(&input));
        assert!(small.point(0, &input).is_some());
        input.k[0] = 0.4;
        assert!(small.point(0, &input).is_none());
        assert!(small.point(1, &input).is_some());
        input.qjltab = qjltab.t();
        assert!(!small.matches(&input));
        input.qjltab = qjltab.view();
        input.reciprocal_basis[0][1] = -0.0;
        assert!(!small.matches(&input));
    }

    #[test]
    fn direct_tail_is_skipped_only_when_each_addition_rounds_away() -> Result<(), KSpaceError> {
        let shape = StructureFactorShape {
            mml_count: 4,
            q_pair_count: 1,
            reciprocal_count: 0,
            max_direct_terms: 96,
        };
        let counts = [96];
        let indices = Array2::zeros((1, 3));
        let by_pair = Array2::zeros((96, 1));
        let cutoff = 2.0_f64.powi(-96);
        let mut terms =
            Array3::from_elem((4, 96, 1).f(), Complex::new(cutoff * 0.75, -cutoff * 0.5));
        // The first small row is followed by a larger term at the
        // boundary. The prefix must cover that later row as well.
        terms[(0, 3, 0)] = Complex::new(cutoff, 0.0);
        let empty = Array2::zeros((0, 3));
        let reciprocal = Array2::zeros((0, 1));
        let d1 = Array1::zeros(2);
        let qjltab = Array2::zeros((2, 2));
        let offsets = Array2::zeros((1, 3));
        let input = KSpaceStrbbddInput {
            k: [0.; 3],
            lmax: 1,
            eta: 1.,
            energy: Complex::default(),
            gmax_squared: 0.,
            reciprocal_basis: [[0.; 3]; 3],
            reciprocal_indices: empty.view(),
            reciprocal_pair_phases: reciprocal.view(),
            d1term3: d1.view(),
            qjltab: qjltab.view(),
            q_pair_offsets: offsets.view(),
            direct_basis: [[0.; 3]; 3],
            direct_indices: indices.view(),
            direct_index_by_pair: by_pair.view(),
            direct_counts: &counts,
            direct_terms: terms.view(),
            d300: Complex::default(),
        };
        let limits = direct_prefixes(&input, shape);
        assert_eq!(limits, [4]);
        for start in [
            Complex::new(2.0_f64.powi(-39), -2.0_f64.powi(-39)),
            Complex::new(0.0, -0.0),
            Complex::new(1., 2.0_f64.powi(-60)),
            Complex::new(-3.25 * cutoff, 1.5 * cutoff),
            Complex::new(Real::from_bits(1), 1.),
        ] {
            let mut expected = [start; 4];
            let mut actual = expected;
            accumulate_direct_lattice_sum(&input, shape, &mut expected, None, &[])?;
            accumulate_direct_lattice_sum(&input, shape, &mut actual, None, &limits)?;
            let bits = |z: Complex| (z.re.to_bits(), z.im.to_bits());
            assert_eq!(actual.map(bits), expected.map(bits));
        }
        let strided = KSpaceStrbbddInput {
            direct_terms: terms.slice_axis(ndarray::Axis(1), ndarray::Slice::new(0, None, -1)),
            ..input
        };
        assert_eq!(direct_prefixes(&strided, shape), []);
        Ok(())
    }
}
