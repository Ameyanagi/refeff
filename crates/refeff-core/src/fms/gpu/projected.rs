//! For compact uniform clusters, solve the symmetry blocks on the CPU.
//! Check one energy per triplet on the GPU while the CPU solves and checks
//! its two neighbors. Every check uses the original, unprojected equations.
use super::{C, Products, Sweep};
use crate::fms::{
    FmsError, FmsRealSpaceEnergyPoint, FmsRealSpacePlan,
    driver::{energy_t_matrix, validate_energy},
    pairs::{RepeatedGeometry, RotatedBlocks, plan_geometry},
    symmetry::{SeedRows, SymmetryPlan},
};
use ndarray::{Array2, Array3, ArrayView2, ShapeBuilder};
use rayon::prelude::*;

pub(in crate::fms) struct ProjectedSweep<'a> {
    geometry: &'a RepeatedGeometry,
    symmetry: &'a SymmetryPlan,
    rows: SeedRows,
    products: Products,
    pub batch: usize,
}

struct Candidate<'a> {
    g0: RotatedBlocks<'a>,
    t: Array2<C>,
    solution: Array2<C>,
    weighted: Array2<C>,
}

pub(in crate::fms) struct Checked {
    pub t: Array2<C>,
    pub scattering: Array3<C>,
}

impl<'a> ProjectedSweep<'a> {
    pub(in crate::fms) fn new(
        sweep: &Sweep<'_>,
        plan: &'a FmsRealSpacePlan<'_>,
        wave: C,
        budget: Option<usize>,
    ) -> Option<Self> {
        let width = sweep.layout.columns.len();
        let n = plan.state_count();
        let atoms = plan.atoms.len();
        if !matches!(width, 9 | 16) || width * atoms != n {
            return None;
        }
        let symmetry = plan
            .symmetry
            .get_or_init(|| SymmetryPlan::new(plan))
            .as_ref()?;
        let geometry = plan_geometry(plan, wave, &plan.repeated).ok()?;
        let assembly = geometry.packed_workspace()?;
        let rows = symmetry.seed_rows(width)?;
        // Count three host workspaces, the device dictionary and the
        // weighted columns, GPU product and readback for one triplet.
        // Reserve one shared in-place LU retry and the device's offsets.
        let rhs = n * width;
        let work = rows.workspace(n) + assembly + symmetry.workspace() + 16 * n;
        let retry = n * n + assembly.max(n * n + rhs) + 16 * n;
        let available =
            (budget.unwrap_or(usize::MAX) / size_of::<C>()).saturating_sub(retry + atoms * atoms);
        let limit = available / (3 * work + assembly + 4 * rhs);
        let max_products =
            sweep.context.solver.max_binding_bytes() / (size_of::<C>() * assembly.max(rhs));
        let count = sweep.capacity.min(limit).min(max_products);
        (count > 0).then(|| Self {
            geometry,
            symmetry,
            rows,
            products: Products::new(sweep.context.clone()),
            batch: 3 * count,
        })
    }

    pub(in crate::fms) fn solve(
        &self,
        sweep: &Sweep<'_>,
        plan: &FmsRealSpacePlan<'_>,
        points: &[FmsRealSpaceEnergyPoint<'_>],
    ) -> Vec<Result<Option<Checked>, FmsError>> {
        let prepare = |point: FmsRealSpaceEnergyPoint<'_>| -> Result<_, FmsError> {
            validate_energy(plan, point)?;
            let Some(g0) = self.geometry.evaluate_blocks(point.wave_numbers[0])? else {
                return Ok(None);
            };
            Ok(Some((g0, energy_t_matrix(plan, point)?)))
        };
        // Whole triplets keep device selection independent of thread count
        // and the available memory. Only the final triplet may be short.
        let candidates = points
            .par_iter()
            .step_by(3)
            .map_init(Vec::new, |scratch, &point| {
                let Some((g0, t)) = prepare(point)? else {
                    return Ok(None);
                };
                let Some(solution) =
                    self.symmetry
                        .project_packed(&self.rows, &g0, t.view(), scratch)
                else {
                    return Ok(None);
                };
                let weighted = Array2::from_shape_fn(solution.dim().f(), |(i, j)| {
                    t[(0, i)] * solution[(i, j)]
                });
                Ok(Some(Candidate {
                    g0,
                    t,
                    solution,
                    weighted,
                }))
            })
            .collect::<Vec<Result<_, FmsError>>>();
        let solve_neighbors = || {
            points
                .par_iter()
                .enumerate()
                .filter(|(i, _)| !i.is_multiple_of(3))
                .map_init(Vec::new, |scratch, (i, &point)| {
                    let Some((g0, t)) = prepare(point)? else {
                        return Ok(None);
                    };
                    let result = self
                        .symmetry
                        .solve_packed(&self.rows, &g0, t.view(), scratch, i);
                    Ok(result.map(|scattering| Checked { t, scattering }))
                })
                .collect::<Vec<_>>()
        };
        let systems = candidates
            .iter()
            .map(|entry| {
                let candidate = entry.as_ref().ok()?.as_ref()?;
                Some((
                    &candidate.g0.blocks[..],
                    candidate.weighted.as_slice_memory_order()?,
                ))
            })
            .collect::<Option<Vec<_>>>();
        let mut neighbors = None;
        let submitted = systems.is_some() && self.products.context.failure.get().is_none();
        let data = systems.and_then(|systems| {
            let first = candidates.first()?.as_ref().ok()?.as_ref()?;
            self.products.multiply(
                sweep.layout.columns.len(),
                first.g0.starts,
                &systems,
                || {
                    neighbors = Some(solve_neighbors());
                },
            )
        });
        // A bad projection or device error can skip the submission callback.
        let mut neighbors = neighbors.unwrap_or_else(solve_neighbors).into_iter();
        let checked = candidates
            .into_par_iter()
            .enumerate()
            .map(|(index, energy)| {
                let Some(Candidate {
                    g0, t, solution, ..
                }) = energy?
                else {
                    return Ok(None);
                };
                let (n, r) = solution.dim();
                let checked = data.as_ref().and_then(|values| {
                    let start = index * n * r;
                    let product =
                        ArrayView2::from_shape((n, r).f(), &values[start..start + n * r]).ok()?;
                    sweep
                        .layout
                        .check_product(solution.view(), product, |i, j| g0.entry(i, j, n))
                });
                if submitted {
                    self.products.context.products.record(checked.is_some());
                }
                let result = checked.or_else(|| {
                    self.symmetry
                        .check_packed(&self.rows, &g0, t.view(), solution, &mut Vec::new())
                });
                Ok(result.map(|scattering| Checked { t, scattering }))
            })
            .collect::<Vec<_>>();
        let mut results = Vec::with_capacity(points.len());
        for result in checked {
            results.push(result);
            results.extend(neighbors.by_ref().take(2));
        }
        results
    }
}
