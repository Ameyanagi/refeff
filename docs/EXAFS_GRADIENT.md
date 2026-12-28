# Fitting coordinates with an EXAFS gradient

The opt-in [Rust API](../crates/refeff-core/src/exafs_gradient.rs) proposes a
starting structure for an extended X-ray absorption fine structure (EXAFS)
fit. It uses single scattering at fixed electronic inputs. Each trial moves
all eligible atoms together. This search is useful when many paths share a
small number of radial responses, for example in a periodic metal.

Run `cargo run --release -p refeff --example exafs_gradient` for a
[self-contained two-atom fit](../crates/refeff/examples/exafs_gradient.rs).
The example uses an analytic toy signal so that the original signal can
be evaluated at any distance independently of the interpolation.

## Prepare the model

1. For each distinct absorber electronic environment and scatterer potential,
   sample the unpolarized two-leg response at uniform distances in ångströms
   (Å). Supply at least four rows to `RadialTable::new`. Include both endpoints.
   Use a common wave number grid in Å⁻¹. The caller chooses the spacing and
   should verify convergence against direct calculations between knots.
2. List each directed `ScatteringPair` once per contributing image. Its
   distance is `r = |x_scatterer + offset − x_absorber|`. Use the Cartesian
   image translation in Å, including for a self-image. For an average over
   N absorbing sites, give each directed pair weight `1/N`. Include any
   fixed amplitude factor once. Include neighbors that may move inside the
   cutoff. With displacement limit D, a pair can shorten by up to 2D.
3. Set each table's upper radius to the physical cutoff. Larger distances
   contribute zero. Set the minimum at or below the shortest reachable
   distance. A shorter distance causes a rejected trial, or an error at the
   start. If the physics allows, choose a cutoff in a shell gap more than 2D
   from any reference pair distance. Otherwise a crossing can produce a jump
   that the gradient cannot predict. Check sensitivity to the cutoff.
4. Optionally apply the same fixed linear transform to every row and the
   observed signal, for example noise scaling, k weighting, and a Fourier
   transform followed by a fixed window. Stack real and imaginary components
   for a complex residual. Magnitudes and fitted normalization factors are
   nonlinear and cannot be applied to individual rows this way.
5. For several datasets, concatenate the transformed targets. Set
   `table.with_output_columns(first, total)` on each table, where `first`
   is that dataset's zero-based offset and `total` is the concatenated
   length. For example, tables with 30 and 50 values per row can occupy
   `(0, 80)` and `(30, 80)`. They store only their own columns. Tables that
   contribute to the same dataset use the same range.

## What the optimizer minimizes

For each pair p with weight wₚ, let fₚ(r) be the four-point cubic Lagrange
interpolant of its table. The prediction is `y = Σₚ wₚ fₚ(rₚ)`, and the loss
for target t is `L = Σⱼ (yⱼ − tⱼ)²`. For a pair at nonzero distance the
derivative with respect to its scatterer's Cartesian position is its unit
direction times `2 wₚ (y − t) · f′ₚ(rₚ)`. The absorber receives the opposite
derivative. Self-image contributions have zero derivative.

`SingleScatteringModel::loss_gradient` adds interpolation weights to radial
histograms and contracts the residual with populated stencils once per node.
It returns one Cartesian triple per atom. The derivative applies inside a
fixed stencil and active set. It can jump when either changes. Coordinates,
tables, residuals and gradients use `f64`.

`SingleScatteringModel::refine` takes the original reference and a starting
geometry. The reference stays fixed through the search. The first direction
is the negative gradient, scaled so the largest free atomic step is at most
`step_size` (default 0.048 Å). The optimizer uses up to five accepted
position and gradient changes to estimate local curvature with
[limited-memory BFGS](https://doi.org/10.1007/BF01589116). These updates
can move an atom by up to twice the initial step length.

The following choices are specific to this implementation. While a site
is inside its displacement sphere, outward steps are attenuated by
`1 − (d/D)²`, where d is the current displacement and D is its limit.
Each trial projects out-of-bounds atoms back onto the sphere. A boundary
site can move along the surface or return to the interior. The optimizer
accepts only strict decreases. Rejections halve the step and count against
`max_steps` (default 16). If backtracking stalls, the optimizer discards
the curvature history. An optional `target_loss` can stop the search early.
Near crystal symmetry the gradient can vanish or
depend on roundoff at a stencil boundary. Use a small, reproducible starting
perturbation within the displacement bound in that case.

Use `refine_with_progress` to inspect the starting fit and the retained
geometry after each evaluation. A rejected trial increments `GradientFit::steps`
while preserving the coordinates and loss. The callback borrows the fit,
so a live monitor can record just the time and loss for each update. For
elapsed-time comparisons also include the initial full calculation, table
generation, starting evaluation, any symmetry trial and the final full check.

## Check the proposal

Keep the original geometry and its full score. Check every proposed structure
against the experimental constraints, including minimum distances. Evaluate
the full model again at the new coordinates, with the same data, electronics,
path orders and penalties. Keep the proposal only if the full score improves.
The optimizer cannot tell whether a smaller single-scattering residual also
improves a multiple-scattering fit. It does not differentiate electronic
relaxation, polarization or structural penalties.

One way to include higher orders in the starting residual is to choose
`t = observed + y(reference) − full(reference)`, in the same projected
coordinates. This holds the higher-order contribution fixed during the
search. A full recalculation is still required at the end. A lower score
alone does not establish unique atomic positions or an equilibrium ensemble.

### Reuse electronic data across full checks

When the electronic inputs stay fixed, the
[ordinary GENFMT evaluator](../crates/refeff-core/src/genfmt/evaluator.rs)
can serve both table generation and full path checks. Use
`refeff::core::GenfmtOrdinaryPathEvaluator::new` with the checked driver,
spin-resolved phase shifts, radial factors and angular data for one
electronic state. It owns copies of the active tables and calculates
the angular-momentum averaged scattering amplitudes once. The number of
stored complex amplitudes scales with the product of spin channels, energy
points, potentials and the largest angular limit plus one.

For each geometry, use
[`refeff::io::GenfmtOrdinaryPathPlan`](../crates/refeff-io/src/phase_bin/genfmt.rs)
to compute the path setup and transition matrices. Supply both to
`evaluate` with leg-end potential indices, positions in bohr and the same
output controls as the direct driver. Preserve the spin and transition
ordering. This API leaves the leg order, rotations, path trace and energy
summation unchanged. The [equivalence test](../crates/refeff-core/src/genfmt/tests.rs)
compares the prepared and direct calculations for two-, three- and
four-leg paths with one and two spin channels.

Build a new evaluator and path plan when the phase shifts, electronic
reference, polarization or driver settings change. A different particle
size or chemical ordering generally requires a new electronic calculation.
Independent coordinate starts on the same reference may share the immutable
evaluator. The caller still decides when the fixed-electronic-state
approximation is appropriate.
