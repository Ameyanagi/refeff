//! Deterministic coordinate refinement for tabulated single scattering.

use super::{GradientError, SingleScatteringModel};

/// Controls for [`SingleScatteringModel::refine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradientOptions {
    /// Maximum candidate evaluations, including rejected trials. Defaults to 16.
    /// Zero evaluates only the supplied starting geometry.
    pub max_steps: usize,
    /// Largest initial atomic step in Å, finite and positive. Defaults to 0.048.
    /// Curvature-informed steps can move up to twice this far per trial.
    pub step_size: f64,
    /// Stop at or below this sum of squared errors, including at the start.
    /// The value must be finite and nonnegative. Defaults to no threshold.
    pub target_loss: Option<f64>,
}

impl Default for GradientOptions {
    fn default() -> Self {
        Self {
            max_steps: 16,
            step_size: 0.048,
            target_loss: None,
        }
    }
}

/// Lowest-loss accepted geometry, or the starting state if no trial improved it.
#[derive(Clone, Debug, PartialEq)]
pub struct GradientFit {
    /// Unwrapped Cartesian positions in Å, in the input atom order.
    pub positions: Vec<[f64; 3]>,
    /// Sum of squared output errors on the radial model at [`Self::positions`].
    pub loss: f64,
    /// Number of candidate evaluations, excluding the starting evaluation.
    /// Includes failed line-search trials and rejected out-of-table geometries.
    pub steps: usize,
    /// Number of strict decreases accepted among [`Self::steps`].
    pub accepted_steps: usize,
}

fn distance(p: [f64; 3], q: [f64; 3]) -> f64 {
    (p[0] - q[0]).hypot(p[1] - q[1]).hypot(p[2] - q[2])
}

type Point = [f64; 3];

fn at_limit(radius: f64, limit: f64, origin: Point) -> bool {
    // The Cartesian addition after projection can round just inside the sphere.
    let scale = origin.into_iter().map(f64::abs).fold(limit, f64::max);
    radius > 0. && limit - radius <= 16. * f64::EPSILON * scale
}

// We subtract this vector in a trial. At a constrained site only its
// negative radial component is blocked. Keep the full tangent direction.
fn project_direction(v: &mut Point, point: Point, origin: Point, limit: f64) -> bool {
    let radius = distance(point, origin);
    if !at_limit(radius, limit, origin) {
        return false;
    }
    let normal: Point = std::array::from_fn(|i| (point[i] - origin[i]) / radius);
    let radial = (0..3).map(|i| normal[i] * v[i]).sum::<f64>();
    if radial >= 0. {
        return false;
    }
    for i in 0..3 {
        v[i] -= radial * normal[i];
    }
    if distance(*v, [0.; 3]) <= 8. * f64::EPSILON * radial.abs() {
        *v = [0.; 3];
    }
    true
}

// Secant pairs for the limited-memory BFGS two-loop recursion. Store only
// accepted changes with positive curvature, and exclude fixed coordinates.
struct Correction {
    displacement: Vec<Point>,
    change: Vec<Point>,
    curvature: f64,
}

fn dot(a: &[Point], b: &[Point]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| x * y)
        .sum()
}

fn add_scaled(a: &mut [Point], factor: f64, b: &[Point]) {
    for (x, y) in a.iter_mut().flatten().zip(b.iter().flatten()) {
        *x += factor * y;
    }
}

fn difference(new: &[Point], old: &[Point]) -> Vec<Point> {
    new.iter()
        .zip(old)
        .map(|(x, y)| std::array::from_fn(|i| x[i] - y[i]))
        .collect()
}

impl SingleScatteringModel {
    /// Refine a starting geometry by bounded, simultaneous Cartesian descent.
    ///
    /// `reference` and `start` contain unwrapped Cartesian coordinates in Å.
    /// Each movable atom must remain within `max_displacement` Å of its own
    /// reference. A zero limit pins the entire structure. Every atom whose
    /// `movable` flag is false must already match its reference. The fixed
    /// image offsets and radial tables must cover the intended search region.
    ///
    /// The loss uses the same target and units as [`Self::loss_gradient`].
    /// Start with steepest descent. Use the last five positive curvature pairs
    /// to estimate an inverse Hessian (limited-memory BFGS). Attenuate outward
    /// moves by one minus the squared fraction of the displacement limit used.
    /// Project a trial outside its displacement sphere onto the sphere. An atom
    /// at the limit can move tangentially or return to the interior. The method
    /// introduces no random perturbation. Near a symmetric stationary point,
    /// rounding or stencil changes can determine the initial direction.
    ///
    /// Accept only strict decreases. Otherwise discard the trial and halve
    /// the step along the current direction. This includes trials below a table's
    /// minimum or with coincident endpoints. An invalid start returns an error.
    /// Refinement stops at the evaluation budget or target loss, when no atom
    /// changes, or when the step reaches the smaller of 10⁻⁶ Å and 1/1024 of
    /// its initial value. Memory use is independent of the evaluation budget.
    /// Cooperative controls are checked before the start and each trial.
    ///
    /// This local search enforces displacement bounds only. Verify all other
    /// restraints and rescore the result with the intended full EXAFS model.
    pub fn refine(
        &self,
        reference: &[[f64; 3]],
        start: &[[f64; 3]],
        movable: &[bool],
        max_displacement: f64,
        target: &[f64],
        options: &GradientOptions,
    ) -> Result<GradientFit, GradientError> {
        self.refine_with_progress(
            reference,
            start,
            movable,
            max_displacement,
            target,
            options,
            |_| {},
        )
    }

    /// Run [`Self::refine`] and observe the current fit at the start and after
    /// each attempted update. After a rejection, only `steps` changes. Borrowed
    /// coordinates are valid for the duration of the callback. Copy them only
    /// if a trajectory is needed. The optimizer retains no trajectory itself.
    #[allow(clippy::too_many_arguments)]
    pub fn refine_with_progress(
        &self,
        reference: &[[f64; 3]],
        start: &[[f64; 3]],
        movable: &[bool],
        max_displacement: f64,
        target: &[f64],
        options: &GradientOptions,
        mut progress: impl FnMut(&GradientFit),
    ) -> Result<GradientFit, GradientError> {
        crate::execution::checkpoint()?;
        if !options.step_size.is_finite() || options.step_size <= 0.0 {
            return Err(GradientError::InvalidStepSize {
                value: options.step_size,
            });
        }
        if let Some(value) = options.target_loss
            && (!value.is_finite() || value < 0.0)
        {
            return Err(GradientError::InvalidTargetLoss { value });
        }
        if !max_displacement.is_finite() || max_displacement < 0.0 {
            return Err(GradientError::InvalidDisplacement {
                value: max_displacement,
            });
        }
        if reference.len() != self.atom_count {
            return Err(GradientError::PositionCount {
                expected: self.atom_count,
                actual: reference.len(),
            });
        }
        if movable.len() != self.atom_count {
            return Err(GradientError::MovableCount {
                expected: self.atom_count,
                actual: movable.len(),
            });
        }
        let evaluate = |x: &[Point]| {
            let (loss, mut gradient) = self.loss_gradient(x, target)?;
            let mut constrained = Vec::new();
            for (i, g) in gradient.iter_mut().enumerate() {
                if !movable[i] {
                    *g = [0.; 3];
                } else if project_direction(g, x[i], reference[i], max_displacement) {
                    constrained.push(i);
                }
            }
            Ok((loss, gradient, constrained))
        };
        let (loss, mut gradient, mut constrained) = evaluate(start)?;
        for (atom, (&origin, &position)) in reference.iter().zip(start).enumerate() {
            if !origin.iter().all(|x| x.is_finite()) {
                return Err(GradientError::NonFinitePosition { atom });
            }
            if !movable[atom] && position != origin {
                return Err(GradientError::FixedAtomMoved { atom });
            }
            if distance(position, origin) > max_displacement {
                return Err(GradientError::StartOutsideBound {
                    atom,
                    limit: max_displacement,
                });
            }
        }

        let mut fit = GradientFit {
            positions: start.to_vec(),
            loss,
            steps: 0,
            accepted_steps: 0,
        };
        progress(&fit);
        const MEMORY: usize = 5;
        let mut history = Vec::<Correction>::with_capacity(MEMORY);
        let mut step = options.step_size;
        let threshold = 1e-6_f64.min(step / 1024.0);
        let mut trial = fit.positions.clone();
        while max_displacement > 0.0
            && fit.steps < options.max_steps
            && step > threshold
            && options.target_loss.is_none_or(|goal| fit.loss > goal)
        {
            crate::execution::checkpoint()?;
            let mut direction = gradient.clone();
            if let Some(last) = history.last() {
                let mut alpha = [0.; MEMORY];
                for (i, h) in history.iter().enumerate().rev() {
                    alpha[i] = dot(&h.displacement, &direction) / h.curvature;
                    add_scaled(&mut direction, -alpha[i], &h.change);
                }
                let scale = last.curvature / dot(&last.change, &last.change);
                for v in direction.iter_mut().flatten() {
                    *v *= scale;
                }
                for (h, a) in history.iter().zip(alpha) {
                    let b = dot(&h.change, &direction) / h.curvature;
                    add_scaled(&mut direction, a - b, &h.displacement);
                }
                // Curvature can mix directions between sites. Remove blocked
                // components before estimating the largest usable atomic step.
                for (i, v) in direction.iter_mut().enumerate() {
                    project_direction(v, fit.positions[i], reference[i], max_displacement);
                }
            }
            let peak = direction
                .iter()
                .map(|&v| distance(v, [0.; 3]))
                .fold(0., f64::max);
            if peak == 0. {
                break;
            }
            let length = if history.is_empty() {
                step
            } else {
                (2. * options.step_size).min(peak) * (step / options.step_size)
            };
            let mut moved = false;
            for (atom, point) in trial.iter_mut().enumerate() {
                let current = fit.positions[atom];
                *point = current;
                if !movable[atom] {
                    continue;
                }
                let g = direction[atom];
                if g == [0.; 3] {
                    continue;
                }
                let origin = reference[atom];
                let displacement: Point = std::array::from_fn(|i| current[i] - origin[i]);
                let outward = (0..3).map(|i| displacement[i] * g[i]).sum::<f64>() < 0.;
                let radius = distance(current, origin);
                let taper = if outward && !at_limit(radius, max_displacement, origin) {
                    1. - (radius / max_displacement).powi(2)
                } else {
                    1.
                };
                let delta =
                    std::array::from_fn(|i| displacement[i] - length * taper * (g[i] / peak));
                let radius = distance(delta, [0.; 3]);
                let scale = (max_displacement / radius).min(1.);
                let mut candidate = std::array::from_fn(|i| origin[i] + scale * delta[i]);
                // A large cell translation can round the projection out of bounds.
                // Leave enough headroom for the final Cartesian addition.
                if distance(candidate, origin) > max_displacement {
                    let margin = origin
                        .iter()
                        .map(|v| v.abs())
                        .fold(max_displacement, f64::max)
                        * (4. * f64::EPSILON);
                    let scale = (max_displacement - margin).max(0.) / radius;
                    candidate = std::array::from_fn(|i| origin[i] + scale * delta[i]);
                }
                if distance(candidate, origin) <= max_displacement {
                    *point = candidate;
                    moved |= candidate != current;
                }
            }
            if !moved && !history.is_empty() {
                history.clear();
                continue;
            }
            if !moved {
                break;
            }

            fit.steps += 1;
            match evaluate(&trial) {
                Ok((loss, next_gradient, next_constrained)) if loss < fit.loss => {
                    let displacement = difference(&trial, &fit.positions);
                    let change = difference(&next_gradient, &gradient);
                    let curvature = dot(&displacement, &change);
                    // Reject flat and nearly orthogonal updates without
                    // introducing an absolute threshold in spectrum units.
                    if constrained != next_constrained {
                        history.clear();
                        constrained = next_constrained;
                    } else if curvature
                        > 1e-12
                            * dot(&displacement, &displacement).sqrt()
                            * dot(&change, &change).sqrt()
                    {
                        if history.len() == MEMORY {
                            history.remove(0);
                        }
                        history.push(Correction {
                            displacement,
                            change,
                            curvature,
                        });
                    }
                    std::mem::swap(&mut fit.positions, &mut trial);
                    fit.loss = loss;
                    fit.accepted_steps += 1;
                    gradient = next_gradient;
                    step = options.step_size;
                }
                Ok(_)
                | Err(GradientError::BelowMinimum { .. } | GradientError::CoincidentPair { .. }) => {
                    step *= 0.5;
                    // The taper and projection can spoil a descent direction.
                    // Restart from the actual gradient if backtracking stalls.
                    if step <= options.step_size / 8. && !history.is_empty() {
                        history.clear();
                    }
                }
                Err(error) => return Err(error),
            }
            progress(&fit);
        }
        Ok(fit)
    }
}
