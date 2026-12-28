//! Single-scattering EXAFS from radial tables and its Cartesian loss gradient.
//!
//! Supply one table per distinct radial response, for example one per absorber
//! environment and scatterer species. The calculation holds electronic inputs
//! fixed. It assumes that each pair's signal depends only on its distance.
//! Polarization-dependent angular changes, multiple scattering and changes in
//! the electronic structure require a separate forward calculation.
//!
//! Four-point Lagrange interpolation assigns each pair to four radial nodes.
//! The sum of the node weights is a histogram, so the model needs only one
//! spectrum accumulation per occupied node. The reverse pass contracts each
//! needed row with the residual once, without forming a spectrum Jacobian.
//!
//! The gradient describes this interpolant within a fixed active set. The
//! derivative can jump where the interpolation stencil changes. A hard radius
//! cutoff can also make the prediction itself discontinuous. Verify proposed
//! structures with the intended full scattering model.

use thiserror::Error;

mod optimizer;
pub use optimizer::{GradientFit, GradientOptions};

/// Invalid inputs or numerical errors in a radial single-scattering model.
#[derive(Debug, Clone, Copy, PartialEq, Error)]
#[non_exhaustive]
pub enum GradientError {
    /// Radius limits in Å must define an increasing grid with a positive step.
    #[error("expected finite radii 0 ≤ min < max and a positive grid spacing in Å")]
    InvalidRadii,
    /// Cubic interpolation requires four radial samples.
    #[error("a radial table needs at least four rows, received {rows}")]
    TooFewRows { rows: usize },
    /// Row or prediction dimensions differ from the expected width.
    #[error("expected {expected} output values, received {actual}")]
    OutputWidth { expected: usize, actual: usize },
    /// A dataset's columns must fit in the stacked spectrum.
    #[error("radial table columns fall outside the output vector")]
    InvalidColumns,
    /// A radial response contains a nonfinite value.
    #[error("radial table row {row} contains a nonfinite value")]
    NonFiniteRow { row: usize },
    /// At least one atom and one radial table are required.
    #[error("a scattering model needs atoms and at least one radial table")]
    EmptyModel,
    /// A pair references an unknown atom or table.
    #[error("pair {pair} references an unknown atom or table")]
    InvalidPairIndex { pair: usize },
    /// Pair weights must be finite and nonnegative, and offsets must be finite.
    #[error("invalid weight or image offset for pair {pair}")]
    InvalidPairParameters { pair: usize },
    /// The number of Cartesian triples must equal the model's atom count.
    #[error("expected {expected} positions, received {actual}")]
    PositionCount { expected: usize, actual: usize },
    /// One Cartesian triple contains a nonfinite coordinate.
    #[error("nonfinite coordinate for atom {atom}")]
    NonFinitePosition { atom: usize },
    /// The pair distance lies below the first tabulated radius.
    #[error("pair {pair} has distance {radius} Å below the table minimum {minimum} Å")]
    BelowMinimum {
        pair: usize,
        radius: f64,
        minimum: f64,
    },
    /// Distinct atoms at zero separation have no defined radial direction.
    #[error("cannot differentiate coincident endpoints of pair {pair}")]
    CoincidentPair { pair: usize },
    /// Loss targets must contain only finite values.
    #[error("target contains a nonfinite value")]
    NonFiniteTarget,
    /// Distance, prediction, loss or gradient arithmetic overflowed.
    #[error("nonfinite result in the single-scattering calculation")]
    NonFiniteResult,
    /// Supply one movement flag per atom.
    #[error("expected {expected} movement flags, received {actual}")]
    MovableCount { expected: usize, actual: usize },
    /// The maximum displacement in Å must be finite and nonnegative.
    #[error("invalid maximum displacement {value} Å")]
    InvalidDisplacement { value: f64 },
    /// A fixed atom must begin at its reference position.
    #[error("fixed atom {atom} differs from its reference position")]
    FixedAtomMoved { atom: usize },
    /// A starting atom lies outside its reference-centered sphere.
    #[error("atom {atom} starts beyond the displacement limit of {limit} Å")]
    StartOutsideBound { atom: usize, limit: f64 },
    /// The initial step length in Å must be finite and strictly positive.
    #[error("invalid refinement step size {value} Å")]
    InvalidStepSize { value: f64 },
    /// A specified stopping loss must be finite and nonnegative.
    #[error("invalid target loss {value}")]
    InvalidTargetLoss { value: f64 },
    /// Cooperative cancellation or deadline expiry interrupted refinement.
    #[error(transparent)]
    Interrupted(#[from] crate::execution::Interrupted),
}

/// Uniform samples of a single pair's radial response at fixed electronic inputs.
///
/// A row can be a real spectrum χ(k) on a common grid or a fixed linear
/// projection of it. For example, stack the real and imaginary parts of a
/// windowed Fourier transform. Apply the same projection to the loss target.
/// Include any desired noise scaling or square-root loss weights in both.
#[derive(Debug, Clone)]
pub struct RadialTable {
    min_radius: f64,
    max_radius: f64,
    step: f64,
    first_column: usize,
    output_width: usize,
    rows: Vec<Vec<f64>>,
}

impl RadialTable {
    /// Store at least four equal-width finite rows in increasing radius order.
    ///
    /// The first and last rows correspond to `min_radius` and `max_radius`
    /// in Å, both inclusive. Radii must be finite and nonnegative. The grid
    /// spacing is `(max_radius - min_radius) / (rows.len() - 1)`.
    pub fn new(
        min_radius: f64,
        max_radius: f64,
        rows: Vec<Vec<f64>>,
    ) -> Result<Self, GradientError> {
        if rows.len() < 4 {
            return Err(GradientError::TooFewRows { rows: rows.len() });
        }
        let step = (max_radius - min_radius) / (rows.len() - 1) as f64;
        if min_radius < 0.0 || !step.is_finite() || step <= 0.0 {
            return Err(GradientError::InvalidRadii);
        }
        let width = rows[0].len();
        for (row, values) in rows.iter().enumerate() {
            if width == 0 || values.len() != width {
                return Err(GradientError::OutputWidth {
                    expected: width.max(1),
                    actual: values.len(),
                });
            }
            if !values.iter().all(|v| v.is_finite()) {
                return Err(GradientError::NonFiniteRow { row });
            }
        }
        Ok(Self {
            min_radius,
            max_radius,
            step,
            first_column: 0,
            output_width: width,
            rows,
        })
    }

    /// Place these rows at `first_column` in a joint output of `output_width`
    /// columns. Both the offset and column indices are zero-based. By default
    /// a table spans the full output. For a joint fit, stack dataset targets
    /// in the same order. Only the stored columns participate in each dot
    /// product, so no zero padding is needed between datasets.
    pub fn with_output_columns(
        mut self,
        first_column: usize,
        output_width: usize,
    ) -> Result<Self, GradientError> {
        if first_column > output_width || self.rows[0].len() > output_width - first_column {
            return Err(GradientError::InvalidColumns);
        }
        self.first_column = first_column;
        self.output_width = output_width;
        Ok(self)
    }
}

/// One directed pair in a fixed scattering catalogue. All indices are zero-based.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScatteringPair {
    /// Index of the absorbing atom.
    pub absorber: usize,
    /// Index of the scattering atom in the same coordinate array.
    pub scatterer: usize,
    /// Fixed Cartesian image translation added to the scatterer, in Å.
    /// Use `[0.0; 3]` for an atom in the same cell.
    pub offset: [f64; 3],
    /// Index of the radial table for this pair.
    pub table: usize,
    /// Nonnegative multiplier applied to this pair's interpolated response.
    /// Use 1/N for each directed pair when averaging N equally weighted sites.
    pub weight: f64,
}

/// A sum of radial responses with fixed pair identities and image translations.
///
/// Supply all pairs that can enter their table's cutoff during refinement.
/// The model does not enumerate neighbors, choose periodic images, enforce
/// displacement restraints or normalize pair weights. With an empty pair list
/// it predicts zero. All calculations use double precision.
#[derive(Debug, Clone)]
pub struct SingleScatteringModel {
    atom_count: usize,
    tables: Vec<RadialTable>,
    pairs: Vec<ScatteringPair>,
    width: usize,
}

// Geometry needed to propagate a scalar radius derivative to the endpoints.
struct ActivePair {
    index: usize,
    bin: usize,
    t: f64,
    delta: [f64; 3],
    radius: f64,
}

impl SingleScatteringModel {
    /// Bind a fixed atom count to the tables and directed pairs.
    ///
    /// Tables may have different radial ranges and spacings. Their output
    /// columns must refer to the same quantities in the same order.
    pub fn new(
        atom_count: usize,
        tables: Vec<RadialTable>,
        pairs: Vec<ScatteringPair>,
    ) -> Result<Self, GradientError> {
        if atom_count == 0 || tables.is_empty() {
            return Err(GradientError::EmptyModel);
        }
        let width = tables[0].output_width;
        for table in &tables {
            if table.output_width != width {
                return Err(GradientError::OutputWidth {
                    expected: width,
                    actual: table.output_width,
                });
            }
        }
        for (index, pair) in pairs.iter().enumerate() {
            if pair.absorber >= atom_count
                || pair.scatterer >= atom_count
                || pair.table >= tables.len()
            {
                return Err(GradientError::InvalidPairIndex { pair: index });
            }
            if !pair.weight.is_finite()
                || pair.weight < 0.0
                || !pair.offset.iter().all(|x| x.is_finite())
            {
                return Err(GradientError::InvalidPairParameters { pair: index });
            }
        }
        Ok(Self {
            atom_count,
            tables,
            pairs,
            width,
        })
    }

    /// Predict the weighted sum for Cartesian coordinates in Å.
    ///
    /// Distances above the table maximum contribute zero. Distances below
    /// the minimum return [`GradientError::BelowMinimum`], including for a
    /// zero-weight pair. A self-image has distance equal to its offset length.
    pub fn predict(&self, positions: &[[f64; 3]]) -> Result<Vec<f64>, GradientError> {
        self.forward(positions, |_| {})
    }

    fn forward(
        &self,
        positions: &[[f64; 3]],
        mut record: impl FnMut(ActivePair),
    ) -> Result<Vec<f64>, GradientError> {
        if positions.len() != self.atom_count {
            return Err(GradientError::PositionCount {
                expected: self.atom_count,
                actual: positions.len(),
            });
        }
        for (atom, position) in positions.iter().enumerate() {
            if !position.iter().all(|x| x.is_finite()) {
                return Err(GradientError::NonFinitePosition { atom });
            }
        }

        let mut histograms: Vec<_> = self
            .tables
            .iter()
            .map(|table| vec![0.0; table.rows.len()])
            .collect();
        for (index, pair) in self.pairs.iter().enumerate() {
            let table = &self.tables[pair.table];
            let delta: [f64; 3] = std::array::from_fn(|d| {
                (positions[pair.scatterer][d] - positions[pair.absorber][d]) + pair.offset[d]
            });
            let radius = delta[0].hypot(delta[1]).hypot(delta[2]);
            if !radius.is_finite() {
                return Err(GradientError::NonFiniteResult);
            }
            if radius < table.min_radius {
                return Err(GradientError::BelowMinimum {
                    pair: index,
                    radius,
                    minimum: table.min_radius,
                });
            }
            if radius > table.max_radius || pair.weight == 0.0 {
                continue;
            }

            // Four Lagrange nodes at t = -1, 0, 1, 2. Shift the stencil inward
            // at both ends of the table so the first and last intervals are valid.
            let histogram = &mut histograms[pair.table];
            let u = if radius == table.max_radius {
                (histogram.len() - 1) as f64
            } else {
                (radius - table.min_radius) / table.step
            };
            let bin = (u as usize).clamp(1, histogram.len() - 3);
            let t = u - bin as f64;
            histogram[bin - 1] -= pair.weight * t * (t - 1.0) * (t - 2.0) / 6.0;
            histogram[bin] += pair.weight * (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0;
            histogram[bin + 1] -= pair.weight * (t + 1.0) * t * (t - 2.0) / 2.0;
            histogram[bin + 2] += pair.weight * (t + 1.0) * t * (t - 1.0) / 6.0;
            if pair.absorber != pair.scatterer {
                record(ActivePair {
                    index,
                    bin,
                    t,
                    delta,
                    radius,
                });
            }
        }

        let mut output = vec![0.0; self.width];
        for (table, counts) in self.tables.iter().zip(histograms) {
            for (row, count) in table.rows.iter().zip(counts) {
                if count != 0.0 {
                    for (value, signal) in output[table.first_column..].iter_mut().zip(row) {
                        *value += count * signal;
                    }
                }
            }
        }
        if !output.iter().all(|v| v.is_finite()) {
            return Err(GradientError::NonFiniteResult);
        }
        Ok(output)
    }

    /// Return the sum of squared prediction errors and its Cartesian gradient.
    ///
    /// For output `y`, the loss is `sum((y[k] - target[k])²)` over all columns.
    /// The returned vector contains the positive derivative for each atom in
    /// squared output units per Å. For descent, subtract a scaled gradient.
    /// A self-image contributes to the prediction but has zero direct derivative.
    /// Distinct coincident endpoints with positive weight have no radial direction
    /// and return [`GradientError::CoincidentPair`] if the table includes zero.
    ///
    /// This differentiates the cubic selected by the current interval, using
    /// the final interval at the upper endpoint. It does not differentiate
    /// changes in cutoff membership or in the supplied electronic inputs.
    pub fn loss_gradient(
        &self,
        positions: &[[f64; 3]],
        target: &[f64],
    ) -> Result<(f64, Vec<[f64; 3]>), GradientError> {
        if target.len() != self.width {
            return Err(GradientError::OutputWidth {
                expected: self.width,
                actual: target.len(),
            });
        }
        if !target.iter().all(|v| v.is_finite()) {
            return Err(GradientError::NonFiniteTarget);
        }
        let mut active = Vec::with_capacity(self.pairs.len());
        let mut residual = self.forward(positions, |pair| active.push(pair))?;
        for (value, goal) in residual.iter_mut().zip(target) {
            *value -= goal;
        }
        let loss = residual.iter().map(|v| v * v).sum::<f64>();
        if !loss.is_finite() {
            return Err(GradientError::NonFiniteResult);
        }

        // Cache residual dot products, including nodes with zero forward weight
        // at a grid point. Their interpolation derivatives may still be nonzero.
        let mut dots: Vec<_> = self
            .tables
            .iter()
            .map(|table| vec![None; table.rows.len()])
            .collect();
        let mut gradient = vec![[0.0; 3]; self.atom_count];
        for ActivePair {
            index,
            bin,
            t,
            delta,
            radius,
        } in active
        {
            if radius == 0.0 {
                return Err(GradientError::CoincidentPair { pair: index });
            }
            let pair = &self.pairs[index];
            let table = &self.tables[pair.table];
            let cache = &mut dots[pair.table];
            let mut dot = |node: usize| {
                *cache[node].get_or_insert_with(|| {
                    residual[table.first_column..]
                        .iter()
                        .zip(&table.rows[node])
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
                })
            };

            // The four basis derivatives sum to zero. Centering at the second
            // node makes the derivative of a constant response exactly zero.
            let center = dot(bin);
            let q = 3.0 * t * t;
            let slope = ((-q + 6.0 * t - 2.0) * (dot(bin - 1) - center)
                + 3.0 * (-q + 2.0 * t + 2.0) * (dot(bin + 1) - center)
                + (q - 1.0) * (dot(bin + 2) - center))
                / 6.0;
            let scale = (2.0 * pair.weight * slope / table.step) / radius;
            for (axis, component) in delta.into_iter().enumerate() {
                let change = scale * component;
                gradient[pair.absorber][axis] -= change;
                gradient[pair.scatterer][axis] += change;
            }
        }
        if !gradient.iter().flatten().all(|v| v.is_finite()) {
            return Err(GradientError::NonFiniteResult);
        }
        Ok((loss, gradient))
    }
}

#[cfg(test)]
mod tests;
