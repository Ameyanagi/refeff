//! Fit one bond with a synthetic radial response. Replace `pair_signal` with
//! unpolarized two-leg GENFMT samples in a real experiment.
use refeff::exafs_gradient::{
    GradientError, GradientOptions, RadialTable, ScatteringPair, SingleScatteringModel,
};

fn pair_signal(radius: f64) -> Vec<f64> {
    // A dimensionless toy signal with k in Å⁻¹ and radius in Å.
    (3..=12)
        .map(|k| (2.0 * f64::from(k) * radius).sin() / radius.powi(2))
        .collect()
}

fn main() -> Result<(), GradientError> {
    let table = RadialTable::new(
        2.3,
        2.7,
        (0..=200)
            .map(|i| pair_signal(2.3 + 0.002 * f64::from(i)))
            .collect(),
    )?;
    let pair = ScatteringPair {
        absorber: 0,
        scatterer: 1,
        offset: [0.0; 3],
        table: 0,
        weight: 1.0,
    };
    let model = SingleScatteringModel::new(2, vec![table], vec![pair])?;
    let reference = [[0.0; 3], [2.5, 0.0, 0.0]];
    let target = pair_signal(2.537);
    let fit = model.refine(
        &reference,
        &reference,
        &[false, true],
        0.15,
        &target,
        &GradientOptions {
            target_loss: Some(1e-9),
            ..Default::default()
        },
    )?;

    // Independently evaluate the original signal at the proposed distance.
    // A real fit should check all constraints and recompute every path order.
    let distance = fit.positions[1][0];
    let loss = pair_signal(distance)
        .iter()
        .zip(target)
        .map(|(y, observed)| (y - observed).powi(2))
        .sum::<f64>();
    println!(
        "{:.6} Å after {} trials ({} downhill), checked loss {loss:.3e}",
        distance, fit.steps, fit.accepted_steps
    );
    Ok(())
}
