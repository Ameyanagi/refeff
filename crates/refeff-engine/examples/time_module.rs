//! Time one isolated module in a disposable, pre-staged working directory.
//! Run via scripts/benchmark-modules.py. Excludes process launch and copying.
use refeff_core::fms::FmsBackend;
use refeff_engine::execution::{ExecutionOptions, with_execution};
use refeff_engine::{ModuleName, execute_module};
use std::{path::Path, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let name = args.next().ok_or("expected module name")?;
    let module = ModuleName::parse(&name)?;
    let fms_backend = match args.next().as_deref() {
        Some("auto") | None => FmsBackend::Auto,
        Some("dense") => FmsBackend::Dense,
        Some("gpu") => FmsBackend::Gpu,
        Some(_) => return Err("expected auto, dense or gpu".into()),
    };
    let options = ExecutionOptions {
        fms_backend,
        ..Default::default()
    };
    let (count, nanos) = with_execution(&options, || {
        let start = Instant::now();
        let report = execute_module(module, Path::new("feff.inp"), Path::new("."))?;
        Ok((report.count, start.elapsed().as_nanos()))
    })?;
    println!("{count} {nanos}");
    Ok(())
}
