//! Declared FF2X comparison inputs.
use super::*;

pub(super) fn source_files(work_dir: &Path) -> Result<Vec<PathBuf>> {
    // Inputs used by FF2X source preparation and its optional damping branches.
    // Final spectra are deliberately excluded from the comparison workspace.
    let names = [
        "ff2x.inp",
        "global.inp",
        "eels.inp",
        "atoms.dat",
        "spring.inp",
        "dmdw.inp",
        "xsect.dat",
        "xsecl.bin",
        "feff.bin",
        "feffl.bin",
        "list.dat",
        "fms.bin",
        "fmsl.bin",
        "phase.bin",
        "pot.bin",
        "geom.dat",
        "paths.dat",
        "hubbard.inp",
        "reciprocal.inp",
        "prexmu.dat",
        "residue.dat",
        "contour.dat",
        "curve.dat",
        "raw.dat",
        "cum.dat",
        "chia.bin",
        FF2X_CFAVERAGE_STATE_FILE,
    ];
    let mut sources: Vec<PathBuf> = names.into_iter().map(PathBuf::from).collect();
    for entry in refeff_io::fs::read_dir(work_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if (name.starts_with("feff") && name.ends_with(".bin"))
            || (name.starts_with("list") && name.ends_with(".dat"))
        {
            sources.push(PathBuf::from(name.as_ref()));
        }
    }
    sources.extend(crate::dmdw_path::scratch_matrix(work_dir)?);
    Ok(sources)
}
