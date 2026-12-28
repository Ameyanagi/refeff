//! Typed, immutable FEFF handoffs for a single calculation.
//!
//! Decode the actual formatted payload once so every consumer sees the same
//! PAD and decimal rounding as a standalone FEFF module. The coordinator keeps
//! one model per format, including when a stage replaces its own output.

use std::{cell::RefCell, path::Path, sync::Arc};

use crate::{
    ApotBinData, GgDatData, PhaseBinData, PotBinData,
    error::{IoError, Result},
    fs, parse_apot_bin, parse_gg_dat_bytes, parse_phase_bin, parse_pot_bin,
};

struct Decoded<T> {
    bytes: Arc<[u8]>,
    model: Arc<T>,
}

#[derive(Default)]
struct Handoffs {
    apot: Option<Decoded<ApotBinData>>,
    pot: Option<Decoded<PotBinData>>,
    phase: Option<Decoded<PhaseBinData>>,
    gg: Option<Decoded<GgDatData>>,
}

thread_local! {
    static MODELS: RefCell<Option<Handoffs>> = const { RefCell::new(None) };
}

/// Share validated handoffs between stages on this thread for the duration
/// of the calculation. A nested calculation receives its own set.
pub fn with_handoffs<T>(run: impl FnOnce() -> T) -> T {
    struct Restore(Option<Handoffs>);
    impl Drop for Restore {
        fn drop(&mut self) {
            MODELS.set(self.0.take());
        }
    }
    let _restore = Restore(MODELS.replace(Some(Handoffs::default())));
    run()
}

fn read<T>(
    path: &Path,
    slot: fn(&mut Handoffs) -> &mut Option<Decoded<T>>,
    decode: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<Arc<T>> {
    // A file can be replaced, even by a same-size payload. Memory-backed
    // files retain their Arc identity, disk-backed reads compare exact bytes.
    let bytes = fs::read_shared(path).map_err(|source| IoError::io(path, source))?;
    decode_shared(bytes, slot, decode)
}

fn decode_shared<T>(
    bytes: Arc<[u8]>,
    slot: fn(&mut Handoffs) -> &mut Option<Decoded<T>>,
    decode: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<Arc<T>> {
    MODELS.with_borrow_mut(|models| {
        let Some(models) = models else {
            return decode(&bytes).map(Arc::new);
        };
        let entry = slot(models);
        if let Some(cached) = entry
            && (Arc::ptr_eq(&cached.bytes, &bytes) || cached.bytes == bytes)
        {
            return Ok(cached.model.clone());
        }
        let model = Arc::new(decode(&bytes)?);
        *entry = Some(Decoded {
            bytes,
            model: model.clone(),
        });
        Ok(model)
    })
}

fn utf8<'a>(path: &Path, bytes: &'a [u8]) -> Result<&'a str> {
    std::str::from_utf8(bytes).map_err(|error| {
        IoError::io(
            path,
            std::io::Error::new(std::io::ErrorKind::InvalidData, error),
        )
    })
}

/// Read the ATOMIC potential with the original lossy header conversion.
pub fn read_apot_bin(path: impl AsRef<Path>) -> Result<Arc<ApotBinData>> {
    read(
        path.as_ref(),
        |models| &mut models.apot,
        |bytes| parse_apot_bin(&String::from_utf8_lossy(bytes)),
    )
}

/// Read a shared, FEFF-rounded potential.
pub fn read_pot_bin(path: impl AsRef<Path>) -> Result<Arc<PotBinData>> {
    let path = path.as_ref();
    read(
        path,
        |models| &mut models.pot,
        |bytes| parse_pot_bin(utf8(path, bytes)?),
    )
}

/// Read a shared, FEFF-rounded phase table.
pub fn read_phase_bin(path: impl AsRef<Path>) -> Result<Arc<PhaseBinData>> {
    let path = path.as_ref();
    read(
        path,
        |models| &mut models.phase,
        |bytes| parse_phase_bin(utf8(path, bytes)?),
    )
}

/// Read a shared Green's-function table from either gg.bin or gg.dat.
pub fn read_gg(path: impl AsRef<Path>) -> Result<Arc<GgDatData>> {
    read(path.as_ref(), |models| &mut models.gg, parse_gg_dat_bytes)
}

/// Prepare the common gg.bin and gg.dat payload for a newly solved matrix.
/// The compatibility writer historically reread and rewrote each file.
/// Preserve that second formatting pass in memory, including any exponent
/// changes after rounding. MKGTR then reuses the decoded matrix if the
/// normalized bytes match.
pub fn generated_gg_bytes(data: &GgDatData) -> Result<Vec<u8>> {
    let bytes = crate::gg_dat_bytes(data)?;
    let rounded = decode_shared(bytes.into(), |models| &mut models.gg, parse_gg_dat_bytes)?;
    crate::gg_dat_bytes(&rounded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handoffs_follow_contents_and_calculation_scope() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("gg.bin");
        let data = GgDatData {
            sections: vec![crate::GgDatSection {
                section_number: 1,
                values: ndarray::array![[num_complex::Complex64::new(1.2345678901234, -3.5)]],
                raw_prefix_lines: None,
            }],
        };
        let bytes = crate::gg_dat_bytes(&data)?;
        fs::write(&path, &bytes)?;
        with_handoffs(|| -> anyhow::Result<()> {
            let generated = generated_gg_bytes(&data)?;
            assert_eq!(
                generated,
                crate::gg_dat_bytes(&parse_gg_dat_bytes(&bytes)?)?
            );
            let first = read_gg(&path)?;
            assert_eq!(*first, parse_gg_dat_bytes(&bytes)?);
            assert_ne!(first.sections[0].values, data.sections[0].values);
            assert!(Arc::ptr_eq(&first, &read_gg(&path)?));
            let nested = with_handoffs(|| read_gg(&path))?;
            assert!(!Arc::ptr_eq(&first, &nested));
            assert!(Arc::ptr_eq(&first, &read_gg(&path)?));

            let mut changed = data;
            changed.sections[0].values[(0, 0)].re = 2.0;
            let replacement = crate::gg_dat_bytes(&changed)?;
            assert_eq!(bytes.len(), replacement.len());
            fs::write(&path, &replacement)?;
            let next = read_gg(&path)?;
            assert_eq!(next.sections[0].values, changed.sections[0].values);
            fs::write(&path, b"invalid")?;
            assert!(read_gg(&path).is_err());
            fs::remove_file(&path)?;
            assert!(read_gg(&path).is_err());
            Ok(())
        })
    }
}
