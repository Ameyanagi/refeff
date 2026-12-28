//! FEFF workspace operations. Ordinary paths use the host filesystem. An
//! in-memory calculation has its own path namespace, including on its Rayon
//! workers. Immutable payloads can be shared by codecs and scratch copies.

use std::{
    borrow::Cow,
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    fs,
    io::{self, ErrorKind, Write},
    path::{Component, Path, PathBuf},
    sync::{
        Arc, RwLock,
        atomic::{AtomicUsize, Ordering},
    },
};

#[derive(Default)]
struct Files {
    dirs: BTreeSet<PathBuf>,
    files: BTreeMap<PathBuf, Arc<[u8]>>,
}

#[derive(Clone)]
pub struct Workspace {
    root: Arc<Path>,
    files: Arc<RwLock<Files>>,
}

thread_local! {
    static ACTIVE: RefCell<Option<Workspace>> = const { RefCell::new(None) };
}

impl Workspace {
    /// Enter a new, empty calculation. Restore the caller's workspace even
    /// when a progress callback or a numerical kernel unwinds.
    pub fn run<T>(calculate: impl FnOnce(&Self) -> T) -> T {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let root = PathBuf::from(format!(
            ".refeff-memory-{}",
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        let mut files = Files::default();
        files.dirs.insert(root.clone());
        let workspace = Self {
            root: root.into(),
            files: Arc::new(RwLock::new(files)),
        };
        struct Restore(Option<Workspace>);
        impl Drop for Restore {
            fn drop(&mut self) {
                ACTIVE.set(self.0.take());
            }
        }
        let _restore = Restore(ACTIVE.replace(Some(workspace.clone())));
        calculate(&workspace)
    }

    pub fn path(&self) -> &Path {
        &self.root
    }

    /// The owned calculation pool inherits only this run's workspace.
    pub fn current() -> Option<Self> {
        ACTIVE.with_borrow(Clone::clone)
    }

    #[doc(hidden)]
    pub fn install_on_worker(workspace: Option<Self>) {
        ACTIVE.set(workspace);
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, Files> {
        self.files
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Files> {
        self.files
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Snapshot the relative names and immutable buffers without copying
    /// any payloads. The caller chooses which files to return or publish.
    pub fn snapshot(&self) -> BTreeMap<PathBuf, Arc<[u8]>> {
        self.read()
            .files
            .iter()
            .filter_map(|(name, data)| {
                let path = name.strip_prefix(&*self.root).ok()?;
                Some((path.to_owned(), data.clone()))
            })
            .collect()
    }
}

// Path components normalize "." and repeated separators. Resolve parents
// for nested INCLUDE files without allowing a relative path to escape.
fn memory(path: &Path) -> io::Result<Option<(Workspace, Cow<'_, Path>)>> {
    let Some(workspace) = ACTIVE.with_borrow(|slot| {
        slot.as_ref()
            .filter(|ws| path.starts_with(&*ws.root))
            .cloned()
    }) else {
        return Ok(None);
    };
    if !path.components().any(|c| c == Component::ParentDir) {
        return Ok(Some((workspace, Cow::Borrowed(path))));
    }
    let mut resolved = PathBuf::new();
    for part in path.components() {
        if part == Component::ParentDir {
            if resolved == *workspace.root {
                return Err(ErrorKind::PermissionDenied.into());
            }
            resolved.pop();
        } else {
            resolved.push(part.as_os_str());
        }
    }
    Ok(Some((workspace, Cow::Owned(resolved))))
}

pub fn canonicalize(path: &Path) -> io::Result<PathBuf> {
    match memory(path)? {
        Some((_, path)) => Ok(path.into_owned()),
        None => path.canonicalize(),
    }
}

/// Workspace-aware counterparts to host-only Path probes.
pub trait WorkspacePath {
    fn is_artifact(&self) -> bool;
    fn is_workspace_dir(&self) -> bool;
}

impl WorkspacePath for Path {
    fn is_artifact(&self) -> bool {
        match memory(self) {
            Ok(Some((ws, path))) => ws.read().files.contains_key(path.as_ref()),
            Ok(None) => self.is_file(),
            Err(_) => false,
        }
    }

    fn is_workspace_dir(&self) -> bool {
        match memory(self) {
            Ok(Some((ws, path))) => ws.read().dirs.contains(path.as_ref()),
            Ok(None) => self.is_dir(),
            Err(_) => false,
        }
    }
}

pub fn read_shared(path: impl AsRef<Path>) -> io::Result<Arc<[u8]>> {
    let path = path.as_ref();
    if let Some((ws, path)) = memory(path)? {
        return ws
            .read()
            .files
            .get(path.as_ref())
            .cloned()
            .ok_or_else(|| ErrorKind::NotFound.into());
    }
    fs::read(path).map(Arc::from)
}

pub fn read(path: impl AsRef<Path>) -> io::Result<Vec<u8>> {
    let path = path.as_ref();
    if let Some((ws, path)) = memory(path)? {
        return ws
            .read()
            .files
            .get(path.as_ref())
            .map(|data| data.to_vec())
            .ok_or_else(|| ErrorKind::NotFound.into());
    }
    fs::read(path)
}

pub fn read_to_string(path: impl AsRef<Path>) -> io::Result<String> {
    let path = path.as_ref();
    if let Some((ws, path)) = memory(path)? {
        let files = ws.read();
        let bytes = files.files.get(path.as_ref()).ok_or(ErrorKind::NotFound)?;
        return std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|err| io::Error::new(ErrorKind::InvalidData, err));
    }
    fs::read_to_string(path)
}

fn insert(ws: &Workspace, path: PathBuf, data: Arc<[u8]>) -> io::Result<()> {
    let mut files = ws.write();
    if files.dirs.contains(&path) {
        return Err(ErrorKind::IsADirectory.into());
    }
    if !path.parent().is_some_and(|dir| files.dirs.contains(dir)) {
        return Err(ErrorKind::NotFound.into());
    }
    files.files.insert(path, data);
    Ok(())
}

pub fn write(path: impl AsRef<Path>, data: impl AsRef<[u8]>) -> io::Result<()> {
    let path = path.as_ref();
    if let Some((ws, path)) = memory(path)? {
        return insert(&ws, path.into_owned(), data.as_ref().into());
    }
    fs::write(path, data)
}

pub fn append(path: &Path, data: &[u8]) -> io::Result<()> {
    if memory(path)?.is_some() {
        let mut bytes = read(path)?;
        bytes.extend_from_slice(data);
        return write(path, bytes);
    }
    fs::OpenOptions::new()
        .append(true)
        .open(path)?
        .write_all(data)
}

pub fn remove_file(path: impl AsRef<Path>) -> io::Result<()> {
    let path = path.as_ref();
    if let Some((ws, path)) = memory(path)? {
        return ws
            .write()
            .files
            .remove(path.as_ref())
            .map(|_| ())
            .ok_or_else(|| ErrorKind::NotFound.into());
    }
    fs::remove_file(path)
}

pub fn create_dir_all(path: impl AsRef<Path>) -> io::Result<()> {
    let path = path.as_ref();
    if let Some((ws, path)) = memory(path)? {
        let mut files = ws.write();
        let mut missing = Vec::new();
        for dir in path.ancestors() {
            if files.dirs.contains(dir) {
                break;
            }
            if files.files.contains_key(dir) {
                return Err(ErrorKind::NotADirectory.into());
            }
            missing.push(dir.to_owned());
        }
        files.dirs.extend(missing);
        return Ok(());
    }
    fs::create_dir_all(path)
}

pub fn copy(from: impl AsRef<Path>, to: impl AsRef<Path>) -> io::Result<u64> {
    let (from, to) = (from.as_ref(), to.as_ref());
    if let Some((ws, to)) = memory(to)? {
        let bytes = read_shared(from)?;
        let size = bytes.len() as u64;
        insert(&ws, to.into_owned(), bytes)?;
        return Ok(size);
    }
    if memory(from)?.is_some() {
        let bytes = read_shared(from)?;
        fs::write(to, &bytes)?;
        return Ok(bytes.len() as u64);
    }
    fs::copy(from, to)
}

pub fn rename(from: impl AsRef<Path>, to: impl AsRef<Path>) -> io::Result<()> {
    let (from, to) = (from.as_ref(), to.as_ref());
    if let Some((ws, to)) = memory(to)? {
        let Some((_, from)) = memory(from)? else {
            return Err(ErrorKind::InvalidInput.into());
        };
        if from != to {
            let value = read_shared(&from)?;
            insert(&ws, to.into_owned(), value)?;
            remove_file(from)?;
        }
        return Ok(());
    }
    if memory(from)?.is_some() {
        return Err(ErrorKind::InvalidInput.into());
    }
    fs::rename(from, to)
}

pub enum Entry {
    Disk(fs::DirEntry),
    Memory(PathBuf, bool),
}

impl Entry {
    pub fn path(&self) -> PathBuf {
        match self {
            Self::Disk(entry) => entry.path(),
            Self::Memory(path, _) => path.clone(),
        }
    }

    pub fn file_name(&self) -> OsString {
        match self {
            Self::Disk(entry) => entry.file_name(),
            Self::Memory(path, _) => path.file_name().unwrap_or_default().to_owned(),
        }
    }

    pub fn is_file(&self) -> io::Result<bool> {
        match self {
            Self::Disk(entry) => Ok(entry.file_type()?.is_file()),
            Self::Memory(_, file) => Ok(*file),
        }
    }

    pub fn is_dir(&self) -> io::Result<bool> {
        match self {
            Self::Disk(entry) => Ok(entry.file_type()?.is_dir()),
            Self::Memory(_, file) => Ok(!file),
        }
    }
}

pub fn read_dir(path: &Path) -> io::Result<Box<dyn Iterator<Item = io::Result<Entry>>>> {
    if let Some((ws, path)) = memory(path)? {
        let files = ws.read();
        if !files.dirs.contains(path.as_ref()) {
            return Err(ErrorKind::NotFound.into());
        }
        let entries = files
            .files
            .keys()
            .map(|name| (name, true))
            .chain(files.dirs.iter().map(|name| (name, false)))
            .filter(|(name, _)| name.parent() == Some(path.as_ref()))
            .map(|(name, file)| Ok(Entry::Memory(name.clone(), file)))
            .collect::<Vec<_>>();
        return Ok(Box::new(entries.into_iter()));
    }
    Ok(Box::new(
        fs::read_dir(path)?.map(|entry| entry.map(Entry::Disk)),
    ))
}

/// A private comparison directory inside an active RAM workspace.
pub struct Scratch {
    workspace: Workspace,
    path: PathBuf,
}
impl Scratch {
    pub fn new(parent: &Path) -> io::Result<Option<Self>> {
        let Some((workspace, parent)) = memory(parent)? else {
            return Ok(None);
        };
        let mut files = workspace.write();
        let mut index = 0usize;
        let path = loop {
            let path = parent.join(format!(".scratch-{index}"));
            if !files.files.contains_key(&path) && files.dirs.insert(path.clone()) {
                break path;
            }
            index += 1;
        };
        drop(files);
        Ok(Some(Self { workspace, path }))
    }
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let mut files = self.workspace.write();
        files.files.retain(|p, _| !p.starts_with(&self.path));
        files.dirs.retain(|p| !p.starts_with(&self.path));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_files_share_payloads_and_obey_workspace_boundaries() -> io::Result<()> {
        Workspace::run(|workspace| {
            let root = workspace.path();
            let dir = root.join("nested");
            let file = root.join("pot.bin");
            create_dir_all(&dir)?;
            write(&file, b"one")?;
            assert!(!root.exists());
            assert!(file.is_artifact());
            assert!(dir.is_workspace_dir());
            assert_eq!(read(dir.join("../pot.bin"))?, b"one");
            assert_eq!(
                read(dir.join("../../pot.bin")).unwrap_err().kind(),
                ErrorKind::PermissionDenied
            );
            assert_eq!(read_dir(root)?.count(), 2);
            let original = read_shared(&file)?;
            let mobile = dir.join("pot.bin");
            copy(&file, &mobile)?;
            assert!(Arc::ptr_eq(&original, &read_shared(&mobile)?));
            append(&file, b" more")?;
            assert_eq!(read_to_string(&file)?, "one more");
            rename(&mobile, &file)?;
            assert_eq!(read(&file)?, b"one");
            assert!(!mobile.is_artifact());
            remove_file(&file)?;
            assert!(read(&file).is_err());
            assert!(workspace.snapshot().is_empty());
            Ok(())
        })
    }

    #[test]
    fn comparison_scratch_and_nested_runs_are_isolated() -> io::Result<()> {
        Workspace::run(|ws| {
            let p = ws.path().join("xmu.dat");
            write(&p, "outer")?;
            Workspace::run(|inner| {
                write(inner.path().join("xmu.dat"), "inner")?;
                assert_eq!(inner.snapshot().len(), 1);
                Ok::<_, io::Error>(())
            })?;
            {
                let temp = Scratch::new(ws.path())?.unwrap();
                let q = temp.path().join("xmu.dat");
                copy(&p, &q)?;
                write(&q, "changed")?;
                assert_eq!(ws.snapshot().len(), 2);
            }
            assert_eq!(ws.snapshot().len(), 1);
            assert_eq!(read_to_string(p)?, "outer");
            Ok(())
        })
    }
}
