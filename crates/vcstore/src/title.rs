// Parts taken from VIctory (GPL-3.0), apps/victory/src/run.rs at 3126bff1, adapted for VCStore:
// `title_executable`, `title_dll`, `absent_title_dlls`, `LateDlls` and `LoaderLock`, and the
// order of `load` (VIctory's `run`), without the title-specific patches (asset policy).
//! The title: found, prepared, mapped with the DLLs it ships, and its imports bound to the
//! HLE, the host and those DLLs (`vcs-loader`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use vcs_hle::{HleResolver, HostPolicy};
use vcs_loader::{BindReport, LoadedImage, UnimplementedPolicy, WithTitleDlls};

use crate::cli::{Run, Unimplemented};

/// The executable given, or the one executable in the folder given (one whose name
/// begins with "game" when there are several and only one does).
pub fn title_executable(given: &Path) -> Result<PathBuf> {
    if !given.is_dir() {
        anyhow::ensure!(
            given.exists(),
            "{} does not exist: give the title's executable, or the folder it is in",
            given.display()
        );
        return Ok(given.to_path_buf());
    }
    let mut exes: Vec<PathBuf> = std::fs::read_dir(given)
        .with_context(|| format!("listing {}", given.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("exe")))
        .collect();
    exes.sort();
    let game = |p: &PathBuf| {
        p.file_name()
            .is_some_and(|n| n.to_string_lossy().to_ascii_lowercase().starts_with("game"))
    };
    if exes.len() > 1 && exes.iter().filter(|p| game(p)).count() == 1 {
        exes.retain(game);
    }
    match exes.as_slice() {
        [one] => Ok(one.clone()),
        [] => anyhow::bail!(
            "{} is a folder with no executable in it: give the title's executable, or the folder it is in",
            given.display()
        ),
        _ => anyhow::bail!(
            "{} is a folder with {} executables in it: give the title's own",
            given.display(),
            exes.len()
        ),
    }
}

/// DLLs the host or our runtime provide are never taken from the title.
fn title_dll(host: &HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !vcs_hle::registry().iter().any(|m| m.serves(dll))
}

/// The DLLs among `imported` (the main image's static imports) that must come from the
/// title's folder (`wanted`) but were not mapped from it: none of their imports can be
/// bound. Each named once, case ignored.
fn absent_title_dlls(imported: &[&str], mapped: &[&str], wanted: &dyn Fn(&str) -> bool) -> Vec<String> {
    let mut absent: Vec<String> = Vec::new();
    for &dll in imported {
        let known = |list: &[&str]| list.iter().any(|m| m.eq_ignore_ascii_case(dll));
        if wanted(dll) && !known(mapped) && !absent.iter().any(|a| a.eq_ignore_ascii_case(dll)) {
            absent.push(dll.to_owned());
        }
    }
    absent
}

fn show(name: &str, report: &BindReport) {
    tracing::info!(
        "bound {name}: {} hle, {} host, {} title, {} missing",
        report.hle,
        report.host,
        report.title,
        report.missing.len()
    );
    for m in &report.missing {
        tracing::info!("  missing {}!{}", m.dll, m.symbol);
    }
}

/// The title, mapped and bound, not started.
pub struct Loaded {
    pub image: Arc<LoadedImage>,
    pub dlls: Vec<(String, LoadedImage)>,
    pub exe: PathBuf,
}

/// Prepares, maps and binds the title (`images`: where the prepared copies go).
pub fn load(run: &Run, images: &Path) -> Result<Loaded> {
    let exe = title_executable(&run.exe)?;
    let original = std::fs::read(&exe).with_context(|| format!("reading {}", exe.display()))?;
    let prepared = vcs_loader::prepare(&original).with_context(|| format!("preparing {}", exe.display()))?;
    tracing::info!("build {}", prepared.original_hash.to_hex());
    let image = vcs_loader::load(&prepared, images)?;
    drop(prepared);
    drop(original);
    vcs_hle::runtime::set_main_image(image.base());
    vcs_hle::runtime::set_image_path(image.base(), &exe);
    tracing::info!("mapped at {:#x} (preferred {:#x})", image.base(), image.info().image_base);

    let resolver = HleResolver::new(if run.strict { HostPolicy::none() } else { HostPolicy::default() });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let title_dir = exe.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let dlls = vcs_loader::load_title_dlls(image.info(), title_dir, images, &wanted)?;
    for (name, dll) in &dlls {
        tracing::info!("title dll {name} at {:#x}", dll.base());
        vcs_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }
    let imported: Vec<&str> = image.info().imports.iter().map(|m| m.dll.as_str()).collect();
    let mapped: Vec<&str> = dlls.iter().map(|(name, _)| name.as_str()).collect();
    let absent = absent_title_dlls(&imported, &mapped, &wanted);
    if !absent.is_empty() {
        let message = format!(
            "{} not in {}, and neither the host nor VCStore provides them: copy every file of the package next to the executable",
            absent.join(", "),
            title_dir.display(),
        );
        tracing::warn!("missing dlls: {message}");
        if run.unimplemented == Unimplemented::Trap {
            anyhow::bail!("the title's own DLLs are missing: {message} (`--unimplemented zero` runs it anyway)");
        }
    }
    let policy = policy(run.unimplemented);
    let with_dlls = WithTitleDlls { inner: &resolver, dlls: &dlls };
    let with_dlls = vcs_hle::modules::bink::SkipMovies { inner: &with_dlls };
    for (name, dll) in &dlls {
        show(name, &dll.bind_imports(&with_dlls, policy)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy().into_owned();
    show(&exe_name, &image.bind_imports(&with_dlls, policy)?);

    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images.to_owned(),
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    vcs_hle::runtime::set_title_dll_loader(Box::new(move |file| late.load(file).map_err(|e| format!("{e:#}"))));
    Ok(Loaded { image: Arc::new(image), dlls, exe })
}

const fn policy(u: Unimplemented) -> UnimplementedPolicy {
    match u {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    }
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports.
struct LateDlls {
    host: HostPolicy,
    title_dir: PathBuf,
    cache_dir: PathBuf,
    policy: UnimplementedPolicy,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, LoadedImage)>>,
    lock: LoaderLock,
}

impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title image called
    /// `file`, mapping it and the title DLLs it needs first, binding them and running their
    /// `DllMain` on the calling thread, as the Windows loader would; `None` if `file` is no
    /// title image.
    fn load(&self, file: &str) -> Result<Option<usize>> {
        use vcs_hle::runtime::{forget_image, image_named, publish_images, stage_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that loads another
        // DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = vcs_loader::load_title_dll(file, &self.title_dir, &self.cache_dir, &wanted)?;
                let hle = HleResolver::new(self.host.clone());
                let old = WithTitleDlls { inner: &hle, dlls: &mapped };
                let resolver = WithTitleDlls { inner: &old, dlls: &new };
                let resolver = vcs_hle::modules::bink::SkipMovies { inner: &resolver };
                let bound = (|| -> Result<()> {
                    for (name, dll) in &new {
                        tracing::info!("title dll {name} at {:#x} (loaded by the title)", dll.base());
                        show(name, &dll.bind_imports(&resolver, self.policy)?);
                    }
                    Ok(())
                })();
                if let Err(error) = bound {
                    for (_, dll) in new.into_iter().rev() {
                        // SAFETY: never attached or published, so no title code holds it.
                        unsafe { dll.unload() };
                    }
                    return Err(error);
                }
                for (name, dll) in &new {
                    stage_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible to this thread before their `DllMain`s run (which may load more),
                // and hidden from other threads until every `DllMain` in this batch
                // succeeds.
                mapped.extend(new.iter().cloned());
                new
            };
            if new.is_empty() {
                return Ok(None);
            }
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                unsafe { dll.attach() }
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            let Some((i, error)) = failed else {
                publish_images(&bases);
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this load attached
            // (the failed one too) and unmap all of it.
            self.mapped
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new.into_iter().rev() {
                forget_image(dll.base());
                // SAFETY: detached, and never published to any other thread.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by the thread that
/// holds it.
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let result = f();
        let mut owner = lock();
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.free.notify_one();
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_dlls_missing_from_the_folder_are_named_once() {
        let wanted = |dll: &str| !dll.eq_ignore_ascii_case("kernel32.dll");
        let absent = absent_title_dlls(
            &["kernel32.dll", "Title.dll", "title.DLL", "Other.dll"],
            &["other.dll"],
            &wanted,
        );
        assert_eq!(absent, ["Title.dll"]);
    }

    #[test]
    fn a_folder_with_one_executable_names_it() {
        let dir = tempfile::tempdir().unwrap();
        assert!(title_executable(dir.path()).is_err(), "none");
        std::fs::write(dir.path().join("a.exe"), b"").unwrap();
        assert_eq!(title_executable(dir.path()).unwrap(), dir.path().join("a.exe"));
        std::fs::write(dir.path().join("GameTitle.exe"), b"").unwrap();
        assert_eq!(title_executable(dir.path()).unwrap(), dir.path().join("GameTitle.exe"));
        std::fs::write(dir.path().join("b.exe"), b"").unwrap();
        assert_eq!(title_executable(dir.path()).unwrap(), dir.path().join("GameTitle.exe"));
        assert!(title_executable(&dir.path().join("missing.exe")).is_err());
    }

    #[test]
    fn the_loader_lock_is_reentrant_and_exclusive() {
        let lock = Arc::new(LoaderLock::default());
        assert_eq!(lock.hold(|| lock.hold(|| 7)), 7);
        let l = Arc::clone(&lock);
        let t = std::thread::spawn(move || l.hold(|| 1));
        assert_eq!(t.join().unwrap(), 1);
    }
}
