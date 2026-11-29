//! OS-backed exclusive namespace lock using `std::fs::File::try_lock`.

use std::fs::{File, OpenOptions, TryLockError};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use chrono::Utc;

use crate::error::{Result, RuntimeError};

/// Exclusive OS-level advisory file lock guarding a `ClaraPaths::state_dir` namespace.
///
/// Ensures at most one `ClaraRuntime` process owns a given state directory at a time.
/// The lock is automatically released by the OS when dropped or when the process exits.
#[derive(Debug)]
pub struct NamespaceLock {
    file: File,
    path: PathBuf,
}

impl NamespaceLock {
    /// Acquire the exclusive namespace lock at `state_dir/runtime.lock`.
    ///
    /// Returns [`RuntimeError::AlreadyOwned`] if another process or instance already holds
    /// the lock.
    #[allow(clippy::incompatible_msrv)]
    pub fn acquire(state_dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(state_dir)?;
        let path = state_dir.join("runtime.lock");
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)?;

        match file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                return Err(RuntimeError::AlreadyOwned(format!(
                    "lock held at {}",
                    path.display()
                )));
            }
            Err(TryLockError::Error(err)) => {
                return Err(RuntimeError::Io(err));
            }
        }

        // Write owner metadata while holding the exclusive lock.
        file.set_len(0)?;
        file.seek(SeekFrom::Start(0))?;
        writeln!(
            file,
            "pid={}\nacquired_at={}",
            std::process::id(),
            Utc::now().to_rfc3339()
        )?;
        file.flush()?;

        Ok(Self { file, path })
    }

    /// Path to the lock file on disk.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for NamespaceLock {
    #[allow(clippy::incompatible_msrv)]
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}
