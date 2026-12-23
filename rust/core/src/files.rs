//! Where files are: on disk, or in memory (in a browser, that has no disk).

use crate::{Error, Result};
use netcdf_reader::NcFile;
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// What the model needs to do with files. The rest of the code doesn't know where they are.
pub trait Files: Send + Sync {
    fn exists(&self, name: &str) -> bool;
    fn open(&self, name: &str) -> Result<NcFile>;
    /// Start a new file, replacing an existing one.
    fn create(&self, name: &str) -> Result<()>;
    fn append(&self, name: &str, bytes: &[u8]) -> Result<()>;
}

pub struct Disk;

impl Files for Disk {
    fn exists(&self, name: &str) -> bool {
        Path::new(name).exists()
    }

    fn open(&self, name: &str) -> Result<NcFile> {
        NcFile::open(name).map_err(|e| Error(format!("Can't open {name}: {e}")))
    }

    fn create(&self, name: &str) -> Result<()> {
        let folder = Path::new(name).parent().unwrap_or(Path::new("."));
        std::fs::create_dir_all(folder)
            .and_then(|_| std::fs::File::create(name))
            .map_err(|e| Error(format!("Can't create {name}: {e}")))?;
        Ok(())
    }

    fn append(&self, name: &str, bytes: &[u8]) -> Result<()> {
        std::fs::OpenOptions::new()
            .append(true)
            .open(name)
            .and_then(|mut file| file.write_all(bytes))
            .map_err(|e| Error(format!("Can't write to {name}: {e}")))
    }
}

/// Files in memory. Folders are ignored: only the last part of a name counts.
#[derive(Default)]
pub struct Memory {
    files: Mutex<HashMap<String, Arc<Vec<u8>>>>,
}

impl Memory {
    pub fn add(&self, name: &str, bytes: Vec<u8>) {
        self.files.lock().unwrap().insert(base_name(name), Arc::new(bytes));
    }

    pub fn get(&self, name: &str) -> Option<Arc<Vec<u8>>> {
        self.files.lock().unwrap().get(&base_name(name)).cloned()
    }

    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<_> = self.files.lock().unwrap().keys().cloned().collect();
        names.sort();
        names
    }
}

fn base_name(name: &str) -> String {
    name.rsplit(['/', '\\']).next().unwrap_or(name).to_string()
}

impl Files for Memory {
    fn exists(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    fn open(&self, name: &str) -> Result<NcFile> {
        let Some(bytes) = self.get(name) else {
            return Err(Error(format!("Can't open {}: add this file first", base_name(name))));
        };
        // Reads parts of the file when needed, without copying all of it
        let length = bytes.len() as u64;
        let read = move |start: u64, length: usize| {
            Ok(bytes[start as usize..start as usize + length].to_vec())
        };
        let storage = hdf5_reader::storage::RangeRequestStorage::new(length, read);
        NcFile::from_storage(Arc::new(storage))
            .map_err(|e| Error(format!("Can't open {}: {e}", base_name(name))))
    }

    fn create(&self, name: &str) -> Result<()> {
        self.add(name, Vec::new());
        Ok(())
    }

    fn append(&self, name: &str, bytes: &[u8]) -> Result<()> {
        match self.files.lock().unwrap().get_mut(&base_name(name)) {
            Some(file) => Arc::make_mut(file).extend_from_slice(bytes),
            None => return Err(Error(format!("Can't write to {name}: it doesn't exist"))),
        }
        Ok(())
    }
}
