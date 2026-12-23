//! The small test cases of WAM2layers, compared with the results of version 3 (in Python).

use std::sync::Arc;
use wam2layers_core::calendar::Calendar;
use wam2layers_core::files::{Disk, Files, Memory};
use wam2layers_core::grid::Selection;
use wam2layers_core::netcdf::Reader;
use wam2layers_core::{config::Config, experiment::Experiment, preprocess::preprocess, Real};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/test_data");

/// Reads from disk, writes to memory.
#[derive(Default)]
struct ReadOnlyDisk(Memory);

impl Files for ReadOnlyDisk {
    fn exists(&self, name: &str) -> bool {
        self.0.exists(name) || Disk.exists(name)
    }
    fn open(&self, name: &str) -> wam2layers_core::Result<netcdf_reader::NcFile> {
        if self.0.exists(name) {
            self.0.open(name)
        } else {
            Disk.open(name)
        }
    }
    fn create(&self, name: &str) -> wam2layers_core::Result<()> {
        self.0.create(name)
    }
    fn append(&self, name: &str, bytes: &[u8]) -> wam2layers_core::Result<()> {
        self.0.append(name, bytes)
    }
}

fn config(name: &str, changes: &[(&str, &str)]) -> Config {
    let mut text = std::fs::read_to_string(format!("{DATA}/{name}")).unwrap();
    text = text.replace("tests/test_data", DATA);
    for (old, new) in changes {
        assert!(text.contains(old), "{old} is not in the config");
        text = text.replace(old, new);
    }
    Config::from_yaml(&text).unwrap()
}

const LIKE_V3: (&str, &str) = ("restart: False", "restart: False\nlike_v3: true");

/// All values of a variable in a file.
fn read(files: &dyn Files, name: &str, variable: &str) -> Vec<Vec<Real>> {
    let calendar = Calendar::Standard;
    let file = Reader::open(files, name, calendar).unwrap();
    let (latitude, longitude) = file.coordinates().unwrap();
    let selection = Selection::new(&latitude, &longitude, None).unwrap();
    let read = |&time| file.field(variable, Some(time), None, &selection).unwrap();
    file.times().iter().map(read).collect()
}

/// The largest difference, relative to the largest value.
fn difference(files: &dyn Files, reference: &str, name: &str, variable: &str) -> f64 {
    // Not from `files`: these ignore folders, so they would give our own output with this name
    let expected = read(&Disk, &format!("{DATA}/verify_output/{reference}"), variable).concat();
    let found = read(files, name, variable).concat();
    assert_eq!(expected.len(), found.len());
    let largest = expected.iter().fold(0.0, |a: Real, b| a.max(b.abs()));
    let error = expected.iter().zip(&found).fold(0.0, |a: Real, (b, c)| a.max((b - c).abs()));
    if largest > 0.0 {
        (error / largest) as f64
    } else {
        error as f64
    }
}

#[test]
fn preprocess_model_levels() {
    let config = config("config_rhine.yaml", &[]);
    let files = ReadOnlyDisk::default();
    preprocess(&config, &files, |_| {}).unwrap();
    let name = "2022-08-31_fluxes_storages.nc";
    for (variable, _, _) in wam2layers_core::preprocess::VARIABLES {
        let difference = difference(&files, &format!("preprocessed_data/{name}"), name, variable);
        assert!(difference < 1e-6, "{variable}: {difference:e}");
    }
}

#[test]
fn preprocess_pressure_levels() {
    let config = config("config_rhine_pl.yaml", &[LIKE_V3]);
    let files = ReadOnlyDisk::default();
    preprocess(&config, &files, |_| {}).unwrap();
    let name = "2020-01-01_fluxes_storages.nc";
    for (variable, _, _) in wam2layers_core::preprocess::VARIABLES {
        // In 12 of 40344 cells, the surface or layer boundary is less than 1 Pa from a level.
        // Because version 3 cuts off the decimals, it then has two points at the same pressure,
        // in an arbitrary order. So compare totals per time here, and most cells.
        let reference = format!("{DATA}/verify_output/preprocessed_data/{name}");
        let expected = read(&Disk, &reference, variable).concat();
        let found = read(&files, name, variable).concat();
        let largest = expected.iter().fold(0.0, |a: Real, b| a.max(b.abs()));
        let differs = |(a, b): &(&Real, &Real)| (*a - *b).abs() > 1e-4 * largest;
        let count = expected.iter().zip(&found).filter(differs).count();
        assert!(count <= 12, "{variable}: {count} cells differ");
        let worst = difference(&files, &format!("preprocessed_data/{name}"), name, variable);
        assert!(worst < 1e-2, "{variable}: {worst:e}");
    }
}

fn track(config: Config) -> Arc<ReadOnlyDisk> {
    let files = Arc::new(ReadOnlyDisk::default());
    track_with(config, files.clone());
    files
}

fn track_with(config: Config, files: Arc<ReadOnlyDisk>) {
    Experiment::new(config, files).unwrap().run(|_, _| {}).unwrap();
}

/// The tolerance is for the area of the grid cells, that version 3 calculates in single
/// precision. With the same area the difference is less than 1e-6: see python/tests.
const TOLERANCE: f64 = 6e-5;

#[test]
fn track_backward() {
    // Don't start from the preprocessed reference data: these were made with another version of
    // xarray, that rounds dry cells differently. Then Python also gives 0.9% other losses.
    let config = config("config_rhine.yaml", &[LIKE_V3]);
    let files = Arc::new(ReadOnlyDisk::default());
    preprocess(&config, &*files, |_| {}).unwrap();
    track_with(config, files.clone());
    let name = "backtrack_2022-08-31T18-00.nc";
    for variable in
        ["e_track", "s_track_upper_restart", "s_track_lower_restart", "tagged_precip", "losses"]
    {
        let difference = difference(&*files, name, name, variable);
        assert!(difference < TOLERANCE, "{variable}: {difference:e}");
    }
}

#[test]
fn track_forward() {
    let files = track(config("config_west_africa.yaml", &[LIKE_V3]));
    let name = "forwardtrack_1979-07-01T23-00.nc";
    for variable in [
        "p_track_upper",
        "p_track_lower",
        "s_track_upper_restart",
        "s_track_lower_restart",
        "losses",
    ] {
        let difference = difference(&*files, name, name, variable);
        assert!(difference < TOLERANCE, "{variable}: {difference:e}");
    }
}

/// Stop halfway, continue from the output, and get exactly the same.
#[test]
fn a_restart_changes_nothing() {
    let name = "config_west_africa.yaml";
    let last = "forwardtrack_1979-07-01T23-00.nc";
    let one_go = track(config(name, &[]));

    let files = Arc::new(ReadOnlyDisk::default());
    let first_half =
        ("tracking_end_date: \"1979-07-01T23:00\"", "tracking_end_date: \"1979-07-01T12:00\"");
    let second_half =
        ("tracking_start_date: \"1979-07-01T00:00\"", "tracking_start_date: \"1979-07-01T12:00\"");
    track_with(config(name, &[first_half]), files.clone());
    assert!(!files.exists(last));
    track_with(config(name, &[second_half, ("restart: False", "restart: True")]), files.clone());
    for variable in ["p_track_lower", "p_track_upper", "s_track_upper_restart", "losses"] {
        let expected = read(&*one_go, last, variable);
        assert_eq!(expected, read(&*files, last, variable), "{variable}");
        assert!(expected[0].iter().any(|&x| x > 0.0));
    }
}

#[test]
fn a_part_of_the_domain() {
    let part = ("tracking_end_date", "tracking_domain: [-3, 4, 3, 10]\ntracking_end_date");
    let files = track(config("config_west_africa.yaml", &[part]));
    let file = Reader::open(&*files, "forwardtrack_1979-07-01T06-00.nc", Calendar::Standard);
    let (latitude, longitude) = file.unwrap().coordinates().unwrap();
    assert_eq!((latitude[0], longitude[0]), (10.0, -3.0));
    assert_eq!((latitude[latitude.len() - 1], longitude[longitude.len() - 1]), (4.0, 3.0));
}
