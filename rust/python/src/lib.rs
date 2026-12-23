//! WAM2layers as a Python package.
//!
//! There are two ways to use it: run a config file, or keep control in Python and give the engine
//! numpy arrays. This file only translates between Python and Rust.

use numpy::{IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;
use wam2layers_core as core;
use wam2layers_core::layers::{self, LevelType, Levels, Surface};
use wam2layers_core::tracking::{Direction, Fluxes, Settings, LOWER, UPPER};
use wam2layers_core::{config::Config, experiment::Experiment, files::Disk, grid::Grid, Real};

type Field<'py> = PyReadonlyArray2<'py, Real>;
type LevelField<'py> = PyReadonlyArray3<'py, Real>;

fn error(error: core::Error) -> PyErr {
    PyValueError::new_err(error.0)
}

fn values(field: &Field) -> Vec<Real> {
    field.as_array().iter().copied().collect()
}

fn read_config(config_file: &str) -> PyResult<Config> {
    Config::from_yaml(&std::fs::read_to_string(config_file)?).map_err(error)
}

/// Preprocess ERA5 data as described in a config file. Returns the names of the new files.
#[pyfunction]
fn preprocess(py: Python, config_file: &str) -> PyResult<Vec<String>> {
    let config = read_config(config_file)?;
    let mut names = Vec::new();
    // Other Python threads can do something else while the engine runs
    py.allow_threads(|| {
        core::preprocess::preprocess(&config, &Disk, |name| names.push(name.to_string()))
    })
    .map_err(error)?;
    Ok(names)
}

/// Track moisture as described in a config file. Returns the names of the new files.
///
/// `area` replaces the area of the grid cells in each row [m2]; use it only to compare results.
#[pyfunction]
#[pyo3(signature = (config_file, verbose=true, area=None))]
fn track(
    py: Python,
    config_file: &str,
    verbose: bool,
    area: Option<Vec<f64>>,
) -> PyResult<Vec<String>> {
    let mut experiment =
        Experiment::new(read_config(config_file)?, Arc::new(Disk)).map_err(error)?;
    if let Some(area) = area {
        replace_area(&mut experiment.tracker.grid, area)?;
    }
    let mut names = Vec::new();
    loop {
        let progress = py.allow_threads(|| experiment.advance()).map_err(error)?;
        py.check_signals()?; // stop at Ctrl+C
        if let Some((name, summary)) = progress.output {
            if verbose {
                py.import("builtins")?.call_method1("print", (summary,))?;
            }
            names.push(name);
        }
        if progress.finished {
            return Ok(names);
        }
    }
}

fn replace_area(grid: &mut Grid, area: Vec<f64>) -> PyResult<()> {
    if area.len() != grid.rows() {
        return Err(PyValueError::new_err("area needs one value for each latitude"));
    }
    grid.area = area;
    Ok(())
}

/// Follows tracked moisture on a grid, one time step at a time.
///
/// Fields are numpy arrays (float32) with shape (latitude, longitude), north first.
#[pyclass]
struct Tracker {
    tracker: core::tracking::Tracker,
}

#[pymethods]
impl Tracker {
    #[new]
    #[pyo3(signature = (latitude, longitude, *, direction, timestep, kvf=3.0, periodic=false, like_v3=false, area=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        latitude: Vec<f64>,
        longitude: Vec<f64>,
        direction: &str,
        timestep: f64,
        kvf: f64,
        periodic: bool,
        like_v3: bool,
        area: Option<Vec<f64>>,
    ) -> PyResult<Tracker> {
        let direction = match direction {
            "forward" => Direction::Forward,
            "backward" => Direction::Backward,
            _ => return Err(PyValueError::new_err("direction should be forward or backward")),
        };
        let mut grid = Grid::new(latitude, longitude).map_err(error)?;
        if let Some(area) = area {
            replace_area(&mut grid, area)?;
        }
        let (timestep, kvf) = (timestep as Real, kvf as Real);
        let settings = Settings { direction, timestep, kvf, periodic, like_v3 };
        Ok(Tracker { tracker: core::tracking::Tracker::new(grid, settings) })
    }

    /// Take one time step.
    ///
    /// The states `s0` and `s1` are at the start and end of the step and the fluxes are halfway,
    /// also when tracking backward: `s0` is always the earliest. Pairs are (upper, lower).
    #[pyo3(signature = (s0, s1, fx, fy, evap, precip, mask=None))]
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        py: Python,
        s0: (Field, Field),
        s1: (Field, Field),
        fx: (Field, Field),
        fy: (Field, Field),
        evap: Field,
        precip: Field,
        mask: Option<Field>,
    ) -> PyResult<()> {
        self.check_shape(&[&s0.0, &s0.1, &s1.0, &s1.1, &fx.0, &fx.1, &fy.0, &fy.1])?;
        self.check_shape(&[&evap, &precip])?;
        self.check_shape(mask.as_slice().iter().collect::<Vec<_>>().as_slice())?;
        let pair = |fields: &(Field, Field)| [values(&fields.0), values(&fields.1)];
        let (s0, s1, mask) = (pair(&s0), pair(&s1), mask.map(|mask| values(&mask)));
        let fluxes = Fluxes {
            eastward: pair(&fx),
            northward: pair(&fy),
            evaporation: values(&evap),
            precipitation: values(&precip),
        };
        py.allow_threads(|| self.tracker.step(&s0, &s1, &fluxes, mask.as_deref())).map_err(error)
    }

    /// Continue with tracked moisture (upper, lower) from an earlier run.
    fn set_storage(&mut self, upper: Field, lower: Field) -> PyResult<()> {
        self.check_shape(&[&upper, &lower])?;
        self.tracker.set_storage(&[values(&upper), values(&lower)]).map_err(error)
    }

    /// The tracked moisture now, and everything that was added up since the last `reset`.
    fn results<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let results = self.tracker.results();
        let output = PyDict::new(py);
        let add = |name: &str, field: Vec<Real>| {
            let field: Bound<PyArray1<Real>> = field.into_pyarray(py);
            output.set_item(name, field.reshape(self.shape())?)
        };
        let [storage_upper, storage_lower] = results.storage;
        let [tracked_upper, tracked_lower] = results.tracked;
        add("s_track_upper", storage_upper)?;
        add("s_track_lower", storage_lower)?;
        add("tracked_upper", tracked_upper)?;
        add("tracked_lower", tracked_lower)?;
        add("tagged", results.tagged)?;
        add("losses", results.losses)?;
        add("gains", results.gains)?;
        Ok(output)
    }

    /// Set everything that is added up to zero. The tracked moisture stays.
    fn reset(&mut self) {
        self.tracker.reset()
    }
}

impl Tracker {
    fn shape(&self) -> [usize; 2] {
        [self.tracker.grid.rows(), self.tracker.grid.columns()]
    }

    fn check_shape(&self, fields: &[&Field]) -> PyResult<()> {
        for field in fields {
            if field.as_array().shape() != self.shape() {
                let (found, expected) = (field.as_array().shape().to_vec(), self.shape());
                let message = format!("found shape {found:?}, but the grid has {expected:?}");
                return Err(PyValueError::new_err(message));
            }
        }
        Ok(())
    }
}

/// Integrate humidity and wind on ERA5 model levels to two layers.
///
/// `q`, `u` and `v` have shape (level, latitude, longitude), and `levels` are the numbers of the
/// levels (1 to 137, the highest first). Returns a dictionary with the state and the fluxes.
#[pyfunction]
#[pyo3(signature = (q, u, v, surface_pressure, levels, total_water=None, boundary=111))]
#[allow(clippy::too_many_arguments)]
fn two_layers<'py>(
    py: Python<'py>,
    q: LevelField,
    u: LevelField,
    v: LevelField,
    surface_pressure: Field,
    levels: Vec<usize>,
    total_water: Option<Field>,
    boundary: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let shape = [surface_pressure.as_array().nrows(), surface_pressure.as_array().ncols()];
    let expected = [levels.len(), shape[0], shape[1]];
    for field in [&q, &u, &v] {
        if field.as_array().shape() != expected {
            let message = format!("q, u and v should have shape {expected:?}");
            return Err(PyValueError::new_err(message));
        }
    }
    let all = |field: &LevelField| field.as_array().iter().copied().collect();
    let data = Levels { q: all(&q), u: all(&u), v: all(&v) };
    let surface = Surface {
        pressure: values(&surface_pressure),
        total_water: total_water.map(|field| values(&field)),
        ..Default::default()
    };
    let (a, b) = layers::era5_interfaces(Some(&levels)).map_err(error)?;
    let upper_levels = levels.iter().filter(|&&level| level <= boundary).count();
    let kind = LevelType::Model { a, b, upper_levels };
    let result = py.allow_threads(|| layers::two_layers(&data, &surface, &kind));
    let (state, fluxes) = result.map_err(error)?;

    let output = PyDict::new(py);
    for (name, mut layers) in [("s", state), ("fx", fluxes.eastward), ("fy", fluxes.northward)] {
        for (layer, side) in [(UPPER, "upper"), (LOWER, "lower")] {
            let field = std::mem::take(&mut layers[layer]).into_pyarray(py).reshape(shape)?;
            output.set_item(format!("{name}_{side}"), field)?;
        }
    }
    Ok(output)
}

#[pymodule]
fn wam2layers_rs(module: &Bound<PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(preprocess, module)?)?;
    module.add_function(wrap_pyfunction!(track, module)?)?;
    module.add_function(wrap_pyfunction!(two_layers, module)?)?;
    module.add_class::<Tracker>()
}
