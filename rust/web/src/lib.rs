//! WAM2layers in a web page. The page adds files, and gets files back; nothing leaves the browser.
//!
//! This file only translates between JavaScript and Rust.

use std::sync::Arc;
use wam2layers_core::experiment::Experiment;
use wam2layers_core::files::Memory;
use wam2layers_core::tracking::Direction;
use wam2layers_core::{config::Config, preprocess, Error, Real};
use wasm_bindgen::prelude::*;

fn error(error: Error) -> JsError {
    JsError::new(&error.0)
}

#[wasm_bindgen]
#[derive(Default)]
pub struct Model {
    files: Arc<Memory>,
    experiment: Option<Experiment>,
}

/// What happened in a time step.
#[wasm_bindgen(getter_with_clone)]
pub struct Step {
    pub finished: bool,
    pub time: String,
    pub file: Option<String>,
    pub summary: Option<String>,
}

#[wasm_bindgen]
impl Model {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Model {
        Model::default()
    }

    /// Add an input file. Only the name counts, not the folder.
    pub fn add_file(&self, name: &str, bytes: Vec<u8>) {
        self.files.add(name, bytes);
    }

    /// Names of all files, including the output.
    pub fn files(&self) -> Vec<String> {
        self.files.names()
    }

    pub fn file(&self, name: &str) -> Option<Vec<u8>> {
        self.files.get(name).map(|bytes| bytes.to_vec())
    }

    pub fn preprocess(&self, config: &str) -> Result<Vec<String>, JsError> {
        let config = Config::from_yaml(config).map_err(error)?;
        let mut names = Vec::new();
        preprocess::preprocess(&config, &*self.files, |name| names.push(name.to_string()))
            .map_err(error)?;
        Ok(names)
    }

    /// Prepare for tracking. Then call `advance` until it is finished.
    pub fn start(&mut self, config: &str) -> Result<(), JsError> {
        let config = Config::from_yaml(config).map_err(error)?;
        self.experiment = Some(Experiment::new(config, self.files.clone()).map_err(error)?);
        Ok(())
    }

    fn started(&self) -> Result<&Experiment, JsError> {
        self.experiment.as_ref().ok_or(JsError::new("Call start first"))
    }

    pub fn advance(&mut self) -> Result<Step, JsError> {
        let experiment = self.experiment.as_mut().ok_or(JsError::new("Call start first"))?;
        let progress = experiment.advance().map_err(error)?;
        let (file, summary) = progress.output.unzip();
        let time = experiment.config.calendar.format(experiment.time);
        Ok(Step { finished: progress.finished, time, file, summary })
    }

    pub fn latitude(&self) -> Result<Vec<f64>, JsError> {
        Ok(self.started()?.tracker.grid.latitude.clone())
    }

    pub fn longitude(&self) -> Result<Vec<f64>, JsError> {
        Ok(self.started()?.tracker.grid.longitude.clone())
    }

    /// Which part of each cell is tagged (0 to 1).
    pub fn mask(&self) -> Result<Vec<Real>, JsError> {
        Ok(self.started()?.mask.clone())
    }

    /// Tracked evaporation (backward) or precipitation (forward) since the start [mm].
    pub fn tracked(&self) -> Result<Vec<Real>, JsError> {
        Ok(self.started()?.tracked_so_far())
    }

    /// Tracked moisture in the air [mm].
    pub fn in_the_air(&self) -> Result<Vec<Real>, JsError> {
        let [upper, lower] = self.started()?.tracker.results().storage;
        Ok(upper.iter().zip(&lower).map(|(a, b)| a + b).collect())
    }

    pub fn is_backward(&self) -> Result<bool, JsError> {
        Ok(self.started()?.config.direction == Direction::Backward)
    }
}
