//! The configuration file. The same YAML files as for the Python model; options that don't exist
//! here (such as `log_level`) are ignored.

use crate::calendar::{parse_frequency, Calendar, Time};
use crate::grid::BoundingBox;
use crate::tracking::Direction;
use crate::{fail, Error, Result};
use serde::Deserialize;

/// The file as written by the user. See the documentation of WAM2layers for each option.
#[derive(Deserialize, Clone, Debug)]
struct ConfigFile {
    filename_template: String,
    preprocessed_data_folder: String,
    output_folder: String,
    #[serde(default)]
    calendar: Option<String>,

    preprocess_start_date: String,
    preprocess_end_date: String,
    level_type: String,
    levels: Levels,
    #[serde(default = "default_layer_boundary")]
    level_layer_boundary: usize,
    #[serde(default = "default_boundary_factor")]
    pressure_boundary_factor: f64,
    #[serde(default = "default_boundary_offset")]
    pressure_boundary_offset: f64,

    tracking_direction: String,
    tracking_domain: Option<BoundingBox>,
    tracking_start_date: String,
    tracking_end_date: String,
    tagging_region: Region,
    tagging_start_date: String,
    tagging_end_date: String,

    input_frequency: String,
    output_frequency: String,
    timestep: i64,
    #[serde(default)]
    restart: bool,
    #[serde(default)]
    periodic_boundary: bool,
    kvf: f64,
    #[serde(default)]
    like_v3: bool,
}

fn default_layer_boundary() -> usize {
    111
}
fn default_boundary_factor() -> f64 {
    0.72878581
}
fn default_boundary_offset() -> f64 {
    7438.803223
}

/// A list of levels, or the word "all".
#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(untagged)]
pub enum Levels {
    Some(Vec<usize>),
    All(String),
}

/// `[west, south, east, north]`, or the name of a netCDF file with a mask.
#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(untagged)]
pub enum Region {
    Box(BoundingBox),
    File(String),
}

/// All options, checked and converted.
#[derive(Clone, Debug)]
pub struct Config {
    pub filename_template: String,
    pub preprocessed_data_folder: String,
    pub output_folder: String,
    pub calendar: Calendar,
    pub preprocess_period: (Time, Time),
    pub pressure_levels: bool,
    pub levels: Levels,
    pub level_layer_boundary: usize,
    pub pressure_boundary: (f64, f64),
    pub direction: Direction,
    pub tracking_domain: Option<BoundingBox>,
    pub tracking_period: (Time, Time),
    pub tagging_region: Region,
    pub tagging_period: (Time, Time),
    pub input_frequency: Time,
    pub output_frequency: Time,
    /// In seconds.
    pub timestep: i64,
    pub restart: bool,
    pub periodic_boundary: bool,
    pub kvf: f64,
    /// Repeat known mistakes in version 3 of WAM2layers, to compare results.
    pub like_v3: bool,
    /// The text of the config, to store with the output.
    pub text: String,
}

impl Config {
    pub fn from_yaml(text: &str) -> Result<Config> {
        let file: ConfigFile =
            serde_yaml_ng::from_str(text).map_err(|e| Error(format!("Error in config: {e}")))?;
        let calendar = Calendar::from_name(file.calendar.as_deref().unwrap_or("standard"))?;
        let period = |name: &str, start: &str, end: &str| {
            let period = (calendar.parse(start)?, calendar.parse(end)?);
            if period.0 > period.1 {
                fail!("{name}_end_date should be later than {name}_start_date");
            }
            Ok(period)
        };
        if file.timestep <= 0 {
            fail!("timestep should be positive");
        }
        if matches!(&file.levels, Levels::All(word) if word.to_lowercase() != "all") {
            fail!("levels should be a list of numbers, or 'all'");
        }
        Ok(Config {
            preprocess_period: period(
                "preprocess",
                &file.preprocess_start_date,
                &file.preprocess_end_date,
            )?,
            tracking_period: period(
                "tracking",
                &file.tracking_start_date,
                &file.tracking_end_date,
            )?,
            tagging_period: period("tagging", &file.tagging_start_date, &file.tagging_end_date)?,
            pressure_levels: match file.level_type.as_str() {
                "pressure_levels" => true,
                "model_levels" => false,
                other => fail!("level_type should be model_levels or pressure_levels, not {other}"),
            },
            direction: match file.tracking_direction.as_str() {
                "forward" => Direction::Forward,
                "backward" => Direction::Backward,
                other => fail!("tracking_direction should be forward or backward, not {other}"),
            },
            input_frequency: parse_frequency(&file.input_frequency)?,
            output_frequency: parse_frequency(&file.output_frequency)?,
            filename_template: file.filename_template,
            preprocessed_data_folder: file.preprocessed_data_folder,
            output_folder: file.output_folder,
            calendar,
            levels: file.levels,
            level_layer_boundary: file.level_layer_boundary,
            pressure_boundary: (file.pressure_boundary_factor, file.pressure_boundary_offset),
            tracking_domain: file.tracking_domain,
            tagging_region: file.tagging_region,
            timestep: file.timestep,
            restart: file.restart,
            periodic_boundary: file.periodic_boundary,
            kvf: file.kvf,
            like_v3: file.like_v3,
            text: text.to_string(),
        })
    }

    /// Name of the raw input file for a variable, from a template such as
    /// `ERA5_{year}-{month:02d}-{day:02d}{levtype}_{variable}.nc`.
    pub fn input_file(&self, variable: &str, levels: &str, time: Time) -> Result<String> {
        let date = self.calendar.date(time);
        let mut name = String::new();
        let mut rest = self.filename_template.as_str();
        while let Some((before, after)) = rest.split_once('{') {
            let Some((field, remainder)) = after.split_once('}') else {
                fail!("filename_template misses a }}: {}", self.filename_template);
            };
            let (field, format) = field.split_once(':').unwrap_or((field, ""));
            let width = format.trim_end_matches('d').parse().unwrap_or(0);
            name += before;
            name += &match field {
                "variable" => variable.to_string(),
                "levtype" => levels.to_string(),
                "year" => format!("{:0width$}", date.year),
                "month" => format!("{:0width$}", date.month),
                "day" => format!("{:0width$}", date.day),
                "hour" => format!("{:0width$}", date.hour),
                "minute" => format!("{:0width$}", date.minute),
                other => fail!("filename_template has an unknown field {{{other}}}"),
            };
            rest = remainder;
        }
        Ok(name + rest)
    }

    pub fn preprocessed_file(&self, time: Time) -> String {
        let date = &self.calendar.format(time)[..10];
        format!("{}/{date}_fluxes_storages.nc", self.preprocessed_data_folder)
    }

    pub fn output_file(&self, time: Time) -> String {
        let mode = match self.direction {
            Direction::Forward => "forwardtrack",
            Direction::Backward => "backtrack",
        };
        let time = self.calendar.format(time).replace(':', "-");
        format!("{}/{mode}_{time}.nc", self.output_folder)
    }
}
