//! The first stage: from ERA5 files to moisture and fluxes in two layers, one file per day.

use crate::calendar::{Time, DAY, SECOND};
use crate::config::{Config, Levels as LevelChoice};
use crate::files::Files;
use crate::grid::Selection;
use crate::layers::{era5_interfaces, humidity_from_dewpoint, two_layers};
use crate::layers::{LevelType, Levels, Surface};
use crate::netcdf::{Reader, VariableInfo, Writer};
use crate::tracking::{Fluxes, State, LOWER, UPPER};
use crate::{fail, Real, Result};
use rayon::prelude::*;

/// Variables in a preprocessed file: name, units and description.
pub const VARIABLES: [VariableInfo; 8] = [
    ("fx_upper", "kg m-1 s-1", "eastward moisture flux in the upper layer"),
    ("fx_lower", "kg m-1 s-1", "eastward moisture flux in the lower layer"),
    ("fy_upper", "kg m-1 s-1", "northward moisture flux in the upper layer"),
    ("fy_lower", "kg m-1 s-1", "northward moisture flux in the lower layer"),
    ("s_upper", "kg m-2", "total moisture in the upper layer"),
    ("s_lower", "kg m-2", "total moisture in the lower layer"),
    ("evap", "kg m-2 s-1", "evaporation since the previous time, positive"),
    ("precip", "kg m-2 s-1", "precipitation and dew since the previous time, positive"),
];

/// Preprocess everything between the dates in the config. Calls `report` after each file.
pub fn preprocess(config: &Config, files: &dyn Files, mut report: impl FnMut(&str)) -> Result<()> {
    let (mut time, end) = config.preprocess_period;
    while time <= end {
        let next_day = (time.div_euclid(DAY) + 1) * DAY;
        let steps = (end.min(next_day - 1) - time) / config.input_frequency + 1;
        let times: Vec<Time> = (0..steps).map(|i| time + i * config.input_frequency).collect();
        report(&preprocess_day(config, files, &times)?);
        time = times[times.len() - 1] + config.input_frequency;
    }
    Ok(())
}

/// Preprocess one day, and return the name of the new file.
fn preprocess_day(config: &Config, files: &dyn Files, times: &[Time]) -> Result<String> {
    let name = config.preprocessed_file(times[0]);
    let mut writer = None;
    for &time in times {
        let (grid, state, fluxes) = era5(config, files, time)?;
        let writer = match &writer {
            Some(writer) => writer,
            None => {
                let attributes = [
                    ("title", "ERA5 data preprocessed for use in WAM2layers"),
                    ("source", "ECMWF Reanalysis v5 (ERA5)"),
                    ("Conventions", "CF-1.6"),
                    ("WAM2layers_config", &config.text),
                ];
                writer.insert(Writer::create(
                    files,
                    &name,
                    &grid,
                    config.calendar,
                    times.len(),
                    &VARIABLES,
                    &attributes,
                )?)
            }
        };
        let fields: [&[Real]; 8] = [
            &fluxes.eastward[UPPER],
            &fluxes.eastward[LOWER],
            &fluxes.northward[UPPER],
            &fluxes.northward[LOWER],
            &state[UPPER],
            &state[LOWER],
            &fluxes.evaporation,
            &fluxes.precipitation,
        ];
        writer.append(time, (time - config.input_frequency, time), &fields)?;
    }
    Ok(name)
}

/// Read ERA5 data for one moment, and integrate them to two layers.
fn era5(
    config: &Config,
    files: &dyn Files,
    time: Time,
) -> Result<(crate::grid::Grid, State, Fluxes)> {
    let open = |variable: &str, levels: &str| {
        Reader::open(files, &config.input_file(variable, levels, time)?, config.calendar)
    };
    let sp = open("sp", "")?;
    let (latitude, longitude) = sp.coordinates()?;
    let selection = Selection::new(&latitude, &longitude, None)?;
    let read = |variable: &str| open(variable, "")?.field(variable, Some(time), None, &selection);

    // Which levels to read, by their position in the file
    let suffix = if config.pressure_levels { "_pl" } else { "_ml" };
    let q_file = open("q", suffix)?;
    let available = q_file.levels()?;
    let chosen: Vec<f64> = match &config.levels {
        LevelChoice::All(_) => available.clone(),
        LevelChoice::Some(levels) => levels.iter().map(|&level| level as f64).collect(),
    };
    let mut positions = Vec::new();
    for level in &chosen {
        match available.iter().position(|x| x == level) {
            Some(position) => positions.push(position),
            None => fail!("There is no level {level} in the input files"),
        }
    }

    let read_levels = |variable: &&str| {
        open(variable, suffix)?.field(variable, Some(time), Some(&positions), &selection)
    };
    let fields: Result<Vec<_>> = ["q", "u", "v"].par_iter().map(read_levels).collect();
    let [q, u, v] = fields?.try_into().expect("three fields");

    let mut surface = Surface { pressure: read("sp")?, ..Default::default() };
    if files.exists(&config.input_file("tcw", "", time)?) {
        surface.total_water = Some(read("tcw")?);
    }

    let kind = if config.pressure_levels {
        let pairs = read("d2m")?.into_iter().zip(&surface.pressure);
        let humidity = |(dewpoint, &p)| humidity_from_dewpoint(dewpoint as f64, p as f64) as Real;
        surface.q = pairs.map(humidity).collect();
        surface.u = read("u10")?;
        surface.v = read("v10")?;
        LevelType::Pressure {
            pressure: chosen.iter().map(|hectopascal| hectopascal * 100.0).collect(),
            factor: config.pressure_boundary.0,
            offset: config.pressure_boundary.1,
            whole_numbers: config.like_v3 && q_file.has_integer_levels(),
        }
    } else {
        let numbers: Vec<usize> = chosen.iter().map(|&level| level as usize).collect();
        let (a, b) = era5_interfaces(Some(&numbers))?;
        let boundary = config.level_layer_boundary;
        let upper_levels = numbers.iter().filter(|&&level| level <= boundary).count();
        LevelType::Model { a, b, upper_levels }
    };
    let (state, mut fluxes) = two_layers(&Levels { q, u, v }, &surface, &kind)?;

    // Meters since the previous time, evaporation negative. Dew counts as precipitation.
    let seconds = (config.input_frequency / SECOND) as Real;
    let evaporation = read("e")?;
    let precipitation = read("tp")?;
    let flux = |meters: Real| 1000.0 * meters / seconds;
    fluxes.evaporation = evaporation.iter().map(|e| flux((-e).max(0.0))).collect();
    fluxes.precipitation = precipitation
        .iter()
        .zip(&evaporation)
        .map(|(tp, e)| flux(tp.max(0.0) + e.max(0.0)))
        .collect();
    Ok((selection.grid, state, fluxes))
}
