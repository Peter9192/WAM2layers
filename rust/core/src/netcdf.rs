//! Read and write netCDF files.
//!
//! Reading: netCDF 3 and 4, with the crate `netcdf-reader`. It is written in Rust, so we don't
//! need the netCDF and HDF5 libraries in C, and reading also works in a browser.
//!
//! Writing: netCDF 3 (64-bit offset), without compression. That format is so simple that it takes
//! less than 100 lines, and all software can read it. The files are larger, but much faster to
//! write: most of the time of the Python preprocessor goes into compression.

use crate::calendar::{Calendar, Time, SECOND};
use crate::files::Files;
use crate::grid::{Grid, Selection};
use crate::{fail, Error, Real, Result};
use netcdf_reader::{NcFile, NcSliceInfo, NcSliceInfoElem, NcType, NcVariable};

/// A file with fields on a latitude/longitude grid.
pub struct Reader {
    file: NcFile,
    name: String,
    times: Vec<Time>,
    calendar: Calendar,
}

impl Reader {
    pub fn open(files: &dyn Files, name: &str, calendar: Calendar) -> Result<Reader> {
        let mut reader =
            Reader { file: files.open(name)?, name: name.into(), times: Vec::new(), calendar };
        if let Ok(time) = reader.variable(&["time", "valid_time"]) {
            let attribute = |name: &str| time.attribute(name).and_then(|a| a.value.as_string());
            if let Some(units) = attribute("units") {
                let found = attribute("calendar").unwrap_or("standard".into());
                if Calendar::from_name(&found)? != calendar {
                    fail!("{name} has calendar '{found}', which differs from the config");
                }
                reader.times = calendar.decode(&reader.numbers(time.name())?, &units)?;
            }
        }
        Ok(reader)
    }

    fn error(&self, message: impl std::fmt::Display) -> Error {
        Error(format!("Error in {}: {message}", self.name))
    }

    /// Find a variable that can have several names.
    fn variable(&self, names: &[&str]) -> Result<&NcVariable> {
        let found = names.iter().find_map(|name| self.file.variable(name).ok());
        found.ok_or_else(|| self.error(format!("there is no variable '{}'", names[0])))
    }

    /// All values of a coordinate.
    fn numbers(&self, name: &str) -> Result<Vec<f64>> {
        let values = self.file.read_variable_as_f64(name).map_err(|e| self.error(e))?;
        Ok(values.iter().copied().collect())
    }

    pub fn times(&self) -> &[Time] {
        &self.times
    }

    pub fn coordinates(&self) -> Result<(Vec<f64>, Vec<f64>)> {
        let latitude = self.variable(&["latitude", "lat"])?.name();
        let longitude = self.variable(&["longitude", "lon"])?.name();
        Ok((self.numbers(latitude)?, self.numbers(longitude)?))
    }

    pub fn levels(&self) -> Result<Vec<f64>> {
        let names = ["level", "lev", "model_level", "pressure_level"];
        self.numbers(self.variable(&names)?.name())
    }

    /// Whether the levels are stored as whole numbers.
    pub fn has_integer_levels(&self) -> bool {
        let names = ["level", "lev", "model_level", "pressure_level"];
        let kind = self.variable(&names).map(|levels| levels.dtype().clone());
        !matches!(kind, Ok(NcType::Float | NcType::Double))
    }

    /// The only variable with the dimensions latitude and longitude, whatever its name.
    pub fn only_field(&self) -> Result<String> {
        let variables = self.file.variables().map_err(|e| self.error(e))?;
        let mut fields = variables.iter().filter(|variable| {
            let names: Vec<_> = variable.dimensions().iter().map(|d| d.name.as_str()).collect();
            matches!(names[..], [.., "latitude" | "lat", "longitude" | "lon"])
        });
        match (fields.next(), fields.next()) {
            (Some(field), None) => Ok(field.name().to_string()),
            _ => Err(self.error("expected exactly one variable with latitude and longitude")),
        }
    }

    /// Read a field at one time, and at some or all levels. Missing values give an error.
    ///
    /// Without `time`, the variable should have only one time, or no time at all.
    pub fn field(
        &self,
        name: &str,
        time: Option<Time>,
        levels: Option<&[usize]>,
        selection: &Selection,
    ) -> Result<Vec<Real>> {
        // The name of the variable can differ from the name in the file name (e.g. u10)
        let name = match self.file.variable(name) {
            Ok(_) => name.to_string(),
            Err(_) => self.only_field()?,
        };
        let variable = self.variable(&[&name])?;
        let shape = variable.shape();
        let extra = shape.len().saturating_sub(2); // dimensions before latitude and longitude
        let time_index = match time {
            Some(time) => self.times.iter().position(|&t| t == time).ok_or_else(|| {
                self.error(format!("there are no data for {}", self.calendar.format(time)))
            })?,
            None => 0,
        };
        let every = NcSliceInfoElem::Slice { start: 0, end: u64::MAX, step: 1 };
        let read = |level: Option<usize>| -> Result<Vec<Real>> {
            let mut part = vec![every.clone(); shape.len()];
            match (extra, level) {
                (0, None) => {}
                (1, None) => part[0] = NcSliceInfoElem::Index(time_index as u64),
                (2, None) => part[0] = NcSliceInfoElem::Index(time_index as u64),
                (2, Some(level)) => {
                    part[0] = NcSliceInfoElem::Index(time_index as u64);
                    part[1] = NcSliceInfoElem::Index(level as u64);
                }
                _ => return Err(self.error(format!("{name} has unexpected dimensions"))),
            }
            self.unpack(&name, variable, NcSliceInfo { selections: part })
        };
        if time.is_none() && extra > 0 && shape[0] > 1 {
            return Err(self.error(format!("{name} has several times, which is not supported")));
        }
        let values = match levels {
            None => read(None)?,
            Some(levels) => {
                let mut values = Vec::new();
                for &level in levels {
                    values.extend(read(Some(level))?);
                }
                values
            }
        };
        if values.iter().any(|value| value.is_nan()) {
            return Err(self.error(format!("{name} has missing values")));
        }
        Ok(selection.apply(&values))
    }

    /// Read numbers, and convert packed ones: files often store 16-bit integers with a scale.
    fn unpack(&self, name: &str, variable: &NcVariable, part: NcSliceInfo) -> Result<Vec<Real>> {
        let attribute = |name: &str| variable.attribute(name).and_then(|a| a.value.as_f64());
        let scale = attribute("scale_factor").unwrap_or(1.0);
        let offset = attribute("add_offset").unwrap_or(0.0);
        let missing = [attribute("_FillValue"), attribute("missing_value")];
        let convert = |value: f64| {
            if missing.contains(&Some(value)) {
                Real::NAN
            } else {
                (value * scale + offset) as Real
            }
        };
        let values = match variable.dtype() {
            NcType::Short => self
                .file
                .read_variable_slice::<i16>(name, &part)
                .map(|values| values.iter().map(|&value| convert(value as f64)).collect()),
            NcType::Float => self
                .file
                .read_variable_slice::<f32>(name, &part)
                .map(|values| values.iter().map(|&value| convert(value as f64)).collect()),
            _ => self
                .file
                .read_variable_slice_as_f64(name, &part)
                .map(|values| values.iter().map(|&value| convert(value)).collect()),
        };
        values.map_err(|e| self.error(e))
    }
}

/// Name, units and description of a variable.
pub type VariableInfo = (&'static str, &'static str, &'static str);

/// Writes a file with fields for a known number of times.
pub struct Writer<'a> {
    files: &'a dyn Files,
    name: String,
    fields: usize,
}

const DIMENSION: u32 = 10;
const VARIABLE: u32 = 11;
const ATTRIBUTE: u32 = 12;
const CHAR: u32 = 2;
const FLOAT: u32 = 5;
const DOUBLE: u32 = 6;

/// The parts of a header. All numbers in the file have their most significant byte first.
#[derive(Default)]
struct Header(Vec<u8>);

impl Header {
    fn number(&mut self, number: usize) {
        self.0.extend((number as u32).to_be_bytes());
    }

    /// Everything is padded to a multiple of 4 bytes.
    fn text(&mut self, text: &str) {
        self.number(text.len());
        self.0.extend(text.as_bytes());
        self.0.resize(self.0.len().next_multiple_of(4), 0);
    }

    fn list(&mut self, kind: u32, length: usize) {
        self.number(if length > 0 { kind as usize } else { 0 });
        self.number(length);
    }

    fn attributes(&mut self, attributes: &[(&str, &str)]) {
        self.list(ATTRIBUTE, attributes.len());
        for (name, value) in attributes {
            self.text(name);
            self.number(CHAR as usize);
            self.text(value);
        }
    }
}

fn doubles(values: impl IntoIterator<Item = f64>) -> Vec<u8> {
    values.into_iter().flat_map(f64::to_be_bytes).collect()
}

impl<'a> Writer<'a> {
    /// Start a file with the grid, and announce the fields. Every time also gets bounds: the
    /// period that it stands for.
    pub fn create(
        files: &'a dyn Files,
        name: &str,
        grid: &Grid,
        calendar: Calendar,
        times: usize,
        fields: &[VariableInfo],
        attributes: &[(&str, &str)],
    ) -> Result<Writer<'a>> {
        let (ny, nx) = (grid.rows(), grid.columns());
        let bounds = |coordinate: &[f64]| {
            let half = (coordinate[1] - coordinate[0]) / 2.0;
            doubles(coordinate.iter().flat_map(|x| [x - half, x + half]))
        };
        let calendar = match calendar {
            Calendar::Standard => "standard",
            Calendar::NoLeap => "noleap",
            Calendar::AllLeap => "all_leap",
            Calendar::Days360 => "360_day",
        };
        let seconds = "seconds since 1900-01-01";

        // Name, kind of number, dimensions (their position in the list below), attributes, size
        type Variable<'v> = (&'v str, u32, Vec<usize>, Vec<(&'v str, &'v str)>, usize);
        let dimensions = [("time", 0), ("latitude", ny), ("longitude", nx), ("bnds", 2)];
        let mut variables: Vec<Variable> = vec![
            (
                "latitude",
                DOUBLE,
                vec![1],
                vec![("units", "degrees_north"), ("bounds", "latitude_bnds")],
                8 * ny,
            ),
            (
                "longitude",
                DOUBLE,
                vec![2],
                vec![("units", "degrees_east"), ("bounds", "longitude_bnds")],
                8 * nx,
            ),
            ("latitude_bnds", DOUBLE, vec![1, 3], vec![], 16 * ny),
            ("longitude_bnds", DOUBLE, vec![2, 3], vec![], 16 * nx),
            (
                "time",
                DOUBLE,
                vec![0],
                vec![("units", seconds), ("calendar", calendar), ("bounds", "time_bnds")],
                8,
            ),
            ("time_bnds", DOUBLE, vec![0, 3], vec![], 16),
        ];
        for (name, units, description) in fields {
            let attributes = vec![("units", *units), ("long_name", *description)];
            variables.push((name, FLOAT, vec![0, 1, 2], attributes, 4 * ny * nx));
        }

        // The header holds the position of each variable, but these depend on the length of the
        // header. So write it twice; the length doesn't change.
        let build = |header_length: usize| {
            let mut header = Header(b"CDF\x02".to_vec());
            header.number(times);
            header.list(DIMENSION, dimensions.len());
            for (name, size) in dimensions {
                header.text(name);
                header.number(size); // 0 for time: this dimension can grow
            }
            header.attributes(attributes);
            header.list(VARIABLE, variables.len());
            let mut position = header_length;
            for (name, kind, dimensions, attributes, size) in &variables {
                header.text(name);
                header.number(dimensions.len());
                dimensions.iter().for_each(|&dimension| header.number(dimension));
                header.attributes(attributes);
                header.number(*kind as usize);
                header.number(*size);
                header.0.extend((position as u64).to_be_bytes());
                position += size;
            }
            header.0
        };
        let mut bytes = build(build(0).len());
        bytes.extend(doubles(grid.latitude.iter().copied()));
        bytes.extend(doubles(grid.longitude.iter().copied()));
        bytes.extend(bounds(&grid.latitude));
        bytes.extend(bounds(&grid.longitude));
        files.create(name)?;
        files.append(name, &bytes)?;
        Ok(Writer { files, name: name.to_string(), fields: fields.len() })
    }

    /// Add the fields for the next time, in the order in which they were announced.
    #[allow(clippy::unnecessary_cast)] // necessary with the feature `double`
    pub fn append(&self, time: Time, bounds: (Time, Time), fields: &[&[Real]]) -> Result<()> {
        assert_eq!(fields.len(), self.fields, "the number of fields differs from the header");
        let seconds = |time: Time| time as f64 / SECOND as f64;
        let mut bytes = doubles([time, bounds.0, bounds.1].map(seconds));
        for field in fields {
            bytes.extend(field.iter().flat_map(|&value| (value as f32).to_be_bytes()));
        }
        self.files.append(&self.name, &bytes)
    }
}
