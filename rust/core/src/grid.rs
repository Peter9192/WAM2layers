//! The grid: sizes of grid cells, and which part of a file to use.

use crate::{fail, Real, Result};
use std::f64::consts::PI;

const METERS_PER_DEGREE: f64 = 111_089.56; // of latitude
const EARTH_RADIUS: f64 = 6.371e6; // [m]

/// A regular grid, with latitude decreasing (north first) and longitude increasing.
#[derive(Clone, Debug, PartialEq)]
pub struct Grid {
    pub latitude: Vec<f64>,
    pub longitude: Vec<f64>,
    /// Area of the grid cells in each row [m2].
    pub area: Vec<f64>,
    /// Length of the east and west sides of a grid cell [m].
    pub dy: f64,
    /// Length of the north and south sides, for each row [m].
    pub dx: Vec<f64>,
}

impl Grid {
    pub fn new(latitude: Vec<f64>, longitude: Vec<f64>) -> Result<Grid> {
        if latitude.len() < 3 || longitude.len() < 3 {
            fail!("The grid needs at least 3 latitudes and 3 longitudes");
        }
        if latitude.windows(2).any(|pair| pair[1] >= pair[0]) {
            fail!("Latitude should be decreasing");
        }
        let radians = PI / 180.0;
        // Longitude may jump from 180 to -180 between two cells
        let dx_degrees = (longitude[1] - longitude[0]).rem_euclid(360.0);
        let dy_degrees = latitude[0] - latitude[1];

        // Like the original model, this assumes that cells are as high as they are wide.
        let half = dx_degrees / 2.0;
        let area_of_row = |lat: &f64| {
            let north = libm::sin((lat + half).min(90.0) * radians);
            let south = libm::sin((lat - half).max(-90.0) * radians);
            radians * EARTH_RADIUS * EARTH_RADIUS * dx_degrees * (north - south)
        };
        let width_of_row = |lat: &f64| {
            let north = libm::cos((lat + half) * radians);
            let south = libm::cos((lat - half) * radians);
            dx_degrees * METERS_PER_DEGREE * (north + south) / 2.0
        };
        Ok(Grid {
            area: latitude.iter().map(area_of_row).collect(),
            dx: latitude.iter().map(width_of_row).collect(),
            dy: dy_degrees * METERS_PER_DEGREE,
            latitude,
            longitude,
        })
    }

    pub fn rows(&self) -> usize {
        self.latitude.len()
    }

    pub fn columns(&self) -> usize {
        self.longitude.len()
    }

    /// 1 inside the box, and 0 outside. If west > east, the box crosses the antimeridian.
    pub fn mask(&self, region: &BoundingBox) -> Vec<Real> {
        let mut mask = Vec::new();
        for lat in &self.latitude {
            for lon in &self.longitude {
                mask.push(if region.contains(*lat, *lon) { 1.0 } else { 0.0 });
            }
        }
        mask
    }
}

/// `[west, south, east, north]` in degrees. The edges are part of the box.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize)]
pub struct BoundingBox(pub f64, pub f64, pub f64, pub f64);

impl BoundingBox {
    pub fn contains_longitude(&self, lon: f64) -> bool {
        let BoundingBox(west, _, east, _) = *self;
        if west > east {
            lon >= west || lon <= east
        } else {
            lon >= west && lon <= east
        }
    }

    pub fn contains_latitude(&self, lat: f64) -> bool {
        self.1 <= lat && lat <= self.3
    }

    pub fn contains(&self, lat: f64, lon: f64) -> bool {
        self.contains_latitude(lat) && self.contains_longitude(lon)
    }
}

/// Which rows and columns of a file to use, and in which order.
///
/// One mechanism for everything that rearranges data: put north first, bring longitudes to the
/// range -180 to 180, cut out a part, and keep a part that crosses the antimeridian together.
#[derive(Clone, Debug, PartialEq)]
pub struct Selection {
    rows: Vec<usize>,
    columns: Vec<usize>,
    file_columns: usize,
    file_rows: usize,
    pub grid: Grid,
}

impl Selection {
    pub fn new(latitude: &[f64], longitude: &[f64], part: Option<BoundingBox>) -> Result<Self> {
        let shift = |lon: f64| {
            if longitude.iter().any(|&x| x > 180.0) {
                (lon + 180.0).rem_euclid(360.0) - 180.0
            } else {
                lon
            }
        };
        let mut rows: Vec<(f64, usize)> = latitude.iter().copied().zip(0..).collect();
        let mut columns: Vec<(f64, usize)> =
            longitude.iter().map(|&lon| shift(lon)).zip(0..).collect();
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        columns.sort_by(|a, b| a.0.total_cmp(&b.0));

        if let Some(part) = part {
            rows.retain(|(lat, _)| part.contains_latitude(*lat));
            columns.retain(|(lon, _)| part.contains_longitude(*lon));
            if part.0 > part.2 {
                // Start at the western edge: first everything west of the antimeridian
                columns.sort_by_key(|(lon, _)| *lon < part.0);
            }
        }
        Ok(Selection {
            grid: Grid::new(
                rows.iter().map(|row| row.0).collect(),
                columns.iter().map(|column| column.0).collect(),
            )?,
            rows: rows.iter().map(|row| row.1).collect(),
            columns: columns.iter().map(|column| column.1).collect(),
            file_columns: longitude.len(),
            file_rows: latitude.len(),
        })
    }

    /// Take the selection from a field, or from several levels behind each other.
    pub fn apply(&self, field: &[Real]) -> Vec<Real> {
        let level_size = self.file_rows * self.file_columns;
        let mut selected = Vec::with_capacity(
            field.len() / level_size.max(1) * self.rows.len() * self.columns.len(),
        );
        for level in field.chunks(level_size) {
            for &j in &self.rows {
                let row = &level[j * self.file_columns..][..self.file_columns];
                selected.extend(self.columns.iter().map(|&i| row[i]));
            }
        }
        selected
    }
}
