//! From many levels to two layers: how much moisture there is, and how much the wind moves.

use crate::tracking::{Fluxes, Layers, State, LOWER, UPPER};
use crate::{fail, Real, Result};
use rayon::prelude::*;

const GRAVITY: f64 = 9.80665; // [m s-2]

/// Humidity and wind at one moment. Each field has all levels behind each other.
pub struct Levels {
    pub q: Vec<Real>, // specific humidity [kg kg-1]
    pub u: Vec<Real>, // eastward wind [m s-1]
    pub v: Vec<Real>, // northward wind [m s-1]
}

/// Fields at the surface at the same moment.
#[derive(Default)]
pub struct Surface {
    pub pressure: Vec<Real>, // [Pa]
    /// Total column water [kg m-2], if available. It includes clouds, so the moisture is scaled
    /// to match it.
    pub total_water: Option<Vec<Real>>,
    /// Humidity and wind near the surface. Only needed with pressure levels.
    pub q: Vec<Real>,
    pub u: Vec<Real>,
    pub v: Vec<Real>,
}

/// How the levels are defined.
pub enum LevelType {
    /// The pressure at the interface between levels `k` and `k+1` is `a[k] + b[k] * surface`.
    /// Levels go from high to low; the first `upper_levels` belong to the upper layer.
    Model { a: Vec<f64>, b: Vec<f64>, upper_levels: usize },
    /// Levels at a fixed pressure [Pa]. The layers meet at `factor * surface + offset`.
    Pressure {
        pressure: Vec<f64>,
        factor: f64,
        offset: f64,
        /// Repeat a mistake in version 3 of WAM2layers, to compare results: it cuts off the
        /// decimals of the surface pressure if levels are stored as whole numbers.
        whole_numbers: bool,
    },
}

/// A piece of the column above one grid cell.
struct Piece {
    layer: usize,
    mass: f64, // of air [kg m-2]
    q: f64,
    u: f64,
    v: f64,
}

/// Add up moisture and moisture transport in two layers.
///
/// Returns the state, and fluxes without evaporation and precipitation.
pub fn two_layers(levels: &Levels, surface: &Surface, kind: &LevelType) -> Result<(State, Fluxes)> {
    let cells = surface.pressure.len();
    let count = match kind {
        LevelType::Model { a, b, .. } if a.len() == b.len() => a.len().saturating_sub(1),
        LevelType::Model { .. } => fail!("a and b should have the same length"),
        LevelType::Pressure { pressure, .. } => pressure.len(),
    };
    for (name, field) in [("q", &levels.q), ("u", &levels.u), ("v", &levels.v)] {
        if field.len() != cells * count || count == 0 {
            fail!("{name} has {} values: expected {count} levels x {cells} cells", field.len());
        }
    }
    if let LevelType::Pressure { .. } = kind {
        for (name, field) in [("q", &surface.q), ("u", &surface.u), ("v", &surface.v)] {
            if field.len() != cells {
                fail!("Pressure levels also need {name} at the surface");
            }
        }
    }

    // [moisture, eastward flux, northward flux] in each layer, for each cell
    let columns: Vec<Layers<[Real; 3]>> = (0..cells)
        .into_par_iter()
        .with_min_len(1000)
        .map_init(Vec::new, |pieces, cell| {
            pieces.clear();
            match kind {
                LevelType::Model { a, b, upper_levels } => {
                    model_levels(pieces, levels, surface, cell, a, b, *upper_levels)
                }
                LevelType::Pressure { pressure, factor, offset, whole_numbers } => {
                    let ps = surface.pressure[cell] as f64;
                    let boundary = factor * ps + offset;
                    pressure_levels(
                        pieces,
                        levels,
                        surface,
                        cell,
                        pressure,
                        boundary,
                        *whole_numbers,
                    )
                }
            }
            add_up(pieces, surface.total_water.as_ref().map(|water| water[cell] as f64))
        })
        .collect();

    let field = |layer: usize, quantity: usize| -> Vec<Real> {
        columns.iter().map(|column| column[layer][quantity]).collect()
    };
    let state = [field(UPPER, 0), field(LOWER, 0)];
    let fluxes = Fluxes {
        eastward: [field(UPPER, 1), field(LOWER, 1)],
        northward: [field(UPPER, 2), field(LOWER, 2)],
        ..Default::default()
    };
    Ok((state, fluxes))
}

fn add_up(pieces: &[Piece], total_water: Option<f64>) -> Layers<[Real; 3]> {
    let mut sums = [[0.0; 3]; 2];
    for piece in pieces {
        let water = piece.q * piece.mass;
        sums[piece.layer][0] += water;
        sums[piece.layer][1] += water * piece.u;
        sums[piece.layer][2] += water * piece.v;
    }
    let vapour = sums[UPPER][0] + sums[LOWER][0];
    let correction = total_water.map_or(1.0, |water| water / vapour);
    sums.map(|layer| layer.map(|sum| (sum * correction) as Real))
}

fn model_levels(
    pieces: &mut Vec<Piece>,
    levels: &Levels,
    surface: &Surface,
    cell: usize,
    a: &[f64],
    b: &[f64],
    upper_levels: usize,
) {
    let cells = surface.pressure.len();
    let ps = surface.pressure[cell] as f64;
    for k in 0..a.len() - 1 {
        let index = k * cells + cell;
        pieces.push(Piece {
            layer: if k < upper_levels { UPPER } else { LOWER },
            mass: ((a[k + 1] - a[k]) + (b[k + 1] - b[k]) * ps) / GRAVITY,
            q: levels.q[index] as f64,
            u: levels.u[index] as f64,
            v: levels.v[index] as f64,
        });
    }
}

/// Values at one pressure in a column.
#[derive(Clone, Copy)]
struct Point {
    p: f64,
    q: f64,
    u: f64,
    v: f64,
}

impl Point {
    /// Interpolate linearly: `weight` is 0 for this point, and 1 for the other.
    fn towards(&self, other: &Point, weight: f64) -> Point {
        let mix = |a: f64, b: f64| a + (b - a) * weight;
        Point {
            p: mix(self.p, other.p),
            q: mix(self.q, other.q),
            u: mix(self.u, other.u),
            v: mix(self.v, other.v),
        }
    }
}

/// Make a profile from the top of the atmosphere to the surface, that also has a point where the
/// layers meet. Each piece between two points gets the average of these points.
fn pressure_levels(
    pieces: &mut Vec<Piece>,
    levels: &Levels,
    surface: &Surface,
    cell: usize,
    pressure: &[f64],
    boundary: f64,
    whole_numbers: bool,
) {
    let cells = surface.pressure.len();
    let ps = surface.pressure[cell] as f64;
    let stored = |p: f64| if whole_numbers { p.trunc() } else { p };

    let mut profile: Vec<Point> = Vec::with_capacity(pressure.len() + 3);
    for (k, &p) in pressure.iter().enumerate() {
        let index = k * cells + cell;
        let (q, u, v) = (levels.q[index] as f64, levels.u[index] as f64, levels.v[index] as f64);
        profile.push(Point { p, q, u, v });
    }
    profile.push(Point {
        p: stored(ps),
        q: surface.q[cell] as f64,
        u: surface.u[cell] as f64,
        v: surface.v[cell] as f64,
    });
    profile.sort_by(|a, b| a.p.total_cmp(&b.p));
    // Top of the atmosphere: no moisture, and the wind of the highest level
    profile.insert(0, Point { p: 0.0, q: 0.0, ..profile[0] });

    // The first point below the boundary. There is always one: the surface.
    let below = profile.iter().position(|point| point.p >= boundary).unwrap_or(profile.len() - 1);
    let (above, next) = (profile[below - 1], profile[below]);
    let weight = (boundary - above.p) / (next.p - above.p);
    profile.insert(below, Point { p: stored(boundary), ..above.towards(&next, weight) });

    for pair in profile.windows(2) {
        let middle = pair[0].towards(&pair[1], 0.5);
        if middle.p < ps {
            pieces.push(Piece {
                layer: if middle.p < boundary { UPPER } else { LOWER },
                mass: (pair[1].p - pair[0].p) / GRAVITY,
                q: middle.q,
                u: middle.u,
                v: middle.v,
            });
        }
    }
}

/// Specific humidity from dew point temperature [K] and pressure [Pa].
///
/// Equations 7.4 and 7.5 of the documentation of the IFS, cycle 47r3, part IV:
/// <https://www.ecmwf.int/en/elibrary/20198-ifs-documentation-cy47r3-part-iv-physical-processes>
pub fn humidity_from_dewpoint(dewpoint: f64, pressure: f64) -> f64 {
    let ratio = 287.0597 / 461.5250; // gas constants of dry air and water vapour
    let vapour_pressure = 611.21 * libm::exp(17.502 * (dewpoint - 273.15) / (dewpoint - 32.19));
    ratio * vapour_pressure / (pressure - (1.0 - ratio) * vapour_pressure)
}

/// Pressure at the interfaces between a selection of the 137 model levels of ERA5 (1 is the
/// highest), as `a + b * surface pressure`. `None` selects all levels.
///
/// Levels that are left out are divided over the selected levels above and below.
pub fn era5_interfaces(selected: Option<&[usize]>) -> Result<(Vec<f64>, Vec<f64>)> {
    let table = include_str!("../data/era5_model_levels.csv");
    let column = |index: usize| -> Vec<f64> {
        let numbers = table.lines().skip(1).filter_map(|line| line.split(',').nth(index));
        numbers.filter_map(|number| number.trim().parse().ok()).collect()
    };
    let select = |interfaces: Vec<f64>| -> Result<Vec<f64>> {
        let Some(selected) = selected else { return Ok(interfaces) };
        let mut centers = Vec::new();
        for &level in selected {
            if level < 1 || level >= interfaces.len() {
                fail!("ERA5 has model levels 1 to {}, not {level}", interfaces.len() - 1);
            }
            centers.push((interfaces[level - 1] + interfaces[level]) / 2.0);
        }
        let mut edges = vec![interfaces[0]];
        edges.extend(centers.windows(2).map(|pair| (pair[0] + pair[1]) / 2.0));
        edges.push(interfaces[interfaces.len() - 1]);
        Ok(edges)
    };
    Ok((select(column(1))?, select(column(2))?))
}
