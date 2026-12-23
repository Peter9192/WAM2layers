//! Track moisture: one time step for the whole grid.
//!
//! Forward and backward tracking are the same calculation. Both move tracked water from the
//! moment `from` to the moment `to`; when tracking backward, time and wind are reversed, and
//! rain and evaporation swap roles:
//!
//! |          | from → to | tagged water comes in with      | tracked water goes out with     |
//! |----------|-----------|---------------------------------|---------------------------------|
//! | forward  | S0 → S1   | evaporation, into lower layer   | rain, out of both layers        |
//! | backward | S1 → S0   | rain, into both layers          | evaporation, out of lower layer |
//!
//! The steps for each row of the grid:
//! 1. [`Flow::calculate`]: limit the horizontal fluxes, so that a cell can't lose more than it has;
//! 2. [`vertical_flux`]: what goes up or down follows from the moisture balance;
//! 3. [`exchange`] and `inflow`: move tracked water along with the fluxes;
//! 4. [`fit`]: tracked water can't be negative, or more than all the water in a cell.
//!
//! Water at the edge of the domain has left it: it is counted as lost, and cells at the edge
//! never hold tracked water. That is why the flow through the outer edge needs no special care.

use crate::grid::Grid;
use crate::{fail, Real, Result};
use rayon::prelude::*;

/// A pair of values or fields: `[upper, lower]`.
pub type Layers<T> = [T; 2];
pub const UPPER: usize = 0;
pub const LOWER: usize = 1;

/// Moisture in each layer at one moment [kg m-2].
pub type State = Layers<Vec<Real>>;

/// Fluxes at one moment.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fluxes {
    pub eastward: Layers<Vec<Real>>,  // [kg m-1 s-1]
    pub northward: Layers<Vec<Real>>, // [kg m-1 s-1]
    pub evaporation: Vec<Real>,       // [kg m-2 s-1], positive
    pub precipitation: Vec<Real>,     // [kg m-2 s-1], positive
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Direction {
    Forward,
    Backward,
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub direction: Direction,
    /// Length of a step [s].
    pub timestep: Real,
    /// Extra mixing between the layers, relative to the vertical flux.
    pub kvf: Real,
    /// The first and last longitude are neighbours.
    pub periodic: bool,
    /// Repeat a mistake in version 3 of WAM2layers, to compare results: divide rain and
    /// evaporation by the area of the cell in the balance for the vertical flux.
    pub like_v3: bool,
}

/// Results for one row of the grid. All in kg m-2; everything but `storage` is accumulated.
#[derive(Clone, Debug, Default)]
struct Row {
    /// Tracked water in the air at this moment.
    storage: Layers<Vec<Real>>,
    /// Tracked water that left through the surface: what we want to know.
    tracked: Layers<Vec<Real>>,
    /// Water that was tagged.
    tagged: Vec<Real>,
    losses: Vec<Real>,
    gains: Vec<Real>,
    /// Work space.
    down: Vec<Real>,
    inflow: Layers<Vec<Real>>,
}

/// Horizontal flow in one row, with an extra cell on each side.
#[derive(Clone, Debug, Default)]
struct Flow {
    /// Water through the east side of a cell [kg s-1], positive eastward.
    east: Layers<Vec<Real>>,
    /// Water through the north side of a cell [kg s-1], positive northward.
    north: Layers<Vec<Real>>,
    /// Which part of the water in this cell is tracked (0 to 1).
    fraction: Layers<Vec<Real>>,
    /// In how many cells the flow was limited.
    limited: usize,
}

/// Keeps the tracked water, and moves it one step at a time.
pub struct Tracker {
    pub grid: Grid,
    pub settings: Settings,
    rows: Vec<Row>,
    /// One more row on the north and south side; those are always 0.
    flows: Vec<Flow>,
    /// How often flow was limited since the last reset, as fraction of all cells and steps.
    limited: usize,
    steps: usize,
}

/// The accumulated results as complete fields.
#[derive(Clone, Debug)]
pub struct Results {
    pub storage: Layers<Vec<Real>>,
    pub tracked: Layers<Vec<Real>>,
    pub tagged: Vec<Real>,
    pub losses: Vec<Real>,
    pub gains: Vec<Real>,
    pub limited: f64,
}

impl Tracker {
    pub fn new(grid: Grid, settings: Settings) -> Tracker {
        let field = || vec![0.0; grid.columns()];
        let wide = || vec![0.0; grid.columns() + 2];
        let row = || Row {
            storage: [field(), field()],
            tracked: [field(), field()],
            tagged: field(),
            losses: field(),
            gains: field(),
            down: field(),
            inflow: [field(), field()],
        };
        let flow = || Flow {
            east: [wide(), wide()],
            north: [wide(), wide()],
            fraction: [wide(), wide()],
            limited: 0,
        };
        Tracker {
            rows: (0..grid.rows()).map(|_| row()).collect(),
            flows: (0..grid.rows() + 2).map(|_| flow()).collect(),
            grid,
            settings,
            limited: 0,
            steps: 0,
        }
    }

    /// Continue with tracked water from an earlier run.
    pub fn set_storage(&mut self, storage: &State) -> Result<()> {
        let nx = self.grid.columns();
        for (layer, field) in storage.iter().enumerate() {
            self.check_size("tracked storage", field)?;
            for (row, values) in self.rows.iter_mut().zip(field.chunks(nx)) {
                row.storage[layer].copy_from_slice(values);
            }
        }
        // Cells at the edge never hold tracked water.
        let last = self.rows.len() - 1;
        for (j, row) in self.rows.iter_mut().enumerate() {
            row.empty_edge(j == 0 || j == last, self.settings.periodic);
        }
        Ok(())
    }

    fn check_size(&self, name: &str, field: &[Real]) -> Result<()> {
        let (ny, nx) = (self.grid.rows(), self.grid.columns());
        if field.len() != ny * nx {
            fail!("{name} has {} values, but the grid has {ny} x {nx} cells", field.len());
        }
        Ok(())
    }

    /// Take one time step.
    ///
    /// `s0` and `s1` are the states at the start and end of the step, and `fluxes` are halfway.
    /// `s0` is the earliest, also when tracking backward. `mask` tells which part of the rain
    /// (backward) or evaporation (forward) to tag; `None` tags nothing.
    pub fn step(
        &mut self,
        s0: &State,
        s1: &State,
        fluxes: &Fluxes,
        mask: Option<&[Real]>,
    ) -> Result<()> {
        for (name, field) in [
            ("upper state", &s0[UPPER]),
            ("lower state", &s0[LOWER]),
            ("upper state", &s1[UPPER]),
            ("lower state", &s1[LOWER]),
            ("upper eastward flux", &fluxes.eastward[UPPER]),
            ("lower eastward flux", &fluxes.eastward[LOWER]),
            ("upper northward flux", &fluxes.northward[UPPER]),
            ("lower northward flux", &fluxes.northward[LOWER]),
            ("evaporation", &fluxes.evaporation),
            ("precipitation", &fluxes.precipitation),
        ] {
            self.check_size(name, field)?;
        }
        if let Some(mask) = mask {
            self.check_size("tagging region", mask)?;
        }

        let Tracker { grid, settings, rows, flows, .. } = self;
        let nx = grid.columns();
        let last = rows.len() - 1;
        let from = match settings.direction {
            Direction::Forward => s0,
            Direction::Backward => s1,
        };
        // Threads take turns in picking up some rows. Less than this isn't worth their time.
        let rows_at_once = (4000 / nx).max(1);

        flows[1..=last + 1]
            .par_iter_mut()
            .zip(rows.par_iter())
            .enumerate()
            .with_min_len(rows_at_once)
            .for_each(|(j, (flow, row))| {
                flow.calculate(row_of(from, j, nx), fluxes, &row.storage, j, grid, settings)
            });
        self.limited += flows.iter().map(|flow| flow.limited).sum::<usize>();
        self.steps += 1;

        let flows = &*flows;
        rows.par_iter_mut().enumerate().with_min_len(rows_at_once).for_each(|(j, row)| {
            let surroundings = [&flows[j], &flows[j + 1], &flows[j + 2]];
            let states = [row_of(s0, j, nx), row_of(s1, j, nx)];
            let cells = j * nx..(j + 1) * nx;
            let evaporation = &fluxes.evaporation[cells.clone()];
            let precipitation = &fluxes.precipitation[cells.clone()];
            let area = grid.area[j] as Real;

            row.vertical_flux(surroundings, states, evaporation, precipitation, area, settings);
            row.inflow(surroundings, area, settings);
            row.update(
                &surroundings[1].fraction,
                states,
                evaporation,
                precipitation,
                mask.map(|mask| &mask[cells]),
                settings,
            );
            row.empty_edge(j == 0 || j == last, settings.periodic);
        });
        Ok(())
    }

    /// Copy the results into complete fields.
    pub fn results(&self) -> Results {
        let gather = |pick: fn(&Row) -> &Vec<Real>| -> Vec<Real> {
            self.rows.iter().flat_map(|row| pick(row).iter().copied()).collect()
        };
        Results {
            storage: [gather(|row| &row.storage[UPPER]), gather(|row| &row.storage[LOWER])],
            tracked: [gather(|row| &row.tracked[UPPER]), gather(|row| &row.tracked[LOWER])],
            tagged: gather(|row| &row.tagged),
            losses: gather(|row| &row.losses),
            gains: gather(|row| &row.gains),
            limited: self.limited as f64
                / (self.steps.max(1) * self.grid.rows() * self.grid.columns()) as f64,
        }
    }

    /// Set everything that is accumulated to 0. The tracked water stays in the air.
    pub fn reset(&mut self) {
        for row in &mut self.rows {
            let [upper, lower] = &mut row.tracked;
            for field in [upper, lower, &mut row.tagged, &mut row.losses, &mut row.gains] {
                field.fill(0.0);
            }
        }
        (self.limited, self.steps) = (0, 0);
    }
}

/// Row `j` of both layers.
fn row_of(state: &State, j: usize, nx: usize) -> Layers<&[Real]> {
    [&state[UPPER][j * nx..][..nx], &state[LOWER][j * nx..][..nx]]
}

/// `part / total`, or 0 if there is nothing at all.
fn share(part: Real, total: Real) -> Real {
    if total > 0.0 {
        part / total
    } else {
        0.0
    }
}

impl Flow {
    /// Prepare everything that neighbouring rows need to know about row `j`.
    ///
    /// The flow is limited (CFL criterion): in one time step, at most half of the water in a cell
    /// can leave, shared between the two directions.
    fn calculate(
        &mut self,
        moisture: Layers<&[Real]>,
        fluxes: &Fluxes,
        storage: &State,
        j: usize,
        grid: &Grid,
        settings: &Settings,
    ) {
        let nx = grid.columns();
        let (dy, dx) = (grid.dy as Real, grid.dx[j] as Real);
        let area_per_second = grid.area[j] as Real / settings.timestep;
        self.limited = 0;

        for layer in [UPPER, LOWER] {
            let eastward = &fluxes.eastward[layer][j * nx..][..nx];
            let northward = &fluxes.northward[layer][j * nx..][..nx];
            let moisture = &moisture[layer][..nx];
            let storage = &storage[layer][..nx];
            // Skip the extra cells
            let east = &mut self.east[layer][1..=nx];
            let north = &mut self.north[layer][1..=nx];
            let fraction = &mut self.fraction[layer][1..=nx];

            let mut limited = 0;
            for i in 0..nx {
                let flow_east = eastward[i] * dy;
                let flow_north = northward[i] * dx;
                let total = flow_east.abs() + flow_north.abs();
                let most = 0.5 * moisture[i] * area_per_second;
                let factor = if total > most { most / total } else { 1.0 };
                limited += (total > most) as u32;
                east[i] = flow_east * factor;
                north[i] = flow_north * factor;
                fraction[i] = share(storage[i], moisture[i]).min(1.0);
            }
            self.limited += limited as usize;

            if settings.periodic {
                for field in [&mut self.east, &mut self.north, &mut self.fraction] {
                    field[layer][0] = field[layer][nx];
                    field[layer][nx + 1] = field[layer][1];
                }
            }
        }
    }
}

/// The flux from the upper to the lower layer in one cell [kg m-2 s-1].
///
/// The layers exchange exactly as much as needed to close the moisture balance: water that came
/// in with the wind, or went out as rain, but doesn't show up in the change of storage. The total
/// of both layers doesn't add up either, because the data are not perfect. This error is divided
/// over the layers in proportion to the moisture in them.
///
/// All arguments per m2 and per second, except the states `s0` and `s1`.
#[inline]
fn vertical_flux(
    s0: Layers<Real>,
    s1: Layers<Real>,
    divergence: Layers<Real>,
    evaporation: Real,
    precipitation: Real,
    timestep: Real,
    kvf: Real,
) -> Real {
    let mean = [(s0[UPPER] + s1[UPPER]) / 2.0, (s0[LOWER] + s1[LOWER]) / 2.0];
    let rain = precipitation * share(mean[UPPER], mean[UPPER] + mean[LOWER]);
    let rain_lower = precipitation * share(mean[LOWER], mean[UPPER] + mean[LOWER]);

    // What is missing in each layer after everything that we know
    let missing_upper = s1[UPPER] - s0[UPPER] + timestep * (divergence[UPPER] + rain);
    let missing_lower =
        s1[LOWER] - s0[LOWER] + timestep * (divergence[LOWER] + rain_lower - evaporation);
    let error_lower = share(s1[LOWER], s1[UPPER] + s1[LOWER]) * (missing_upper + missing_lower);

    // Never empty a layer in one step, also not with the extra mixing (`kvf`)
    let most = mean[UPPER].min(mean[LOWER]) / (kvf + 1.0);
    (missing_lower - error_lower).max(-most).min(most) / timestep
}

/// Tracked water that goes from the upper to the lower layer [kg m-2 s-1], if `down` is the flux
/// of all water, and `fraction` tells which part of the water in each layer is tracked.
#[inline]
fn exchange(down: Real, fraction: Layers<Real>, kvf: Real) -> Real {
    let source = if down >= 0.0 { fraction[UPPER] } else { fraction[LOWER] };
    let mixing = kvf * down.abs() * (fraction[UPPER] - fraction[LOWER]);
    down * source + mixing
}

/// Make tracked water fit in the cell. Returns the new storage, and what was lost and gained.
#[inline]
fn fit(storage: Layers<Real>, moisture: Layers<Real>) -> (Layers<Real>, Real, Real) {
    // What doesn't fit in one layer goes to the other
    let excess_upper = (storage[UPPER] - moisture[UPPER]).max(0.0);
    let excess_lower = (storage[LOWER] - moisture[LOWER]).max(0.0);
    let upper = storage[UPPER] - excess_upper + excess_lower;
    let lower = storage[LOWER] - excess_lower + excess_upper;

    // Fill up negative storage. This adds water that didn't exist
    let gains = (-upper).max(0.0) + (-lower).max(0.0);
    let (upper, lower) = (upper.max(0.0), lower.max(0.0));

    // What still doesn't fit is lost
    let losses = (upper - moisture[UPPER]).max(0.0) + (lower - moisture[LOWER]).max(0.0);
    ([upper.min(moisture[UPPER]), lower.min(moisture[LOWER])], losses, gains)
}

impl Row {
    /// Calculate the vertical flux for each cell. `surroundings`: the row to the north, this row,
    /// and the row to the south.
    fn vertical_flux(
        &mut self,
        surroundings: [&Flow; 3],
        [s0, s1]: [Layers<&[Real]>; 2],
        evaporation: &[Real],
        precipitation: &[Real],
        area: Real,
        settings: &Settings,
    ) {
        let nx = self.down.len();
        let [north, here, south] = surroundings;
        let surface_area = if settings.like_v3 { area } else { 1.0 };
        // Net flow out of the cell, from the flow in the cells around it
        let divergence = |layer: usize, i: usize| {
            let eastward = here.east[layer][i + 2] - here.east[layer][i];
            let northward = north.north[layer][i + 1] - south.north[layer][i + 1];
            (eastward + northward) / (2.0 * area)
        };
        for i in 0..nx {
            self.down[i] = vertical_flux(
                [s0[UPPER][i], s0[LOWER][i]],
                [s1[UPPER][i], s1[LOWER][i]],
                [divergence(UPPER, i), divergence(LOWER, i)],
                evaporation[i] / surface_area,
                precipitation[i] / surface_area,
                settings.timestep,
                settings.kvf,
            );
        }
        if settings.direction == Direction::Backward {
            self.down.iter_mut().for_each(|down| *down = -*down);
        }
    }

    /// Tracked water that comes in with the wind, minus what goes out [kg m-2 s-1].
    ///
    /// The flow through a side is the average of the cells at both sides. It takes along tracked
    /// water from the cell where it comes from (donor cell scheme).
    fn inflow(&mut self, surroundings: [&Flow; 3], area: Real, settings: &Settings) {
        let nx = self.down.len();
        let [north, here, south] = surroundings;
        let half = match settings.direction {
            Direction::Forward => 0.5,
            Direction::Backward => -0.5, // the wind blows the other way
        };
        // Tracked water through a side, positive from cell a to cell b
        let through = |flow_a: Real, flow_b: Real, fraction_a: Real, fraction_b: Real| {
            let flow = half * (flow_a + flow_b);
            flow * if flow > 0.0 { fraction_a } else { fraction_b }
        };
        for layer in [UPPER, LOWER] {
            let inflow = &mut self.inflow[layer][..nx];
            let east = &here.east[layer][..nx + 2];
            let fraction = &here.fraction[layer][..nx + 2];
            let (north_flow, north_fraction) =
                (&north.north[layer][1..=nx], &north.fraction[layer][1..=nx]);
            let (here_flow, here_fraction) = (&here.north[layer][1..=nx], &fraction[1..=nx]);
            let (south_flow, south_fraction) =
                (&south.north[layer][1..=nx], &south.fraction[layer][1..=nx]);

            for i in 0..nx {
                // The rows have an extra cell: `i` is west of this cell, `i + 2` is east of it
                let west_side = through(east[i], east[i + 1], fraction[i], fraction[i + 1]);
                let east_side = through(east[i + 1], east[i + 2], fraction[i + 1], fraction[i + 2]);
                let south_side =
                    through(south_flow[i], here_flow[i], south_fraction[i], here_fraction[i]);
                let north_side =
                    through(here_flow[i], north_flow[i], here_fraction[i], north_fraction[i]);
                inflow[i] = (west_side - east_side + south_side - north_side) / area;
            }
        }
    }

    /// Move the tracked water, and add up the results.
    fn update(
        &mut self,
        fraction: &Layers<Vec<Real>>,
        [s0, s1]: [Layers<&[Real]>; 2],
        evaporation: &[Real],
        precipitation: &[Real],
        mask: Option<&[Real]>,
        settings: &Settings,
    ) {
        let nx = self.down.len();
        let dt = settings.timestep;
        let forward = settings.direction == Direction::Forward;
        let (from, to) = if forward { (s0, s1) } else { (s1, s0) };
        let Row { storage, tracked, tagged, losses, gains, down, inflow } = self;
        let ([storage_upper, storage_lower], [tracked_upper, tracked_lower]) = (storage, tracked);
        let fraction = [&fraction[UPPER][1..=nx], &fraction[LOWER][1..=nx]];

        for i in 0..nx {
            let tag = mask.map_or(0.0, |mask| mask[i]);
            let fraction = [fraction[UPPER][i], fraction[LOWER][i]];

            // Rain comes from both layers, evaporation goes into the lower layer
            let moisture = from[UPPER][i] + from[LOWER][i];
            let rain = [
                precipitation[i] * share(from[UPPER][i], moisture),
                precipitation[i] * share(from[LOWER][i], moisture),
            ];
            let evaporation = [0.0, evaporation[i]];
            let (source, sink) = if forward { (evaporation, rain) } else { (rain, evaporation) };

            let out = [sink[UPPER] * fraction[UPPER], sink[LOWER] * fraction[LOWER]];
            let exchange = exchange(down[i], fraction, settings.kvf);
            let upper = inflow[UPPER][i] - exchange + tag * source[UPPER] - out[UPPER];
            let lower = inflow[LOWER][i] + exchange + tag * source[LOWER] - out[LOWER];
            let (stored, lost, gained) = fit(
                [storage_upper[i] + dt * upper, storage_lower[i] + dt * lower],
                [to[UPPER][i], to[LOWER][i]],
            );

            storage_upper[i] = stored[UPPER];
            storage_lower[i] = stored[LOWER];
            tracked_upper[i] += dt * out[UPPER];
            tracked_lower[i] += dt * out[LOWER];
            tagged[i] += dt * tag * (source[UPPER] + source[LOWER]);
            losses[i] += lost;
            gains[i] += gained;
        }
    }

    /// Water at the edge of the domain is lost.
    fn empty_edge(&mut self, whole_row: bool, periodic: bool) {
        let nx = self.down.len();
        let mut empty = |i: usize| {
            self.losses[i] += self.storage[UPPER][i] + self.storage[LOWER][i];
            self.storage[UPPER][i] = 0.0;
            self.storage[LOWER][i] = 0.0;
        };
        if whole_row {
            (0..nx).for_each(empty);
        } else if !periodic {
            empty(0);
            empty(nx - 1);
        }
    }
}
