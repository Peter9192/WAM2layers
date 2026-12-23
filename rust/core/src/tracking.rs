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
//! 3. [`inflow`] and [`exchange`]: move tracked water along with the fluxes;
//! 4. [`divide_rain`] and [`update`]: rain and evaporation, and add everything up;
//! 5. [`fit`]: tracked water can't be negative, or more than all the water in a cell.
//!
//! The formulas are in functions for a single cell. The functions that loop over a row take what
//! they change as separate arguments, so that the compiler knows that these don't overlap, and can
//! calculate several cells at the same time (SIMD). That makes a step about twice as fast.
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
    /// Work space: the vertical flux, and what goes in and out of each layer [kg m-2 s-1].
    down: Vec<Real>,
    inflow: Layers<Vec<Real>>,
    source: Layers<Vec<Real>>,
    sink: Layers<Vec<Real>>,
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
            source: [field(), field()],
            sink: [field(), field()],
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
        let rows_at_once = (10_000 / nx).max(1);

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
        let nothing = vec![0.0; nx];
        rows.par_iter_mut().enumerate().with_min_len(rows_at_once).for_each(|(j, row)| {
            let surroundings = [&flows[j], &flows[j + 1], &flows[j + 2]];
            let states = [row_of(s0, j, nx), row_of(s1, j, nx)];
            let cells = j * nx..(j + 1) * nx;
            let evaporation = &fluxes.evaporation[cells.clone()];
            let precipitation = &fluxes.precipitation[cells.clone()];
            let area = grid.area[j] as Real;

            let mask = mask.map_or(&nothing[..], |mask| &mask[cells]);
            row.step(surroundings, states, [evaporation, precipitation], mask, area, settings);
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
    let rain_upper = precipitation * share(mean[UPPER], mean[UPPER] + mean[LOWER]);
    let rain_lower = precipitation - rain_upper;

    // What is missing in each layer after everything that we know
    let missing_upper = s1[UPPER] - s0[UPPER] + timestep * (divergence[UPPER] + rain_upper);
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

    // Tiny amounts mean nothing (one molecule per m2 is 3e-26 kg), but numbers below 1e-38 are
    // very slow to calculate with. Without this, a run for two weeks takes 25% longer.
    let clean = |x: Real| if x.abs() < 1e-20 { 0.0 } else { x };
    let (upper, lower) = (clean(upper), clean(lower));

    // Fill up negative storage. This adds water that didn't exist
    let gains = (-upper).max(0.0) + (-lower).max(0.0);
    let (upper, lower) = (upper.max(0.0), lower.max(0.0));

    // What still doesn't fit is lost
    let losses = (upper - moisture[UPPER]).max(0.0) + (lower - moisture[LOWER]).max(0.0);
    ([upper.min(moisture[UPPER]), lower.min(moisture[LOWER])], losses, gains)
}

impl Row {
    /// Move the tracked water in this row, and add up the results.
    ///
    /// `surroundings`: the row to the north, this row, and the row to the south.
    fn step(
        &mut self,
        surroundings: [&Flow; 3],
        [s0, s1]: [Layers<&[Real]>; 2],
        [evaporation, precipitation]: [&[Real]; 2],
        mask: &[Real],
        area: Real,
        settings: &Settings,
    ) {
        let forward = settings.direction == Direction::Forward;
        let (from, to) = if forward { (s0, s1) } else { (s1, s0) };
        let cells = 1..self.down.len() + 1; // without the extra cells
        let fraction = surroundings[1].fraction.each_ref().map(|field| &field[cells.clone()]);

        // The vertical flux follows from what the wind brings in and takes away
        let [divergence_upper, divergence_lower] = &mut self.inflow; // borrow some work space
        divergence(divergence_upper, surroundings, UPPER, area);
        divergence(divergence_lower, surroundings, LOWER, area);
        let divergence = [&divergence_upper[..], &divergence_lower[..]];
        let scale = if settings.like_v3 { 1.0 / area } else { 1.0 };
        let surface = [evaporation, precipitation];
        vertical_fluxes(&mut self.down, [s0, s1], divergence, surface, scale, settings);

        // What goes in and out through the sides, between the layers, and through the surface
        for layer in [UPPER, LOWER] {
            inflow(&mut self.inflow[layer], surroundings, layer, area, forward);
        }
        exchanges(&mut self.down, fraction, settings.kvf, forward);
        let (rain, evaporated) = if forward {
            (&mut self.sink, &mut self.source)
        } else {
            (&mut self.source, &mut self.sink)
        };
        let [rain_upper, rain_lower] = rain;
        divide_rain(rain_upper, rain_lower, precipitation, from);
        evaporated[LOWER].copy_from_slice(evaporation); // `evaporated[UPPER]` is always 0

        for (layer, sign) in [(UPPER, -1.0), (LOWER, 1.0)] {
            let changes = Changes {
                inflow: &self.inflow[layer],
                exchange: (&self.down, sign),
                source: &self.source[layer],
                mask,
                sink: &self.sink[layer],
                fraction: fraction[layer],
                timestep: settings.timestep,
            };
            let (storage, tracked) = (&mut self.storage[layer], &mut self.tracked[layer]);
            update(storage, tracked, &mut self.tagged, changes);
        }
        let [upper, lower] = &mut self.storage;
        fit_row(upper, lower, &mut self.losses, &mut self.gains, to);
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

/// Net flow of all water out of each cell [kg m-2 s-1], from the flow in the cells around it.
fn divergence(divergence: &mut [Real], surroundings: [&Flow; 3], layer: usize, area: Real) {
    let n = divergence.len();
    let [north, here, south] = surroundings;
    // The rows have an extra cell: 0 is west of the first cell, and 2 is east of it
    let (west, east) = (&here.east[layer][0..n], &here.east[layer][2..n + 2]);
    let (north, south) = (&north.north[layer][1..=n], &south.north[layer][1..=n]);
    let per_area = 0.5 / area;
    for i in 0..n {
        divergence[i] = (east[i] - west[i] + north[i] - south[i]) * per_area;
    }
}

/// [`vertical_flux`] for each cell.
fn vertical_fluxes(
    down: &mut [Real],
    [s0, s1]: [Layers<&[Real]>; 2],
    divergence: Layers<&[Real]>,
    [evaporation, precipitation]: [&[Real]; 2],
    scale: Real,
    settings: &Settings,
) {
    let n = down.len();
    // Taking `n` values shows the compiler that `i` always exists
    let (s0_upper, s0_lower) = (&s0[UPPER][..n], &s0[LOWER][..n]);
    let (s1_upper, s1_lower) = (&s1[UPPER][..n], &s1[LOWER][..n]);
    let (divergence_upper, divergence_lower) = (&divergence[UPPER][..n], &divergence[LOWER][..n]);
    let (evaporation, precipitation) = (&evaporation[..n], &precipitation[..n]);
    for i in 0..n {
        down[i] = vertical_flux(
            [s0_upper[i], s0_lower[i]],
            [s1_upper[i], s1_lower[i]],
            [divergence_upper[i], divergence_lower[i]],
            evaporation[i] * scale,
            precipitation[i] * scale,
            settings.timestep,
            settings.kvf,
        );
    }
}

/// Tracked water that comes in with the wind, minus what goes out [kg m-2 s-1].
///
/// The flow through a side is the average of the cells at both sides. It takes along tracked
/// water from the cell where it comes from (donor cell scheme).
fn inflow(inflow: &mut [Real], surroundings: [&Flow; 3], layer: usize, area: Real, forward: bool) {
    let n = inflow.len();
    let [north, here, south] = surroundings;
    let (west_flow, west_fraction) = (&here.east[layer][0..n], &here.fraction[layer][0..n]);
    let (here_flow, fraction) = (&here.east[layer][1..=n], &here.fraction[layer][1..=n]);
    let (east_flow, east_fraction) = (&here.east[layer][2..n + 2], &here.fraction[layer][2..n + 2]);
    let (north_flow, north_fraction) = (&north.north[layer][1..=n], &north.fraction[layer][1..=n]);
    let here_flow_north = &here.north[layer][1..=n];
    let (south_flow, south_fraction) = (&south.north[layer][1..=n], &south.fraction[layer][1..=n]);

    // When tracking backward, the wind blows the other way
    let half = if forward { 0.5 } else { -0.5 };
    // Tracked water through a side, positive from cell a to cell b
    let through = |flow_a: Real, flow_b: Real, fraction_a: Real, fraction_b: Real| {
        let flow = half * (flow_a + flow_b);
        flow * if flow > 0.0 { fraction_a } else { fraction_b }
    };
    let per_area = 1.0 / area;
    for i in 0..n {
        let from_west = through(west_flow[i], here_flow[i], west_fraction[i], fraction[i]);
        let to_east = through(here_flow[i], east_flow[i], fraction[i], east_fraction[i]);
        let from_south = through(south_flow[i], here_flow_north[i], south_fraction[i], fraction[i]);
        let to_north = through(here_flow_north[i], north_flow[i], fraction[i], north_fraction[i]);
        inflow[i] = (from_west - to_east + from_south - to_north) * per_area;
    }
}

/// Replace the flux of all water by the flux of tracked water: [`exchange`] for each cell.
fn exchanges(down: &mut [Real], fraction: Layers<&[Real]>, kvf: Real, forward: bool) {
    let n = down.len();
    let (upper, lower) = (&fraction[UPPER][..n], &fraction[LOWER][..n]);
    let sign = if forward { 1.0 } else { -1.0 };
    for i in 0..n {
        down[i] = exchange(sign * down[i], [upper[i], lower[i]], kvf);
    }
}

/// Rain comes from both layers, in proportion to the moisture in them.
fn divide_rain(
    rain_upper: &mut [Real],
    rain_lower: &mut [Real],
    precipitation: &[Real],
    moisture: Layers<&[Real]>,
) {
    let n = rain_upper.len();
    let rain_lower = &mut rain_lower[..n];
    let precipitation = &precipitation[..n];
    let (upper, lower) = (&moisture[UPPER][..n], &moisture[LOWER][..n]);
    for i in 0..n {
        rain_upper[i] = precipitation[i] * share(upper[i], upper[i] + lower[i]);
        rain_lower[i] = precipitation[i] - rain_upper[i];
    }
}

/// Everything that changes the tracked water in one layer [kg m-2 s-1].
struct Changes<'a> {
    inflow: &'a [Real],
    /// The flux of tracked water between the layers, and if it goes in (1) or out (-1).
    exchange: (&'a [Real], Real),
    /// All water that comes in through the surface, and which part of it is tagged.
    source: &'a [Real],
    mask: &'a [Real],
    /// All water that goes out through the surface, and which part of it is tracked.
    sink: &'a [Real],
    fraction: &'a [Real],
    timestep: Real,
}

/// Change the storage in one layer, and add up what was tracked and tagged.
fn update(storage: &mut [Real], tracked: &mut [Real], tagged: &mut [Real], changes: Changes) {
    let n = storage.len();
    let (tracked, tagged) = (&mut tracked[..n], &mut tagged[..n]);
    let (inflow, exchange) = (&changes.inflow[..n], &changes.exchange.0[..n]);
    let (source, mask) = (&changes.source[..n], &changes.mask[..n]);
    let (sink, fraction) = (&changes.sink[..n], &changes.fraction[..n]);
    let (sign, dt) = (changes.exchange.1, changes.timestep);
    for i in 0..n {
        let tag = source[i] * mask[i];
        let out = sink[i] * fraction[i];
        storage[i] += dt * (inflow[i] + sign * exchange[i] + tag - out);
        tracked[i] += dt * out;
        tagged[i] += dt * tag;
    }
}

/// [`fit`] for each cell.
fn fit_row(
    upper: &mut [Real],
    lower: &mut [Real],
    losses: &mut [Real],
    gains: &mut [Real],
    moisture: Layers<&[Real]>,
) {
    let n = upper.len();
    let (lower, losses, gains) = (&mut lower[..n], &mut losses[..n], &mut gains[..n]);
    let (moisture_upper, moisture_lower) = (&moisture[UPPER][..n], &moisture[LOWER][..n]);
    for i in 0..n {
        let moisture = [moisture_upper[i], moisture_lower[i]];
        let (storage, lost, gained) = fit([upper[i], lower[i]], moisture);
        (upper[i], lower[i]) = (storage[UPPER], storage[LOWER]);
        losses[i] += lost;
        gains[i] += gained;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Real, b: Real) -> bool {
        (a - b).abs() < 1e-5
    }

    /// Without wind, rain and evaporation: 2 mm disappeared from the upper layer, and the lower
    /// layer gained 1 mm. The missing 1 mm is an error in the data, that we divide over the layers
    /// in proportion to the final moisture (8 and 7 mm): 1 + 7/15 mm went down.
    #[test]
    fn vertical_flux_closes_the_balance() {
        let flux = vertical_flux([10.0, 6.0], [8.0, 7.0], [0.0; 2], 0.0, 0.0, 1.0, 0.0);
        assert!(close(flux, 1.0 + 7.0 / 15.0), "{flux}");
    }

    /// Rain and evaporation as large as the moisture that disappears or appears: nothing needs to
    /// go up or down. The rain comes from both layers in proportion to the mean moisture.
    #[test]
    fn rain_and_evaporation_count_in_the_balance() {
        // Upper and lower layer both lose 10%
        let flux = vertical_flux([10.0, 20.0], [9.0, 18.0], [0.0; 2], 0.0, 0.3, 10.0, 0.0);
        assert!(close(flux, 0.0), "{flux}");
        let flux = vertical_flux([10.0, 20.0], [10.0, 23.0], [0.0; 2], 0.3, 0.0, 10.0, 0.0);
        assert!(close(flux, 0.0), "{flux}");
    }

    /// At most the mean moisture of the emptiest layer, divided by 1 + kvf.
    #[test]
    fn vertical_flux_is_limited() {
        let down = vertical_flux([20.0, 2.0], [4.0, 6.0], [0.0; 2], 0.0, 0.0, 2.0, 3.0);
        assert!(close(down, 4.0 / 4.0 / 2.0), "{down}");
        let up = vertical_flux([2.0, 20.0], [6.0, 4.0], [0.0; 2], 0.0, 0.0, 2.0, 3.0);
        assert!(close(up, -4.0 / 4.0 / 2.0), "{up}");
    }

    #[test]
    fn exchange_takes_tracked_water_from_the_source_layer() {
        assert!(close(exchange(2.0, [0.5, 0.1], 0.0), 1.0)); // down
        assert!(close(exchange(-2.0, [0.5, 0.1], 0.0), -0.2)); // up
        assert!(close(exchange(-2.0, [0.5, 0.1], 3.0), -0.2 + 3.0 * 2.0 * 0.4));
        // mixing
    }

    #[test]
    fn tracked_water_fits_in_the_cell() {
        // Excess moves to the other layer
        let (storage, losses, gains) = fit([5.0, 1.0], [3.0, 10.0]);
        assert_eq!((storage, losses, gains), ([3.0, 3.0], 0.0, 0.0));
        // What doesn't fit there either is lost
        let (storage, losses, gains) = fit([5.0, 9.0], [3.0, 10.0]);
        assert_eq!((storage, losses, gains), ([3.0, 10.0], 1.0, 0.0));
        // Negative storage is filled up
        let (storage, losses, gains) = fit([-1.0, 2.0], [3.0, 10.0]);
        assert_eq!((storage, losses, gains), ([0.0, 2.0], 0.0, 1.0));
    }
}
