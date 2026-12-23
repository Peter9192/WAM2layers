//! The second stage: track moisture through a period, and write the results.

use crate::calendar::{Time, SECOND};
use crate::config::{Config, Region};
use crate::files::Files;
use crate::grid::Selection;
use crate::netcdf::{Reader, VariableInfo, Writer};
use crate::preprocess::VARIABLES;
use crate::tracking::{Direction, Fluxes, Results, Settings, State, Tracker, LOWER, UPPER};
use crate::{fail, Real, Result};
use rayon::prelude::*;
use std::sync::Arc;

/// Everything that is known about one moment.
struct Moment {
    time: Time,
    state: State,
    fluxes: Fluxes,
}

/// A run of the model. Call [`Experiment::advance`] until it is finished.
pub struct Experiment {
    pub config: Config,
    pub tracker: Tracker,
    files: Arc<dyn Files>,
    selection: Selection,
    /// Which part of each cell to tag.
    pub mask: Vec<Real>,
    /// The end of the last step: the start of the next one.
    pub time: Time,
    /// The last moments that were read.
    moments: Vec<Arc<Moment>>,
    totals: Totals,
}

/// What happened in a call to [`Experiment::advance`].
#[derive(Debug, Default)]
pub struct Progress {
    pub finished: bool,
    /// The file that was written, if any, and a summary for the log.
    pub output: Option<(String, String)>,
}

impl Experiment {
    pub fn new(config: Config, files: Arc<dyn Files>) -> Result<Experiment> {
        let backward = config.direction == Direction::Backward;
        let (start, end) = config.tracking_period;
        let time = if backward { end } else { start };

        let first = Reader::open(&*files, &config.preprocessed_file(time), config.calendar)?;
        let (latitude, longitude) = first.coordinates()?;
        let selection = Selection::new(&latitude, &longitude, config.tracking_domain)?;
        let mask = match &config.tagging_region {
            Region::Box(region) => selection.grid.mask(region),
            Region::File(name) if name.ends_with(".shp") => {
                fail!("Shapefiles are not supported: convert {name} to a netCDF file with a mask")
            }
            Region::File(name) => {
                let file = Reader::open(&*files, name, config.calendar)?;
                if file.coordinates()? != (latitude, longitude) {
                    fail!("The grid of {name} differs from the grid of the input data");
                }
                file.field(&file.only_field()?, None, None, &selection)?
            }
        };
        let settings = Settings {
            direction: config.direction,
            timestep: config.timestep as Real,
            kvf: config.kvf as Real,
            periodic: config.periodic_boundary,
            like_v3: config.like_v3,
        };
        let mut tracker = Tracker::new(selection.grid.clone(), settings);
        if config.restart {
            let name = config.output_file(time);
            let file = Reader::open(&*files, &name, config.calendar)?;
            // Output files only have the selected part of the grid
            let (latitude, longitude) = file.coordinates()?;
            let all = Selection::new(&latitude, &longitude, config.tracking_domain)?;
            if all.grid != selection.grid {
                fail!("The grid of {name} differs from the grid of this experiment");
            }
            let read = |name: &str| file.field(name, None, None, &all);
            tracker
                .set_storage(&[read("s_track_upper_restart")?, read("s_track_lower_restart")?])?;
        }
        Ok(Experiment {
            config,
            tracker,
            files,
            selection,
            mask,
            time,
            moments: Vec::new(),
            totals: Totals::default(),
        })
    }

    /// Take one time step, and write a file if it's time for output.
    pub fn advance(&mut self) -> Result<Progress> {
        let step = self.config.timestep * SECOND;
        let (start, end) = self.config.tracking_period;
        let backward = self.config.direction == Direction::Backward;
        let (t0, t1) =
            if backward { (self.time - step, self.time) } else { (self.time, self.time + step) };
        if t0 < start || t1 > end {
            return Ok(Progress { finished: true, output: None });
        }

        let s0 = self.state_at(t0)?;
        let s1 = self.state_at(t1)?;
        let fluxes = self.fluxes_at(t0 + step / 2)?;
        let (tagging_start, tagging_end) = self.config.tagging_period;
        let tagging = tagging_start <= self.time && self.time <= tagging_end;
        self.tracker.step(&s0, &s1, &fluxes, tagging.then_some(&self.mask))?;

        self.time = if backward { t0 } else { t1 };
        let finished = if backward { t0 - step < start } else { t1 + step > end };
        let output = if finished || self.time % self.config.output_frequency == 0 {
            Some(self.write()?)
        } else {
            None
        };
        Ok(Progress { finished, output })
    }

    /// Run until the end.
    pub fn run(&mut self, mut report: impl FnMut(&str, &str)) -> Result<()> {
        loop {
            let progress = self.advance()?;
            if let Some((file, summary)) = &progress.output {
                report(file, summary);
            }
            if progress.finished {
                return Ok(());
            }
        }
    }

    /// What was tracked in each cell since the start [kg m-2]: evaporation when tracking backward,
    /// precipitation when tracking forward.
    pub fn tracked_so_far(&self) -> Vec<Real> {
        add_layers(&self.tracker.results().tracked, &self.totals.field)
    }

    fn state_at(&mut self, time: Time) -> Result<State> {
        let (a, b, weight) = self.moments_around(time)?;
        Ok(mix_layers(&a.state, &b.state, weight))
    }

    fn fluxes_at(&mut self, time: Time) -> Result<Fluxes> {
        let (a, b, weight) = self.moments_around(time)?;
        let (a, b) = (&a.fluxes, &b.fluxes);
        Ok(Fluxes {
            eastward: mix_layers(&a.eastward, &b.eastward, weight),
            northward: mix_layers(&a.northward, &b.northward, weight),
            evaporation: mix(&a.evaporation, &b.evaporation, weight),
            precipitation: mix(&a.precipitation, &b.precipitation, weight),
        })
    }

    /// The input fields before and after `time`, and the weight of the second for interpolation.
    fn moments_around(&mut self, time: Time) -> Result<(Arc<Moment>, Arc<Moment>, Real)> {
        let frequency = self.config.input_frequency;
        let before = time.div_euclid(frequency) * frequency;
        let a = self.moment(before)?;
        if time == before {
            return Ok((a.clone(), a, 0.0)); // don't read the next one: it may not exist
        }
        let weight = (time - before) as Real / frequency as Real;
        Ok((a, self.moment(before + frequency)?, weight))
    }

    /// Read a moment, or take it from memory: several time steps need the same data.
    fn moment(&mut self, time: Time) -> Result<Arc<Moment>> {
        if let Some(moment) = self.moments.iter().find(|moment| moment.time == time) {
            return Ok(moment.clone());
        }
        let name = self.config.preprocessed_file(time);
        let file = Reader::open(&*self.files, &name, self.config.calendar)?;
        let read =
            |(name, _, _): &VariableInfo| file.field(name, Some(time), None, &self.selection);
        let fields: Result<Vec<_>> = VARIABLES.par_iter().map(read).collect();
        // The order of `VARIABLES`
        let [fx_upper, fx_lower, fy_upper, fy_lower, s_upper, s_lower, evap, precip] =
            fields?.try_into().expect("eight fields");
        let moment = Arc::new(Moment {
            time,
            state: [s_upper, s_lower],
            fluxes: Fluxes {
                eastward: [fx_upper, fx_lower],
                northward: [fy_upper, fy_lower],
                evaporation: evap,
                precipitation: precip,
            },
        });
        // A step needs three moments at most, if it crosses the time of an input field
        if self.moments.len() == 3 {
            self.moments.remove(0);
        }
        self.moments.push(moment.clone());
        Ok(moment)
    }

    /// Write the results since the last output. Returns the name of the file and a summary.
    fn write(&mut self) -> Result<(String, String)> {
        let results = self.tracker.results();
        let state = "tracked moisture in the air at the output time (to restart from)";
        let mut fields: Vec<(VariableInfo, &[Real])> = vec![
            (("s_track_upper_restart", "kg m-2", state), &results.storage[UPPER]),
            (("s_track_lower_restart", "kg m-2", state), &results.storage[LOWER]),
            (
                (
                    "losses",
                    "kg m-2",
                    "tracked moisture that left the domain, or didn't fit in a cell",
                ),
                &results.losses,
            ),
            (
                ("gains", "kg m-2", "tracked moisture added to prevent negative values"),
                &results.gains,
            ),
        ];
        if self.config.direction == Direction::Backward {
            fields.push((
                ("e_track", "kg m-2", "evaporation that becomes tagged precipitation"),
                &results.tracked[LOWER],
            ));
            fields.push((("tagged_precip", "kg m-2", "tagged precipitation"), &results.tagged));
        } else {
            fields.push((
                (
                    "p_track_upper",
                    "kg m-2",
                    "precipitation of tagged evaporation, from the upper layer",
                ),
                &results.tracked[UPPER],
            ));
            fields.push((
                (
                    "p_track_lower",
                    "kg m-2",
                    "precipitation of tagged evaporation, from the lower layer",
                ),
                &results.tracked[LOWER],
            ));
            fields.push((("tagged_evap", "kg m-2", "tagged evaporation"), &results.tagged));
        }
        let (information, values): (Vec<_>, Vec<_>) = fields.into_iter().unzip();
        let name = self.config.output_file(self.time);
        let attributes = [
            ("title", "WAM2layers tracking output"),
            ("Conventions", "CF-1.6"),
            ("WAM2layers_config", &self.config.text),
        ];
        let writer = Writer::create(
            &*self.files,
            &name,
            &self.tracker.grid,
            self.config.calendar,
            1,
            &information,
            &attributes,
        )?;
        let period = self.config.output_frequency;
        let other = match self.config.direction {
            Direction::Forward => self.time - period,
            Direction::Backward => self.time + period,
        };
        writer.append(self.time, (other, self.time), &values)?;

        let time = self.config.calendar.format(self.time);
        let summary = self.totals.add(&results, &self.tracker);
        self.tracker.reset();
        Ok((name, format!("{time}: {summary}")))
    }
}

/// The sum of both layers and an earlier total, which is empty at the start.
fn add_layers(layers: &State, earlier: &[Real]) -> Vec<Real> {
    let earlier = earlier.iter().copied().chain(std::iter::repeat(0.0));
    let layers = layers[UPPER].iter().zip(&layers[LOWER]);
    layers.zip(earlier).map(|((upper, lower), earlier)| upper + lower + earlier).collect()
}

/// Interpolate linearly: `weight` is 0 for `a`, and 1 for `b`.
fn mix(a: &[Real], b: &[Real], weight: Real) -> Vec<Real> {
    a.iter().zip(b).map(|(a, b)| a + weight * (b - a)).collect()
}

fn mix_layers(a: &State, b: &State, weight: Real) -> State {
    [mix(&a[UPPER], &b[UPPER], weight), mix(&a[LOWER], &b[LOWER], weight)]
}

/// Totals since the start of the experiment, weighted by area, to check the moisture balance.
#[derive(Default)]
struct Totals {
    /// Tracked water in each cell, until the last output.
    field: Vec<Real>,
    tagged: f64,
    tracked: f64,
    left_domain: f64,
    lost: f64,
    gained: f64,
}

impl Totals {
    fn add(&mut self, results: &Results, tracker: &Tracker) -> String {
        let (ny, nx) = (tracker.grid.rows(), tracker.grid.columns());
        let total = |field: &[Real]| -> f64 {
            let rows = field.chunks(nx).zip(&tracker.grid.area);
            rows.map(|(row, area)| area * row.iter().map(|&x| x as f64).sum::<f64>()).sum()
        };
        let mut interior = results.losses.clone();
        for (index, value) in interior.iter_mut().enumerate() {
            let (j, i) = (index / nx, index % nx);
            let side = !tracker.settings.periodic && (i == 0 || i == nx - 1);
            if j == 0 || j == ny - 1 || side {
                *value = 0.0;
            }
        }
        let lost = total(&interior);
        self.field = add_layers(&results.tracked, &self.field);
        self.tagged += total(&results.tagged);
        self.tracked += total(&results.tracked[UPPER]) + total(&results.tracked[LOWER]);
        self.left_domain += total(&results.losses) - lost;
        self.lost += lost;
        self.gained += total(&results.gains);
        let in_air = total(&results.storage[UPPER]) + total(&results.storage[LOWER]);

        let percent =
            |amount: f64| if self.tagged > 0.0 { 100.0 * amount / self.tagged } else { 0.0 };
        let sum = self.tracked + in_air + self.left_domain + self.lost - self.gained;
        format!(
            "{:.2}% tracked, {:.2}% in the air, {:.2}% left the domain, {:.2}% lost, {:.2}% \
             gained, balance {:.2}%. Wind limited in {:.1}% of the cells.",
            percent(self.tracked),
            percent(in_air),
            percent(self.left_domain),
            percent(self.lost),
            percent(self.gained),
            percent(sum),
            100.0 * results.limited
        )
    }
}
