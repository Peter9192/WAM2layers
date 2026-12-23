//! The same physics as `tracking/core.py` and `bmi/tracker.py`, cell by cell.

use std::collections::HashMap;

pub struct Settings {
    pub timestep: f64,
    pub end_time: f64,
    pub forward: bool,
    pub kvf: f64,
    pub periodic: bool,
}

/// Short name, BMI name, whether it is an input, whether it is an output, whether it
/// is a scalar. The names should be the same as in `bmi/variables.py`.
#[rustfmt::skip]
pub const VARIABLES: [(&str, &str, bool, bool, bool); 20] = [
    ("s_upper_start", "atmosphere_layer~upper_water__start-of-step_mass-per-area", true, false, false),
    ("s_lower_start", "atmosphere_layer~lower_water__start-of-step_mass-per-area", true, false, false),
    ("s_upper_end", "atmosphere_layer~upper_water__end-of-step_mass-per-area", true, false, false),
    ("s_lower_end", "atmosphere_layer~lower_water__end-of-step_mass-per-area", true, false, false),
    ("fx_upper", "atmosphere_layer~upper_water__eastward_mass_transport", true, false, false),
    ("fy_upper", "atmosphere_layer~upper_water__northward_mass_transport", true, false, false),
    ("fx_lower", "atmosphere_layer~lower_water__eastward_mass_transport", true, false, false),
    ("fy_lower", "atmosphere_layer~lower_water__northward_mass_transport", true, false, false),
    ("precip", "atmosphere_water__precipitation_mass_flux", true, false, false),
    ("evap", "land_surface_water__evaporation_mass_flux", true, false, false),
    ("tag", "atmosphere_water~entering__tagged_fraction", true, false, false),
    ("s_track_upper", "atmosphere_layer~upper_water~tagged__mass-per-area", true, true, false),
    ("s_track_lower", "atmosphere_layer~lower_water~tagged__mass-per-area", true, true, false),
    ("entered", "atmosphere_water~tagged~entering__cumulative_mass", false, true, false),
    ("left_upper", "atmosphere_layer~upper_water~tagged~leaving__cumulative_mass", false, true, false),
    ("left_lower", "atmosphere_layer~lower_water~tagged~leaving__cumulative_mass", false, true, false),
    ("losses", "atmosphere_water~tagged~lost__cumulative_mass", false, true, false),
    ("gains", "atmosphere_water~tagged~gained__cumulative_mass", false, true, false),
    ("limited_fraction", "model_grid~flux-limited__area_fraction", false, true, true),
    ("strongest_limit", "model_flux-limiter__min_of_factor", false, true, true),
];

pub struct Tracker {
    pub settings: Settings,
    pub time: f64,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub values: HashMap<&'static str, Vec<f64>>,
    area: Vec<f64>, // per latitude, m2
    dx: Vec<f64>,   // per latitude, m
    dy: f64,        // m
}

/// Horizontal transport in one layer, in kg s-1 per grid cell.
struct Transport {
    fx: Vec<f64>,
    fy: Vec<f64>,
}

impl Tracker {
    pub fn new(settings: Settings, x: Vec<f64>, y: Vec<f64>) -> Self {
        let size = x.len() * y.len();
        let values = VARIABLES
            .iter()
            .map(|&(key, .., scalar)| (key, vec![0.0; if scalar { 1 } else { size }]))
            .collect();

        let metre_per_degree = 111089.56;
        let radius: f64 = 6.371e6;
        let (dx_deg, dy_deg) = ((x[1] - x[0]).abs(), (y[1] - y[0]).abs());
        let sin = |lat: f64| lat.clamp(-90.0, 90.0).to_radians().sin();
        let cos = |lat: f64| lat.to_radians().cos();
        let area = y
            .iter()
            .map(|lat| {
                let height = (sin(lat + 0.5 * dx_deg) - sin(lat - 0.5 * dx_deg)).abs();
                dx_deg.to_radians() * radius * radius * height
            })
            .collect();
        let dx = y
            .iter()
            .map(|lat| {
                0.5 * dx_deg * metre_per_degree * (cos(lat + dx_deg / 2.0) + cos(lat - dx_deg / 2.0))
            })
            .collect();
        Tracker { settings, time: 0.0, x, y, values, area, dx, dy: dy_deg * metre_per_degree }
    }

    /// Reduce the fluxes where more water would leave a cell than there is.
    fn limited_transport(&self, layer: &str, lowest: &mut [f64]) -> Transport {
        let nx = self.x.len();
        let get = |name: &str| &self.values[format!("{name}_{layer}").as_str()];
        let (fx_in, fy_in, s) = (get("fx"), get("fy"), &self.values[format!("s_{layer}_start").as_str()]);
        let mut out = Transport { fx: vec![0.0; s.len()], fy: vec![0.0; s.len()] };
        for c in 0..s.len() {
            let row = c / nx;
            let (fx, fy) = (fx_in[c] * self.dy, fy_in[c] * self.dx[row]);
            let outflow = (fx.abs() + fy.abs()) * self.settings.timestep;
            let limit = 0.5 * s[c] * self.area[row];
            let factor = if outflow > limit { limit / outflow } else { 1.0 };
            lowest[c] = lowest[c].min(factor);
            out.fx[c] = fx * factor;
            out.fy[c] = fy * factor;
        }
        out
    }

    fn divergence(&self, f: &Transport, row: usize, col: usize) -> f64 {
        let (nx, ny) = (self.x.len(), self.y.len());
        let c = row * nx + col;
        let dfx = match col {
            0 if self.settings.periodic => 0.5 * (f.fx[c + 1] - f.fx[c + nx - 1]),
            0 => f.fx[c + 1] - f.fx[c],
            _ if col == nx - 1 && self.settings.periodic => 0.5 * (f.fx[c + 1 - nx] - f.fx[c - 1]),
            _ if col == nx - 1 => f.fx[c] - f.fx[c - 1],
            _ => 0.5 * (f.fx[c + 1] - f.fx[c - 1]),
        };
        let dfy = match row {
            0 => f.fy[c + nx] - f.fy[c],
            _ if row == ny - 1 => f.fy[c] - f.fy[c - nx],
            _ => 0.5 * (f.fy[c + nx] - f.fy[c - nx]),
        };
        dfx - dfy // latitude decreases
    }

    /// Donor cell scheme: how much tracer each cell gains, in kg s-1.
    fn advection(&self, s: &[f64], f: &Transport, sign: f64) -> Vec<f64> {
        let (nx, ny) = (self.x.len(), self.y.len());
        let periodic = self.settings.periodic;
        let mut gain = vec![0.0; s.len()];
        for row in 1..ny - 1 {
            for col in 0..(if periodic { nx } else { nx - 1 }) {
                let (west, east) = (row * nx + col, row * nx + (col + 1) % nx);
                let flux = sign * 0.5 * (f.fx[west] + f.fx[east]);
                let moved = flux * if flux > 0.0 { s[west] } else { s[east] };
                gain[west] -= moved;
                gain[east] += moved;
            }
        }
        let columns = if periodic { 0..nx } else { 1..nx - 1 };
        for row in 0..ny - 1 {
            for col in columns.clone() {
                let (north, south) = (row * nx + col, (row + 1) * nx + col);
                let flux = sign * 0.5 * (f.fy[north] + f.fy[south]);
                let moved = flux * if flux > 0.0 { s[south] } else { s[north] };
                gain[south] -= moved;
                gain[north] += moved;
            }
        }
        gain
    }

    pub fn step(&mut self) {
        let Settings { timestep: dt, forward, kvf, periodic, .. } = self.settings;
        let (nx, ny) = (self.x.len(), self.y.len());
        let sign = if forward { 1.0 } else { -1.0 };

        let mut factor = vec![1.0; nx * ny];
        let lower = self.limited_transport("lower", &mut factor);
        let upper = self.limited_transport("upper", &mut factor);

        // Concentration of tagged water
        let v = &self.values;
        let ratio = |a: &str, b: &str| -> Vec<f64> {
            v[a].iter().zip(&v[b]).map(|(a, b)| (a / b).min(1.0)).collect()
        };
        let c_lower = ratio("s_track_lower", "s_lower_start");
        let c_upper = ratio("s_track_upper", "s_upper_start");
        let advection_lower = self.advection(&c_lower, &lower, sign);
        let advection_upper = self.advection(&c_upper, &upper, sign);

        // Per cell: tagged water in the lower and upper layer, entered, left_lower,
        // left_upper, losses, gains
        // Look these up once, not for every cell
        let get = |key: &str| self.values[key].as_slice();
        let s_lower_start = get("s_lower_start");
        let s_upper_start = get("s_upper_start");
        let s_lower_end = get("s_lower_end");
        let s_upper_end = get("s_upper_end");
        let precip = get("precip");
        let evap = get("evap");
        let tag = get("tag");
        let s_track_lower = get("s_track_lower");
        let s_track_upper = get("s_track_upper");
        let mut result = vec![[0.0; 7]; nx * ny];
        for row in 0..ny {
            let area = self.area[row];
            for col in 0..nx {
                let c = row * nx + col;
                let start = (s_lower_start[c], s_upper_start[c]);
                let end = (s_lower_end[c], s_upper_end[c]);
                let (precip, evap, tag) = (precip[c], evap[c], tag[c]);

                // Vertical flux: closes the balance. The surface fluxes are divided by the
                // area once too often, like in Python and in `main` (see REPORT.md).
                let (s0, s1) = if forward { (start, end) } else { (end, start) };
                let mean = (0.5 * (s0.0 + s1.0), 0.5 * (s0.1 + s1.1));
                let total = mean.0 + mean.1;
                let residual_lower = s1.0 - s0.0
                    + dt / area * (self.divergence(&lower, row, col) + precip * mean.0 / total - evap);
                let residual_upper = s1.1 - s0.1
                    + dt / area * (self.divergence(&upper, row, col) + precip * mean.1 / total);
                let limit = mean.0.min(mean.1) / (kvf + 1.0);
                let fz = (residual_lower - s1.0 / (s1.0 + s1.1) * (residual_lower + residual_upper))
                    .clamp(-limit, limit)
                    / dt;

                let fz = sign * fz;
                let donor = if fz >= 0.0 { c_upper[c] } else { c_lower[c] };
                let downward = fz * donor + kvf * fz.abs() * (c_upper[c] - c_lower[c]);

                let precip_lower = precip * start.0 / (start.0 + start.1);
                let precip_upper = precip - precip_lower;
                let (into, out_of) = if forward {
                    ((evap, 0.0), (precip_lower, precip_upper))
                } else {
                    ((precip_lower, precip_upper), (evap, 0.0))
                };
                let entering = (tag * into.0, tag * into.1);
                let leaving = (c_lower[c] * out_of.0, c_upper[c] * out_of.1);

                let mut low = s_track_lower[c]
                    + dt * (advection_lower[c] / area + downward + entering.0 - leaving.0);
                let mut up = s_track_upper[c]
                    + dt * (advection_upper[c] / area - downward + entering.1 - leaving.1);

                // Remove tagged water from the edge of the domain
                let mut losses = 0.0;
                let at_side = !periodic && (col == 0 || col == nx - 1);
                if row == 0 || row == ny - 1 || at_side {
                    losses = low + up;
                    (low, up) = (0.0, 0.0);
                }
                // What doesn't fit in one layer goes to the other
                let excess = ((low - end.0).max(0.0), (up - end.1).max(0.0));
                low += excess.1 - excess.0;
                up += excess.0 - excess.1;
                // Negative amounts are set to zero, and what still doesn't fit is lost
                let gains = (-low).max(0.0) + (-up).max(0.0);
                (low, up) = (low.max(0.0), up.max(0.0));
                losses += (low - end.0).max(0.0) + (up - end.1).max(0.0);

                result[c] = [
                    low.min(end.0),
                    up.min(end.1),
                    dt * (entering.0 + entering.1),
                    dt * leaving.0,
                    dt * leaving.1,
                    losses,
                    gains,
                ];
            }
        }

        for (i, key) in ["s_track_lower", "s_track_upper"].iter().enumerate() {
            let target = self.values.get_mut(key).unwrap();
            target.iter_mut().zip(&result).for_each(|(t, r)| *t = r[i]);
        }
        let meters = ["entered", "left_lower", "left_upper", "losses", "gains"];
        for (i, key) in meters.iter().enumerate() {
            let target = self.values.get_mut(key).unwrap();
            target.iter_mut().zip(&result).for_each(|(t, r)| *t += r[i + 2]);
        }
        let limited = factor.iter().filter(|f| **f < 1.0).count();
        self.values.get_mut("limited_fraction").unwrap()[0] = limited as f64 / factor.len() as f64;
        self.values.get_mut("strongest_limit").unwrap()[0] =
            factor.iter().copied().fold(1.0, f64::min);
        self.time += dt;
    }
}
