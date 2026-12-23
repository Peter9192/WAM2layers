//! Time per step on a made-up grid: cargo run --release --example speed -- <rows> <columns> <steps>

use std::time::Instant;
use wam2layers_core::grid::Grid;
use wam2layers_core::tracking::{Direction, Fluxes, Settings, Tracker};
use wam2layers_core::Real;

fn main() {
    let numbers: Vec<usize> = std::env::args().skip(1).map(|x| x.parse().unwrap()).collect();
    let [rows, columns, steps] = numbers[..] else { panic!("give rows, columns and steps") };
    let degrees = 160.0 / rows as f64;
    let grid = Grid::new(
        (0..rows).map(|j| 80.0 - degrees * j as f64).collect(),
        (0..columns).map(|i| -180.0 + degrees * i as f64).collect(),
    )
    .unwrap();
    let wave = |size: f64, mean: f64, shift: f64| -> Vec<Real> {
        let value = |k: usize| {
            let (j, i) = ((k / columns) as f64, (k % columns) as f64);
            (mean + size * (0.1 * i + shift).sin() * (0.07 * j).cos()) as Real
        };
        (0..rows * columns).map(value).collect()
    };
    let state = [wave(4.0, 10.0, 0.0), wave(8.0, 15.0, 1.0)];
    let later = [wave(4.0, 10.0, 0.01), wave(8.0, 15.0, 1.01)];
    let fluxes = Fluxes {
        eastward: [wave(200.0, 50.0, 0.0), wave(100.0, 20.0, 2.0)],
        northward: [wave(100.0, 0.0, 3.0), wave(100.0, 0.0, 4.0)],
        evaporation: wave(3e-5, 3e-5, 0.0),
        precipitation: wave(3e-5, 3e-5, 2.0),
    };
    let mask = wave(1.0, 0.0, 0.0).iter().map(|x| (*x > 0.0) as u8 as Real).collect::<Vec<_>>();
    let settings = Settings {
        direction: Direction::Backward,
        timestep: 480.0,
        kvf: 3.0,
        periodic: true,
        like_v3: false,
    };
    let mut tracker = Tracker::new(grid, settings);
    let start = Instant::now();
    for _ in 0..steps {
        tracker.step(&state, &later, &fluxes, Some(&mask)).unwrap();
    }
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "{rows} x {columns}: {:.3} ms per step, {:.1} ns per cell ({} threads)",
        1e3 * seconds / steps as f64,
        1e9 * seconds / (steps * rows * columns) as f64,
        rayon::current_num_threads(),
    );
}
