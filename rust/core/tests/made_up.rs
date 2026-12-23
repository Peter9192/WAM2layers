//! Cases for which we know what should happen, with made-up data that reach every limit.

use wam2layers_core::grid::Grid;
use wam2layers_core::tracking::*;
use wam2layers_core::Real;

const NY: usize = 12;
const NX: usize = 20;

/// Random numbers that are the same every time.
struct Random(u64);

impl Random {
    fn field(&mut self, low: f64, high: f64) -> Vec<Real> {
        let mut next = || {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as f64 / (1u64 << 31) as f64
        };
        (0..NY * NX).map(|_| (low + (high - low) * next()) as Real).collect()
    }
}

struct Case {
    s0: State,
    s1: State,
    fluxes: Fluxes,
}

fn random_case(seed: u64) -> Case {
    let mut random = Random(seed);
    Case {
        s0: [random.field(2.0, 20.0), random.field(2.0, 30.0)],
        s1: [random.field(2.0, 20.0), random.field(2.0, 30.0)],
        fluxes: Fluxes {
            eastward: [random.field(-600.0, 900.0), random.field(-400.0, 500.0)],
            northward: [random.field(-600.0, 600.0), random.field(-400.0, 400.0)],
            evaporation: random.field(0.0, 2e-3),
            precipitation: random.field(0.0, 2e-3),
        },
    }
}

fn tracker(direction: Direction, periodic: bool) -> Tracker {
    let grid = Grid::new(
        (0..NY).map(|j| 60.0 - j as f64).collect(),
        (0..NX).map(|i| -10.0 + i as f64).collect(),
    );
    let settings = Settings { direction, timestep: 1800.0, kvf: 3.0, periodic, like_v3: false };
    Tracker::new(grid.unwrap(), settings)
}

fn sum(field: &[Real]) -> f64 {
    field.iter().map(|&x| x as f64).sum()
}

/// Everything that is tagged should be somewhere. The transport between cells conserves mass, so
/// the sum has to be weighted by the area of the cells.
#[test]
fn the_moisture_balance_closes() {
    for direction in [Direction::Forward, Direction::Backward] {
        for periodic in [true, false] {
            let mut tracker = tracker(direction, periodic);
            for seed in 0..30 {
                let Case { s0, s1, fluxes } = random_case(seed);
                tracker.step(&s0, &s1, &fluxes, Some(&vec![1.0; NY * NX])).unwrap();
            }
            let area = tracker.grid.area.clone();
            let total = |field: &Vec<Real>| -> f64 {
                field.chunks(NX).zip(&area).map(|(row, area)| area * sum(row)).sum()
            };
            let results = tracker.results();
            let [stored, tracked] =
                [&results.storage, &results.tracked].map(|x| total(&x[UPPER]) + total(&x[LOWER]));
            let (tagged, gains) = (total(&results.tagged), total(&results.gains));
            let error = tagged + gains - stored - tracked - total(&results.losses);
            assert!(error.abs() < 1e-5 * tagged, "{direction:?} {periodic}: {}", error / tagged);
            // The case only means something if all of these happen
            assert!(gains > 0.0 && stored > 0.0 && tracked > 0.0 && results.limited > 0.1);
        }
    }
}

/// With a periodic boundary no longitude is special: shift all fields, and the results shift.
#[test]
fn a_periodic_domain_has_no_edge() {
    let shift = |field: &Vec<Real>| -> Vec<Real> {
        field.chunks(NX).flat_map(|row| [&row[7..], &row[..7]].concat()).collect()
    };
    let shift_both = |layers: &State| [shift(&layers[UPPER]), shift(&layers[LOWER])];
    let mut random = Random(99);
    let mask = random.field(0.0, 1.0);
    let (mut a, mut b) = (tracker(Direction::Backward, true), tracker(Direction::Backward, true));
    for seed in 0..10 {
        let Case { s0, s1, fluxes } = random_case(seed);
        a.step(&s0, &s1, &fluxes, Some(&mask)).unwrap();
        let shifted = Fluxes {
            eastward: shift_both(&fluxes.eastward),
            northward: shift_both(&fluxes.northward),
            evaporation: shift(&fluxes.evaporation),
            precipitation: shift(&fluxes.precipitation),
        };
        b.step(&shift_both(&s0), &shift_both(&s1), &shifted, Some(&shift(&mask))).unwrap();
    }
    let (a, b) = (a.results(), b.results());
    assert_eq!(shift(&a.tracked[LOWER]), b.tracked[LOWER]);
    assert_eq!(shift_both(&a.storage), b.storage);
}

/// A flow of exactly zero gave NaN in version 3.
#[test]
fn no_wind_and_no_moisture_give_numbers() {
    let zero = || vec![0.0; NY * NX];
    let Case { s0, s1, mut fluxes } = random_case(1);
    fluxes.eastward = [zero(), zero()];
    fluxes.northward = [zero(), zero()];
    let mut tracker = tracker(Direction::Forward, false);
    tracker.step(&s0, &s1, &fluxes, Some(&vec![1.0; NY * NX])).unwrap();
    tracker.step(&[zero(), zero()], &[zero(), zero()], &fluxes, None).unwrap();
    let results = tracker.results();
    let all = [&results.storage[UPPER], &results.storage[LOWER], &results.losses, &results.gains];
    assert!(all.iter().all(|field| field.iter().all(|x| x.is_finite())));
}

/// In one step, wind can take at most half of the water out of a cell. With wind in one direction
/// everywhere, exactly that arrives in the next cell.
#[test]
fn strong_wind_moves_half_of_the_water() {
    let all = |value: Real| vec![value; NY * NX];
    let mut tracker = tracker(Direction::Forward, true);
    let moisture = [all(10.0), all(20.0)];
    let mut tracked = all(0.0);
    tracked[5 * NX + 8] = 10.0; // the full upper layer of one cell
    tracker.set_storage(&[tracked, all(0.0)]).unwrap();
    let fluxes = Fluxes {
        eastward: [all(1e5), all(0.0)],
        northward: [all(0.0), all(0.0)],
        evaporation: all(0.0),
        precipitation: all(0.0),
    };
    tracker.step(&moisture, &moisture, &fluxes, None).unwrap();
    let upper = &tracker.results().storage[UPPER];
    assert!((upper[5 * NX + 8] - 5.0).abs() < 1e-5, "{}", upper[5 * NX + 8]);
    assert!((upper[5 * NX + 9] - 5.0).abs() < 1e-5, "{}", upper[5 * NX + 9]);
}

/// Fields of the wrong size give an error, not a crash or nonsense.
#[test]
fn wrong_sizes_are_refused() {
    let Case { s0, mut s1, fluxes } = random_case(1);
    s1[LOWER].pop();
    let error = tracker(Direction::Forward, false).step(&s0, &s1, &fluxes, None).unwrap_err();
    assert!(error.0.contains("lower state has 239 values"), "{error}");
}
