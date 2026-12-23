//! WAM2layers as a standalone program: no Python, and no libraries to install.

use std::sync::Arc;
use std::time::Instant;
use wam2layers_core::{config::Config, experiment::Experiment, files::Disk, preprocess, Error};

const USAGE: &str = "Usage:
    wam2layers preprocess <config.yaml>    ERA5 data to two layers
    wam2layers track <config.yaml>         track moisture forward or backward";

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let start = Instant::now();
    let result = match arguments.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["preprocess", config] => read(config).and_then(|config| {
            preprocess::preprocess(&config, &Disk, |file| println!("Wrote {file}"))
        }),
        ["track", config] => read(config)
            .and_then(|config| Experiment::new(config, Arc::new(Disk)))
            .and_then(|mut experiment| experiment.run(|_, summary| println!("{summary}"))),
        _ => Err(Error(USAGE.into())),
    };
    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(1);
    }
    println!("Done in {:.2} s", start.elapsed().as_secs_f64());
}

fn read(name: &str) -> Result<Config, Error> {
    let text = std::fs::read_to_string(name);
    Config::from_yaml(&text.map_err(|e| Error(format!("Can't read {name}: {e}")))?)
}
