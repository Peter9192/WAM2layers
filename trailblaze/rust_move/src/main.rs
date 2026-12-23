//! core.move for a periodic grid, in Rust without dependencies.
//! Arrays are [layer][row][column], row-major, as numpy saves them.
use std::fs;
use std::time::Instant;

fn read(dir: &str, name: &str) -> Vec<f64> {
    fs::read(format!("{dir}/{name}.bin")).unwrap()
        .chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect()
}

struct Input { m: usize, n: usize, dt: f64, kvf: f64, s_track: Vec<f64>, s_start: Vec<f64>,
    s_end: Vec<f64>, fx: Vec<f64>, fy: Vec<f64>, fz: Vec<f64>, source: Vec<f64>,
    sink: Vec<f64>, area: Vec<f64> }

/// One row of the result: s_track and tracked for both layers, losses and gains.
fn row(inp: &Input, frac: &[f64], j: usize, out: &mut [f64]) {
    let (m, n) = (inp.m, inp.n);
    let at = |k: usize, j: usize, i: usize| k * m * n + j * n + i;
    let boundary = j == 0 || j == m - 1;
    for i in 0..n {
        let c = j * n + i;
        let (low, up) = (frac[at(0, j, i)], frac[at(1, j, i)]);
        let f = inp.fz[c];
        let down = if f >= 0.0 { f * up } else { f * low } + inp.kvf * f.abs() * (up - low);
        let mut s = [0.0; 2];
        let mut tracked = [0.0; 2];
        for k in 0..2 {
            let fr = |jj: usize, ii: usize| frac[at(k, jj, ii)];
            // east-west through the staggered fluxes, which exist for rows 1..m-2
            let mut transport = 0.0;
            if !boundary {
                let row_u = k * (m - 2) * (n + 1) + (j - 1) * (n + 1);
                let (west, east) = (inp.fx[row_u + i], inp.fx[row_u + i + 1]);
                let (iw, ie) = ((i + n - 1) % n, (i + 1) % n);
                transport += if west > 0.0 { west * fr(j, iw) } else { west * fr(j, i) };
                transport -= if east > 0.0 { east * fr(j, i) } else { east * fr(j, ie) };
            }
            // north-south: interface j-1 is north of row j, interface j is south of it
            let v = |jj: usize| inp.fy[k * (m - 1) * n + jj * n + i];
            if j < m - 1 {
                let south = v(j);
                transport += if south > 0.0 { south * fr(j + 1, i) } else { south * fr(j, i) };
            }
            if j > 0 {
                let north = v(j - 1);
                transport -= if north > 0.0 { north * fr(j, i) } else { north * fr(j - 1, i) };
            }
            let exchange = if k == 0 { down } else { -down };
            tracked[k] = inp.dt * inp.sink[at(k, j, i)] * fr(j, i);
            s[k] = inp.s_track[at(k, j, i)]
                + inp.dt * (transport / inp.area[j] + exchange + inp.source[at(k, j, i)])
                - tracked[k];
        }
        let (mut losses, mut gains) = (0.0, 0.0);
        if boundary {
            losses = s[0] + s[1];
            s = [0.0, 0.0];
        }
        let end = [inp.s_end[at(0, j, i)], inp.s_end[at(1, j, i)]];
        let excess = [(s[0] - end[0]).max(0.0), (s[1] - end[1]).max(0.0)];
        for k in 0..2 {
            let mut value = s[k] - excess[k] + excess[1 - k];
            gains += (-value).max(0.0);
            value = value.max(0.0);
            losses += (value - end[k]).max(0.0);
            out[k * n + i] = value.min(end[k]);
            out[2 * n + k * n + i] = tracked[k];
        }
        out[4 * n + i] = losses;
        out[5 * n + i] = gains;
    }
}

fn step(inp: &Input, threads: usize) -> Vec<f64> {
    let frac: Vec<f64> = inp.s_track.iter().zip(&inp.s_start).map(|(a, b)| (a / b).min(1.0)).collect();
    let mut out = vec![0.0; inp.m * 6 * inp.n];
    let rows_per = (inp.m + threads - 1) / threads;
    std::thread::scope(|scope| {
        for (t, chunk) in out.chunks_mut(rows_per * 6 * inp.n).enumerate() {
            let frac = &frac;
            scope.spawn(move || {
                for (r, o) in chunk.chunks_mut(6 * inp.n).enumerate() {
                    row(inp, frac, t * rows_per + r, o);
                }
            });
        }
    });
    out
}

fn main() {
    let dir = std::env::args().nth(1).unwrap();
    let meta = fs::read_to_string(format!("{dir}/meta.txt")).unwrap();
    let p: Vec<f64> = meta.split_whitespace().map(|x| x.parse().unwrap()).collect();
    let r = |name: &str| read(&dir, name);
    let inp = Input { m: p[0] as usize, n: p[1] as usize, dt: p[2], kvf: p[3],
        s_track: r("s_track"), s_start: r("s_start"), s_end: r("s_end"), fx: r("fx"),
        fy: r("fy"), fz: r("fz"), source: r("source"), sink: r("sink"), area: r("area") };
    let (m, n) = (inp.m, inp.n);
    let names = ["s_track", "tracked", "losses", "gains"];
    let expected: Vec<Vec<f64>> = names.iter().map(|x| r(&format!("expected_{x}"))).collect();
    for threads in [1, 4, 8] {
        let out = step(&inp, threads);
        let start = Instant::now();
        for _ in 0..20 { std::hint::black_box(step(&inp, threads)); }
        let ms = start.elapsed().as_secs_f64() / 20.0 * 1000.0;
        // compare with numpy: out holds per row [s_track 2n, tracked 2n, losses n, gains n]
        let mut worst = [0.0f64; 4];
        for j in 0..m { for i in 0..n {
            let o = |x: usize| out[j * 6 * n + x * n + i];
            for k in 0..2 {
                let c = k * m * n + j * n + i;
                worst[0] = worst[0].max((o(k) - expected[0][c]).abs());
                worst[1] = worst[1].max((o(2 + k) - expected[1][c]).abs());
            }
            worst[2] = worst[2].max((o(4) - expected[2][j * n + i]).abs());
            worst[3] = worst[3].max((o(5) - expected[3][j * n + i]).abs());
        }}
        println!("rust, {threads} threads: {ms:.1} ms per step; largest difference with numpy {:.1e} {:.1e} {:.1e} {:.1e}", worst[0], worst[1], worst[2], worst[3]);
    }
}
