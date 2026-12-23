"""Tests of the linear model. Everything runs on the small ERA5 cases or on random input."""

from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

from linearwam import io, operators, physics, preprocess, run, sensitivity, track
from linearwam.physics import MAIN, Physics, Weather

DATA = Path("tests/test_data")
REFERENCE = DATA / "verify_output"
DT = 600.0


def assert_close(new, reference, tolerance):
    """Differences relative to the largest value."""
    new, reference = np.squeeze(new).astype("f8"), np.squeeze(reference).astype("f8")
    np.testing.assert_allclose(new, reference, rtol=0, atol=tolerance * abs(reference).max() + 1e-12)


@pytest.fixture(scope="module")
def preprocessed(tmp_path_factory):
    folder = tmp_path_factory.mktemp("preprocessed")
    for name in "config_rhine", "config_rhine_pl":
        config = io.Config.from_yaml(DATA / f"{name}.yaml", preprocessed_data_folder=str(folder))
        preprocess.preprocess(config)
    return str(folder)


@pytest.fixture(scope="module")
def rhine(preprocessed):
    """One day over western Europe, in double precision."""
    config = io.Config.from_yaml(DATA / "config_rhine.yaml", preprocessed_data_folder=preprocessed)
    lat, lon = io.read_coordinates(config)
    data, steps = run.load_period(config, config.tracking_start_date, config.tracking_end_date, "f8")
    return SimpleNamespace(
        config=config, data=data, steps=steps, lat=lat, lon=lon,
        always=steps._replace(tagging=jnp.ones_like(steps.tagging)),
        grid=physics.make_grid(lat, lon, dtype="f8"),
        region=jnp.asarray(io.read_region(config, lat, lon)),
        nothing=jnp.zeros((1, 2, lat.size, lon.size)),
    )


def box(rows, columns, shape=(41, 41)):
    return jnp.zeros((1, *shape)).at[0, slice(*rows), slice(*columns)].set(1.0)


def kg(x, grid):
    return float((x * grid.area).sum())


# The same results as WAM2layers


@pytest.mark.parametrize(
    "file, tolerance",
    # WAM2layers cuts off decimals of the surface pressure in the case on pressure levels
    [("2022-08-31", 1e-6), ("2020-01-01", 1e-2)],
)
def test_preprocessing(preprocessed, file, tolerance):
    new, reference = (
        xr.open_dataset(f"{folder}/{file}_fluxes_storages.nc")
        for folder in (preprocessed, REFERENCE / "preprocessed_data")
    )
    for name in ("s_upper", "s_lower", "fx_upper", "fx_lower", "fy_upper", "fy_lower", "precip", "evap"):
        assert_close(new[name].values, reference[name].values, tolerance)


@pytest.mark.parametrize(
    "name, file",
    [("config_rhine", "backtrack_2022-08-31T18-00.nc"),
     ("config_west_africa", "forwardtrack_1979-07-01T23-00.nc")],
)
def test_reference(preprocessed, tmp_path, name, file):
    config = io.Config.from_yaml(DATA / f"{name}.yaml", output_folder=str(tmp_path))
    if name == "config_rhine":
        config.preprocessed_data_folder = preprocessed
    run.run(config, "main")
    new, reference = xr.open_dataset(tmp_path / file), xr.open_dataset(REFERENCE / file)
    for variable in set(reference.data_vars) - {"latitude_bnds", "longitude_bnds", "time_bnds"}:
        assert_close(new[variable].values, reference[variable].values, 1e-6)


@pytest.mark.parametrize("backward", [True, False])
@pytest.mark.parametrize("wind", [30, 3000])
def test_one_step_of_wam2layers(backward, wind):
    """Random weather and too much tagged moisture, so that all limits are used.

    In realistic cases these are hardly ever used, so the reference data can't test them.
    """
    from wam2layers.tracking import core
    from wam2layers.tracking.backtrack import backtrack
    from wam2layers.tracking.forwardtrack import forwardtrack

    rng = np.random.default_rng(3)
    lat, lon = np.linspace(50, 40, 11), np.linspace(0, 12, 13)
    shape, dims = (lat.size, lon.size), ("latitude", "longitude")

    def dataset(**fields):
        return xr.Dataset({k: (dims, v.copy()) for k, v in fields.items()}, {"latitude": lat, "longitude": lon})

    s0, s1 = rng.uniform(2, 20, (2, 2, *shape))
    fx, fy = rng.normal(0, wind, (2, 2, *shape))
    precip, evap = rng.uniform(0, 5e-3, (2, *shape))
    tagged = rng.uniform(0, 1.3, (2, *shape)) * (s1 if backward else s0)
    tagged[:, [0, -1]] = tagged[:, :, [0, -1]] = 0  # always the case along the edge
    region = rng.integers(0, 2, shape)

    config = SimpleNamespace(timestep=DT, kvf=3, periodic_boundary=False)
    F = dataset(fx_upper=fx[0], fx_lower=fx[1], fy_upper=fy[0], fy_lower=fy[1], precip=precip, evap=evap)
    S0, S1 = (dataset(s_upper=s[0], s_lower=s[1]) for s in (s0, s1))
    area, dy, dx = core.get_grid_info(F)
    for level in "upper", "lower":
        F[f"fx_{level}"] *= dy
        F[f"fy_{level}"] *= dx
    ignore = SimpleNamespace(track_stability_correction=lambda *args: None)
    core.stabilize_fluxes(F, S1 if backward else S0, ignore, config, None)
    F["f_vert"] = core.calculate_fz(F, S0, S1, DT, 3)
    names = ["e_track", "tagged_precip"] if backward else ["p_track_upper", "p_track_lower", "tagged_evap"]
    out = dataset(**{x: np.zeros(shape) for x in [*names, "losses", "gains"]},
                  s_track_upper_restart=tagged[0], s_track_lower_restart=tagged[1])
    (backtrack if backward else forwardtrack)(F, S1, S0, region, out, config)

    # The same in JAX, as one step in a series of one
    grid = physics.make_grid(lat, lon)
    data = Weather(*map(jnp.asarray, (np.stack([s0, s1]), s0, np.stack([fx, fx]), np.stack([fy, fy]),
                                      np.stack([precip, precip]), np.stack([evap, evap]))))
    steps = track.make_steps(1, 1, [1], "f8")
    scheme = track.backward if backward else track.forward
    state, new = scheme(jnp.asarray(tagged)[None], jnp.asarray(region[None], "f8"), data, steps, grid, DT, MAIN)
    for x in names + ["losses", "gains"]:
        assert_close(new[x][0], out[x].values, 1e-12)
    assert_close(state[0, 0], out["s_track_upper_restart"].values, 1e-12)
    assert_close(state[0, 1], out["s_track_lower_restart"].values, 1e-12)
    assert float(new["gains"].sum()) > 0 and float((new["losses"] * grid.interior).sum()) > 0


# Forward and backward tracking are the same linear map


SCHEMES = {
    "linear": Physics(),
    "not closed": Physics(close_balance=False),
    "as main, without clipping": MAIN._replace(clip=False),
}


@pytest.mark.parametrize("scheme", SCHEMES.values(), ids=SCHEMES)
def test_dot_product(rhine, scheme):
    """<step(x), y> = <x, transposed_step(y)> for random x and y, in kg."""
    keys = jax.random.split(jax.random.key(0), 3)
    x, value, region = (jax.random.normal(k, (2, 41, 41)) for k in keys)
    now = jax.tree.map(lambda x: x[70], rhine.steps)
    c = physics.prepare(track.weather_at(rhine.data, now), rhine.grid, DT, scheme)
    new, rain = physics.step(x, c, rhine.grid)
    left = kg(new * value + rain * region, rhine.grid)
    right = kg(x * physics.transposed_step(value, region, c, rhine.grid), rhine.grid)
    assert left == pytest.approx(right, rel=1e-12)


def two_ways(rhine, scheme, backward):
    """Evaporation in A that rains out in B, by forward and by backward tracking."""
    a, b = box((10, 18), (8, 16)), box((15, 30), (15, 30))
    args = rhine.data, rhine.always, rhine.grid, DT, scheme
    _, f = track.forward(rhine.nothing, a, *args)
    _, r = backward(rhine.nothing, b, *args)
    return kg((f["p_track_upper"] + f["p_track_lower"]) * b, rhine.grid), kg(r["e_track"] * a, rhine.grid)


@pytest.mark.parametrize("scheme", SCHEMES.values(), ids=SCHEMES)
def test_forward_is_backward(rhine, scheme):
    forward, backward = two_ways(rhine, scheme, track.adjoint)
    assert forward > 0
    assert forward == pytest.approx(backward, rel=1e-12)


def test_wam2layers_differs_because_the_balance_is_open(rhine):
    def mismatch(scheme):
        forward, backward = two_ways(rhine, scheme, track.backward)
        return abs(backward / forward - 1)

    assert mismatch(MAIN) > 0.02
    assert mismatch(MAIN._replace(units_bug=False, close_balance=True)) < 0.002


def test_budget_and_bounds(rhine):
    """All rain has a source, and concentrations stay between 0 and 1 without clipping."""
    everywhere = jnp.stack([rhine.region, jnp.ones((41, 41))])
    for scheme in Physics(), Physics(close_balance=False):
        result = run.run(rhine.config, regions=everywhere, dtype="f8", physics=scheme, write=False)
        budget = run.budget(result)
        np.testing.assert_allclose(sum(budget.values()), 1, rtol=1e-12)
        assert (budget["appear"].max() < 1e-12) == scheme.close_balance
        assert 0 <= result["state"].min() and result["state"].max() <= 1
        start = (rhine.data.s0[0] * rhine.grid.interior)[None]  # all water is tagged
        tagged, _ = track.forward(start, everywhere[1:], rhine.data, rhine.always, rhine.grid, DT, scheme)
        fraction = tagged[0] / rhine.data.s0[-1]
        assert 0 <= fraction.min() and 0.5 < fraction.max() <= 1


@pytest.mark.parametrize("close", [True, False])
def test_all_water_tagged(rhine, close):
    """If all water is tagged, a step gives the moisture in the weather data."""
    weather = track.weather_at(rhine.data, jax.tree.map(lambda x: x[70], rhine.steps))
    c = physics.prepare(weather, rhine.grid, DT, Physics(close_balance=close))
    new, _ = physics.step(c.s, c, rhine.grid)
    inside = rhine.grid.interior
    assert_close((new + c.evap + c.appear) * inside, weather.s1 * inside, 1e-13)
    assert ((new + c.evap) * inside <= weather.s1 * (1 + 1e-13)).all()  # never more than there is


def test_superposition(rhine):
    west = jnp.where(rhine.lon < 7, rhine.region, 0)
    regions = jnp.stack([west, rhine.region - west, rhine.region])
    start = jnp.zeros((3, 2, 41, 41))
    _, out = track.adjoint(start, regions, rhine.data, rhine.steps, rhine.grid, DT)
    e = out["e_track"]
    assert_close(e[0] + e[1], e[2], 1e-13)
    assert e[0].sum() > 0 and e[1].sum() > 0


def test_matrix_is_step(rhine):
    now = jax.tree.map(lambda x: x[70], rhine.steps)
    c = physics.prepare(track.weather_at(rhine.data, now), rhine.grid, DT, Physics())
    matrix, inside = operators.to_sparse(operators.stencil(c, rhine.grid), rhine.grid.interior)
    r = np.random.default_rng(0).uniform(size=(2, 41, 41)) * np.asarray(rhine.grid.interior)
    new, _ = physics.step(r * c.s, c, rhine.grid)
    change = np.asarray((new - r * c.s) * rhine.grid.area).ravel()[inside]
    assert_close(matrix @ r.ravel()[inside], change, 1e-12)


@pytest.mark.parametrize("solver", ["scipy", "klu"])
def test_steady_state(rhine, solver):
    if solver == "klu":
        pytest.importorskip("splineax")
    diagonals, _, rain = operators.mean_stencil(rhine.data, rhine.steps, rhine.grid, DT)
    matrix, inside = operators.to_sparse(diagonals, rhine.grid.interior)
    b = np.asarray(rain * rhine.region).ravel()[inside]
    x = operators.solve_steady_state(matrix, b, transpose=True, solver=solver)
    assert 0 < x.max() < 1
    assert_close(-(matrix.T @ x), b, 1e-10)


def test_repeating_cycle(rhine):
    args = rhine.region[None], rhine.data, rhine.steps, rhine.grid, DT
    value, _, info = operators.repeating_cycle(*args, tolerance=1e-9)
    many = rhine.nothing
    for _ in range(40):
        many, _ = track.adjoint(many, *args)
    once, _ = track.adjoint(rhine.nothing, *args)
    assert_close(value, many, 1e-7)
    assert abs(once - many).max() > 0.01 * many.max()  # spin-up matters here


def random_weather(wind, rain):
    rng = np.random.default_rng(4)
    s0, s1 = rng.uniform(2, 20, (2, 2, 11, 13))
    fx, fy = rng.normal(0, wind, (2, 2, 11, 13))
    precip, evap = rng.uniform(0, rain, (2, 11, 13))
    grid = physics.make_grid(np.linspace(50, 40, 11), np.linspace(0, 12, 13))
    return Weather(*map(jnp.asarray, (s0, s1, fx, fy, precip, evap))), grid


@pytest.mark.parametrize("close", [True, False])
def test_extreme_weather(close):
    """The limits prevent that cells give away more than they have.

    ERA5 doesn't need these limits, so here the wind is impossibly strong.
    """
    weather, grid = random_weather(wind=3000, rain=3e-3)
    c = physics.prepare(weather, grid, DT, Physics(close_balance=close))
    diagonal = operators.stencil(c, grid)[5:].sum(0) / grid.area  # loss per unit of concentration
    left = c.s + diagonal
    assert (left >= -1e-12).all()
    assert (c.mixing >= 0).all() and (c.leak >= 0).all()
    assert (left < 1e-12).any()  # some cells do reach the limit


def test_same_coefficients_as_main_without_limits():
    """In calm weather, the two schemes have the same fluxes and mixing."""
    weather, grid = random_weather(wind=1, rain=1e-5)
    weather = weather._replace(s1=weather.s0 * 1.001)
    options = dict(units_bug=False, leak=False, close_balance=False)
    ours = physics.prepare(weather, grid, DT, Physics()._replace(**options))
    main = physics.prepare(weather, grid, DT, MAIN._replace(**options))
    assert abs(main.mixing).max() > 0
    for name in "fx", "fy", "fz", "mixing", "precip":
        assert_close(getattr(ours, name), getattr(main, name), 1e-3)


# Derivatives


@pytest.fixture(scope="module")
def gradient(rhine):
    args = rhine.region, rhine.grid.interior, rhine.steps, rhine.grid, DT, 23
    share = jax.jit(lambda data, kvf: sensitivity.share(data, kvf, *args))
    return share, sensitivity.share_and_gradient(rhine.data, 3.0, *args)


def test_gradient_to_mixing(rhine, gradient):
    share, (_, (_, d_kvf)) = gradient
    numerical = (share(rhine.data, 3.001) - share(rhine.data, 2.999)) / 0.002
    assert float(d_kvf) == pytest.approx(float(numerical), rel=1e-5)


@pytest.mark.parametrize("name", ["s0", "fx", "fy", "precip", "evap"])
def test_gradient_to_weather(rhine, gradient, name):
    """Against a finite difference in a random direction.

    The steps are tiny, because upwind differences and limits give kinks.
    """
    share, (_, (d_data, _)) = gradient
    x = getattr(rhine.data, name)
    direction = x * np.random.default_rng(1).standard_normal(x.shape)
    analytical = float((getattr(d_data, name) * direction).sum())
    plus, minus = (rhine.data._replace(**{name: x + e * direction}) for e in (1e-7, -1e-7))
    numerical = float(share(plus, 3.0) - share(minus, 3.0)) / 2e-7
    assert numerical == pytest.approx(analytical, rel=1e-3)


def test_scaling_all_water_changes_nothing(rhine, gradient):
    _, (_, (d_data, _)) = gradient
    parts = [float((getattr(d_data, k) * getattr(rhine.data, k)).sum()) for k in ("s0", "fx", "fy", "precip", "evap")]
    assert abs(sum(parts)) < 1e-10 * max(map(abs, parts))


# Known bugs of WAM2layers


@pytest.mark.parametrize("method", ["main", "linear"])
def test_restart(rhine, tmp_path, method):
    options = dict(preprocessed_data_folder=rhine.config.preprocessed_data_folder)
    for folder, changes in {
        "once": [{}],
        "twice": [{"tracking_start_date": "2022-08-31T12:00"},
                  {"tracking_end_date": "2022-08-31T12:00", "restart": True}],
    }.items():
        for change in changes:
            config = io.Config.from_yaml(DATA / "config_rhine.yaml", output_folder=str(tmp_path / folder), **options, **change)
            run.run(config, method)
    file = "backtrack_2022-08-31T00-00.nc"
    once, twice = (xr.open_dataset(tmp_path / x / file) for x in ("once", "twice"))
    assert once.e_track.max() > 0
    for x in once.data_vars:
        assert_close(twice[x].values, once[x].values, 1e-5)


@pytest.mark.parametrize("scheme, back", [(Physics(), track.adjoint), (MAIN, track.backward)])
def test_periodic(rhine, scheme, back):
    """On a globe it doesn't matter at which longitude the grid starts."""
    scheme = scheme._replace(periodic=True)
    grid = physics.make_grid(rhine.lat, rhine.lon, periodic=True, dtype="f8")
    region = box((15, 25), (0, 6))
    roll = lambda tree: jax.tree.map(lambda x: jnp.roll(x, 17, axis=-1), tree)  # noqa: E731
    _, a = back(rhine.nothing, region, rhine.data, rhine.always, grid, DT, scheme)
    _, b = back(rhine.nothing, roll(region), roll(rhine.data), rhine.always, grid, DT, scheme)
    assert a["e_track"][0, :, 30:].sum() > 0  # moisture did cross the edge
    assert_close(b["e_track"], roll(a["e_track"]), 1e-12)


@pytest.mark.parametrize("scheme", [Physics(), MAIN])
def test_no_wind(rhine, scheme):
    calm = rhine.data._replace(fx=rhine.data.fx.at[..., 10:20, 10:20].set(0), fy=rhine.data.fy.at[..., 10:20, 10:20].set(0))
    _, out = track.forward(rhine.nothing, rhine.region[None], calm, rhine.always, rhine.grid, DT, scheme)
    assert all(jnp.isfinite(x).all() for x in out.values())


def test_domain_across_date_line():
    config = SimpleNamespace(tracking_domain=[170, -10, -170, 10])
    lon = np.arange(-180, 180, 5.0)
    rows, columns = io.in_domain(config, np.arange(20, -21, -5.0), lon)
    assert list(lon[columns]) == [175, -180, -175]
    assert list(rows) == [2, 3, 4, 5, 6]
