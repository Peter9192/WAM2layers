"""Use the page like a person would, and check after each action that the state is right."""

import http.client
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from browser import serve

from wam2layers.control_room.case import Case
from wam2layers.utils.grid import get_grid_info

CASES = sorted(Path("demo").glob("*.yaml"))


@pytest.fixture(scope="module")
def url():
    with serve(*CASES) as (_, url):
        yield url


def open_case(page, url, case="2-rhine", play=0):
    page.goto(f"{url}/?case={case}&play={play}")
    wait_until_done(page)


def wait_until_done(page):
    """The run is done, and the page shows that."""
    page.wait_for_function(
        "window.controlRoom?.result && controlRoom.clock.until === null"
    )
    settle(page)


def settle(page):
    """Wait until everything that was asked is on the screen."""
    page.evaluate("""async () => {
      const frame = () => new Promise(requestAnimationFrame);
      await frame();
      while (controlRoom.dirty || controlRoom.clock.until !== null) await frame();
      await frame();
    }""")


def look(page):
    """What the page shows, and what the model has."""
    return page.evaluate("""() => {
          const a = controlRoom, r = a.run;
          return {
            id: r.id, step: a.clock.step, stateStep: a.state.step, playing: a.clock.playing,
            solved: r.solved, steps: r.steps, balance: r.balance, result: a.result,
            region: [...r.region], camera: [a.camera.x, a.camera.y, a.camera.distance],
            scales: a.scales, time: document.getElementById("time").textContent,
            story: document.getElementById("answer").textContent, tip: a.tip,
            message: document.getElementById("message").textContent,
          };
        }""")


def numbers(page):
    """All numbers of the state that is on the screen."""
    return np.array(
        page.evaluate("() => [...controlRoom.run.read(controlRoom.state)]"), "f4"
    )


def position(page, lat, lon):
    """Where a place is on the screen."""
    return page.evaluate(
        """([lat, lon]) => {
          const { camera: c, canvas } = controlRoom, rad = Math.PI / 180;
          const [x, y] = c.project([lon * rad - c.centre[0], lat * rad]);
          return [(x + 1) / 2 * canvas.clientWidth, (1 - y) / 2 * canvas.clientHeight];
        }""",
        [lat, lon],
    )


def rain_on(region):
    """Tagged rain of the Rhine case in km3, calculated from the input file."""
    case = Case(CASES[1])
    path = (
        "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
    )
    with xr.open_dataset(path) as ds:
        precip = ds.precip.values.astype("f8")
        area = get_grid_info(ds)[0][:, None]
    total = 0
    for step in range(138):
        middle = 23 - (step + 0.5) / 6  # hours, for steps of 10 minutes back from 23:00
        if 23 - step / 6 >= 12:
            hour, part = int(middle), middle % 1
            rain = (1 - part) * precip[hour] + part * precip[min(hour + 1, 23)]
            total += (rain * region * area).sum() * 600 / 1e12
    assert case.config.timestep == 600
    return total


def test_opens_with_a_result(page, url):
    requests = []
    page.on("request", lambda r: requests.append(r.url))
    open_case(page, url)
    now = look(page)
    assert now["solved"] == now["steps"] == 138
    assert now["result"]["total"] == pytest.approx(
        rain_on(Case(CASES[1]).region), rel=1e-4
    )
    parts = now["result"]
    assert "138 steps in" in page.locator("#status").inner_text()
    assert parts["sea"] + parts["land"] + parts["left"] + parts[
        "lost"
    ] == pytest.approx(parts["total"], rel=1e-4)
    assert f"{1000 * parts['total']:.0f} million m³" in now["story"]
    # Works without internet
    assert all(r.startswith((url, "data:", "blob:")) for r in requests)


def test_play_pause_and_rewind(page, url):
    open_case(page, url)
    page.click("#play")
    page.wait_for_function("controlRoom.clock.step > 15")
    page.click("#play")
    settle(page)
    paused = look(page)
    before = numbers(page)
    settle(page)
    page.wait_for_timeout(300)
    again = look(page)
    assert again["step"] == paused["step"] and again["time"] == paused["time"]
    assert paused["stateStep"] == int(paused["step"])

    # Further, and then back to exactly the same moment
    page.click("#play")
    page.wait_for_function(
        "step => controlRoom.clock.step > step + 10", arg=paused["step"]
    )
    assert not np.array_equal(numbers(page), before)
    page.click("#rewind")
    at = look(page)["step"]
    page.wait_for_timeout(300)
    assert look(page)["step"] < at
    page.click("#rewind")  # stop
    page.evaluate("step => controlRoom.seek(step)", paused["step"])
    settle(page)
    assert np.array_equal(numbers(page), before)
    assert look(page)["time"] == paused["time"]

    # Rewind stops at the start, where nothing has been tracked yet
    page.select_option("#speed", "4")
    page.click("#rewind")
    page.wait_for_function(
        "controlRoom.clock.step === 0 && controlRoom.clock.playing === 0"
    )
    settle(page)
    assert look(page)["time"] == "31 Aug 2022, 23:00"
    assert not numbers(page).any()


def test_click_another_region(page, url):
    open_case(page, url)
    old = look(page)
    old_numbers = numbers(page)
    page.mouse.click(*position(page, 48.0, 8.0))
    wait_until_done(page)
    new = look(page)
    region = np.reshape(new["region"], (41, 41))
    row, column = (55 - 48) * 4, 8 * 4
    assert new["id"] > old["id"] and region[row, column] == 1
    assert (
        150 < region.sum() < 180
    )  # 1.5 degrees around the place, in cells of 0.25 degree
    # Nothing is left of the previous run
    assert new["result"]["runId"] == new["id"]
    assert new["result"]["total"] == pytest.approx(rain_on(region), rel=1e-4)
    assert new["result"]["total"] != pytest.approx(old["result"]["total"], rel=0.01)
    assert new["story"] != old["story"]
    assert [b["step"] for b in new["balance"]][0] == 0 and len(new["balance"]) == len(
        old["balance"]
    )
    assert not np.array_equal(numbers(page), old_numbers)

    # And back to the original region: exactly the old result
    page.click("#original")
    wait_until_done(page)
    assert np.array_equal(numbers(page), old_numbers)
    assert look(page)["result"]["total"] == old["result"]["total"]


def test_click_while_playing_starts_again(page, url):
    open_case(page, url)
    page.click("#play")
    page.wait_for_function("controlRoom.clock.step > 40")
    page.mouse.click(*position(page, 50.0, 6.0))
    page.wait_for_timeout(200)
    now = look(page)
    assert (
        now["playing"] == 1 and now["step"] < 20 and now["stateStep"] <= now["solved"]
    )


def test_drag_a_region(page, url):
    open_case(page, url)
    ids = {look(page)["id"]}
    camera = look(page)["camera"]
    page.keyboard.down("Shift")
    page.mouse.move(*position(page, 52, 3))
    page.mouse.down()
    for lon in np.linspace(3, 7, 9):
        page.mouse.move(*position(page, 52, lon))
        ids.add(look(page)["id"])
    page.mouse.up()
    page.keyboard.up("Shift")
    wait_until_done(page)
    now = look(page)
    assert len(ids) >= 9 and now["camera"] == camera
    region = np.reshape(now["region"], (41, 41))
    assert region[(55 - 52) * 4, 7 * 4] == 1 and region[(55 - 52) * 4, 3 * 4] == 0
    assert now["result"]["total"] == pytest.approx(rain_on(region), rel=1e-4)


def test_turn_zoom_and_flatten(page, url):
    open_case(page, url)
    old, old_numbers = look(page), numbers(page)
    start = position(page, 50, 5)
    page.mouse.move(*start)
    page.mouse.down()
    page.mouse.move(start[0] - 60, start[1] + 40, steps=5)
    # The place that was grabbed is still under the pointer
    assert position(page, 50, 5) == pytest.approx([start[0] - 60, start[1] + 40], abs=2)
    settle(page)
    page.mouse.up()
    page.mouse.wheel(0, -200)
    page.wait_for_timeout(300)
    page.click("#projection")
    page.wait_for_function("controlRoom.camera.flat === 1")
    new = look(page)
    assert new["camera"][0] != old["camera"][0] and new["camera"][2] < old["camera"][2]
    # The model didn't notice anything
    assert new["id"] == old["id"] and np.array_equal(numbers(page), old_numbers)
    # On the flat map, a click still finds the right place
    page.click("#home")
    page.wait_for_timeout(1500)
    page.mouse.click(*position(page, 48.0, 8.0))
    wait_until_done(page)
    assert np.reshape(look(page)["region"], (41, 41))[28, 32] == 1


def test_choose_a_layer(page, url):
    open_case(page, url)
    page.click("text=Upper >> nth=0")
    settle(page)
    most = {
        k: max(b[k] for b in look(page)["balance"]) for k in ("maxUpper", "maxLower")
    }
    upper = look(page)["scales"]["air"]
    image = page.locator("#view").screenshot()
    page.click("text=Lower >> nth=0")
    settle(page)
    lower = look(page)["scales"]["air"]
    assert most["maxUpper"] <= upper <= 2 * most["maxUpper"]
    assert most["maxLower"] <= lower <= 2 * most["maxLower"]
    assert page.locator("#view").screenshot() != image


def test_numbers_under_the_pointer(page, url):
    open_case(page, url)
    page.evaluate("controlRoom.seek(controlRoom.run.stepAt(12 * 3600))")
    settle(page)
    page.mouse.move(*position(page, 49.0, 7.0))
    settle(page)
    tip = look(page)["tip"]
    assert tip["cell"] == [28, 24]
    path = (
        "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
    )
    with xr.open_dataset(path) as ds:
        cell = ds.isel(time=12).sel(latitude=49, longitude=7)
        assert tip["rain"] == pytest.approx(float(cell.precip) * 3600, rel=1e-3)
        assert tip["all"] == pytest.approx(float(cell.s_upper + cell.s_lower), rel=1e-3)
    values = numbers(page).reshape(2, 41, 41, 4)[0, 24, 28]
    assert [tip["upper"], tip["lower"]] == pytest.approx(values[:2].tolist())
    assert "49.00° N, 7.00° E" in page.locator("#tip").inner_text()


def test_change_the_model(page, url):
    open_case(page, url)
    page.evaluate("controlRoom.seek(100)")
    settle(page)
    old, old_numbers = look(page), numbers(page)
    page.click("summary")
    page.click("#fix")
    wait_until_done(page)
    new = look(page)
    assert new["id"] > old["id"] and new["step"] == 100  # the same moment
    assert new["result"]["found"] != old["result"]["found"]
    page.click("#fix")
    wait_until_done(page)
    assert np.array_equal(numbers(page), old_numbers)


def test_change_case_quickly(page, url):
    """Input of a case that was left must not end up in the next one."""
    page.add_init_script("""
      const original = window.fetch;
      window.fetch = async (path, ...rest) => {
        const answer = await original(path, ...rest);
        if (String(path).includes("3-west-africa/slice"))
          await new Promise((done) => setTimeout(done, 1000));
        return answer;
      };""")
    open_case(page, url)
    old_numbers = numbers(page)
    page.select_option("#case", "3-west-africa")
    page.wait_for_function("controlRoom.meta.id === '3-west-africa'")
    page.wait_for_timeout(200)  # now it waits for its input
    page.select_option("#case", "2-rhine")
    page.wait_for_function("controlRoom.meta.id === '2-rhine'")
    page.wait_for_timeout(1500)  # the input of the other case has arrived
    page.click("#play")  # stop
    page.evaluate("controlRoom.chooseRegion(null)")
    wait_until_done(page)
    assert np.array_equal(numbers(page), old_numbers)

    page.select_option("#case", "3-west-africa")
    page.wait_for_function("controlRoom.meta.id === '3-west-africa'")
    page.wait_for_function("controlRoom.result", timeout=20_000)
    settle(page)
    assert "evaporation" in page.locator("#question").inner_text()
    assert "1 Jul 1979" in look(page)["time"]


def test_no_rain_and_outside(page, url):
    open_case(page, url, "3-west-africa")
    old = look(page)
    # Outside the domain, a click does nothing
    page.mouse.click(*position(page, 5.0, 6.0))
    page.wait_for_timeout(200)
    assert look(page)["id"] == old["id"]
    # A region without any evaporation in the tagging period
    page.evaluate("""() => {
      const a = controlRoom;
      a.run.restart(new Float32Array(a.run.region.length));
      a.newRun();
    }""")
    page.wait_for_function("controlRoom.result")
    assert "Nothing evaporated here" in look(page)["story"]


def test_save(page, url, tmp_path):
    open_case(page, url)
    values = numbers(page).reshape(2, 41, 41, 4)
    page.click("summary")
    with page.expect_download() as download:
        page.click("#save")
    assert download.value.suggested_filename == "backtrack_2022-08-31T00-00.nc"
    download.value.save_as(tmp_path / "saved.nc")
    with xr.open_dataset(tmp_path / "saved.nc") as ds:
        assert np.array_equal(ds.e_track.values[0], values[1, ..., 0])
        assert np.array_equal(ds.s_track_lower_restart.values[0], values[0, ..., 1])
        assert "WAM2Layers_config" in ds.attrs


@pytest.mark.parametrize(
    "header", [{"Host": "example.com"}, {"Origin": "http://example.com"}]
)
def test_other_websites_are_refused(url, header):
    connection = http.client.HTTPConnection(url.removeprefix("http://"))
    connection.request("GET", "/data/cases")
    assert connection.getresponse().status == 200
    connection.close()
    connection.request("GET", "/data/cases", headers=header)
    assert connection.getresponse().status == 403
    connection.close()


def test_unknown_data_is_not_found(url):
    connection = http.client.HTTPConnection(url.removeprefix("http://"))
    for path in (
        "/data/nothing/meta",
        "/data/2-rhine/slice/24",
        "/data/2-rhine/slice/-1",
        "/../case.py",
    ):
        connection.request("GET", path)
        answer = connection.getresponse()
        answer.read()
        assert answer.status == 404, path
    connection.close()
