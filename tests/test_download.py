import subprocess
import threading
from datetime import date
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock

import pytest
import requests

from wam2layers import download_preprocessed
from wam2layers.download import download, get_4tu_catalog, get_4tu_id, parse_doi


@pytest.fixture
def server(tmp_path):
    """Serve the files in a folder on this computer, and return the address."""
    (tmp_path / "server").mkdir()
    (tmp_path / "server/2021-07-01_fluxes_storages.nc").write_text("data")
    handler = partial(SimpleHTTPRequestHandler, directory=tmp_path / "server")
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever).start()
        yield f"http://127.0.0.1:{server.server_port}"
        server.shutdown()


def test_download(server, tmp_path):
    """Save data, but not the error page if a file doesn't exist."""
    download(f"{server}/2021-07-01_fluxes_storages.nc", tmp_path, "data.nc")
    assert (tmp_path / "data.nc").read_text() == "data"

    with pytest.raises(requests.HTTPError):
        download(f"{server}/missing.nc", tmp_path)
    assert not (tmp_path / "missing.nc").exists()


def test_download_preprocessed(server, tmp_path, monkeypatch):
    """Save data, but not the error page if a file doesn't exist."""
    monkeypatch.setattr(download_preprocessed, "ENDPOINT_HTTP", server)
    download_preprocessed.download_http(date(2021, 7, 1), tmp_path)
    assert (tmp_path / "2021-07-01_fluxes_storages.nc").read_text() == "data"

    with pytest.raises(subprocess.CalledProcessError):
        download_preprocessed.download_http(date(2021, 7, 2), tmp_path)
    assert not (tmp_path / "2021-07-02_fluxes_storages.nc").exists()


def test_interrupted_download(server, tmp_path, monkeypatch):
    """If we stop before the file is ready, there is no file that looks complete."""
    monkeypatch.setattr(download_preprocessed, "ENDPOINT_HTTP", server)
    box = (-10, 40, 20, 60)
    with pytest.raises(
        ValueError
    ):  # this isn't a netCDF file, so we can't select a box
        download_preprocessed.download_http(date(2021, 7, 1), tmp_path, box)
    assert not (tmp_path / "2021-07-01_fluxes_storages.nc").exists()


@pytest.mark.parametrize(
    "doi,prefix,suffix",
    [
        ("https://doi.org/10.5281/zenodo.11093876", "10.5281", "zenodo.11093876"),
        ("http://doi.org/10.5281/zenodo.11093876", "10.5281", "zenodo.11093876"),
        ("doi.org/10.5281/zenodo.11093876", "10.5281", "zenodo.11093876"),
        ("10.5281/zenodo.11093876", "10.5281", "zenodo.11093876"),
        (
            "https://doi.org/10.4121/f9572240-f179-4338-9e1b-82c5598529e2",
            "10.4121",
            "f9572240-f179-4338-9e1b-82c5598529e2",
        ),
        (
            "http://doi.org/10.4121/f9572240-f179-4338-9e1b-82c5598529e2",
            "10.4121",
            "f9572240-f179-4338-9e1b-82c5598529e2",
        ),
        (
            "doi.org/10.4121/f9572240-f179-4338-9e1b-82c5598529e2",
            "10.4121",
            "f9572240-f179-4338-9e1b-82c5598529e2",
        ),
        (
            "10.4121/f9572240-f179-4338-9e1b-82c5598529e2",
            "10.4121",
            "f9572240-f179-4338-9e1b-82c5598529e2",
        ),
    ],
)
def test_parse_doi(doi, prefix, suffix):
    pref, suff = parse_doi(doi)
    assert pref == prefix
    assert suff == suffix


@pytest.mark.parametrize(
    "doi,id_4tu",
    [
        (
            "https://doi.org/10.4121/bbe10a2a-39dc-4098-a69f-0f677d06ecdd.v1",
            "bbe10a2a-39dc-4098-a69f-0f677d06ecdd",
        ),
        (
            "doi.org/10.4121/bbe10a2a-39dc-4098-a69f-0f677d06ecdd.v1",
            "bbe10a2a-39dc-4098-a69f-0f677d06ecdd",
        ),
        (
            "10.4121/bbe10a2a-39dc-4098-a69f-0f677d06ecdd.v1",
            "bbe10a2a-39dc-4098-a69f-0f677d06ecdd",
        ),
        (
            "https://doi.org/10.4121/bbe10a2a-39dc-4098-a69f-0f677d06ecdd",
            "bbe10a2a-39dc-4098-a69f-0f677d06ecdd",
        ),
    ],
)
def test_get_4tu_id(doi, id_4tu):
    result = get_4tu_id(doi)
    assert result == id_4tu


def test_get_4tu_catalog(monkeypatch):
    """Find the catalog in an answer like that of 4TU.

    We don't ask 4TU itself: then our tests would fail whenever their server is down.
    """
    catalog = "https://opendap.4tu.nl/thredds/catalog/data2/djht/some-id/1/catalog"
    answer = {
        "custom_fields": [
            {"name": "Publisher", "value": ["4TU.ResearchData"]},
            {"name": "Data Link", "value": [f"{catalog}.html"]},
        ]
    }
    response = Mock(json=lambda: answer)
    monkeypatch.setattr(requests, "get", lambda url: response)

    assert get_4tu_catalog("some-id") == f"{catalog}.xml"


def test_dap4_gives_a_warning(tmp_path, monkeypatch, caplog):
    """This protocol is unstable, but people can try it."""
    days = []
    monkeypatch.setattr(
        download_preprocessed, "download_dap4", lambda day, *_: days.append(day.day)
    )
    download_preprocessed.download_from_config(
        preprocessed_data_folder=tmp_path,
        preprocess_start_date="2021-07-01",
        preprocess_end_date="2021-07-02",
        protocol="dap4",
    )
    assert days == [1, 2]
    assert caplog.text.count("files with wrong values") == 1
