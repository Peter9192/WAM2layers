"""A small web server for the control room, for use on your own computer only."""

import json
import logging
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from wam2layers.control_room.case import Case

logger = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"


class Handler(SimpleHTTPRequestHandler):
    """Serves the page, and the data of the cases:

    GET  /data/cases                  list of names
    GET  /data/<case>/meta            JSON
    GET  /data/<case>/region          float32
    GET  /data/<case>/slice/<number>  float32
    POST /data/<case>/netcdf/<seconds>  model state (float32) -> netCDF file
    """

    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True  # otherwise each answer waits for 40 ms
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".json": "application/json",
    }

    def __init__(self, *args, cases: dict[str, Case], **kwargs):
        self.cases = cases
        super().__init__(*args, directory=str(STATIC), **kwargs)

    def do_GET(self):
        if not self._is_local():
            return
        path = [
            unquote(part) for part in urlsplit(self.path).path.strip("/").split("/")
        ]
        if path == ["favicon.ico"]:
            return self._send(b"")
        if path[0] != "data":
            return super().do_GET()
        try:
            match path[1:]:
                case ["cases"]:
                    self._send(json.dumps(list(self.cases)), "application/json")
                case [name, "meta"]:
                    self._send(json.dumps(self.cases[name].meta()), "application/json")
                case [name, "region"]:
                    self._send(self.cases[name].region.tobytes())
                case [name, "slice", number]:
                    index = int(number)
                    if not 0 <= index < len(self.cases[name].times):
                        raise KeyError(number)
                    self._send(self.cases[name].time_slice(index))
                case _:
                    self.send_error(404)
        except KeyError as error:
            self.send_error(404, f"Not found: {error}")
        except Exception as error:  # show the reason in the page
            logger.exception("Request failed")
            self.send_error(500, type(error).__name__, str(error))

    def do_POST(self):
        if not self._is_local():
            return
        match [unquote(part) for part in self.path.strip("/").split("/")]:
            case ["data", name, "netcdf", seconds] if name in self.cases:
                case = self.cases[name]
                length = int(self.headers.get("Content-Length", 0))
                if length != 2 * 4 * 4 * case.region.size:
                    self.close_connection = True
                    return self.send_error(400, "Wrong size")
                filename, content = case.to_netcdf(
                    self.rfile.read(length), float(seconds)
                )
                self._send(content, "application/x-netcdf", filename)
            case _:
                self.close_connection = True
                self.send_error(404)

    def _is_local(self) -> bool:
        """Refuse requests that another website sends through the browser of the user."""
        port = self.connection.getsockname()[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in hosts and (
            origin is None or urlsplit(origin).netloc in hosts
        ):
            return True
        self.close_connection = True
        self.send_error(403)
        return False

    def _send(
        self, content: bytes | str, kind="application/octet-stream", filename=None
    ):
        content = content.encode() if isinstance(content, str) else content
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        if filename:
            self.send_header(
                "Content-Disposition", f'attachment; filename="{filename}"'
            )
        self.end_headers()
        self.wfile.write(content)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format, *args):
        logger.debug(format, *args)


def make_server(config_files, port: int = 0) -> ThreadingHTTPServer:
    """Read the cases and prepare a server. Port 0 picks a free one."""
    cases = {}
    for config_file in config_files:
        case = Case(config_file)
        name = case.id
        while name in cases:
            name += "+"
        cases[name] = case
    server = ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, cases=cases))
    server.daemon_threads = True
    return server


def run(config_files, port: int, open_browser: bool):
    with make_server(config_files, port) as server:
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        print(f"The control room is open at {url}\nPress Ctrl+C to stop.", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Closed.")
