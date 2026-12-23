"""A local OPeNDAP server that is slow and unreliable, to test how the model copes.

It needs pydap[server], and pydap 3.5.11 needs a fix: remove `.reshape(self._reshape)`
in pydap/handlers/netcdf_handler/__init__.py. DAP2 has no 64-bit integers, so the files
need time as float64.

python flaky_opendap_server.py <folder> <seconds per request> <fraction cut off halfway>
"""

import random
import sys
import time

from pydap.wsgi.app import DapServer
from werkzeug.serving import WSGIRequestHandler, make_server

app = DapServer(sys.argv[1])
delay, failures = float(sys.argv[2]), float(sys.argv[3])
log = open("requests.log", "w", buffering=1)  # noqa: SIM115
random.seed(1)


def serve(env, start_response):
    time.sleep(delay)
    headers = []
    body = b"".join(app(env, lambda *args: headers.extend(args)))
    cut = random.random() < failures
    log.write(f"{'CUT ' if cut else ''}{env['PATH_INFO']}?{env['QUERY_STRING']}\n")
    start_response(
        headers[0], [h for h in headers[1] if h[0].lower() != "content-length"]
    )
    return [body[: len(body) // 2] if cut else body]


class Quiet(WSGIRequestHandler):
    def log(self, *args):
        pass


make_server(
    "127.0.0.1", 8011, serve, threaded=True, request_handler=Quiet
).serve_forever()
