"""Run a component in a process of its own, reachable from this computer only.

    python -m wam2layers.bmi.serve grpc 50051 wam2layers.bmi.tracker:Tracker
    wam2layers track <config file> --engine grpc://localhost:50051

grpc4bmi and remotebmi both have a command `run-bmi-server` for this. We can't use it,
because installing the one replaces that of the other, and the one of grpc4bmi also accepts
connections from other computers. The clients that connect to the server are theirs.
"""

import sys
from concurrent import futures

import numpy as np

from wam2layers.bmi.coupler import create

HOST = "127.0.0.1"


def serve(protocol: str, port: int, component: str) -> None:
    model = create(component)
    if protocol == "grpc":
        import grpc
        from grpc4bmi import bmi_pb2_grpc
        from grpc4bmi.bmi_grpc_server import BmiServer

        # The default limit of 4 MB is too small for one variable on a global grid of 0.25
        # degrees. grpc4bmi cuts large arrays in parts when getting, but not when setting.
        server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=1),
            options=[("grpc.max_receive_message_length", -1)],
        )
        bmi_pb2_grpc.add_BmiServiceServicer_to_server(BmiServer(model), server)
        server.add_insecure_port(f"{HOST}:{port}")
        server.start()
        server.wait_for_termination()
    elif protocol == "http":
        import uvicorn
        from remotebmi.server import api, make_app

        # Two functions of the server in remotebmi 0.1.0 don't work. Replace them.
        # connexion takes a tuple for (body, status, headers):
        api.get_input_var_names = lambda: list(model.get_input_var_names())
        # and it calls the content of a request `body`, not `src`:
        api.set_value = lambda name, body: model.set_value(name, np.array(body))

        uvicorn.run(make_app(model), host=HOST, port=port, log_level="warning")
    else:
        raise ValueError(f"protocol should be grpc or http, not {protocol}")


if __name__ == "__main__":
    serve(sys.argv[1], int(sys.argv[2]), sys.argv[3])
