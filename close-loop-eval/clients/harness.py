"""Model-agnostic socket server for close-loop driving (inference side).

This file is shared by every model and is **never modified per model**. Each model's
``inference.py`` is the container entrypoint: it builds its engine and calls
:func:`serve`, which loads the model, binds the socket (only *after* the model is
resident, so a successful client connect doubles as a readiness signal), and serves
control requests for the lifetime of the container. The model stays loaded across
routes (one ``accept`` per route); the server never dies on a single bad request.

A model plugs in by implementing this duck-typed contract (no base class):

    engine.sensor_config -> dict
        {"cameras": [ {id,x,y,z,roll,pitch,yaw,width,height,fov}, ... ],
         "extra_sensors": [ ... ]}   # sent verbatim in HELLO_ACK; garage builds sensors()

    engine.load() -> None
        Load weights onto the GPU. Called once, before the socket binds.

    engine.begin_episode(episode_id: str, output_path: str, vehicle_params: dict) -> None
        New route (new connection). Reset per-route state (history buffers, EKF,
        prev-trajectory); record where to save.

    engine.infer(payload: dict) -> {"steer": float, "throttle": float, "brake": float}
        One tick. Append current sensors to history, run the model, map output to a
        single control, save, and return the control. During warmup (history not yet
        full) it returns a gentle creep control.

    engine.end_episode() -> None
        Route finished. Flush logs, render the replay.

Run (inside the inference container), via the model file::

    python clients/simlingo/inference.py    # calls serve(SimlingoEngine())

Env: ``INFERENCE_HOST`` (default 127.0.0.1), ``INFERENCE_PORT`` (9911).
"""

from __future__ import annotations

import os
import socket
import traceback

import wire_protocol as wp


def _handle_connection(conn: socket.socket, engine) -> None:
    """Per-connection request loop (one connection == one route)."""
    while True:
        try:
            msg_type, payload = wp.recv_msg(conn)
        except ConnectionError:
            return

        if msg_type == wp.HELLO:
            engine.begin_episode(
                str(payload.get("episode_id", "")),
                str(payload.get("output_path", "")),
                dict(payload.get("vehicle_params") or {}),
            )
            wp.send_msg(
                conn,
                wp.HELLO_ACK,
                {
                    "sensor_config": engine.sensor_config,
                    "model_ready": True,
                    "device": "cuda",
                    "protocol_version": wp.PROTOCOL_VERSION,
                },
            )
        elif msg_type == wp.INFER:
            _handle_infer(conn, engine, payload)
        elif msg_type == wp.CLOSE:
            try:
                engine.end_episode()
            except Exception as exc:  # noqa: BLE001 - route teardown must not kill server
                print(f"[harness] end_episode failed: {exc}", flush=True)
                traceback.print_exc()
            return
        else:
            wp.send_msg(
                conn,
                wp.ERROR,
                {"error": f"unknown msg_type {msg_type}", "traceback": "", "fatal": False},
            )


def _handle_infer(conn: socket.socket, engine, payload: dict) -> None:
    """Run one inference, replying with INFER_RESPONSE or a non-fatal ERROR."""
    try:
        control = engine.infer(payload)
        wp.send_msg(
            conn,
            wp.INFER_RESPONSE,
            {
                "seq": payload.get("seq"),
                "ok": True,
                "steer": float(control["steer"]),
                "throttle": float(control["throttle"]),
                "brake": float(control["brake"]),
            },
        )
    except Exception as exc:  # noqa: BLE001 - one bad request must not kill the server
        print(f"[harness] inference error: {exc}", flush=True)
        wp.send_msg(
            conn,
            wp.ERROR,
            {
                "seq": payload.get("seq"),
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "fatal": False,
            },
        )


def serve(engine) -> None:
    """Load the engine, bind the socket, and serve one connection (route) at a time."""
    host = os.environ.get("INFERENCE_HOST", "127.0.0.1")
    port = int(os.environ.get("INFERENCE_PORT", "9911"))

    print("[harness] loading model (this can take a few minutes)...", flush=True)
    engine.load()

    server = socket.create_server((host, port), reuse_port=False)
    wp.set_tcp_nodelay(server)
    print(f"[harness] model loaded, listening on {host}:{port}", flush=True)
    try:
        while True:
            conn, addr = server.accept()
            print(f"[harness] client connected: {addr}", flush=True)
            wp.set_tcp_nodelay(conn)
            try:
                _handle_connection(conn, engine)
            except (ConnectionError, OSError) as exc:
                print(f"[harness] connection dropped: {exc}", flush=True)
            finally:
                conn.close()
                print("[harness] client disconnected; model stays resident", flush=True)
    finally:
        server.close()
