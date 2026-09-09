"""Length-prefixed msgpack wire protocol shared by the garage and inference sides.

The two halves of close-loop driving run in separate containers with independent
Python/numpy stacks (py3.10 garage, py3.12+ inference). They talk over a plain TCP
socket using a tiny self-describing framing so neither side needs the other's
pickle/numpy version:

    [1 byte msg_type][4 byte big-endian uint32 length N][N byte msgpack payload]

This module is the *single source of truth* for the framing and message schema so the
two containers can never drift out of byte-compatibility. It is dependency-light
(``msgpack`` + ``numpy``) and importable under a plain module name so both
``harness.py`` (inference) and ``close_loop_runner.py`` (garage) can
``import wire_protocol`` directly.

Message set (K=1, config-over-wire design):

    HELLO       garage -> infer   {protocol_version, episode_id, output_path}
    HELLO_ACK   infer  -> garage  {sensor_config, model_ready, device}
    INFER       garage -> infer   {seq, images{cam{i}}, pose, ego_speed_mps,
                                    command, distance_to_waypoint_m, vehicle_params,
                                    inference_options?}
    INFER_RESPONSE infer -> garage {seq, ok, steer, throttle, brake}
    CLOSE       garage -> infer   {episode_id}
    ERROR       infer  -> garage  {seq, error, traceback, fatal}

There is no ``RESET`` — a new socket connection *is* a new route, so the client
resets per-episode state when it handles ``HELLO``. There is no ``num_frames`` /
``num_history`` on the wire: the garage streams only the current tick and the client
accumulates whatever history its model needs.

``inference_options`` is an optional JSON-compatible, model-owned object. The generic
garage proxy forwards it verbatim on every request; only the selected inference engine
interprets its keys. This supports experiment settings that must be recorded and applied
per tick without putting model-specific configuration in the shared server.
"""

from __future__ import annotations

import socket
import struct
from typing import Any

import msgpack
import numpy as np

PROTOCOL_VERSION = 1

# Message type bytes.
HELLO = 1  # garage -> infer: handshake (episode id + output path)
HELLO_ACK = 2  # infer -> garage: sensor config the garage builds sensors() from
INFER = 3  # garage -> infer: current-tick sensors + command
INFER_RESPONSE = 4  # infer -> garage: one {steer, throttle, brake}
CLOSE = 5  # garage -> infer: route finished
ERROR = 6  # infer -> garage: one bad request (non-fatal unless flagged)

_HEADER = struct.Struct(">BI")  # msg_type (uint8), length (uint32 big-endian)


def encode_array(array: np.ndarray) -> dict[str, Any]:
    """Serialize a numpy array to a msgpack-friendly ``{dtype, shape, data}`` dict."""
    array = np.ascontiguousarray(array)
    return {
        "__ndarray__": True,
        "dtype": str(array.dtype),
        "shape": list(array.shape),
        "data": array.tobytes(),
    }


def decode_array(payload: dict[str, Any]) -> np.ndarray:
    """Rebuild a numpy array from an :func:`encode_array` dict."""
    return np.frombuffer(payload["data"], dtype=payload["dtype"]).reshape(payload["shape"])


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly ``n`` bytes from ``sock`` (TCP gives partial reads)."""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("socket closed mid-frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_msg(sock: socket.socket, msg_type: int, payload: dict[str, Any]) -> None:
    """Frame and send one message. ``sendall`` guarantees the whole frame is written."""
    body = msgpack.packb(payload, use_bin_type=True)
    sock.sendall(_HEADER.pack(msg_type, len(body)) + body)


def recv_msg(sock: socket.socket) -> tuple[int, dict[str, Any]]:
    """Receive one framed message, returning ``(msg_type, payload)``."""
    header = _recv_exact(sock, _HEADER.size)
    msg_type, length = _HEADER.unpack(header)
    body = _recv_exact(sock, length) if length else b""
    payload = msgpack.unpackb(body, raw=False) if body else {}
    return msg_type, payload


def set_tcp_nodelay(sock: socket.socket) -> None:
    """Disable Nagle so the request/response round-trip isn't coalesced/stalled."""
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
