"""Zero-external-dependency OpenPI WebSocket client (stdlib socket + msgpack)
compatible 1:1 with `openpi4OpenHLM/scripts/serve_policy.py` (`WebsocketPolicyServer`).

Avoids installing third-party `websockets` into the offline `g1_isaac` conda environment.
"""

from __future__ import annotations

import base64
import hashlib
import os
import socket
import struct
import time
from typing import Any

import msgpack
import numpy as np
from PIL import Image


# Exact bit-compatible port of `openpi_client.msgpack_numpy`
def _pack_array(obj: Any) -> Any:
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": np.ascontiguousarray(obj).tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def _unpack_array(obj: Any) -> Any:
    if b"__ndarray__" in obj:
        return np.ndarray(
            buffer=obj[b"data"],
            dtype=np.dtype(obj[b"dtype"]),
            shape=tuple(obj[b"shape"]),
        ).copy()
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def packb_numpy(obj: Any) -> bytes:
    return msgpack.packb(obj, default=_pack_array)


def unpackb_numpy(data: bytes) -> Any:
    return msgpack.unpackb(data, object_hook=_unpack_array)


def resize_with_pad_rgb(rgb: np.ndarray, height: int = 224, width: int = 224) -> np.ndarray:
    """Exact PIL bilinear resize_with_pad matching OpenPI training & openpi_client.image_tools."""
    h, w = rgb.shape[:2]
    if h == height and w == width:
        return np.ascontiguousarray(rgb, dtype=np.uint8)
    ratio = max(w / width, h / height)
    rh = max(1, int(h / ratio))
    rw = max(1, int(w / ratio))
    pil_im = Image.fromarray(rgb).resize((rw, rh), resample=Image.BILINEAR)
    canvas = Image.new("RGB", (width, height), 0)
    canvas.paste(pil_im, (max(0, int((width - rw) / 2)), max(0, int((height - rh) / 2))))
    return np.asarray(canvas, dtype=np.uint8)


class _MinimalRFC6455Client:
    """Minimal synchronous RFC-6455 WebSocket client over stdlib TCP socket (no compression)."""

    _GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

    def __init__(self, host: str, port: int, path: str = "/", timeout_s: float = 60.0):
        self._sock = socket.create_connection((host, port), timeout=timeout_s)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._buf = bytearray()
        self._handshake(host, port, path)

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(max(65536, n - len(self._buf)))
            if not chunk:
                raise ConnectionError("WebSocket closed unexpectedly by peer")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _handshake(self, host: str, port: int, path: str) -> None:
        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {ws_key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        self._sock.sendall(req)

        # Read HTTP response headers
        while b"\r\n\r\n" not in self._buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("WebSocket handshake failed: EOF")
            self._buf.extend(chunk)
        sep = self._buf.index(b"\r\n\r\n")
        header_bytes = bytes(self._buf[:sep])
        del self._buf[: sep + 4]

        lines = header_bytes.decode("latin1").split("\r\n")
        if "101" not in lines[0]:
            raise ConnectionError(f"WebSocket upgrade rejected: {lines[0]}")
        expected_accept = base64.b64encode(hashlib.sha1((ws_key + self._GUID).encode("ascii")).digest()).decode("ascii")
        headers = {k.strip().lower(): v.strip() for line in lines[1:] if ":" in line for k, v in [line.split(":", 1)]}
        if headers.get("sec-websocket-accept") != expected_accept:
            raise ConnectionError("WebSocket Sec-WebSocket-Accept mismatch")

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask_key = os.urandom(4)
        length = len(payload)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            header.append(0x80 | length)
        elif length < (1 << 16):
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)

        # Fast vectorized XOR masking via NumPy
        if length > 0:
            arr = np.frombuffer(payload, dtype=np.uint8)
            mask = np.frombuffer(mask_key, dtype=np.uint8)
            masked = np.bitwise_xor(arr, mask[np.arange(length) & 3]).tobytes()
        else:
            masked = b""
        self._sock.sendall(bytes(header) + masked)

    def send_binary(self, payload: bytes) -> None:
        self._send_frame(0x2, payload)

    def recv_message(self) -> bytes | str:
        msg_opcode: int | None = None
        fragments: list[bytes] = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            plen = b2 & 0x7F
            if plen == 126:
                (plen,) = struct.unpack("!H", self._recv_exact(2))
            elif plen == 127:
                (plen,) = struct.unpack("!Q", self._recv_exact(8))
            mask_key = self._recv_exact(4) if masked else None
            payload = self._recv_exact(plen)
            if mask_key is not None and plen > 0:
                arr = np.frombuffer(payload, dtype=np.uint8)
                mask = np.frombuffer(mask_key, dtype=np.uint8)
                payload = np.bitwise_xor(arr, mask[np.arange(plen) & 3]).tobytes()

            if opcode == 0x9:  # Ping -> reply Pong
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # Pong -> ignore
                continue
            if opcode == 0x8:  # Close
                self._send_frame(0x8, b"")
                raise ConnectionError("WebSocket closed by server")

            if opcode != 0x0:
                msg_opcode = opcode
            fragments.append(payload)
            if fin:
                full = b"".join(fragments)
                if msg_opcode == 0x1:
                    return full.decode("utf-8", errors="replace")
                return full

    def close(self) -> None:
        try:
            self._send_frame(0x8, b"")
        except Exception:
            pass
        try:
            self._sock.close()
        except Exception:
            pass


class OpenPIWebsocketClient:
    """Drop-in synchronous client for `openpi4OpenHLM/scripts/serve_policy.py`."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8000, timeout_s: float = 120.0, retries: int = 30):
        self.host = host
        self.port = int(port)
        self._ws: _MinimalRFC6455Client | None = None
        self.metadata: dict[str, Any] = {}
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                ws = _MinimalRFC6455Client(self.host, self.port, timeout_s=timeout_s)
                first_msg = ws.recv_message()
                if isinstance(first_msg, str):
                    raise RuntimeError(f"Unexpected server text handshake: {first_msg}")
                self._ws = ws
                self.metadata = unpackb_numpy(first_msg)
                return
            except Exception as exc:
                last_err = exc
                if attempt < retries - 1:
                    time.sleep(1.0)
        raise ConnectionError(f"Could not connect to OpenPI server at ws://{host}:{port}: {last_err}")

    def _reconnect(self) -> None:
        self.close()
        ws = _MinimalRFC6455Client(self.host, self.port, timeout_s=180.0)
        first_msg = ws.recv_message()
        if isinstance(first_msg, str):
            raise RuntimeError(f"Unexpected server text handshake: {first_msg}")
        self._ws = ws
        self.metadata = unpackb_numpy(first_msg)

    def infer(self, obs_request: dict[str, Any]) -> dict[str, Any]:
        assert self._ws is not None
        payload = packb_numpy(obs_request)
        for attempt in range(2):
            try:
                self._ws.send_binary(payload)
                resp = self._ws.recv_message()
                if isinstance(resp, str):
                    raise RuntimeError(f"OpenPI policy server returned error:\n{resp}")
                return unpackb_numpy(resp)
            except (BrokenPipeError, ConnectionError, OSError):
                if attempt == 0:
                    self._reconnect()
                    continue
                raise

    def close(self) -> None:
        if self._ws is not None:
            self._ws.close()
            self._ws = None


class HoldPosePolicyClient:
    """Offline sanity-check policy returning a constant 46-D SONIC default standing pose + open hands."""

    def __init__(self, horizon: int = 50):
        from isaac_sim4OpenHLM.config.g1_edu_u8_revo2_cfg import SONIC_DEFAULT_ANGLES_29
        from isaac_sim4OpenHLM.envs.g1_table_shelf_env import pack_dual46_state

        self.horizon = int(horizon)
        self._action_46 = pack_dual46_state(
            SONIC_DEFAULT_ANGLES_29,
            np.zeros(12, dtype=np.float32),
            np.zeros(3, dtype=np.float32),
        )
        self.metadata = {"policy": "HoldPosePolicyClient"}

    def infer(self, obs_request: dict[str, Any]) -> dict[str, Any]:
        return {
            "actions": np.tile(self._action_46[None, :], (self.horizon, 1)),
            "policy_timing": {"infer_ms": 0.1},
        }

    def close(self) -> None:
        pass
