import asyncio
import http
import io
import logging
import time
import traceback

import numpy as np
from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy
import websockets.asyncio.server as _server
import websockets.frames

try:
    import cv2 as _cv2
except ImportError:  # pragma: no cover
    _cv2 = None

from PIL import Image as _PILImage

logger = logging.getLogger(__name__)


def _decode_jpeg_obs_images(obs: dict) -> float:
    """Decode any JPEG-encoded byte images in `obs` in-place to RGB uint8 HxWx3 arrays.

    Backwards-compatible: raw numpy arrays pass through untouched with 0 overhead.
    """
    t0 = time.monotonic()
    decoded_any = False
    for k, v in list(obs.items()):
        if isinstance(v, (bytes, bytearray, memoryview)):
            raw = bytes(v)
            if len(raw) >= 4 and raw[:2] == b"\xff\xd8":
                if _cv2 is not None:
                    arr = np.frombuffer(raw, dtype=np.uint8)
                    bgr = _cv2.imdecode(arr, _cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise ValueError(f"Failed to decode JPEG image for key {k}")
                    obs[k] = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2RGB)
                else:
                    obs[k] = np.asarray(_PILImage.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
                decoded_any = True
    return (time.monotonic() - t0) * 1000.0 if decoded_any else 0.0


class WebsocketPolicyServer:
    """Serves a policy using the websocket protocol.

    Supports:
      - Optional high-quality JPEG byte payloads for image keys (auto-decoded to RGB uint8).
      - Per-request dynamic `num_steps` (`num_steps` / `inference/num_steps`).
      - Inference-Time RTC kwargs (`rtc/inference_delay`, `rtc/execution_horizon`, `rtc/action_prefix`,
        `rtc/max_guidance_weight`, `rtc/schedule`).
    """

    def __init__(
        self,
        policy: _base_policy.BasePolicy,
        host: str = "0.0.0.0",
        port: int | None = None,
        metadata: dict | None = None,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self):
        async with _server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            process_request=_health_check,
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket: _server.ServerConnection):
        logger.info(f"Connection from {websocket.remote_address} opened")
        packer = msgpack_numpy.Packer()

        await websocket.send(packer.pack(self._metadata))

        prev_total_time = None
        while True:
            try:
                start_time = time.monotonic()
                obs = msgpack_numpy.unpackb(await websocket.recv())

                decode_ms = _decode_jpeg_obs_images(obs)

                # Extract RTC & dynamic inference parameters from obs if present
                extra_kwargs = {}
                if "rtc/inference_delay" in obs:
                    extra_kwargs["inference_delay"] = obs.pop("rtc/inference_delay")
                if "rtc/execution_horizon" in obs:
                    extra_kwargs["execution_horizon"] = obs.pop("rtc/execution_horizon")
                if "rtc/action_prefix" in obs:
                    extra_kwargs["action_prefix"] = obs.pop("rtc/action_prefix")
                if "rtc/max_guidance_weight" in obs:
                    extra_kwargs["max_guidance_weight"] = obs.pop("rtc/max_guidance_weight")
                if "rtc/schedule" in obs:
                    extra_kwargs["rtc_schedule"] = obs.pop("rtc/schedule")
                if "inference/num_steps" in obs:
                    extra_kwargs["num_steps"] = max(1, min(30, int(obs.pop("inference/num_steps"))))
                elif "num_steps" in obs:
                    extra_kwargs["num_steps"] = max(1, min(30, int(obs.pop("num_steps"))))

                infer_t0 = time.monotonic()
                action = self._policy.infer(obs, **extra_kwargs)
                infer_ms = (time.monotonic() - infer_t0) * 1000.0
                gpu_ms = float(action.get("policy_timing", {}).get("infer_ms", infer_ms))
                rtc_active = (
                    "action_prefix" in extra_kwargs and extra_kwargs["action_prefix"] is not None
                )

                action["server_timing"] = {
                    "infer_ms": infer_ms + decode_ms,
                    "policy_ms": infer_ms,
                    "gpu_ms": gpu_ms,
                    "decode_ms": decode_ms,
                    "rtc_active": bool(rtc_active),
                }
                if "num_steps" in extra_kwargs:
                    action["server_timing"]["num_steps"] = int(extra_kwargs["num_steps"])
                if prev_total_time is not None:
                    action["server_timing"]["prev_total_ms"] = prev_total_time * 1000.0

                await websocket.send(packer.pack(action))
                prev_total_time = time.monotonic() - start_time

            except websockets.ConnectionClosed:
                logger.info(f"Connection from {websocket.remote_address} closed")
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise


def _health_check(connection: _server.ServerConnection, request: _server.Request) -> _server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    # Continue with the normal request handling.
