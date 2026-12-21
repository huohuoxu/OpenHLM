#!/usr/bin/env python3
"""Automated verification of VLA <-> SONIC + Revo2 contract alignment (no SimulationApp needed):
  1. Bit-exact parity between isaac_sim4OpenHLM 46-D packing & openpi4OpenHLM brainco_layout.py
  2. Revo2 Stark [0, 1] <-> physical radians round-trip accuracy
  3. Strict two-branch isolation:
       - Body Expert idx 7 & 15 grasp proxies NEVER affect Revo2 hand commands
       - Hand Action Expert [34:46] NEVER affects SONIC body inputs
  4. 30 Hz [50, 46] -> 50 Hz [83, ...] resampling, yaw integration & cross-fade continuity
  5. Live `sonic_release` ONNX (mode_id=0 "g1") 15-tick numerical closed-loop check
  6. OpenPI RFC-6455 WebSocket + msgpack_numpy loopback round-trip test
"""

from __future__ import annotations

import base64
import hashlib
import math
import socket
import struct
import sys
import threading
import numpy as np

sys.path.insert(0, "/home/daji/users/xuyan/my_project/G1/OpenHLM/src")
sys.path.insert(0, "/home/daji/users/xuyan/my_project/G1/OpenHLM/src/openpi4OpenHLM/src")

from openpi.policies import brainco_layout as openpi_layout
from isaac_sim4OpenHLM.clients.openpi_ws_client import OpenPIWebsocketClient, packb_numpy, unpackb_numpy
from isaac_sim4OpenHLM.config.g1_edu_u8_revo2_cfg import (
    REVO2_UPPER_LIMITS_RAD,
    SONIC_DEFAULT_ANGLES_29,
)
from isaac_sim4OpenHLM.controllers.revo2_hand_driver import (
    Revo2DirectHandDriver,
    revo2_rad_to_stark_norm_12,
    stark_norm_to_revo2_rad_12,
)
from isaac_sim4OpenHLM.controllers.sonic_wbc import (
    SonicWBCConfig,
    SonicWholeBodyController,
    quat_yaw,
)
from isaac_sim4OpenHLM.envs.g1_table_shelf_env import (
    grasp_open_ratio_5finger,
    pack_dual46_state,
    split_dual46_action_chunk,
)


def test_1_layout_parity_with_openpi():
    rng = np.random.default_rng(7)
    body_29 = rng.uniform(-0.8, 0.8, size=(29,)).astype(np.float32)
    hand_12 = rng.uniform(0.0, 1.0, size=(12,)).astype(np.float32)
    root_3 = np.array([0.05, -0.08, 0.35], dtype=np.float32)

    s_isaac = pack_dual46_state(body_29, hand_12, root_3)
    s_openpi = openpi_layout.assemble_wbt_frame_46(
        left_arm_7=body_29[15:22],
        right_arm_7=body_29[22:29],
        left_leg_6=body_29[0:6],
        right_leg_6=body_29[6:12],
        waist_3=body_29[12:15],
        root_3=root_3,
        hand_12=hand_12,
    )
    diff = float(np.max(np.abs(s_isaac - s_openpi)))
    assert diff < 1e-6, f"46-D packing mismatch vs openpi brainco_layout: {diff}"

    # Verify thumb_lat (channel 1) is strictly excluded from grasp openness proxy
    h6_a = np.array([0.4, 0.0, 0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    h6_b = np.array([0.4, 0.99, 0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    assert abs(float(grasp_open_ratio_5finger(h6_a)) - float(grasp_open_ratio_5finger(h6_b))) < 1e-7
    print("[PASS] 1. 46-D layout & 5-finger grasp proxy bit-exact with openpi brainco_layout.py")


def test_2_revo2_unit_roundtrip():
    rng = np.random.default_rng(11)
    norm_12 = rng.uniform(0.0, 1.0, size=(12,)).astype(np.float32)
    rad_12 = stark_norm_to_revo2_rad_12(norm_12)
    assert np.all(rad_12[:6] <= REVO2_UPPER_LIMITS_RAD + 1e-6)
    assert np.all(rad_12[6:12] <= REVO2_UPPER_LIMITS_RAD + 1e-6)
    rec_12 = revo2_rad_to_stark_norm_12(rad_12[:6], rad_12[6:12])
    err = float(np.max(np.abs(norm_12 - rec_12)))
    assert err < 1e-6, f"Revo2 unit round-trip error {err}"
    print("[PASS] 2. Revo2 Stark [0,1] <-> physical radians round-trip exact")


def test_3_strict_two_branch_isolation():
    rng = np.random.default_rng(13)
    chunk_a = rng.uniform(0.0, 0.8, size=(50, 46)).astype(np.float32)
    chunk_b = chunk_a.copy()
    # Mutate Body grasp proxies idx 7 & 15 drastically
    chunk_b[:, 7] = 1.0 - chunk_b[:, 7]
    chunk_b[:, 15] = 0.0

    ba, ra, ha = split_dual46_action_chunk(chunk_a)
    bb, rb, hb = split_dual46_action_chunk(chunk_b)
    assert np.allclose(ba, bb) and np.allclose(ra, rb) and np.allclose(ha, hb), "idx 7,15 leaked!"

    # Mutate Hand Action Expert outputs [34:46] drastically
    chunk_c = chunk_a.copy()
    chunk_c[:, 34:46] = 1.0 - chunk_c[:, 34:46]
    bc, rc, hc = split_dual46_action_chunk(chunk_c)
    assert np.allclose(ba, bc) and np.allclose(ra, rc), "Hand Expert leaked into Body/SONIC!"
    assert np.max(np.abs(ha - hc)) > 0.1, "Hand Expert changes were not propagated!"

    # Also verify exact match with openpi_layout.action46_to_u8_44
    u8_44 = openpi_layout.action46_to_u8_44(chunk_a)
    assert np.allclose(u8_44[:, 7:13], ha[:, 0:6], atol=1e-6)
    assert np.allclose(u8_44[:, 20:26], ha[:, 6:12], atol=1e-6)
    assert np.allclose(u8_44[:, 41:44], ra, atol=1e-6)
    print("[PASS] 3. Strict two-branch split (Body->SONIC, Hand->Revo2, idx 7/15 discarded)")


def test_4_resampling_and_sonic_release_streaming():
    cfg = SonicWBCConfig(policy_variant="release", deploy_root="auto", load_planner=False, use_gpu=False)
    wbc = SonicWholeBodyController(cfg)
    assert "models/sonic_release" in wbc.resolved_deploy_root, f"Unexpected root: {wbc.resolved_deploy_root}"

    q_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    wbc.reset(q_wxyz, np.zeros(3), SONIC_DEFAULT_ANGLES_29.copy(), np.zeros(29))

    # Build a smooth 50-step 30 Hz chunk turning left at 0.3 rad/s & raising right arm
    h = 50
    t30 = np.arange(h) / 30.0
    q_hw = np.tile(SONIC_DEFAULT_ANGLES_29.reshape(1, 29), (h, 1))
    q_hw[:, 22] += -0.4 * np.sin(0.5 * math.pi * t30 / t30[-1])  # right shoulder pitch
    root = np.zeros((h, 3), dtype=np.float64)
    root[:, 2] = 0.30  # +0.30 rad/s yaw rate
    seq = wbc.set_body_chunk_32(q_hw, root, chunk_fps=30.0, blend_frames=5)
    assert seq.timesteps >= 83, f"Expected >=83 50Hz frames, got {seq.timesteps}"
    # Check yaw advanced smoothly over 1.0 s (~0.30 rad)
    y0 = quat_yaw(seq.body_quat[0])
    y50 = quat_yaw(seq.body_quat[50])
    assert 0.22 < (y50 - y0) < 0.36, f"Unexpected yaw integration: {y50 - y0:.4f} rad"

    # Step 15 SONIC ticks & ensure finite, reasonable outputs
    hand_drv = Revo2DirectHandDriver(control_hz=50.0)
    hand_drv.reset()
    hand_seq_30 = np.linspace(0.0, 0.8, h)[:, None] * np.ones((1, 12))
    h50 = hand_drv.set_hand_chunk_12(hand_seq_30, chunk_fps=30.0, blend_frames=5)
    assert h50.shape == (83, 12)

    for _ in range(15):
        out = wbc.step(q_wxyz, np.zeros(3), SONIC_DEFAULT_ANGLES_29.copy(), np.zeros(29))
        assert np.isfinite(out["body_q_target_hw_29"]).all()
        lh_r, rh_r, hn = hand_drv.step_50hz()
        assert lh_r.shape == (6,) and rh_r.shape == (6,) and np.all((hn >= 0.0) & (hn <= 1.0))

    # Inject a second chunk and verify cursor yaw stays anchored at executed tick (not overshot to end of chunk 1)
    y_cursor = quat_yaw(wbc.current_motion.body_quat[wbc.current_frame])
    seq2 = wbc.set_body_chunk_32(q_hw, np.zeros((h, 3)), chunk_fps=30.0, blend_frames=5)
    assert abs(quat_yaw(seq2.body_quat[10]) - y_cursor) < 0.05, "Chunk 2 yaw overshot unexecuted tail!"
    print(f"[PASS] 4. 30Hz->50Hz streaming + sonic_release ONNX verified (15 ticks, root={wbc.resolved_deploy_root})")


def test_5_websocket_client_loopback():
    """Spin up a tiny stdlib RFC-6455 echo server and verify OpenPIWebsocketClient msgpack_numpy round-trip."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)

    def _serve_one():
        conn, _ = srv.accept()
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += conn.recv(4096)
        hdrs = buf.decode("latin1").split("\r\n")
        key = [h.split(":", 1)[1].strip() for h in hdrs if h.lower().startswith("sec-websocket-key:")][0]
        acc = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()).decode()
        conn.sendall(
            f"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {acc}\r\n\r\n".encode()
        )
        def _send(payload: bytes):
            n = len(payload)
            if n < 126:
                hdr = bytes([0x82, n])
            elif n < 65536:
                hdr = bytes([0x82, 126]) + struct.pack("!H", n)
            else:
                hdr = bytes([0x82, 127]) + struct.pack("!Q", n)
            conn.sendall(hdr + payload)

        # Send metadata
        _send(packb_numpy({"test": "ok"}))
        # Read 1 masked client frame (>65536 bytes to exercise 64-bit length framing too!)
        rb = bytearray()
        def _exact(k: int) -> bytes:
            while len(rb) < k:
                rb.extend(conn.recv(65536))
            o = bytes(rb[:k])
            del rb[:k]
            return o
        _, b2 = _exact(2)
        plen = b2 & 0x7F
        if plen == 126:
            (plen,) = struct.unpack("!H", _exact(2))
        elif plen == 127:
            (plen,) = struct.unpack("!Q", _exact(8))
        mk = _exact(4)
        pl = np.bitwise_xor(np.frombuffer(_exact(plen), dtype=np.uint8), np.frombuffer(mk, dtype=np.uint8)[np.arange(plen) & 3]).tobytes()
        obs = unpackb_numpy(pl)
        assert obs["observation/state"].shape == (46,)
        _send(packb_numpy({"actions": np.ones((50, 46), dtype=np.float32) * 0.25}))
        conn.close()
        srv.close()

    t = threading.Thread(target=_serve_one, daemon=True)
    t.start()
    client = OpenPIWebsocketClient("127.0.0.1", port, retries=3)
    assert client.metadata == {"test": "ok"}
    res = client.infer(
        {
            "observation/head_image_left": np.zeros((224, 224, 3), dtype=np.uint8),
            "observation/state": np.zeros((46,), dtype=np.float32),
            "prompt": "test",
        }
    )
    assert res["actions"].shape == (50, 46) and np.allclose(res["actions"], 0.25)
    client.close()
    t.join(timeout=2.0)
    print("[PASS] 5. Zero-dep RFC-6455 WebSocket + msgpack_numpy large-frame round-trip verified")


if __name__ == "__main__":
    test_1_layout_parity_with_openpi()
    test_2_revo2_unit_roundtrip()
    test_3_strict_two_branch_isolation()
    test_4_resampling_and_sonic_release_streaming()
    test_5_websocket_client_loopback()
    print("\n=== ALL 5 VLA <-> SONIC + REVO2 ALIGNMENT TESTS PASSED! ===")
