#!/usr/bin/env python3
"""Test E: Free-base gravity-enabled foot-ground contact & 1.0 s passive standing verification."""

import argparse
import sys
import traceback

sys.path.insert(0, "/home/daji/users/xuyan/my_project/G1/OpenHLM/src")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Free-base standing & foot-contact verification for G1 EDU U8 + Revo2")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationCfg, SimulationContext

from isaac_sim4OpenHLM.config.g1_edu_u8_revo2_cfg import G1_EDU_U8_REVO2_CFG


def main():
    sim_cfg = SimulationCfg(dt=1.0 / 200.0, device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    gcfg = sim_utils.GroundPlaneCfg()
    gcfg.func("/World/defaultGroundPlane", gcfg)

    cfg = G1_EDU_U8_REVO2_CFG.copy()
    cfg.prim_path = "/World/Robot"
    cfg.init_state = cfg.init_state.copy()
    cfg.init_state.pos = (0.0, 0.0, 0.793)
    cfg.init_state.joint_pos = {".*": 0.0}
    cfg.actuators = dict(cfg.actuators)
    # Stiffened open-loop PD purely to verify foot-ground contact without active RL balance controller
    for k in ["legs", "feet", "waist", "arms"]:
        cfg.actuators[k] = cfg.actuators[k].copy()
        cfg.actuators[k].stiffness = 200.0
        cfg.actuators[k].damping = 15.0

    robot = Articulation(cfg=cfg)
    sim.reset()
    default_q = robot.data.default_joint_pos.torch.clone()
    robot.write_joint_position_to_sim_index(position=default_q)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(default_q))

    b_idx = {n: i for i, n in enumerate(robot.body_names)}
    z_hist, lf_z_hist, rf_z_hist = [], [], []
    for _ in range(200):  # 1.0 s @ 200 Hz
        robot.set_joint_position_target_index(target=default_q)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(sim_cfg.dt)
        pos = robot.data.root_pos_w.torch[0].detach().cpu().numpy()
        bpos = robot.data.body_link_pos_w.torch[0].detach().cpu().numpy()
        z_hist.append(float(pos[2]))
        lf_z_hist.append(float(bpos[b_idx["left_ankle_roll_link"], 2]))
        rf_z_hist.append(float(bpos[b_idx["right_ankle_roll_link"], 2]))

    root_pos = robot.data.root_pos_w.torch[0].detach().cpu().numpy()
    qx, qy, qz, qw = robot.data.root_quat_w.torch[0].detach().cpu().numpy()
    up_z = float(1.0 - 2.0 * (qx * qx + qy * qy))
    lin_vel = robot.data.root_lin_vel_w.torch[0].detach().cpu().numpy()
    finite_ok = bool(np.isfinite(root_pos).all() and np.isfinite(lin_vel).all())
    print("=== [TEST E] 1.0 s Free-Base Gravity-On Foot-Contact & Standing Check ===")
    print(f"  pelvis pos_end={root_pos.round(4)} m (z_min={min(z_hist):.4f}, z_max={max(z_hist):.4f})")
    print(f"  ankle_roll_link z_end: L={lf_z_hist[-1]:.4f} m, R={rf_z_hist[-1]:.4f} m (expected ~0.035 m)")
    print(f"  upright_cos={up_z:.4f}, lin_vel_end={lin_vel.round(4)} m/s, finite_ok={finite_ok}")
    assert finite_ok and root_pos[2] > 0.70 and up_z > 0.90 and abs(lf_z_hist[-1] - 0.035) < 0.01
    print("  [PASS] Foot-ground contact & 1.0 s gravity-on standing stability PASSED!")


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        rc = 1
    finally:
        simulation_app.close()
    sys.exit(rc)
