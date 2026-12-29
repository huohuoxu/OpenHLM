#!/usr/bin/env python3
"""Stage-2 True Camera-Rendered Closed-Loop 18-D (12D Hand + 6D Wrist) Tactile Residual Anchored PPO.

Runs 100% locally on `.172`:
  - Frozen Dual-Expert VLA + Whole-Body `RL Token` server runs on local `127.0.0.1:<port>` (e.g. GPU 4/6).
  - Isaac Lab (`--headless --enable_cameras`) + `AnchoredPPOTrainer` runs on local SIM GPU (e.g. GPU 3).
  - Every `open_loop_sonic_ticks=25` (0.50 s), renders fresh 3-camera RGB images and queries
    `(a_ref_chunk_46, e_rl_64)`.
  - At every 50 Hz physics tick, pushes pure objective sensor measurements
    `x_tac = [F_tilde(10), q_hand(12), q_wrist(6)]` into `TactileSensorWindow28D` (16 frames = 0.32 s).
  - Every `policy_stride_ticks=5` (10 Hz decision rate over 50 Hz sensor window), outputs 18-D
    target actions (`[hand_12, wrist_6]`) with zero hard clipping locks and pure sparse milestone
    rewards (`+0.5` clean lift >= 0.06m, `+0.5` placed in tray & not fallen; `0` + early stop on
    fall, post-lift drop, or crush force violation).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train Stage-2 Closed-Loop 18-D Tactile Residual Anchored PPO")
parser.add_argument("--host", type=str, default="127.0.0.1")
parser.add_argument("--port", type=int, default=8021)
parser.add_argument("--tactile_calib", type=str, required=True, help="Path to Stage-1 tactile_calib.json")
parser.add_argument("--save_dir", type=str, required=True)
parser.add_argument("--instruction", type=str, default="Pick up the bottle on the table and place it on the tray.")
parser.add_argument("--num_episodes", type=int, default=120)
parser.add_argument("--update_every_episodes", type=int, default=6)
parser.add_argument("--max_sonic_ticks", type=int, default=950, help="950 ticks @ 50Hz = 19.0 s")
parser.add_argument("--open_loop_sonic_ticks", type=int, default=25, help="25 ticks @ 50Hz = 0.50 s")
parser.add_argument("--policy_stride_ticks", type=int, default=5, help="5 ticks @ 50Hz = 10 Hz PPO steps over 50 Hz tactile window")
parser.add_argument("--settle_ticks", type=int, default=45)
parser.add_argument("--blend_frames", type=int, default=5)
parser.add_argument("--ablate_zero_rlt", action="store_true", default=False, help="Zero out e_rl for strict ablation")
parser.add_argument("--contact_challenge_prob", type=float, default=0.60, help="Prob of sampling low-friction/mass/crush challenge per episode")
parser.add_argument("--friction_min", type=float, default=0.42)
parser.add_argument("--friction_max", type=float, default=0.85)
parser.add_argument("--mass_min", type=float, default=0.12)
parser.add_argument("--mass_max", type=float, default=0.34)
parser.add_argument("--crush_force_limit_n", type=float, default=52.0, help="Crush force termination threshold (N) on challenge episodes (0=off)")
parser.add_argument("--lr", type=float, default=2.5e-4)
parser.add_argument("--anchor_coef", type=float, default=0.30)
parser.add_argument("--p_ref_drop", type=float, default=0.30)
parser.add_argument("--ent_coef", type=float, default=0.004)
parser.add_argument("--ppo_epochs", type=int, default=4)
parser.add_argument("--minibatch_size", type=int, default=64)
parser.add_argument("--init_hand_std", type=float, default=0.055)
parser.add_argument("--init_wrist_std", type=float, default=0.030)
parser.add_argument("--seed", type=int, default=4026, help="Training seed distinct from demo seed 2026 & eval seed 9001")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch

from isaac_sim4OpenHLM.clients.openpi_ws_client import OpenPIWebsocketClient, resize_with_pad_rgb
from isaac_sim4OpenHLM.controllers.tactile_residual_ppo import (
    WRIST_HW_IDX_6,
    AnchoredPPOTrainer,
    RolloutBuffer,
    TactileNormalizer,
    TactileResidualActorCritic18D,
    TactileSensorWindow28D,
    save_residual_policy_checkpoint,
)
from isaac_sim4OpenHLM.envs.g1_table_shelf_env import G1TableShelfEvalCfg, G1TableShelfEvalEnv
from isaac_sim4OpenHLM.experts.bottle_to_plate_expert import (
    StratifiedHomeResetSampler,
    evaluate_episode_quality_gate,
)

SONIC_PLANNER_IDLE_HW_29 = np.array([
    -0.060, -0.006, -0.020,  0.240, -0.189,  0.005,
    -0.038, -0.006, -0.020,  0.210, -0.180,  0.005,
     0.016,  0.006,  0.003,
     0.005,  0.255, -0.450,  1.067, -0.183, -0.061,  0.035,
     0.007, -0.250,  0.485,  1.048,  0.102, -0.041, -0.095,
], dtype=np.float64)


def main() -> int:
    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    rng = np.random.default_rng(args_cli.seed)

    save_dir = Path(args_cli.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    normalizer = TactileNormalizer.load_json(args_cli.tactile_calib)
    device = args_cli.device

    env_cfg = G1TableShelfEvalCfg(
        scene_preset="tabletop_reach",
        policy_variant="release",
        use_gpu_sonic=True,
        load_planner=False,
        randomize_objects=False,
        seed=args_cli.seed,
        device=device,
    )
    env = G1TableShelfEvalEnv(env_cfg)
    client = OpenPIWebsocketClient(host=args_cli.host, port=args_cli.port, timeout_s=180.0, retries=90)
    sampler = StratifiedHomeResetSampler(num_episodes=max(args_cli.num_episodes, 64), seed=args_cli.seed)

    policy = TactileResidualActorCritic18D(
        rlt_dim=64,
        tac_in_dim=28,
        tac_feat_dim=128,
        act_dim=18,
        mlp_hidden=256,
        p_ref_drop=args_cli.p_ref_drop,
        ablate_zero_rlt=args_cli.ablate_zero_rlt,
        init_hand_std=args_cli.init_hand_std,
        init_wrist_std=args_cli.init_wrist_std,
    ).to(device)
    trainer = AnchoredPPOTrainer(
        policy,
        lr=args_cli.lr,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        vf_coef=0.5,
        ent_coef=args_cli.ent_coef,
        anchor_coef=args_cli.anchor_coef,
        ppo_epochs=args_cli.ppo_epochs,
        minibatch_size=args_cli.minibatch_size,
        device=device,
    )

    n_params = sum(p.numel() for p in policy.parameters())
    mode_tag = "ABLATION(e_rl=0)" if args_cli.ablate_zero_rlt else "FULL(RL_Token+18D)"
    print(
        f"=== [Stage-2 Closed-Loop 18D Anchored PPO] mode={mode_tag} | params={n_params/1e6:.3f}M | "
        f"episodes={args_cli.num_episodes} | calib={normalizer.to_dict()} ===",
        flush=True,
    )

    tac_window = TactileSensorWindow28D(normalizer, window_len=16)
    buffer = RolloutBuffer()
    episode_logs: list[dict[str, Any]] = []
    update_logs: list[dict[str, Any]] = []
    best_rolling_ret = -1e9
    t_all = time.perf_counter()

    try:
        for ep_idx in range(args_cli.num_episodes):
            t0_ep = time.perf_counter()
            smp = sampler.get_slot_sample(ep_idx, retry_idx=0)
            is_challenge = bool(rng.random() < args_cli.contact_challenge_prob)
            if is_challenge:
                b_fric = float(rng.uniform(args_cli.friction_min, args_cli.friction_max))
                b_mass = float(rng.uniform(args_cli.mass_min, args_cli.mass_max))
                crush_limit = float(args_cli.crush_force_limit_n)
            else:
                b_fric = None
                b_mass = None
                crush_limit = 0.0

            phys_info = env.set_bottle_physics_challenge(friction=b_fric, mass_kg=b_mass)
            env.reset(settle_ticks=1, reset_overrides=smp.to_reset_overrides())
            hold_body = np.tile(SONIC_PLANNER_IDLE_HW_29.reshape(1, 29), (max(55, args_cli.settle_ticks + 5), 1))
            hold_root = np.zeros((hold_body.shape[0], 3), dtype=np.float64)
            env.wbc.set_body_chunk_32(hold_body, hold_root, chunk_fps=50.0, blend_frames=0)
            for _ in range(args_cli.settle_ticks):
                st_s = env._read_raw_state()
                wbc_s = env.wbc.step(st_s["root_quat_wxyz"], st_s["root_ang_vel_b"], st_s["body_q_hw"], st_s["body_dq_hw"])
                lh_s, rh_s, _ = env.hand_driver.step_50hz()
                env._apply_targets_and_step_physics(wbc_s["body_q_target_hw_29"], lh_s, rh_s, render=False)
            env.sim.render()
            env.scene.update(env.cfg.physics_dt)
            env.sonic_tick = 0
            env._last_obs_tick = 0

            st0 = env._read_raw_state()
            tac_window.reset(st0["tactile_10"], st0["hand_norm_12"], st0["body_q_hw"][list(WRIST_HW_IDX_6)])
            obs = env.get_vla_observation(include_third_person=False)

            ep_steps: list[dict[str, Any]] = []
            lifted_awarded = False
            max_lift = 0.0
            max_tac_n = 0.0
            any_fallen = False
            crush_violated = False
            dropped_after_lift = False
            in_tray_hold_chunks = 0
            free_space_res_norms: list[float] = []
            contact_res_norms: list[float] = []

            num_chunks = max(1, (args_cli.max_sonic_ticks + args_cli.open_loop_sonic_ticks - 1) // args_cli.open_loop_sonic_ticks)

            policy.eval()
            for c_idx in range(num_chunks):
                req = {
                    "observation/head_image_left": resize_with_pad_rgb(obs["head_image_left"], 224, 224),
                    "observation/left_wrist_image": resize_with_pad_rgb(obs["left_wrist_image"], 224, 224),
                    "observation/right_wrist_image": resize_with_pad_rgb(obs["right_wrist_image"], 224, 224),
                    "observation/state": obs["state"].astype(np.float32),
                    "prompt": args_cli.instruction,
                }
                resp = client.infer(req)
                actions_46 = np.asarray(resp["actions"], dtype=np.float32)
                e_rl_np = np.asarray(resp.get("rl_token", np.zeros(64, dtype=np.float32)), dtype=np.float32).reshape(64)
                ticks_this = min(args_cli.open_loop_sonic_ticks, args_cli.max_sonic_ticks - c_idx * args_cli.open_loop_sonic_ticks)

                def _policy_fn(tac_win_np: np.ndarray, a_ref_18: np.ndarray, st_before: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
                    with torch.no_grad():
                        a_t, lp_t, v_t, mu_t, dm_t = policy.act(
                            torch.from_numpy(e_rl_np)[None].to(device),
                            torch.from_numpy(tac_win_np)[None].to(device),
                            torch.from_numpy(a_ref_18)[None].to(device),
                            deterministic=False,
                            apply_ref_dropout=False,  # Reference Action Dropout is applied cleanly inside AnchoredPPOTrainer.update
                        )
                    a_np = a_t[0].cpu().numpy().astype(np.float32)
                    mu_np = mu_t[0].cpu().numpy().astype(np.float32)
                    res_norm = float(np.linalg.norm(mu_np - a_ref_18))
                    if float(np.max(st_before["tactile_10"])) <= normalizer.f_noise:
                        free_space_res_norms.append(res_norm)
                    else:
                        contact_res_norms.append(res_norm)
                    meta = {
                        "e_rl": e_rl_np.copy(),
                        "tac_win": tac_win_np.copy(),
                        "a_ref": a_ref_18.copy(),
                        "action": a_np.copy(),
                        "log_prob": float(lp_t[0].item()),
                        "value": float(v_t[0].item()),
                        "dropped": bool(dm_t[0, 0].item()),
                    }
                    return a_np, meta

                obs, chunk_info = env.step_vla_chunk_with_tactile_policy(
                    actions_46,
                    tac_window=tac_window,
                    policy_fn=_policy_fn,
                    open_loop_sonic_ticks=ticks_this,
                    policy_stride_ticks=args_cli.policy_stride_ticks,
                    chunk_fps=30.0,
                    blend_frames=args_cli.blend_frames,
                    crush_force_limit_n=crush_limit,
                    render_every=0,
                    include_third_person=False,
                )

                max_lift = max(max_lift, float(chunk_info["max_bottle_lift_m"]))
                max_tac_n = max(max_tac_n, float(chunk_info["max_tactile_n"]))

                # Process step records and assign pure sparse milestone rewards
                ep_terminated = False
                for rec in chunk_info["step_records"]:
                    rew = 0.0
                    done_step = False
                    if (not lifted_awarded) and rec["lift_m"] >= 0.06 and rec["active_fingers"] >= 2 and (not rec["crush_violated"]):
                        rew += 0.5
                        lifted_awarded = True

                    if rec["fallen"]:
                        any_fallen = True
                        done_step = True
                        ep_terminated = True
                    elif rec["crush_violated"]:
                        crush_violated = True
                        rew = 0.0
                        done_step = True
                        ep_terminated = True
                    elif lifted_awarded and rec["lift_m"] < 0.025 and (not rec["in_plate_now"]):
                        dropped_after_lift = True
                        rew = 0.0
                        done_step = True
                        ep_terminated = True

                    rec_meta = rec["meta"]
                    rec_meta["reward"] = float(rew)
                    rec_meta["done"] = bool(done_step)
                    ep_steps.append(rec_meta)
                    if ep_terminated:
                        break

                if ep_terminated:
                    break

                # Check early clean completion inside tray
                raw_now = env._read_raw_state()
                g_now = evaluate_episode_quality_gate(raw_now, any_tick_fallen=any_fallen)
                r_hand_open = float(np.mean(raw_now["hand_norm_12"][6:12])) < 0.45
                if g_now["passed"] and r_hand_open:
                    in_tray_hold_chunks += 1
                    if in_tray_hold_chunks >= 3:
                        break
                else:
                    in_tray_hold_chunks = 0

            # Final episode terminal milestone (+0.5 if clean placement in tray & not fallen/crushed)
            final_raw = env._read_raw_state()
            gate = evaluate_episode_quality_gate(final_raw, any_tick_fallen=any_fallen)
            clean_success = bool(gate["passed"] and (not crush_violated) and (not dropped_after_lift))
            if ep_steps:
                if clean_success:
                    ep_steps[-1]["reward"] += 0.5
                ep_steps[-1]["done"] = True
                for stp in ep_steps:
                    buffer.add(
                        stp["e_rl"],
                        stp["tac_win"],
                        stp["a_ref"],
                        stp["action"],
                        stp["log_prob"],
                        stp["value"],
                        stp["reward"],
                        stp["done"],
                        stp["dropped"],
                    )

            ep_ret = sum(s["reward"] for s in ep_steps)
            ep_rec = {
                "episode": ep_idx,
                "challenge": is_challenge,
                "friction": phys_info["friction"],
                "mass_kg": phys_info["mass_kg"],
                "crush_limit_n": crush_limit,
                "return": round(float(ep_ret), 3),
                "lifted": bool(lifted_awarded),
                "success": clean_success,
                "fallen": any_fallen,
                "crush_violated": crush_violated,
                "dropped_after_lift": dropped_after_lift,
                "max_lift_m": round(max_lift, 4),
                "max_tactile_n": round(max_tac_n, 2),
                "free_res_norm": round(float(np.mean(free_space_res_norms)), 4) if free_space_res_norms else 0.0,
                "contact_res_norm": round(float(np.mean(contact_res_norms)), 4) if contact_res_norms else 0.0,
                "ppo_steps": len(ep_steps),
                "wall_s": round(time.perf_counter() - t0_ep, 1),
            }
            episode_logs.append(ep_rec)

            # PPO update every N episodes
            upd_str = ""
            if (ep_idx + 1) % args_cli.update_every_episodes == 0 or (ep_idx + 1) == args_cli.num_episodes:
                upd_stats = trainer.update(buffer)
                buffer.clear()
                recent = episode_logs[-max(12, args_cli.update_every_episodes * 2) :]
                roll_ret = float(np.mean([r["return"] for r in recent]))
                roll_succ = float(np.mean([1.0 if r["success"] else 0.0 for r in recent]))
                roll_lift = float(np.mean([1.0 if r["lifted"] else 0.0 for r in recent]))
                upd_rec = {
                    "episode": ep_idx + 1,
                    "rolling_return": round(roll_ret, 4),
                    "rolling_success": round(roll_succ, 4),
                    "rolling_lift": round(roll_lift, 4),
                    **upd_stats,
                }
                update_logs.append(upd_rec)
                upd_str = (
                    f" | PPO upd: roll_ret={roll_ret:.3f} roll_succ={roll_succ:.2f} "
                    f"ppo={upd_stats.get('loss_ppo',0):.4f} anc={upd_stats.get('loss_anchor',0):.4f} "
                    f"kl={upd_stats.get('approx_kl',0):.4f}"
                )
                save_residual_policy_checkpoint(
                    save_dir / "latest.pt", policy, normalizer, extra={"episode": ep_idx + 1, "rolling_return": roll_ret}
                )
                if roll_ret >= best_rolling_ret:
                    best_rolling_ret = roll_ret
                    save_residual_policy_checkpoint(
                        save_dir / "best.pt", policy, normalizer, extra={"episode": ep_idx + 1, "rolling_return": roll_ret}
                    )
                (save_dir / "ppo_metrics.json").write_text(
                    json.dumps(
                        {
                            "mode": mode_tag,
                            "args": vars(args_cli),
                            "best_rolling_return": round(best_rolling_ret, 4),
                            "total_wall_min": round((time.perf_counter() - t_all) / 60.0, 2),
                            "updates": update_logs,
                            "episodes": episode_logs,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

            print(
                f"  [Ep {ep_idx+1:03d}/{args_cli.num_episodes} {'CHAL' if is_challenge else 'STD '}] "
                f"ret={ep_ret:.1f} succ={int(clean_success)} lift={int(lifted_awarded)} "
                f"drop={int(dropped_after_lift)} crush={int(crush_violated)} "
                f"Fmax={max_tac_n:5.1f}N free_d={ep_rec['free_res_norm']:.3f} wall={ep_rec['wall_s']:4.1f}s{upd_str}",
                flush=True,
            )

    finally:
        client.close()

    print(
        f"=== [Stage-2 PPO DONE] mode={mode_tag} | best_roll_ret={best_rolling_ret:.3f} | "
        f"wall={(time.perf_counter()-t_all)/60.0:.1f} min -> {save_dir / 'best.pt'} ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    rc = 0
    try:
        rc = main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        rc = 1
    finally:
        try:
            simulation_app.close()
        except Exception:
            pass
    sys.exit(rc)
