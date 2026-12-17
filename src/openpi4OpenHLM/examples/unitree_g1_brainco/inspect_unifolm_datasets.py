"""Comprehensive diagnostic & calibration tool for the 4 Unitree G1 + BrainCo datasets.

Checks performed:
  1. Per-channel distributions (min, q01, median, q99, max) & NaN/Inf audit for:
       - WBT `observation.state.hand_state` & `action.hand_cmd` (and verifies `fig6d ≈ 1 - hand_state`)
       - Tabletop `observation.state[14:26]` & `action[14:26]`
       - Resulting 5-finger weighted `grasp_open_ratio` (excluding [1] thumb_lat)
  2. Base quaternion convention (`[qx, qy, qz, qw]`) & derived `root = [roll, pitch, yaw_vel]` stats.
  3. WBT wrist joint order verification via mesh-free MuJoCo forward kinematics on `g1_mocap_29dof.xml`:
       Compares `as_stored` vs `yrp_to_rpy` ([4,5,6] -> [5,6,4]) against `left/right_ee_pose_gripper_torso`
       and against Tabletop `kLeftWristRoll/Pitch/Yaw` distributions.
  4. WBT action-to-state temporal lag analysis: `mean |action(t) - state(t+k)|` for k = 0..6.
  5. Exports a 3-camera RGB montage (`head + left_wrist + right_wrist`) per dataset + `inspect_report.md`.
"""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as R
import tyro

from openpi.policies.brainco_layout import (
    STARK_HAND_CHANNEL_NAMES_6,
    compute_root_rpy_yawvel_seq,
    grasp_open_ratio,
    permute_arm_yrp_to_rpy,
)

WBT_NAMES = (
    "G1_WBT_Brainco_Supermarket_Shelf_Organizing",
    "G1_WBT_Brainco_Pick_Up_Fruit",
)
TABLETOP_NAMES = (
    "G1_Brainco_PickDrink_Dataset",
    "G1_Brainco_PickApple_Dataset",
)


def _fmt_quantiles(arr: np.ndarray) -> str:
    q = np.quantile(arr, [0.0, 0.01, 0.5, 0.99, 1.0])
    return f"min={q[0]:+.4f}, q01={q[1]:+.4f}, med={q[2]:+.4f}, q99={q[3]:+.4f}, max={q[4]:+.4f}"


def _read_parquets(ds_dir: Path, max_files: int = 4) -> dict[str, np.ndarray]:
    files = sorted((ds_dir / "data").glob("chunk-*/file-*.parquet"))[:max_files]
    if not files:
        raise FileNotFoundError(f"No parquet files found under {ds_dir / 'data'}")
    tables = [pq.read_table(f) for f in files]
    cols: dict[str, list[np.ndarray]] = {name: [] for name in tables[0].column_names}
    for t in tables:
        d = t.to_pydict()
        for k, v in d.items():
            cols[k].append(np.asarray(v))
    return {k: np.concatenate(v, axis=0) for k, v in cols.items()}


def _load_meshfree_mujoco_model(xml_path: Path):
    import mujoco

    tree = ET.parse(xml_path)
    root = tree.getroot()
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag == "mesh" or (
                child.tag == "geom" and ("mesh" in child.attrib or child.attrib.get("type") == "mesh")
            ):
                parent.remove(child)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def _check_wbt_wrist_fk(cols: dict[str, np.ndarray], xml_path: Path, max_samples: int = 1500) -> dict[str, float | str]:
    import mujoco

    model = _load_meshfree_mujoco_model(xml_path)
    data = mujoco.MjData(model)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    lwrist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    rwrist_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")

    valid = np.ones(len(cols["episode_index"]), dtype=bool)
    if "observation.state.recomputed_ee_valid" in cols:
        valid &= cols["observation.state.recomputed_ee_valid"].reshape(-1) > 0
    idxs = np.where(valid)[0]
    if len(idxs) > max_samples:
        rng = np.random.default_rng(42)
        idxs = np.sort(rng.choice(idxs, size=max_samples, replace=False))

    l_arm = cols["observation.state.left_arm"][idxs]
    r_arm = cols["observation.state.right_arm"][idxs]
    waist = cols["observation.state.waist_state_joint"][idxs]
    l_ee = cols["observation.state.left_ee_pose_gripper_torso"][idxs]  # [x, y, z, roll, pitch, yaw]
    r_ee = cols["observation.state.right_ee_pose_gripper_torso"][idxs]

    def eval_order(permute_yrp: bool) -> tuple[float, float]:
        la = permute_arm_yrp_to_rpy(l_arm) if permute_yrp else l_arm
        ra = permute_arm_yrp_to_rpy(r_arm) if permute_yrp else r_arm

        # Fit constant tool offset p_tool in wrist frame and R_offset = R_fk^T R_gt across frames:
        # p_gt_in_torso = p_wrist_in_torso + R_wrist_in_torso @ p_tool
        a_mats_l, b_vecs_l, rel_rots_l = [], [], []
        a_mats_r, b_vecs_r, rel_rots_r = [], [], []

        for i in range(len(idxs)):
            data.qpos[:] = 0.0
            data.qpos[3] = 1.0  # qw = 1
            data.qpos[19:22] = waist[i]
            data.qpos[22:29] = la[i]
            data.qpos[29:36] = ra[i]
            mujoco.mj_kinematics(model, data)

            p_t = data.xpos[torso_id].copy()
            r_t = data.xmat[torso_id].reshape(3, 3).copy()

            for wid, ee_i, a_list, b_list, rot_list in (
                (lwrist_id, l_ee[i], a_mats_l, b_vecs_l, rel_rots_l),
                (rwrist_id, r_ee[i], a_mats_r, b_vecs_r, rel_rots_r),
            ):
                p_w_in_t = r_t.T @ (data.xpos[wid] - p_t)
                r_w_in_t = r_t.T @ data.xmat[wid].reshape(3, 3)
                a_list.append(r_w_in_t)
                b_list.append(ee_i[0:3] - p_w_in_t)
                r_gt = R.from_euler("xyz", ee_i[3:6], degrees=False).as_matrix()
                rot_list.append(r_w_in_t.T @ r_gt)

        def pos_and_rot_residual(a_list, b_list, rot_list) -> tuple[float, float]:
            a_mat = np.concatenate(a_list, axis=0)  # [3N, 3]
            b_vec = np.concatenate(b_list, axis=0)  # [3N]
            p_tool, _, _, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
            pos_err = np.linalg.norm((a_mat @ p_tool - b_vec).reshape(-1, 3), axis=-1)

            # Mean rotation via SVD projection onto SO(3), then geodesic angle residual
            m_sum = np.sum(np.stack(rot_list, axis=0), axis=0)
            u, _, vt = np.linalg.svd(m_sum)
            r_mean = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
            ang_errs = []
            for r_i in rot_list:
                d_r = r_mean.T @ r_i
                cos_th = np.clip((np.trace(d_r) - 1.0) * 0.5, -1.0, 1.0)
                ang_errs.append(np.degrees(np.arccos(cos_th)))
            return float(np.mean(pos_err) * 1000.0), float(np.mean(ang_errs))

        lp_mm, lr_deg = pos_and_rot_residual(a_mats_l, b_vecs_l, rel_rots_l)
        rp_mm, rr_deg = pos_and_rot_residual(a_mats_r, b_vecs_r, rel_rots_r)
        return 0.5 * (lp_mm + rp_mm), 0.5 * (lr_deg + rr_deg)

    pos_as_stored_mm, rot_as_stored_deg = eval_order(permute_yrp=False)
    pos_yrp2rpy_mm, rot_yrp2rpy_deg = eval_order(permute_yrp=True)
    recommended = "yrp_to_rpy" if rot_yrp2rpy_deg + 1.0 < rot_as_stored_deg else "as_stored"
    return {
        "pos_as_stored_mm": pos_as_stored_mm,
        "rot_as_stored_deg": rot_as_stored_deg,
        "pos_yrp_to_rpy_mm": pos_yrp2rpy_mm,
        "rot_yrp_to_rpy_deg": rot_yrp2rpy_deg,
        "recommended_wbt_wrist_order": recommended,
    }


def _compute_lag_table(cols: dict[str, np.ndarray], max_k: int = 6) -> dict[str, list[float]]:
    ep = cols["episode_index"].reshape(-1)
    groups = {
        "left_arm": ("observation.state.left_arm", "action.left_arm"),
        "right_arm": ("observation.state.right_arm", "action.right_arm"),
        "left_leg": ("observation.state.left_leg", "action.left_leg"),
        "right_leg": ("observation.state.right_leg", "action.right_leg"),
        "waist": ("observation.state.waist_state_joint", "action.waist_action_joint"),
        "hand": ("observation.state.hand_state", "action.hand_cmd"),
    }
    out: dict[str, list[float]] = {g: [] for g in groups}
    for k in range(max_k + 1):
        if k == 0:
            valid = np.ones(len(ep), dtype=bool)
            s_idx = np.arange(len(ep))
            a_idx = s_idx
        else:
            valid = ep[:-k] == ep[k:]
            a_idx = np.where(valid)[0]
            s_idx = a_idx + k
        for g, (sk, ak) in groups.items():
            err = np.mean(np.abs(cols[ak][a_idx] - cols[sk][s_idx]))
            out[g].append(float(err))
    return out


def _save_three_cam_montage(ds_dir: Path, cam_keys: tuple[str, str, str], out_png: Path) -> bool:
    imgs = []
    for ck in cam_keys:
        vids = sorted((ds_dir / "videos" / ck).glob("chunk-*/file-*.mp4"))
        if not vids:
            return False
        container = av.open(str(vids[0]))
        frame = next(container.decode(video=0))
        rgb = frame.to_ndarray(format="rgb24")
        container.close()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(bgr, ck.split(".")[-1], (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        imgs.append(bgr)
    montage = np.concatenate(imgs, axis=1)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), montage)
    return True


def main(
    raw_dir: str,
    *,
    report_dir: str | None = None,
    mjcf_path: str | None = None,
    max_parquet_files: int = 4,
) -> None:
    raw_root = Path(raw_dir).expanduser().resolve()
    rep_root = Path(report_dir).expanduser().resolve() if report_dir else (raw_root / "inspect_report")
    rep_root.mkdir(parents=True, exist_ok=True)

    if mjcf_path is None:
        default_xml = Path(__file__).resolve().parents[1] / "unitree_g1" / "robot_assets" / "g1_mocap_29dof.xml"
    else:
        default_xml = Path(mjcf_path).expanduser().resolve()

    lines: list[str] = ["# Unitree G1 + BrainCo Dataset Diagnostic & Calibration Report\n"]

    for name in (*WBT_NAMES, *TABLETOP_NAMES):
        ds_dir = raw_root / name
        if not ds_dir.exists():
            lines.append(f"## {name} (NOT FOUND at `{ds_dir}`)\n")
            continue

        is_wbt = name in WBT_NAMES
        print(f"Inspecting {name} (is_wbt={is_wbt})...")
        cols = _read_parquets(ds_dir, max_files=max_parquet_files)
        n_rows = len(cols["episode_index"])
        n_eps = len(np.unique(cols["episode_index"]))
        lines.append(f"## `{name}` ({'WBT 29-DoF + 12D Hand' if is_wbt else 'Tabletop 14D Arm + True 6-DoF 12D Hand'})")
        lines.append(f"- Loaded sample rows: **{n_rows}** across **{n_eps}** episodes.")

        # NaN/Inf audit
        nan_cols = [k for k, v in cols.items() if np.issubdtype(v.dtype, np.floating) and not np.all(np.isfinite(v))]
        lines.append(f"- Non-finite (NaN/Inf) float columns: **{nan_cols if nan_cols else 'None (0 NaNs)'}**")

        if is_wbt:
            hs = cols["observation.state.hand_state"]
            ha = cols["action.hand_cmd"]
            if "observation.state.left_fig6d" in cols:
                fig_l = cols["observation.state.left_fig6d"]
                sum_check = float(np.median(hs[:, :6] + fig_l))
                lines.append(f"- Polarity check `median(hand_state[:6] + left_fig6d)` = **{sum_check:.4f}** (≈1.0 confirms `fig6d = 1 - hand_state`).")

            # Quaternion & root check
            q = cols["observation.state.state_base_rot_quat"]
            q_med_abs = np.median(np.abs(q), axis=0)
            lines.append(
                f"- Base quaternion `median(|qx, qy, qz, qw|)` = `{[round(float(x), 4) for x in q_med_abs]}` "
                f"(`|qw|` dominant at idx 3 confirms `xyzw` order)."
            )
            # Compute root per episode
            ep_ids = cols["episode_index"].reshape(-1)
            roots = []
            for eid in np.unique(ep_ids)[:20]:
                m = ep_ids == eid
                roots.append(compute_root_rpy_yawvel_seq(q[m], fps=30.0))
            root_all = np.concatenate(roots, axis=0)
            for ri, rname in enumerate(("roll", "pitch", "yaw_vel")):
                lines.append(f"  - `root.{rname}`: `{_fmt_quantiles(root_all[:, ri])}`")

            # FK wrist check
            if default_xml.exists():
                fk_res = _check_wbt_wrist_fk(cols, default_xml)
                lines.append(
                    f"- **MuJoCo FK Wrist Order Check**:\n"
                    f"  - `as_stored` (cols `[4,5,6]` -> `[roll,pitch,yaw]`): pos residual = `{fk_res['pos_as_stored_mm']:.2f} mm`, "
                    f"rot residual = `{fk_res['rot_as_stored_deg']:.2f} deg`\n"
                    f"  - `yrp_to_rpy` (cols `[5,6,4]` -> `[roll,pitch,yaw]`): pos residual = `{fk_res['pos_yrp_to_rpy_mm']:.2f} mm`, "
                    f"rot residual = `{fk_res['rot_yrp_to_rpy_deg']:.2f} deg`\n"
                    f"  - **Recommended `--wbt_wrist_order`**: **`{fk_res['recommended_wbt_wrist_order']}`**"
                )

            # Lag table
            lags = _compute_lag_table(cols, max_k=6)
            lines.append("- **Action-State Lag `mean|action(t) - state(t+k)|` (k = 0..6)**:")
            for g, vals in lags.items():
                best_k = int(np.argmin(vals))
                v_str = ", ".join(f"k={i}:{v:.4f}" for i, v in enumerate(vals))
                lines.append(f"  - `{g}` (min at **k={best_k}**): {v_str}")

            cam_keys = (
                "observation.images.head_stereo_left",
                "observation.images.wrist_left",
                "observation.images.wrist_right",
            )
        else:
            hs = cols["observation.state"][:, 14:26]
            ha = cols["action"][:, 14:26]
            s_arm_l = cols["observation.state"][:, 0:7]
            lines.append(
                f"- Tabletop left wrist `[Roll, Pitch, Yaw]` medians: "
                f"`{[round(float(x), 4) for x in np.median(s_arm_l[:, 4:7], axis=0)]}`"
            )
            cam_keys = (
                "observation.images.cam_left_high",
                "observation.images.cam_left_wrist",
                "observation.images.cam_right_wrist",
            )

        # Hand channel quantiles
        lines.append("- **Hand 12-D Channels (`0.0 = open, 1.0 = closed`)**:")
        for side_idx, side in enumerate(("Left", "Right")):
            for ci, cname in enumerate(STARK_HAND_CHANNEL_NAMES_6):
                idx = side_idx * 6 + ci
                lines.append(f"  - `{side}.{cname}` state: `{_fmt_quantiles(hs[:, idx])}` | cmd: `{_fmt_quantiles(ha[:, idx])}`")

        # Grasp openness proxy quantiles
        gl_s = grasp_open_ratio(hs[:, 0:6], low=0.0, high=0.8)
        gr_s = grasp_open_ratio(hs[:, 6:12], low=0.0, high=0.8)
        gl_a = grasp_open_ratio(ha[:, 0:6], low=0.0, high=0.8)
        gr_a = grasp_open_ratio(ha[:, 6:12], low=0.0, high=0.8)
        lines.append("- **5-Finger Grasp Openness Proxy (`1.0 = open, 0.0 = closed`, `thumb_lat` excluded, `high=0.8`)**:")
        lines.append(f"  - Left  state[7]: `{_fmt_quantiles(gl_s)}` | action[7]: `{_fmt_quantiles(gl_a)}`")
        lines.append(f"  - Right state[15]: `{_fmt_quantiles(gr_s)}` | action[15]: `{_fmt_quantiles(gr_a)}`")

        png_path = rep_root / f"{name}_3cam.png"
        if _save_three_cam_montage(ds_dir, cam_keys, png_path):
            lines.append(f"- 3-Camera montage saved to `{png_path.name}`.\n")
        else:
            lines.append("- 3-Camera montage skipped (video files missing).\n")

    report_md = rep_root / "inspect_report.md"
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[OK] Wrote diagnostic report to {report_md}")
    print("\n".join(lines))


if __name__ == "__main__":
    tyro.cli(main)
