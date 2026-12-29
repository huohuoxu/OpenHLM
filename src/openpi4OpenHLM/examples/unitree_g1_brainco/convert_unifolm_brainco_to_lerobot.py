"""Convert Unitree UnifoLM WBT & Tabletop BrainCo v3.0 datasets into OpenHLM-compatible
46-D LeRobot v2.1 datasets (+ 5% episode validation split and sample-level `action_loss_mask`).

Outputs (under `$HF_LEROBOT_HOME` / `$LEROBOT_HOME`):
  --mode wbt:
    - `<repo_prefix>/g1_brainco_wbt46`
    - `<repo_prefix>/g1_brainco_wbt46_val`
  --mode tabletop:
    - `<repo_prefix>/g1_brainco_tabletop46`
    - `<repo_prefix>/g1_brainco_tabletop46_val`
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
import shutil
from typing import Literal

import av
from lerobot.common.datasets import video_utils as lerobot_video_utils
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
import numpy as np
from PIL import Image
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm import tqdm
import tyro

from openpi.policies.brainco_layout import (
    MASK_TABLETOP_46,
    MASK_WBT_46,
    TOTAL_DIM,
    assemble_tabletop_26_to_46,
    assemble_wbt_frame_46,
    compute_root_rpy_yawvel_seq,
    permute_arm_yrp_to_rpy,
)

WBT_SOURCES = (
    "G1_WBT_Brainco_Supermarket_Shelf_Organizing",
    "G1_WBT_Brainco_Pick_Up_Fruit",
)
TABLETOP_SOURCES = (
    "G1_Brainco_PickDrink_Dataset",
    "G1_Brainco_PickApple_Dataset",
)


def _resize_with_pad_224(rgb: np.ndarray, target_h: int = 224, target_w: int = 224) -> np.ndarray:
    """Exact PIL bilinear resize_with_pad matching OpenHLM's convert_g1_data_to_lerobot.py."""
    h, w = rgb.shape[:2]
    if h == target_h and w == target_w:
        return rgb
    ratio = max(w / target_w, h / target_h)
    rh = max(1, int(h / ratio))
    rw = max(1, int(w / ratio))
    pil_im = Image.fromarray(rgb).resize((rw, rh), resample=Image.BILINEAR)
    canvas = Image.new("RGB", (target_w, target_h), 0)
    canvas.paste(pil_im, (max(0, int((target_w - rw) / 2)), max(0, int((target_h - rh) / 2))))
    return np.asarray(canvas, dtype=np.uint8)


class SequentialChunkVideoReader:
    """Fast sequential PyAV reader for LeRobot v3.0 concatenated chunk MP4 files."""

    def __init__(self) -> None:
        self._path: Path | None = None
        self._container: av.container.InputContainer | None = None
        self._stream = None
        self._iter = None
        self._buffered_frame = None
        self._last_time: float = -1.0

    def close(self) -> None:
        if self._container is not None:
            self._container.close()
        self._path = None
        self._container = None
        self._stream = None
        self._iter = None
        self._buffered_frame = None
        self._last_time = -1.0

    def _open(self, mp4_path: Path) -> None:
        self.close()
        self._path = mp4_path
        self._container = av.open(str(mp4_path))
        self._stream = self._container.streams.video[0]
        self._stream.thread_type = "AUTO"
        self._iter = self._container.decode(video=0)
        self._buffered_frame = None
        self._last_time = -1.0

    def read_clip(
        self,
        mp4_path: Path,
        from_timestamp: float,
        num_frames: int,
        fps: float = 30.0,
    ) -> list[np.ndarray]:
        if self._path != mp4_path or self._container is None:
            self._open(mp4_path)

        # Seek only if cursor is past from_timestamp or far behind (> 2.0s)
        tol = 0.55 / fps
        if self._last_time > from_timestamp + tol or (self._last_time >= 0 and from_timestamp - self._last_time > 2.0):
            assert self._container is not None and self._stream is not None
            seek_sec = max(0.0, from_timestamp - 0.5)
            pts = int(seek_sec / float(self._stream.time_base))
            self._container.seek(pts, stream=self._stream)
            self._iter = self._container.decode(video=0)
            self._buffered_frame = None
            self._last_time = -1.0

        frames_out: list[np.ndarray] = []
        last_rgb: np.ndarray | None = None

        def next_frame():
            if self._buffered_frame is not None:
                f = self._buffered_frame
                self._buffered_frame = None
                return f
            return next(self._iter)

        while len(frames_out) < num_frames:
            try:
                frame = next_frame()
            except StopIteration:
                break
            t_sec = float(frame.pts * frame.time_base) if frame.pts is not None else (self._last_time + 1.0 / fps)
            self._last_time = t_sec
            if t_sec < from_timestamp - tol:
                continue
            rgb = _resize_with_pad_224(frame.to_ndarray(format="rgb24"))
            last_rgb = rgb
            frames_out.append(rgb)

        if not frames_out:
            raise RuntimeError(f"Decoded 0 frames from {mp4_path} at from_timestamp={from_timestamp}")
        while len(frames_out) < num_frames:
            frames_out.append(last_rgb.copy())
        return frames_out


def _create_output_dataset(repo_id: str, fps: int, image_storage: Literal["image", "video_h264"]) -> LeRobotDataset:
    out_dir = HF_LEROBOT_HOME / repo_id
    if out_dir.exists():
        print(f"Removing existing output dataset: {out_dir}")
        shutil.rmtree(out_dir)

    img_dtype = "image" if image_storage == "image" else "video"
    features = {
        "head_image_left": {"dtype": img_dtype, "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
        "left_wrist_image": {"dtype": img_dtype, "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
        "right_wrist_image": {"dtype": img_dtype, "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
        "state": {"dtype": "float32", "shape": (TOTAL_DIM,), "names": ["state"]},
        "actions": {"dtype": "float32", "shape": (TOTAL_DIM,), "names": ["actions"]},
        "action_loss_mask": {"dtype": "float32", "shape": (TOTAL_DIM,), "names": ["action_loss_mask"]},
    }
    return LeRobotDataset.create(
        repo_id=repo_id,
        robot_type="unitree_g1_brainco",
        fps=fps,
        features=features,
        image_writer_threads=8,
        image_writer_processes=4,
    )


def _load_v3_episodes_meta(ds_dir: Path) -> tuple[dict, dict[int, str], list[dict]]:
    info = json.loads((ds_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    tasks_tbl = pq.read_table(ds_dir / "meta" / "tasks.parquet").to_pandas()
    # Handle LeRobot v3 tasks.parquet layout (task string can be index or column)
    tasks_map: dict[int, str] = {}
    if "task_index" in tasks_tbl.columns and "task" in tasks_tbl.columns:
        for _, row in tasks_tbl.iterrows():
            tasks_map[int(row["task_index"])] = str(row["task"])
    elif "task_index" in tasks_tbl.columns:
        for idx_val, row in tasks_tbl.iterrows():
            tasks_map[int(row["task_index"])] = str(idx_val)
    else:
        for i, row in enumerate(tasks_tbl.itertuples()):
            tasks_map[i] = str(row[1])

    ep_files = sorted((ds_dir / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    episodes: list[dict] = []
    for ef in ep_files:
        t = pq.read_table(ef)
        keep_cols = [c for c in t.column_names if not c.startswith("stats/")]
        episodes.extend(t.select(keep_cols).to_pylist())
    episodes.sort(key=lambda r: int(r["episode_index"]))
    return info, tasks_map, episodes


def main(
    raw_dir: str,
    *,
    mode: Literal["wbt", "tabletop"],
    repo_prefix: str = "unifolm",
    wbt_wrist_order: Literal["as_stored", "yrp_to_rpy"] = "as_stored",
    leg_root_source: Literal["state_shift", "action"] = "state_shift",
    lookahead: int = 1,
    hand_low: float = 0.0,
    hand_high: float = 0.8,
    val_ratio: float = 0.05,
    max_episodes_per_source: int | None = None,
    image_storage: Literal["image", "video_h264"] = "image",
    seed: int = 42,
) -> None:
    if image_storage == "video_h264":
        # Patch lerobot 0.1.0 default codec from libsvtav1 to h264 so system ffmpeg succeeds
        lerobot_video_utils.encode_video_frames = functools.partial(
            lerobot_video_utils.encode_video_frames, vcodec="h264"
        )

    raw_root = Path(raw_dir).expanduser().resolve()
    source_names = WBT_SOURCES if mode == "wbt" else TABLETOP_SOURCES
    train_repo = f"{repo_prefix}/g1_brainco_{mode}46"
    val_repo = f"{repo_prefix}/g1_brainco_{mode}46_val"

    train_ds = _create_output_dataset(train_repo, fps=30, image_storage=image_storage)
    val_ds = _create_output_dataset(val_repo, fps=30, image_storage=image_storage)

    cam_keys = (
        (
            "observation.images.head_stereo_left",
            "observation.images.wrist_left",
            "observation.images.wrist_right",
        )
        if mode == "wbt"
        else (
            "observation.images.cam_left_high",
            "observation.images.cam_left_wrist",
            "observation.images.cam_right_wrist",
        )
    )

    total_train_ep, total_val_ep = 0, 0

    for src_name in source_names:
        ds_dir = raw_root / src_name
        if not ds_dir.exists():
            raise FileNotFoundError(f"Source dataset directory not found: {ds_dir}")

        info, tasks_map, episodes = _load_v3_episodes_meta(ds_dir)
        fps = float(info.get("fps", 30.0))
        data_tmpl = info.get("data_path", "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet")
        vid_tmpl = info.get("video_path", "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")

        # Filter episodes whose underlying parquet and 3 video chunks exist on disk (supports --sample_only)
        avail_eps = []
        for ep in episodes:
            p_file = ds_dir / data_tmpl.format(
                chunk_index=int(ep["data/chunk_index"]), file_index=int(ep["data/file_index"])
            )
            if not p_file.exists():
                continue
            vids_ok = True
            for ck in cam_keys:
                vf = ds_dir / vid_tmpl.format(
                    video_key=ck,
                    chunk_index=int(ep[f"videos/{ck}/chunk_index"]),
                    file_index=int(ep[f"videos/{ck}/file_index"]),
                )
                if not vf.exists():
                    vids_ok = False
                    break
            if vids_ok:
                avail_eps.append(ep)

        if max_episodes_per_source is not None:
            avail_eps = avail_eps[:max_episodes_per_source]
        if not avail_eps:
            raise RuntimeError(f"No available episodes with complete parquet + 3 RGB videos in {ds_dir}")

        rng = np.random.default_rng(seed)
        n_val = max(1, int(round(len(avail_eps) * val_ratio))) if len(avail_eps) >= 2 else 0
        val_ep_ids = set(
            int(avail_eps[i]["episode_index"])
            for i in rng.choice(len(avail_eps), size=n_val, replace=False)
        ) if n_val > 0 else set()

        print(f"[{src_name}] Converting {len(avail_eps)} episodes (train={len(avail_eps) - n_val}, val={n_val})...")

        cached_pq_path: Path | None = None
        cached_pq_table = None
        vid_readers = [SequentialChunkVideoReader() for _ in range(3)]

        try:
            for ep in tqdm(avail_eps, desc=src_name):
                ep_idx = int(ep["episode_index"])
                p_file = ds_dir / data_tmpl.format(
                    chunk_index=int(ep["data/chunk_index"]), file_index=int(ep["data/file_index"])
                )
                if cached_pq_path != p_file:
                    cached_pq_table = pq.read_table(p_file)
                    cached_pq_path = p_file

                sub_tbl = cached_pq_table.filter(pc.equal(cached_pq_table["episode_index"], ep_idx))
                cols = {k: np.asarray(v) for k, v in sub_tbl.to_pydict().items()}
                order = np.argsort(cols["frame_index"].reshape(-1))
                cols = {k: v[order] for k, v in cols.items()}
                ep_len = len(order)
                if ep_len == 0:
                    continue

                # Resolve language instruction
                ep_tasks = ep.get("tasks")
                if isinstance(ep_tasks, list) and ep_tasks:
                    task_str = str(ep_tasks[0])
                else:
                    t_idx = int(cols["task_index"].reshape(-1)[0]) if "task_index" in cols else 0
                    task_str = tasks_map.get(t_idx, src_name.replace("_", " "))

                # Decode 3 RGB streams
                cam_frames = []
                for ci, ck in enumerate(cam_keys):
                    vf = ds_dir / vid_tmpl.format(
                        video_key=ck,
                        chunk_index=int(ep[f"videos/{ck}/chunk_index"]),
                        file_index=int(ep[f"videos/{ck}/file_index"]),
                    )
                    from_ts = float(ep[f"videos/{ck}/from_timestamp"])
                    cam_frames.append(vid_readers[ci].read_clip(vf, from_timestamp=from_ts, num_frames=ep_len, fps=fps))

                # Build 46-D state, actions, and action_loss_mask
                if mode == "wbt":
                    if "observation.state.recomputed_ee_valid" in cols:
                        # Keep episode alignment continuous; only inspect uses valid mask
                        pass
                    s_la = cols["observation.state.left_arm"].astype(np.float32)
                    s_ra = cols["observation.state.right_arm"].astype(np.float32)
                    a_la = cols["action.left_arm"].astype(np.float32)
                    a_ra = cols["action.right_arm"].astype(np.float32)
                    if wbt_wrist_order == "yrp_to_rpy":
                        s_la = permute_arm_yrp_to_rpy(s_la)
                        s_ra = permute_arm_yrp_to_rpy(s_ra)
                        a_la = permute_arm_yrp_to_rpy(a_la)
                        a_ra = permute_arm_yrp_to_rpy(a_ra)

                    s_ll = cols["observation.state.left_leg"].astype(np.float32)
                    s_rl = cols["observation.state.right_leg"].astype(np.float32)
                    s_w = cols["observation.state.waist_state_joint"].astype(np.float32)
                    s_root = compute_root_rpy_yawvel_seq(cols["observation.state.state_base_rot_quat"], fps=fps)
                    s_hand = cols["observation.state.hand_state"].astype(np.float32)

                    a_w = cols["action.waist_action_joint"].astype(np.float32)
                    a_hand = cols["action.hand_cmd"].astype(np.float32)
                    if leg_root_source == "state_shift":
                        shift_idx = np.minimum(np.arange(ep_len) + lookahead, ep_len - 1)
                        a_ll = s_ll[shift_idx]
                        a_rl = s_rl[shift_idx]
                        a_root = s_root[shift_idx]
                    else:
                        a_ll = cols["action.left_leg"].astype(np.float32)
                        a_rl = cols["action.right_leg"].astype(np.float32)
                        a_root = compute_root_rpy_yawvel_seq(cols["action.action_base_rot"], fps=fps)

                    states_46 = assemble_wbt_frame_46(
                        s_la, s_ra, s_ll, s_rl, s_w, s_root, s_hand, hand_low=hand_low, hand_high=hand_high
                    )
                    actions_46 = assemble_wbt_frame_46(
                        a_la, a_ra, a_ll, a_rl, a_w, a_root, a_hand, hand_low=hand_low, hand_high=hand_high
                    )
                    loss_mask = MASK_WBT_46
                else:
                    states_46 = assemble_tabletop_26_to_46(
                        cols["observation.state"], hand_low=hand_low, hand_high=hand_high
                    )
                    actions_46 = assemble_tabletop_26_to_46(cols["action"], hand_low=hand_low, hand_high=hand_high)
                    loss_mask = MASK_TABLETOP_46

                target_ds = val_ds if ep_idx in val_ep_ids else train_ds
                for t in range(ep_len):
                    target_ds.add_frame(
                        {
                            "head_image_left": cam_frames[0][t],
                            "left_wrist_image": cam_frames[1][t],
                            "right_wrist_image": cam_frames[2][t],
                            "state": states_46[t],
                            "actions": actions_46[t],
                            "action_loss_mask": loss_mask,
                            "task": task_str,
                        }
                    )
                target_ds.save_episode()
                if ep_idx in val_ep_ids:
                    total_val_ep += 1
                else:
                    total_train_ep += 1
        finally:
            for vr in vid_readers:
                vr.close()

    print(
        f"[DONE] Mode={mode}: train={train_repo} ({total_train_ep} eps, {train_ds.meta.total_frames} frames) | "
        f"val={val_repo} ({total_val_ep} eps, {val_ds.meta.total_frames} frames)"
    )


if __name__ == "__main__":
    tyro.cli(main)
