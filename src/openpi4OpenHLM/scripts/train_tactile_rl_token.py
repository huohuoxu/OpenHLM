#!/usr/bin/env python3
"""Stage-1 Offline Physics-Supervised Training for Whole-Body-Aware Tactile RL Token.

Runs locally on `.172` (single 48GB RTX 4090):
  1. Loads 200 tactile demo `.npz` episodes (`sim_home_tactile_200`) and fits `TactileNormalizer`
     (`tactile_calib.json`) strictly on training episodes (180 train / 20 val split).
  2. Runs a SINGLE frozen BF16 pass of `PI0DualExpertPytorch` (exact 10-step Euler denoising)
     to pre-extract and cache compact whole-body latents on disk (`stride=2` @ 15 Hz,
     ~22k overlapping 50-step windows):
       - `prefix_compact` (2x2 pooled 3-cam visual tokens 192 + trimmed valid language & 34-D discrete body state)
       - `body_out` (`[50, 1024]` full whole-body 34-D planning hidden states)
       - `hand_out` (`[51, 1024]` 1 hand-state + 50 hand-action hidden states)
  3. Trains `RLTokenEncoder` + `RLTokenFutureDecoder` for 60 epochs predicting future 50-step
     10-D normalized fingertip tactile forces + 18-D end-effector motion (`[hand_12, wrist_6]`).
  4. Saves best `rlt_encoder.pt`, `rlt_full.pt`, `tactile_calib.json`, and `stage1_metrics.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from openpi.models import model as _model
from openpi.models_pytorch.tactile_rl_token import (
    RLTokenEncoder,
    RLTokenFutureDecoder,
    TactileNormalizer,
    compute_stage1_rlt_loss,
    extract_ee18_from_dual46,
    extract_wholebody_vla_latents_and_actions,
)
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("train_tactile_rl_token")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Stage-1 Whole-Body Tactile RL Token Encoder-Decoder")
    p.add_argument("--data-dir", type=str, required=True, help="Directory containing episodes/episode_*.npz")
    p.add_argument("--policy-config", type=str, default="brainco_dual_s3_sim_home")
    p.add_argument("--policy-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--cache-dir", type=str, default="", help="Optional latent cache dir (default: <out-dir>/latent_cache)")
    p.add_argument("--memmap-dir", type=str, default="/tmp/xuyan_stage1_mm", help="Fast local NVMe dir for Stage-1 memmap")
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--frame-stride", type=int, default=2, help="Subsample stride on 30 Hz demos (2 -> 15 Hz)")
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--num-denoise-steps", type=int, default=10)
    p.add_argument("--extract-batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--contact-boost", type=float, default=3.0)
    p.add_argument("--ee18-weight", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max-episodes", type=int, default=0, help="Debug cap on episode count (0 = all)")
    return p.parse_args()


def _load_episode_list(data_dir: Path, max_episodes: int = 0) -> list[Path]:
    if (data_dir / "npz").is_dir():
        ep_dir = data_dir / "npz"
    elif (data_dir / "episodes").is_dir():
        ep_dir = data_dir / "episodes"
    else:
        ep_dir = data_dir
    files = sorted(ep_dir.glob("episode_*.npz"))
    if not files:
        files = sorted(ep_dir.glob("*.npz"))
    if max_episodes > 0:
        files = files[:max_episodes]
    if not files:
        raise FileNotFoundError(f"No .npz episodes found under {ep_dir}")
    return files


def _build_future_window(arr: np.ndarray, start: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Slice `[start : start + horizon]` with repeat-last padding and binary validity mask."""
    t_len = arr.shape[0]
    end = min(start + horizon, t_len)
    seg = arr[start:end]
    valid_len = seg.shape[0]
    mask = np.zeros((horizon,), dtype=np.float32)
    mask[:valid_len] = 1.0
    if valid_len < horizon:
        pad = np.repeat(seg[-1:], horizon - valid_len, axis=0)
        seg = np.concatenate([seg, pad], axis=0)
    return seg.astype(np.float32), mask


def preextract_episode_latents(
    ep_files: list[Path],
    policy: Any,
    normalizer: TactileNormalizer,
    cache_dir: Path,
    *,
    frame_stride: int = 2,
    horizon: int = 50,
    num_steps: int = 10,
    extract_batch_size: int = 16,
    device: str = "cuda",
) -> list[Path]:
    """Extract and cache compact whole-body frozen VLA latents per episode in BF16."""
    import jax

    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_paths: list[Path] = []
    model = policy._model
    t_start = time.perf_counter()

    for idx, ep_path in enumerate(ep_files):
        out_pt = cache_dir / f"{ep_path.stem}_s{frame_stride}.pt"
        if out_pt.exists():
            cached_paths.append(out_pt)
            continue

        d = np.load(ep_path, allow_pickle=False)
        head = d["head_image_left"]
        lw = d["left_wrist_image"]
        rw = d["right_wrist_image"]
        states = d["state"].astype(np.float32)
        actions = d["actions"].astype(np.float32)
        tactile_raw = d["tactile_10"].astype(np.float32)
        prompt = str(d["prompt"].item()) if d["prompt"].ndim == 0 else str(d["prompt"])

        t_len = states.shape[0]
        sample_indices = list(range(0, max(1, t_len - 1), frame_stride))
        tactile_norm = normalizer.normalize_np(tactile_raw)
        ee18_all = extract_ee18_from_dual46(actions)

        pref_list = []
        pmask_list = []
        body_list = []
        hand_list = []
        gt_tac_list = []
        gt_ee18_list = []
        vmask_list = []

        for b0 in range(0, len(sample_indices), extract_batch_size):
            batch_idx = sample_indices[b0 : b0 + extract_batch_size]
            transformed_items = []
            for ti in batch_idx:
                req = {
                    "observation/head_image_left": head[ti],
                    "observation/left_wrist_image": lw[ti],
                    "observation/right_wrist_image": rw[ti],
                    "observation/state": states[ti],
                    "prompt": prompt,
                }
                transformed_items.append(policy._input_transform(req))
                gt_t, vm = _build_future_window(tactile_norm, ti, horizon)
                gt_e, _ = _build_future_window(ee18_all, ti, horizon)
                gt_tac_list.append(gt_t)
                gt_ee18_list.append(gt_e)
                vmask_list.append(vm)

            # Collate transformed numpy pytrees into batched PyTorch tensors
            batched = jax.tree.map(
                lambda *xs: torch.from_numpy(np.stack([np.asarray(x) for x in xs], axis=0)).to(device),
                *transformed_items,
            )
            obs = _model.Observation.from_dict(batched)
            with torch.no_grad():
                lat = extract_wholebody_vla_latents_and_actions(
                    model,
                    device,
                    obs,
                    num_steps=num_steps,
                    trim_trailing_pad=False,
                )
            pref_list.append(lat["prefix_compact"].to(torch.bfloat16).cpu())
            pmask_list.append(lat["prefix_pad_mask"].to(torch.bool).cpu())
            body_list.append(lat["body_out"].to(torch.bfloat16).cpu())
            hand_list.append(lat["hand_out"].to(torch.bfloat16).cpu())

        pref_all = torch.cat(pref_list, dim=0)
        pmask_all = torch.cat(pmask_list, dim=0)
        # Trim trailing padding across the entire episode to save disk & RAM
        valid_cols = pmask_all.any(dim=0)
        last_valid = int(torch.nonzero(valid_cols, as_tuple=False)[-1].item()) + 1 if valid_cols.any() else 193
        pref_all = pref_all[:, :last_valid, :].contiguous()
        pmask_all = pmask_all[:, :last_valid].contiguous()

        payload = {
            "prefix_compact": pref_all,
            "prefix_pad_mask": pmask_all,
            "body_out": torch.cat(body_list, dim=0).contiguous(),
            "hand_out": torch.cat(hand_list, dim=0).contiguous(),
            "gt_tactile": torch.from_numpy(np.stack(gt_tac_list, axis=0)).to(torch.float16),
            "gt_ee18": torch.from_numpy(np.stack(gt_ee18_list, axis=0)).to(torch.float16),
            "valid_mask": torch.from_numpy(np.stack(vmask_list, axis=0)).to(torch.float16),
        }
        tmp_pt = out_pt.with_suffix(".tmp.pt")
        torch.save(payload, tmp_pt)
        tmp_pt.replace(out_pt)
        cached_paths.append(out_pt)

        if (idx + 1) % 10 == 0 or (idx + 1) == len(ep_files):
            el = time.perf_counter() - t_start
            logger.info(
                "Pre-extracted %d/%d episodes (last=%s, N=%d, L_pref=%d) in %.1fs",
                idx + 1,
                len(ep_files),
                ep_path.name,
                pref_all.shape[0],
                pref_all.shape[1],
                el,
            )

    return cached_paths


class CachedWholeBodyLatentDataset(Dataset):
    """Single-pass NVMe memory-mapped dataset over cached per-episode BF16 whole-body latents.

    Reads each `.pt` file ONCE from `/home` and writes compact contiguous memmaps onto fast
    local NVMe (`/tmp/xuyan_stage1_mm` by default), achieving < 3 GiB RSS and ~3 s/epoch training.
    """

    def __init__(self, pt_paths: list[Path], memmap_dir: Path, max_pref_len: int | None = None):
        self.memmap_dir = Path(memmap_dir)
        self.memmap_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self.memmap_dir / "memmap_meta.json"

        need_build = True
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("num_files") == len(pt_paths) and (max_pref_len is None or meta.get("max_pref_len") >= max_pref_len):
                need_build = False

        if need_build:
            t0 = time.perf_counter()
            # Peek first file for fixed dims and use fixed generous prefix ceiling (360 >= 192 + max valid tokens)
            it0 = torch.load(str(pt_paths[0]), map_location="cpu", weights_only=False)
            vlm_dim = int(it0["prefix_compact"].shape[2])
            b_len, b_dim = int(it0["body_out"].shape[1]), int(it0["body_out"].shape[2])
            h_len, h_dim = int(it0["hand_out"].shape[1]), int(it0["hand_out"].shape[2])
            hor = int(it0["gt_tactile"].shape[1])
            mp = max(360, int(it0["prefix_compact"].shape[1]), int(max_pref_len or 0))
            del it0

            # Stream-append raw contiguous binary files in ONE SINGLE PASS over pt_paths!
            f_pref = open(self.memmap_dir / "prefix_compact.u16", "wb")
            f_pmask = open(self.memmap_dir / "prefix_pad_mask.u8", "wb")
            f_body = open(self.memmap_dir / "body_out.u16", "wb")
            f_hand = open(self.memmap_dir / "hand_out.u16", "wb")
            f_tac = open(self.memmap_dir / "gt_tactile.f32", "wb")
            f_ee18 = open(self.memmap_dir / "gt_ee18.f32", "wb")
            f_vmask = open(self.memmap_dir / "valid_mask.f32", "wb")

            total_n = 0
            try:
                for idx, p in enumerate(pt_paths):
                    it = torch.load(str(p), map_location="cpu", weights_only=False)
                    n = int(it["prefix_compact"].shape[0])
                    lp = int(it["prefix_compact"].shape[1])
                    if lp > mp:
                        raise ValueError(f"{p.name} prefix length {lp} exceeds fixed ceiling {mp}")

                    pref_arr = np.zeros((n, mp, vlm_dim), dtype=np.uint16)
                    pref_arr[:, :lp, :] = it["prefix_compact"].contiguous().view(torch.uint16).numpy()
                    f_pref.write(pref_arr.tobytes())

                    pmask_arr = np.zeros((n, mp), dtype=np.uint8)
                    pmask_arr[:, :lp] = it["prefix_pad_mask"].to(torch.uint8).numpy()
                    f_pmask.write(pmask_arr.tobytes())

                    f_body.write(it["body_out"].contiguous().view(torch.uint16).numpy().tobytes())
                    f_hand.write(it["hand_out"].contiguous().view(torch.uint16).numpy().tobytes())
                    f_tac.write(it["gt_tactile"].float().contiguous().numpy().tobytes())
                    f_ee18.write(it["gt_ee18"].float().contiguous().numpy().tobytes())
                    f_vmask.write(it["valid_mask"].float().contiguous().numpy().tobytes())

                    total_n += n
                    del it, pref_arr, pmask_arr
                    if (idx + 1) % 30 == 0 or (idx + 1) == len(pt_paths):
                        logger.info(
                            "Packed NVMe memmap %d/%d episodes (N=%d) in %.1fs -> %s",
                            idx + 1,
                            len(pt_paths),
                            total_n,
                            time.perf_counter() - t0,
                            self.memmap_dir,
                        )
            finally:
                for fh in (f_pref, f_pmask, f_body, f_hand, f_tac, f_ee18, f_vmask):
                    fh.close()

            meta = {
                "num_files": len(pt_paths),
                "total_n": total_n,
                "max_pref_len": mp,
                "vlm_dim": vlm_dim,
                "b_len": b_len,
                "b_dim": b_dim,
                "h_len": h_len,
                "h_dim": h_dim,
                "hor": hor,
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.total_n = int(self.meta["total_n"])
        self.max_pref_len = int(self.meta["max_pref_len"])
        self.vlm_dim = int(self.meta["vlm_dim"])
        self.b_len, self.b_dim = int(self.meta["b_len"]), int(self.meta["b_dim"])
        self.h_len, self.h_dim = int(self.meta["h_len"]), int(self.meta["h_dim"])
        self.hor = int(self.meta["hor"])

        self._mm_pref = np.memmap(self.memmap_dir / "prefix_compact.u16", dtype=np.uint16, mode="r", shape=(self.total_n, self.max_pref_len, self.vlm_dim))
        self._mm_pmask = np.memmap(self.memmap_dir / "prefix_pad_mask.u8", dtype=np.uint8, mode="r", shape=(self.total_n, self.max_pref_len))
        self._mm_body = np.memmap(self.memmap_dir / "body_out.u16", dtype=np.uint16, mode="r", shape=(self.total_n, self.b_len, self.b_dim))
        self._mm_hand = np.memmap(self.memmap_dir / "hand_out.u16", dtype=np.uint16, mode="r", shape=(self.total_n, self.h_len, self.h_dim))
        self._mm_tac = np.memmap(self.memmap_dir / "gt_tactile.f32", dtype=np.float32, mode="r", shape=(self.total_n, self.hor, 10))
        self._mm_ee18 = np.memmap(self.memmap_dir / "gt_ee18.f32", dtype=np.float32, mode="r", shape=(self.total_n, self.hor, 18))
        self._mm_vmask = np.memmap(self.memmap_dir / "valid_mask.f32", dtype=np.float32, mode="r", shape=(self.total_n, self.hor))

    def __len__(self) -> int:
        return self.total_n

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        return {
            "prefix_compact": torch.from_numpy(np.array(self._mm_pref[idx], copy=True)).view(torch.bfloat16),
            "prefix_pad_mask": torch.from_numpy(np.array(self._mm_pmask[idx], copy=True)).bool(),
            "body_out": torch.from_numpy(np.array(self._mm_body[idx], copy=True)).view(torch.bfloat16),
            "hand_out": torch.from_numpy(np.array(self._mm_hand[idx], copy=True)).view(torch.bfloat16),
            "gt_tactile": torch.from_numpy(np.array(self._mm_tac[idx], copy=True)),
            "gt_ee18": torch.from_numpy(np.array(self._mm_ee18[idx], copy=True)),
            "valid_mask": torch.from_numpy(np.array(self._mm_vmask[idx], copy=True)),
        }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "latent_cache")

    ep_files = _load_episode_list(data_dir, max_episodes=args.max_episodes)
    n_total = len(ep_files)
    n_val = max(1, int(round(n_total * args.val_ratio)))
    # Deterministic stratified holdout across episode slots
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_total)
    val_idx = set(perm[:n_val].tolist())
    train_files = [ep_files[i] for i in range(n_total) if i not in val_idx]
    val_files = [ep_files[i] for i in range(n_total) if i in val_idx]
    logger.info("Dataset split: %d train episodes, %d val episodes (total %d)", len(train_files), len(val_files), n_total)

    # Fit TactileNormalizer strictly on training episodes
    calib_path = out_dir / "tactile_calib.json"
    if calib_path.exists():
        normalizer = TactileNormalizer.load_json(calib_path)
        logger.info("Loaded existing tactile_calib.json: %s", normalizer.to_dict())
    else:
        tac_arrays = [np.load(p, allow_pickle=False)["tactile_10"] for p in train_files]
        normalizer = TactileNormalizer.fit_from_arrays(tac_arrays, f_noise=0.05, f0=0.50, quantile=0.95)
        normalizer.save_json(calib_path)
        logger.info("Calibrated TactileNormalizer on %d train eps: %s", len(train_files), normalizer.to_dict())

    # Check if any episode needs pre-extraction
    missing_cache = [p for p in ep_files if not (cache_dir / f"{p.stem}_s{args.frame_stride}.pt").exists()]
    if missing_cache:
        logger.info("Loading frozen base VLA %s from %s for one-time latent pre-extraction (%d episodes missing)...", args.policy_config, args.policy_dir, len(missing_cache))
        train_cfg = _config.get_config(args.policy_config)
        policy = _policy_config.create_trained_policy(
            train_cfg,
            args.policy_dir,
            sample_kwargs={"num_steps": args.num_denoise_steps},
        )
        policy._model.eval()
        preextract_episode_latents(
            ep_files,
            policy,
            normalizer,
            cache_dir,
            frame_stride=args.frame_stride,
            horizon=args.horizon,
            num_steps=args.num_denoise_steps,
            extract_batch_size=args.extract_batch_size,
            device=args.device,
        )
        # Free the 3B VLA from VRAM before Stage-1 training
        del policy
        torch.cuda.empty_cache()

    train_pts = [cache_dir / f"{p.stem}_s{args.frame_stride}.pt" for p in train_files]
    val_pts = [cache_dir / f"{p.stem}_s{args.frame_stride}.pt" for p in val_files]

    logger.info("Packing/opening low-RAM memmap whole-body latent splits...")
    mm_root = Path(args.memmap_dir)
    ds_train = CachedWholeBodyLatentDataset(train_pts, memmap_dir=mm_root / f"mm_train_s{args.frame_stride}")
    ds_val = CachedWholeBodyLatentDataset(val_pts, memmap_dir=mm_root / f"mm_val_s{args.frame_stride}", max_pref_len=ds_train.max_pref_len)
    logger.info("Loaded train=%d samples, val=%d samples (max_pref_len=%d)", len(ds_train), len(ds_val), ds_train.max_pref_len)

    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=False)
    dl_val = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    encoder = RLTokenEncoder(
        vlm_dim=ds_train.vlm_dim,
        body_dim=ds_train.b_dim,
        hand_dim=ds_train.h_dim,
        d_model=256,
        rlt_dim=64,
        num_layers=2,
        nhead=8,
        body_len=ds_train.b_len,
        hand_len=ds_train.h_len,
        dropout=0.05,
    ).to(args.device)
    decoder = RLTokenFutureDecoder(
        rlt_dim=64,
        d_model=256,
        horizon=args.horizon,
        tactile_dim=10,
        ee_dim=18,
        num_layers=2,
        nhead=8,
        dropout=0.05,
    ).to(args.device)

    n_enc_params = sum(p.numel() for p in encoder.parameters())
    n_dec_params = sum(p.numel() for p in decoder.parameters())
    logger.info("Model params: RLTokenEncoder=%.2fM, RLTokenFutureDecoder=%.2fM", n_enc_params / 1e6, n_dec_params / 1e6)

    params = list(encoder.parameters()) + list(decoder.parameters())
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_val_loss = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        encoder.train()
        decoder.train()
        tr_stats = {"loss": 0.0, "loss_tactile": 0.0, "loss_ee18": 0.0, "mae_tactile": 0.0, "mae_tactile_contact": 0.0, "mae_ee18": 0.0}
        tr_batches = 0
        t_ep = time.perf_counter()

        for batch in dl_train:
            optim.zero_grad(set_to_none=True)
            e_rl = encoder(
                batch["prefix_compact"].to(args.device, non_blocking=True),
                batch["prefix_pad_mask"].to(args.device, non_blocking=True),
                batch["body_out"].to(args.device, non_blocking=True),
                batch["hand_out"].to(args.device, non_blocking=True),
            )
            pred_tac, pred_ee18 = decoder(e_rl)
            res = compute_stage1_rlt_loss(
                pred_tac,
                batch["gt_tactile"].to(args.device, non_blocking=True),
                pred_ee18,
                batch["gt_ee18"].to(args.device, non_blocking=True),
                batch["valid_mask"].to(args.device, non_blocking=True),
                contact_boost=args.contact_boost,
                ee18_weight=args.ee18_weight,
            )
            res["loss"].backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()

            for k in tr_stats:
                tr_stats[k] += float(res[k].item())
            tr_batches += 1

        sched.step()
        for k in tr_stats:
            tr_stats[k] /= max(1, tr_batches)

        # Validation
        encoder.eval()
        decoder.eval()
        va_stats = {"loss": 0.0, "loss_tactile": 0.0, "loss_ee18": 0.0, "mae_tactile": 0.0, "mae_tactile_contact": 0.0, "mae_ee18": 0.0}
        va_batches = 0
        with torch.no_grad():
            for batch in dl_val:
                e_rl = encoder(
                    batch["prefix_compact"].to(args.device, non_blocking=True),
                    batch["prefix_pad_mask"].to(args.device, non_blocking=True),
                    batch["body_out"].to(args.device, non_blocking=True),
                    batch["hand_out"].to(args.device, non_blocking=True),
                )
                pred_tac, pred_ee18 = decoder(e_rl)
                res = compute_stage1_rlt_loss(
                    pred_tac,
                    batch["gt_tactile"].to(args.device, non_blocking=True),
                    pred_ee18,
                    batch["gt_ee18"].to(args.device, non_blocking=True),
                    batch["valid_mask"].to(args.device, non_blocking=True),
                    contact_boost=args.contact_boost,
                    ee18_weight=args.ee18_weight,
                )
                for k in va_stats:
                    va_stats[k] += float(res[k].item())
                va_batches += 1
        for k in va_stats:
            va_stats[k] /= max(1, va_batches)

        rec = {
            "epoch": epoch,
            "lr": float(sched.get_last_lr()[0]),
            "wall_s": round(time.perf_counter() - t_ep, 2),
            **{f"train_{k}": round(v, 5) for k, v in tr_stats.items()},
            **{f"val_{k}": round(v, 5) for k, v in va_stats.items()},
        }
        history.append(rec)

        improved = va_stats["loss"] < best_val_loss
        if improved:
            best_val_loss = va_stats["loss"]
            enc_payload = {
                "encoder_config": encoder.config,
                "encoder_state_dict": encoder.state_dict(),
                "tactile_calib": normalizer.to_dict(),
                "best_epoch": epoch,
                "best_val_metrics": {k: float(v) for k, v in va_stats.items()},
                "policy_config": args.policy_config,
                "policy_dir": args.policy_dir,
            }
            torch.save(enc_payload, out_dir / "rlt_encoder.pt")
            full_payload = dict(enc_payload)
            full_payload["decoder_state_dict"] = decoder.state_dict()
            torch.save(full_payload, out_dir / "rlt_full.pt")

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs or improved:
            logger.info(
                "Epoch %02d/%02d (%.1fs) | tr_loss=%.4f (tac_mae=%.4f, ee18_mae=%.4f) | "
                "val_loss=%.4f (tac_mae=%.4f, tac_contact_mae=%.4f, ee18_mae=%.4f)%s",
                epoch,
                args.epochs,
                rec["wall_s"],
                tr_stats["loss"],
                tr_stats["mae_tactile"],
                tr_stats["mae_ee18"],
                va_stats["loss"],
                va_stats["mae_tactile"],
                va_stats["mae_tactile_contact"],
                va_stats["mae_ee18"],
                " *BEST*" if improved else "",
            )

    summary = {
        "n_train_episodes": len(train_files),
        "n_val_episodes": len(val_files),
        "n_train_samples": len(ds_train),
        "n_val_samples": len(ds_val),
        "tactile_calib": normalizer.to_dict(),
        "encoder_params": n_enc_params,
        "decoder_params": n_dec_params,
        "best_val_loss": round(best_val_loss, 5),
        "final_epoch": history[-1] if history else {},
        "history": history,
    }
    (out_dir / "stage1_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Stage-1 RL Token training DONE! Best val_loss=%.5f -> %s", best_val_loss, out_dir / "rlt_encoder.pt")


if __name__ == "__main__":
    main()
