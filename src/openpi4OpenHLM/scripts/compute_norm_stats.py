"""Compute normalization statistics for a config (supports multi-repo datasets and mask-aware per-dim stats)."""

from __future__ import annotations

import pathlib

import numpy as np
import tqdm
import tyro

import openpi.models.model as _model
import openpi.shared.normalize as normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.transforms as transforms


class RemoveStrings(transforms.DataTransformFn):
    def __call__(self, x: dict) -> dict:
        return {k: v for k, v in x.items() if not np.issubdtype(np.asarray(v).dtype, np.str_)}


def create_torch_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    model_config: _model.BaseModelConfig,
    num_workers: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.TorchDataLoader, int]:
    if data_config.repo_id is None and not getattr(data_config, "repo_weights", None):
        raise ValueError("Data config must have a repo_id or repo_weights")
    dataset = _data_loader.create_torch_dataset(data_config, action_horizon, model_config)
    dataset = _data_loader.TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            # Remove strings since they are not supported by JAX and are not needed to compute norm stats.
            RemoveStrings(),
        ],
    )
    eff_bs = min(batch_size, len(dataset))
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max(1, max_frames // eff_bs)
        shuffle = True
    else:
        num_batches = max(1, len(dataset) // eff_bs)
        shuffle = False
    data_loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=eff_bs,
        num_workers=num_workers,
        shuffle=shuffle,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def create_rlds_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.RLDSDataLoader, int]:
    dataset = _data_loader.create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=False)
    dataset = _data_loader.IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            RemoveStrings(),
        ],
        is_batched=True,
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // batch_size
    else:
        num_batches = len(dataset) // batch_size
    data_loader = _data_loader.RLDSDataLoader(
        dataset,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def _merge_per_dim_stats(per_dim_runners: list[normalize.RunningStats]) -> normalize.NormStats:
    stats_list = [r.get_statistics() for r in per_dim_runners]
    return normalize.NormStats(
        mean=np.concatenate([s.mean for s in stats_list], axis=0),
        std=np.concatenate([s.std for s in stats_list], axis=0),
        q01=np.concatenate([s.q01 for s in stats_list], axis=0),
        q99=np.concatenate([s.q99 for s in stats_list], axis=0),
    )


def main(config_name: str, max_frames: int | None = None):
    config = _config.get_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model)

    if data_config.rlds_data_dir is not None:
        data_loader, num_batches = create_rlds_dataloader(
            data_config, config.model.action_horizon, config.batch_size, max_frames
        )
    else:
        print(f"Using num_workers={config.num_workers}")
        data_loader, num_batches = create_torch_dataloader(
            data_config, config.model.action_horizon, config.batch_size, config.model, config.num_workers, max_frames
        )

    keys = ["state", "actions"]
    global_stats: dict[str, normalize.RunningStats] = {key: normalize.RunningStats() for key in keys}
    masked_dim_stats: dict[str, list[normalize.RunningStats] | None] = {key: None for key in keys}
    used_mask = False

    for batch in tqdm.tqdm(data_loader, total=num_batches, desc="Computing stats"):
        mask = batch.get("action_loss_mask")
        if mask is None:
            for key in keys:
                global_stats[key].update(np.asarray(batch[key]))
        else:
            used_mask = True
            mask_np = np.asarray(mask)  # [B, D]
            for key in keys:
                arr = np.asarray(batch[key])
                d_len = arr.shape[-1]
                if masked_dim_stats[key] is None:
                    masked_dim_stats[key] = [normalize.RunningStats() for _ in range(d_len)]
                # Broadcast mask [B, D] across action_horizon if arr is [B, T, D]
                if arr.ndim == 3 and mask_np.ndim == 2:
                    m_exp = np.broadcast_to(mask_np[:, None, :], (*arr.shape[:2], mask_np.shape[-1]))
                else:
                    m_exp = mask_np
                arr_flat = arr.reshape(-1, d_len)
                m_flat = m_exp.reshape(-1, m_exp.shape[-1])
                for d in range(d_len):
                    if d < m_flat.shape[-1]:
                        valid = m_flat[:, d] > 0.5
                    else:
                        valid = np.ones(arr_flat.shape[0], dtype=bool)
                    if np.any(valid):
                        masked_dim_stats[key][d].update(arr_flat[valid, d : d + 1])

    norm_stats = {}
    for key in keys:
        print(f"Computing norm stats for: {key} (mask_aware={used_mask})")
        if used_mask and masked_dim_stats[key] is not None:
            norm_stats[key] = _merge_per_dim_stats(masked_dim_stats[key])
        else:
            norm_stats[key] = global_stats[key].get_statistics()

    target_asset_id = data_config.asset_id or data_config.repo_id
    if target_asset_id is None:
        raise ValueError("Cannot determine output asset_id or repo_id for saving norm_stats.")
    base_assets_dir = (
        pathlib.Path(config.data.assets.assets_dir).resolve()
        if getattr(config.data, "assets", None) is not None and config.data.assets.assets_dir is not None
        else config.assets_dirs
    )
    output_path = base_assets_dir / target_asset_id
    print(f"Writing stats to: {output_path}")
    normalize.save(output_path, norm_stats)


if __name__ == "__main__":
    tyro.cli(main)
