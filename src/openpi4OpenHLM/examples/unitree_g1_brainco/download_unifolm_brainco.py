"""Download the 4 selected Unitree G1 + BrainCo datasets via hf-mirror.com (3 RGB streams only).

Selected datasets:
  WBT (29-DoF whole body + 12-D hands):
    - unitreerobotics/G1_WBT_Brainco_Supermarket_Shelf_Organizing
    - unitreerobotics/G1_WBT_Brainco_Pick_Up_Fruit
    Kept cameras: head_stereo_left, wrist_left, wrist_right
    Skipped:      head_stereo_right, *_ir*

  Tabletop (14-D dual arms + true 6-DoF 12-D hands):
    - unitreerobotics/G1_Brainco_PickDrink_Dataset
    - unitreerobotics/G1_Brainco_PickApple_Dataset
    Kept cameras: cam_left_high, cam_left_wrist, cam_right_wrist
    Skipped:      cam_right_high, *_ir*

Usage:
  # Full download (for training server .150):
  uv run examples/unitree_g1_brainco/download_unifolm_brainco.py --raw_dir /path/to/unifolm_raw

  # Lightweight first-chunk sample download (for smoke verification on .172):
  uv run examples/unitree_g1_brainco/download_unifolm_brainco.py --raw_dir /path/to/unifolm_raw --sample_only
"""

from __future__ import annotations

import os
from pathlib import Path
import time

import tyro

WBT_REPOS: tuple[str, ...] = (
    "unitreerobotics/G1_WBT_Brainco_Supermarket_Shelf_Organizing",
    "unitreerobotics/G1_WBT_Brainco_Pick_Up_Fruit",
)

TABLETOP_REPOS: tuple[str, ...] = (
    "unitreerobotics/G1_Brainco_PickDrink_Dataset",
    "unitreerobotics/G1_Brainco_PickApple_Dataset",
)

WBT_IGNORE_PATTERNS: list[str] = [
    "*head_stereo_right*",
    "*_ir/*",
    "*_ir_*",
    "*_ir.*",
]

TABLETOP_IGNORE_PATTERNS: list[str] = [
    "*cam_right_high*",
    "*_ir/*",
    "*_ir_*",
    "*_ir.*",
]

SAMPLE_ALLOW_PATTERNS: list[str] = [
    "README.md",
    "meta/**",
    "data/chunk-000/file-000.parquet",
    "videos/*/chunk-000/file-000.mp4",
]


def _download_one(
    repo_id: str,
    local_dir: Path,
    *,
    endpoint: str,
    ignore_patterns: list[str],
    allow_patterns: list[str] | None,
    max_workers: int,
    max_retries: int,
) -> None:
    os.environ["HF_ENDPOINT"] = endpoint
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, max_retries + 1):
        try:
            print(f"[{attempt}/{max_retries}] Downloading {repo_id} -> {local_dir} (endpoint={endpoint})")
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(local_dir),
                endpoint=endpoint,
                ignore_patterns=ignore_patterns,
                allow_patterns=allow_patterns,
                max_workers=max_workers,
            )
            print(f"[OK] Finished {repo_id}")
            return
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Attempt {attempt} failed for {repo_id}: {exc}")
            if attempt == max_retries:
                raise
            time.sleep(min(5 * attempt, 30))


def main(
    raw_dir: str,
    *,
    endpoint: str = "https://hf-mirror.com",
    sample_only: bool = False,
    mode: str = "all",  # "all" | "wbt" | "tabletop"
    max_workers: int = 4,
    max_retries: int = 8,
) -> None:
    root = Path(raw_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    allow_patterns = SAMPLE_ALLOW_PATTERNS if sample_only else None

    targets: list[tuple[str, list[str]]] = []
    if mode in ("all", "wbt"):
        for r in WBT_REPOS:
            targets.append((r, WBT_IGNORE_PATTERNS))
    if mode in ("all", "tabletop"):
        for r in TABLETOP_REPOS:
            targets.append((r, TABLETOP_IGNORE_PATTERNS))
    if not targets:
        raise ValueError(f"Unknown mode={mode!r}; expected 'all', 'wbt', or 'tabletop'.")

    for repo_id, ignores in targets:
        short_name = repo_id.split("/")[-1]
        _download_one(
            repo_id=repo_id,
            local_dir=root / short_name,
            endpoint=endpoint,
            ignore_patterns=ignores,
            allow_patterns=allow_patterns,
            max_workers=max_workers,
            max_retries=max_retries,
        )


if __name__ == "__main__":
    tyro.cli(main)
