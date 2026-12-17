# G1 EDU U8 + BrainCo Revo2 双 Action Expert（Body + Hand）微调与部署指南

本架构在 OpenHLM（`π0.5` PyTorch）上扩展了第二个 Mixture-of-Transformers 动作专家（`Hand Expert`），用于将 OpenHLM 34 维全身运控先验无损迁移至 **Unitree G1 EDU U8 + 强脑 Revo2 六自由度灵巧手**。

## 1. 架构与动作空间总览

- **VLM 离散状态**：严格保持前 **34 维**（`state[0:34]`，含 `idx 7, 15` 五指加权抓握意图代理），与 OpenHLM 预训练分布 100% 对齐。
- **Body Expert（34 维）**：原封不动加载 OpenHLM `12tasks_12full-teleop` 的 34 维投影层与 `gemma_300m` 权重；块因果掩码完全隔离 Hand Token（Body 不可见 Hand）。
- **Hand Expert（12 维）**：复制 Body Expert 权重初始化，释放无用的 257k 词表 `lm_head`；输入 1 个连续手部状态 Token（`hand_state_proj(state[34:46])`，预留零初始化 `tactile_in_proj(10D)` 触觉残差接口）与 50 个去噪动作 Token，每层单向 Attend 到 `[VLM Prefix, Body(t), Hand(t)]`。
- **46 维布局**（定义见 `src/openpi/policies/brainco_layout.py`）：
  - `0:7` 左臂、`7` 左手抓握代理、`8:15` 右臂、`15` 右手抓握代理、`16:28` 双腿、`28:31` 腰部、`31:34` Root `(roll, pitch, yaw_vel)`、`34:46` 强脑双手 12 维（Stark 顺序，统一极性 `0.0 = 张开, 1.0 = 闭合`）。
  - 抓握代理（`idx 7, 15`）严格剔除 `[1] thumb_lat`，由 5 个屈伸通道加权计算并翻转极性为 `1.0 = 张开, 0.0 = 闭合`；实机部署通过 `action46_to_u8_44` 丢弃 `idx 7, 15` 并重排为 `isaac_sim4OpenHLM` 的 44 维接口。

## 2. 环境准备（训练服务器）

```bash
cd OpenHLM/src/openpi4OpenHLM
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
```

## 3. 数据下载、校验与转换

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_LEROBOT_HOME=/data/nvme/LLM1/xuyan/G1_datasets/lerobot
unset LEROBOT_HOME
RAW_DIR=/data/nvme/LLM1/xuyan/G1_datasets/unifolm_raw

# 1) 仅下载 4 个目标数据集的 3 路 RGB 视频与 parquet
uv run examples/unitree_g1_brainco/download_unifolm_brainco.py --raw_dir "${RAW_DIR}"

# 2) 生成通道分布、滞后与 MuJoCo FK 腕关节顺序诊断报告
JAX_PLATFORMS=cpu uv run examples/unitree_g1_brainco/inspect_unifolm_datasets.py --raw_dir "${RAW_DIR}"

# 3) 转换为两个同构 46D LeRobot v2.1 数据集（含 5% 验证集与样本级 action_loss_mask）
JAX_PLATFORMS=cpu uv run examples/unitree_g1_brainco/convert_unifolm_brainco_to_lerobot.py \
  --raw_dir "${RAW_DIR}" --mode wbt --wbt_wrist_order as_stored --lookahead 1
JAX_PLATFORMS=cpu uv run examples/unitree_g1_brainco/convert_unifolm_brainco_to_lerobot.py \
  --raw_dir "${RAW_DIR}" --mode tabletop
```

## 4. 两阶段混训流程

1. **掩码感知共享 `norm_stats`**（Stage 1 与 Stage 2 共用 `./assets/brainco_dual_shared/g1_brainco_mix46/norm_stats.json`）：
   - `0:16`（双臂+抓握代理）与 `34:46`（12D 手）综合 WBT + Tabletop 统计；
   - `16:34`（腿/腰/root）仅在 `action_loss_mask > 0` 的真实 WBT 样本上统计，避免 Tabletop 默认站姿压缩分位数。
2. **Stage 1（`brainco_dual_s1_openhlm`，不单独部署）**：50% WBT + 50% Tabletop，冻结 VLM + Body Expert，仅训练 Hand Expert（12D Hand Loss，`peak_lr=1e-4`，10k 步）。
3. **Stage 2（`brainco_dual_s2_openhlm`，最终部署权重）**：75% WBT + 25% Tabletop，全链路解冻并采用分层学习率（`VLM 1e-5 / Body 5e-5 / Hand 1e-4`），联合监督 34D Body（Tabletop 屏蔽下肢/腰/root 18 维，按有效元素归一化）+ 12D Hand（30k 步）。

一键启动：
```bash
HF_LEROBOT_HOME=/data/nvme/LLM1/xuyan/G1_datasets/lerobot \
OPENHLM_CKPT=/home/LLM1/xuyan/my_project/G1/OpenHLM/checkpoints/12tasks_12full-teleop \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/train_brainco_dual.sh
```

## 5. 离线评估与部署

```bash
uv run scripts/eval_dual_offline.py \
  --checkpoint-dir ./checkpoints/brainco_dual_s2_openhlm/s2_brainco_75_25/30000 \
  --config-name brainco_dual_s2_openhlm
```
部署到 `isaac_sim4OpenHLM` 或真机时，将配置中的 `output_u8_44d=True` 或直接调用 `openpi.policies.brainco_layout.action46_to_u8_44(actions_46)` 即可得到 44 维动作（29 关节 + 3 root 给 `SONIC`，2×6 给强脑 Revo2）。
