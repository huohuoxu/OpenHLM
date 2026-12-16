# `isaac_sim4OpenHLM`: G1 EDU U8 + BrainCo Revo2 仿真机器人模型与 SONIC 底层闭环

本模块纳入 `OpenHLM/src/` 管理（与 `GR00T-WholeBodyControl4OpenHLM`、`HuMI4OpenHLM`、`openpi4OpenHLM` 平级），包含 **Unitree G1 EDU U8（29-DoF 银灰机身）+ 强脑 BrainCo Revo2 触觉灵巧手（2×6 主动通道 + 10 被动耦合关节 + 10 指尖触觉传感器）+ 头部与掌心内侧双腕相机** 的 Isaac Sim USD 模型资产、配置文件与 SONIC 50 Hz 全身运控接口。

## 目录结构

```text
OpenHLM/src/isaac_sim4OpenHLM/
├── assets/g1_29dof_rev_1_0_revo2/
│   ├── g1_edu_u8_revo2.usda          # 分层 USD 入口（10 mimic + 3 标定相机 + 10 触觉刚体）
│   ├── g1_29dof_rev_1_0_revo2.usda   # MJCF 转换原始层
│   ├── payloads/                     # 几何、材质、物理、关节配置层
│   └── Textures/                     # 贴图资源
├── config/
│   └── g1_edu_u8_revo2_cfg.py        # IsaacLab ArticulationCfg、SONIC 增益、相机/触觉与 44D/54D 接口定义
├── controllers/
│   └── sonic_wbc.py                  # 纯 Python 进程内 SONIC 50 Hz 全身运控 + V2 行走规划器
└── scripts/
    ├── build_g1_edu_u8_revo2_usd.py      # 从 GR00T-WholeBodyControl MJCF 重建分层 USD
    ├── verify_g1_edu_u8_revo2_phase2.py  # 机器人+灵巧手模型、相机与触觉验证
    ├── verify_g1_edu_u8_standing.py      # 站立物理稳定性验证
    └── verify_sonic_wbc_phase3.py        # SONIC 50 Hz 底层闭环验证
```
