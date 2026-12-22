# NavDP + LeWM 世界模型 Critic · 一页摘要

> 用 **LeWM**（JEPA 世界模型）的潜空间价值头替换 **NavDP** 内置 critic，在 Habitat 做图像目标导航的闭环评测。结论是负结果，但定位到了真正的瓶颈：**方向盲区**。

## 问题

- 世界模型的开环指标（潜变量回归）很好，不代表闭环控制会变好。
- 需要一套同 episode 配对、统计显著的评测，回答「world-model critic 到底有没有用」。

## 方法

1. **只换打分器**：冻结 NavDP 官方策略与 64 条采样轨迹，只把轨迹打分从原生 critic 换成 LeWM 潜空间价值头。
2. **三种训练设置**：`fusion`（价值头对齐）、`inverse-dynamics`（逆动力学辅助任务）、`OPF`（正交因子投影）。
3. **评测**：Habitat + MPC 跟踪；同 episode、同输入帧、同 seed 配对；McNemar 精确检验 + 距离符号检验；按材质 × 距离二维分档。

## 结果

| 实验 | 配对数 | 结果 |
|---|---:|---|
| Fusion vs NavDP（Replica） | 228 | **+3.5 pp**（p=0.152，不显著）；终点距离显著更近（133:85，p=0.001） |
| Fusion vs NavDP（Matterport3D） | 400 / 722 | −0.5 pp / −3.0 pp；路径变长 |
| Inverse dynamics（开 vs 关） | 722 | +0.7 pp（p=0.640） |
| OPF | — | 仅机制与训练侧，暂无闭环结果 |

**关键诊断**

- 潜变量距离与目标距离相关系数 **0.970**（世界模型「知道在哪」）。
- 但方向读出误差 **17.20°**，劣于 15.68° 的平凡基线（「不知道往哪走」）。
- 用真实相对位置替换目标图像，成功率 **+17.1 pp**；几何 oracle 达 **96.5%**（环境上限 96.9%；改变执行方式的上界参照）。
- **15 组评测路线：0 个显著提升，4 个显著退化**——这是负结果，但也是可复用的评测证据。

## 为什么对具身智能有用

- **世界模型评估**：开环相关高不等于闭环有效，必须配对闭环验证。
- **策略评估**：value head / critic 是 RL 与模仿学习中的轨迹打分组件，可迁移到机械臂与 VLA。
- **工程能力**：定位并修复三条归一化路径不一致（LayerNorm / Identity / BatchNorm1d）导致的静默参数丢失，开环相关从接近随机恢复到 0.970。

## 复现入口

- 仓库：<https://github.com/qingyangzheng1/navdp-lewm-critic>
- 三个变体：`1-fusion/`、`2-inverse-dynamics/`、`3-opf/`
- 快速开始：`pip install -r requirements.txt && cd 1-fusion && bash demo/run.sh`
- 完整说明：[README_zh.md](../README_zh.md) ｜ [English README](../README.md) ｜ [技术架构](architecture.md) ｜ [评测协议](evaluation.md) ｜ [主要发现](findings.md) ｜ [复现与版本](reproducibility.md)

## 边界

- 这是**导航**任务，不是机械臂操作或真机控制；Habitat 为仿真评测。
- 样本量与算力有限（单 GPU），部分结论的置信区间仍较宽。
- 权重与数据不随仓库分发，需按上游协议自行获取。
