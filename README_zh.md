# NavDP + LeWM：面向图像目标导航的世界模型 Critic

**一份世界模型 critic 的闭环评测——以及「潜空间更好」为何不等于「导航更好」的诊断。**

| 一眼看懂 | |
|---|---|
| **做了什么** | 用 **LeWM**（Le World Model，一种基于 JEPA 的世界模型）的潜空间价值头（value head，为候选轨迹打分的价值网络）替换 **NavDP**（图像目标导航策略）内置的 critic（轨迹打分器），在 Habitat 中做闭环导航评测。 |
| **主要发现** | 成功率没有显著提升。瓶颈不在世界模型预测，而在**方向读出**：潜变量距离与目标距离的相关系数达 **0.970**，但方向误差 **17.20°**（还不如 15.68° 的平凡基线）。用真实相对位置替换目标图像可提升 **17.1 pp**；沿 navmesh 最短路径行走的几何 oracle 成功率达 **96.5%**（环境上限 96.9%）。 |
| **为什么值得看** | 一套可复用的评测协议：同 episode 配对控制、McNemar 检验、对负结果的诚实分析。 |
| **接着看** | [English README](README.md) · [一页摘要](docs/onepager.md) · [Fusion 结果](1-fusion/results/fusion-result.md) |

> **一句话结论**：负结果，正方法。最好的变体也在噪声范围内：Replica 成功率 **+3.5 pp**（p=0.152），但终点距离显著更近（133:85，p=0.001）；Matterport3D 上增益消失、路径变长。诊断指向**方向盲区**，而非世界模型质量。

## 文档

以下技术文档为英文；中文概要见本页与一页摘要。

- [一页摘要](docs/onepager.md)
- [技术架构](docs/architecture.md) — 双评分器、逆动力学头、OPF、版本演进
- [评测协议](docs/evaluation.md) — 配对、指标、统计、噪声校准
- [主要发现](docs/findings.md) — 15 条路线、显著性归档、四个对照点、四层归因
- [复现与版本](docs/reproducibility.md) — 六个快照、归一化矩阵、验证与限制

---

## 核心结果

所有增益都来自同 episode、同输入帧的配对评测，只更换轨迹打分器。显著性使用 McNemar 精确检验（SR@1.5，α = 0.05）；距离指标为辅助指标。

| 实验 | 材料 | 配对数 | SR@1.5 变化 | 显著性 |
|---|---|---|---|---|
| Fusion vs NavDP | Replica | 228 | **+3.5 pp**（72.4% → 75.9%） | SR p=0.152；终点距离 p=0.001（133:85） |
| Fusion vs NavDP | Matterport3D | 400 | −0.5 pp | p=0.892；步数 +12.4（显著） |
| Fusion vs NavDP | Matterport3D（完整重跑） | 722 | −3.0 pp | SR p=0.063；SPL −0.042（显著） |
| Inverse dynamics（开 vs 关） | Matterport3D | 722 | +0.7 pp | p=0.640 |
| Orthogonal factor projection（OPF） | — | — | — | 仅机制与训练侧，暂无闭环结果 |

**15 组评测路线：0 个显著提升，4 个显著退化。**

四个值得引用的显著退化结果：

- 初始 value head（Replica）：**−6.1 pp**（p=0.020）。
- 初始 value head（HSSD）：**−6.2 pp**（p=0.023）。
- 多视角方向估计：长距离分档 **−25.7 pp**（p=0.004）。
- Stuck-recovery informative perturbation：**−10.1 pp**。

## 数字口径（3 / 6 / 15 / 1600+ / 0.970）

| 数字 | 定义 | 在哪里核对 |
|---|---|---|
| **3 个变体** | `1-fusion`、`2-inverse-dynamics`、`3-opf`，三个自包含代码库 | 各变体目录 |
| **6 个可运行配置** | 3 个变体 × 2 种评分模式：原生 NavDP critic（`pure`）与 LeWM 价值头（`value_head`） | `run_parallel.sh` 的 mode 参数；`demo/run.sh` 会跑两种模式 |
| **15 组技术路线** | 项目报告中的 15 条评估路线（**10 条输出层 + 3 条结构/训练 + 2 条控制/探索**）：0 个显著提升、4 个显著退化 | [主要发现](docs/findings.md)；四个负结果见 [`1-fusion/results/negative-results.md`](1-fusion/results/negative-results.md) |
| **1,600+ 组配对实验** | 项目总结采用的保守口径；8 组已记录实验合计 **3,018 次配对评测**（228 + 400 + 722 + 246 + 422 + 722 + 228 + 50），不同实验的 episode 集合有重叠 | [`fusion-result.md`](1-fusion/results/fusion-result.md)、[`negative-results.md`](1-fusion/results/negative-results.md)、[`inverse-dynamics-result.md`](2-inverse-dynamics/results/inverse-dynamics-result.md) |
| **0.970** | 归一化修复后，潜变量距离与目标距离的 Pearson 相关系数（开环，`1-fusion`） | [`1-fusion/README.md`](1-fusion/README.md) |
| **17.20° / 15.68°** | 方向读出误差 vs. 平凡基线 | 项目报告 |

## 为什么没有提升：方向盲区

潜空间很好地表示了「我在哪」——潜变量距离与目标距离的相关系数 **0.970**——却没有通路把它变成「往哪走」：

- 方向读出误差：**17.20°**（劣于 15.68° 的平凡基线）。
- 用真实相对位置替换目标图像：成功率 **+17.1 pp**。
- 沿 navmesh 最短路径行走的几何 oracle：**96.5%** 成功率（环境上限 96.9%）。

四个控制点定位了提升空间：

| NavDP pure | 4 种选择策略的并集 | 几何 oracle | 环境上限 |
|---|---|---|---|
| 72.4% | 79.8%（下界） | 96.5% | 96.9% |

选择阶段至少有约 **7.4 pp** 的空间；基线到几何 oracle 的落差约 **24 pp**，但该 oracle 同时改变了方向输入与执行方式，只能作为上界参照，不是纯读出增益。15 个输出层干预都没有成功，因为它们只是在候选池里重新排序，而候选池的上限未知且可能很低。

## 三条方法论教训

1. **开环指标只能证伪，不能证实。** 修复 bug 后开环相关到 0.97，闭环成功率却没有提升。任何增益都必须用闭环配对评测确认。
2. **小样本会翻转结论。** 同一配置在 27 对时是 +7.4 pp，到 246 对时变成 −6.1 pp。
3. **「不显著」不等于「证明有害」。** 样本量不足时，正确表述是「未观察到增益」，而不是「这条路线无效」。

最大的负结果同样有价值。**初始 value head** 的根因：三条归一化路径不一致（权重用 LayerNorm、推理传 `None`/Identity、训练用 BatchNorm1d），`strict=False` 加载静默丢弃了 affine 参数。对齐之后，开环相关从接近随机升到 0.97，闭环结果从「显著更差」变为「持平 / 略好」。这是整个项目最有价值的调试经验。

## 三个变体与六个可运行配置

```
navdp-lewm-critic/
├── requirements.txt
├── 1-fusion/              NavDP + LeWM：用世界模型价值头替换 critic
├── 2-inverse-dynamics/    1-fusion + 逆动力学辅助训练任务
└── 3-opf/                 1-fusion + 正交因子投影（OPF）
```

每个变体都是自包含的：`code/`、`demo/`、训练代码，以及（有结果的）`results/` 和对应 `README.md`。每个变体都支持 `pure`（原生 NavDP critic）与 `value_head`（LeWM 价值头）两种评分模式，因此共 **6 个可运行配置**。项目完整工作区另有 **6 个代码快照**（2 个上游原版 + 4 个改装版本）；本仓库发布三个改装版本：**04 → `1-fusion`**、**05 → `2-inverse-dynamics`**、**06 → `3-opf`**，详见[复现与版本](docs/reproducibility.md)。

## 快速开始

```bash
pip install -r requirements.txt
cd 1-fusion
# 权重与数据不随仓库分发，见下文「权重与数据」
bash demo/run.sh          # 起服务 -> 单帧 -> 可视化 -> 停止
```

环境：Python 3.10+，PyTorch 2.4（CUDA 11.8 实测）。推理单 GPU 足够；训练 15M 参数的世界模型需要数小时。

闭环评测还需要 Habitat-Lab / Habitat-Sim（不在 `requirements.txt` 中），按 Habitat 官方说明安装，并把 `WB_PY_HABITAT` 指向该解释器。

## 评测协议

- **配对控制**：同一 episode、同一输入帧、同一 seed，只更换轨迹打分器。报告中的运行使用 `--seeds 0`。
- **主指标**：SR@1.5。显著性使用 McNemar 精确检验（对不一致对，α = 0.05）；距离指标使用符号检验。
- **分档**：按材质 × 距离二维分档，避免总体增益掩盖某个区间的失败。

## 权重与数据

- **NavDP 策略权重**：官方发布，本仓库不训练；放到 `<variant>/weights/` 或设置 `WB_WEIGHTS_DIR`。
- **LeWM / value head 权重**：用本仓库代码自行训练；各变体 README 给出训练命令。
- **数据集**：Replica、HSSD、Matterport3D，均需按上游协议自行下载，仓库不包含场景与轨迹（约 800 GB）。
- `demo/` 不需要数据集，但需要上述权重。

## 与具身智能的关系

- **世界模型必须做闭环验证。** 一个几乎完美预测距离的潜空间（0.970）仍可能对控制无用——这里的配对协议正是用来抓这种落差。
- **Critic 就是策略评估。** 价值头是强化学习与模仿学习里给轨迹打分的组件；干净地替换它能隔离它对策略的影响。
- **负结果也是工程证据。** 归一化 bug（三条不一致路径 + `strict=False` 静默加载）对任何 JEPA / 世界模型栈都是可复用的教训。
- **评测框架可迁移。** 同 episode 配对、McNemar 精确检验、材质 × 距离分档与任务无关，同样适用于机械臂操作与 VLA 评测。

## 报告

- [一页摘要](docs/onepager.md)：适合快速浏览。
- [主要发现](docs/findings.md)：15 条路线、显著性归档、四个对照点与四层归因。
- 完整中文技术报告（含 15 组技术路线对比，约 20 页）可联系作者获取；当前未提交到仓库。

## 已知限制

- **HSSD 未在修复后的口径下重跑。** 修复后的闭环结果只覆盖 Replica 与 Matterport3D。
- **Matterport3D 的 fusion 评测只覆盖 400/722 条 episode（55%）**；完整 722 对重跑为 −3.0 pp（SR p=0.063，SPL −0.042 显著）。
- **OPF 在当前口径下没有闭环结果**，只完成机制与训练侧验证。
- **逆动力学只训练了 3 个 epoch（诊断规模）**；50 对的效率信号不显著，更大样本上与基线持平。
- **仅仿真评测。** 全部闭环结果都在 Habitat 中完成，未做真机或 sim-to-real 验证。
- **v1 未发布**，因为其结果来自存在缺陷的归一化路径；见[复现与版本](docs/reproducibility.md)。

## 上游项目与许可

- **NavDP**（ICRA 2026）：CC BY-NC-SA 4.0，非商业、相同方式共享、署名。
- **LeWM (LeWorldModel)**：MIT。

本仓库以 **CC BY-NC-SA 4.0** 发布，全文见 [LICENSE](LICENSE)。仅用于研究与教育，结果受数据集、场景与评测协议限制，不构成投资或生产建议。
