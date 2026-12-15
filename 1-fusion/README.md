# 1 · Fusion

> Variant root. All paths in `code/` and `demo/` are relative to this directory.

This variant aligns the normalization and action dimensions of the value head with the world model. The open-loop latent space recovered from near-random to a correlation of **0.97**, and closed-loop performance recovered from "significantly worse" to "on par with the original NavDP, slightly better on Replica."

## Directory layout

```
1-fusion/
├── code/
│   ├── brain_server.py               Dual-brain planner (~1350 lines; ESDF / memory / deadlock-recovery switches, all off by default)
│   ├── pipe_variants.py              Value-head variants (GoalValueHead / DirectionValueHead, etc.), imported directly by brain_server
│   ├── esdf_query.py                 Geometric cost utilities (path_ratio, etc.)
│   ├── wb_closedloop_eval.py         Single-episode evaluator (one process per shard)
│   ├── run_parallel.sh               Multi-shard parallel evaluation (start servers → shard → merge)
│   ├── merge_closedloop.py           Merge JSON shards
│   ├── compare_paired.py             Paired tests (McNemar exact / sign test / distance bins)
│   ├── pick_episodes.py              Build an episode list from the data directory
│   ├── action_norm.npz               Action-normalization statistics (628 B)
│   ├── value_head/
│   │   ├── train_value_head.py              Real-frame value-head training (--phase precompute builds z_cache)
│   │   ├── train_value_head_rollout.py      Rollout value-head training (robust to distribution shift)
│   │   └── run_vh_retrain.sh                Three-step sequence: rebuild z_cache → real-frame head → rollout head
│   ├── navdp_lib/                    NavDP policy (includes depth_anything)
│   ├── lewm_lib/                     jepa / module / utils
│   └── utils_tasks/
└── demo/
```

## Three fixes

| # | Defect | Fix |
|---|---|---|
| 1 | `projector` / `pred_proj` used three inconsistent normalizations: the checkpoint stores LayerNorm, inference builds Identity, and training uses BatchNorm1d | Use `norm_fn=nn.LayerNorm` and match the checkpoint. This is **the most important fix**: with `strict=False`, an Identity layer silently discards all affine parameters without any error |
| 2 | `action_encoder` dimension mismatch: checkpoint and inference use 16-D, while training uses `frameskip × action_dim = 80` | Set `effective_act_dim = cfg.wm.action_dim`; at training time, **take the last 16 dimensions** of the 80-D action |
| 3 | The rollout value head `value_head_rollout_weights.pt` was trained but not used on the default inference path | It is now loaded by default; override with `WB_VH_CKPT` |

Why item 3 matters: the real-frame value head reaches ~0.96 correlation on "teacher-forced" latent states, but during inference it is fed **rollout latent states sampled from the world model**. The two distributions differ, and the rollout head is trained specifically on sampled latents to close that gap.

## Start the server

```bash
cd 1-fusion
WB_PORT=8888 PYTHONDONTWRITEBYTECODE=1 python code/brain_server.py
```

Optional environment variables:

| Variable | Default | Description |
|---|---|---|
| `WB_WM_CKPT` | `weights/lewm_epoch_10_object.ckpt` | World-model checkpoint |
| `WB_VH_CKPT` | `weights/value_head_rollout_weights.pt` | Value-head checkpoint |
| `WB_TORCH_THREADS` | 4 | Rollout consists of many small operators; more threads actually slow it down |

**Closed-loop batch run (8 shards):**

```bash
cd 1-fusion/code
export NAVDP_TRAJ_ROOT=/your/path/to/traj_data
bash run_parallel.sh replica value_head "apartment_0/traj_0,apartment_0/traj_1" 8 800 mytag "--seeds 0" 4
# Arguments: material, mode, episode list, shard count, max steps, tag, extra args, GPU count
# Output: wb_results/mytag_value_head_merged.json
```

**Paired comparison:**

```bash
python compare_paired.py \
  --a wb_results/mytag_pure_merged.json \
  --b wb_results/mytag_value_head_merged.json \
  --label-a pure --label-b wm \
  --out wb_results/pairwise_comparison_mytag.md
```

## Results (all rerun after the fix)

Full tables: [`results/fusion-result.md`](results/fusion-result.md). Negative results of the initial value head: [`results/negative-results.md`](results/negative-results.md).

### Open loop: the latent space is rescued

| Metric | Before fix | After fix |
|---|---|---|
| Distance-regression correlation `corr(dist)` | near-random | **+0.970** |
| Position error | — | 0.340 m |
| Distance MAE | — | 0.287 m |

### Closed loop: 50 pairs from the same batch, only the value head replaced

| Material | Old value head | New value head | Change |
|---|---|---|---|
| Replica | 78.0% → 70.0% (**−8.0 pp**) | 78.0% → **82.0%** (**+4.0 pp**) | 12 pp reversal |
| Matterport3D | 64.0% → 66.0% (+2.0 pp) | 64.0% → 62.0% (−2.0 pp) | 4 pp swing |

Key point: **the pure arm's numbers are unchanged** (78.0% / 64.0%), so the difference can be attributed cleanly to the value head rather than random fluctuation.
⇒ The earlier "Replica −8.0 pp" was an artifact of mismatched metrics.

### Large sample

| Material | Log | Pure SR | WM SR | Difference | McNemar p |
|---|---|---|---|---|---|
| Replica (full) | 228 | 72.4% | **75.9%** | **+3.5 pp** | 0.152 |
| Matterport3D (400/722) | 400 | 57.8% | 57.2% | −0.5 pp | 0.892 |
| **Combined** | **628** | 63.06% | 64.01% | **+0.96 pp** | 0.572 |

Two details that are easy to overlook:

1. **Replica's distance metric is significantly better**: WM is closer in 133 pairs vs. farther in 85 pairs, **p=0.001**; "WM-only success / pure-only success" = 16 : 8.
   The success rate did not cross the 1.5 m threshold, but "closer to the goal" holds up — quantitative evidence that the direction is broadly correct while the precision is insufficient to cross the success line.
2. **The cost on Matterport is inefficiency**: steps +12.4 (significant), success rate unchanged — a detour without a worse outcome.

Limitations:

- Matterport covered only **400/722 (55%)**, with a confidence interval of about ±4 pp; the remaining 322 would narrow it to ±2 pp.
- **HSSD was not rerun after the fix** (it was the worst of the three materials before the fix).
- Replica's +3.5 pp **did not pass p<0.05**. We can only say "trending positive, supported by secondary indicators", not "a significant increase".
- The world model yields no significant **success-rate** benefit; this holds both before and after the fix (−0.1 pp → +0.96 pp).

## Retraining the value head (optional, ~1.5 h)

```bash
cd 1-fusion/code/value_head
bash run_vh_retrain.sh          # precompute (200 ep) → real-frame head → rollout head
```

Why three steps: first encode frames with the world model to build `z_cache` (**must be recomputed with the fixed encoder**; the old z_cache used the Identity normalization), then train the real-frame head and the rollout head in the same latent space so that training and inference are fully aligned.

## Implementation notes

`policy_network.py` / `policy_backbone.py` in `navdp_lib/` use the **numpy interface compatible with the upstream NavDP `policy_agent`**:
the policy internally uses `np.concatenate` to concatenate the goal image with the current frame. Upstream has another `torch.cat` version, which conflicts with the way the upstream client passes numpy:
once switched, `/step` raises `TypeError: expected Tensor as element 0 in argument 0, but got numpy.ndarray` (HTTP 500).
The two files differ in only 3 places, `torch.cat` → `np.concatenate`; the network structures are identical.

## Weights — what is official and what you train

| File | Source |
|---|---|
| `weights/navdp-cross-modal.ckpt` | **Official NavDP release** (<https://github.com/Sage-PhysicalAI/NavDP>). Download it and place it here; it is not trained in this repository. |
| `weights/lewm_epoch_10_object.ckpt` | **Train here** with `lewm_training/train.py` (see the training command above). |
| `weights/value_head_rollout_weights.pt` | **Train here** with `code/value_head/train_value_head_rollout.py`. |

`WB_WEIGHTS_DIR` points to the weight directory (default `<variant>/weights`); `WB_WM_CKPT` / `WB_VH_CKPT` override individual files. Scene datasets and trajectories are listed in the root README under "Datasets".

## One-click demo

```bash
bash demo/run.sh
```

Starts the service → sends one frame each for `pure` / `value_head` → writes output to `demo/vis/` → stops the service.
