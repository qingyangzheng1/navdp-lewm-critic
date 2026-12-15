# 2 · Inverse Dynamics

> Variant root. All paths in `code/` and `demo/` are relative to this directory.

On top of `1-fusion`, this variant adds an **auxiliary training task** to the world model: inverse dynamics from the latent states of adjacent frames.
The goal is to force the latent space to encode "pose change", not just "visual similarity".

## Directory layout

Everything from `1-fusion`, plus an additional training-side directory:

```
2-inverse-dynamics/
├── code/
│   ├── (same inference/evaluation code as 1-fusion)
│   └── lewm_training/
│       ├── train.py              Training entry point with inv_dyn wiring
│       ├── jepa.py  module.py  utils.py
│       ├── inv_dyn.py            Inverse-dynamics module: InvDynHead + inv_dyn_loss
│       ├── opf.py                Imported at the top level by train.py (not enabled in this version)
│       ├── ram_dataset.py  packed_dataset.py  fast_transforms.py
│       └── config/train/lewm_invdyn.yaml + data/tworoom.yaml, tworoom_fs1.yaml
└── demo/
```

`lewm_invdyn.ckpt` is warm-started from `lewm_epoch_10`, then fine-tuned for 3 epochs on a Replica subset
(batch 64, ~6,000 clips, ~24 s per epoch). After training, `inv_dyn_head` is stripped from the checkpoint (305 → 297 tensors) —
**the inference side does not need this head**; keeping it would cause a key-name mismatch when loading.

## Start the server

```bash
cd 2-inverse-dynamics
WB_PORT=8888 \
WB_WM_CKPT="$PWD/weights/lewm_invdyn.ckpt" \
PYTHONDONTWRITEBYTECODE=1 python code/brain_server.py
```

Note: `brain_server.py` defaults to `lewm_epoch_10` (without inverse dynamics). **`WB_WM_CKPT` must be set explicitly**,
otherwise the `1-fusion` configuration is used.

Closed-loop evaluation is identical to `1-fusion` (`run_parallel.sh matterport value_head ...`); only the server-side weights change.

**Retraining inverse dynamics:**

```bash
cd 2-inverse-dynamics/code/lewm_training
export STABLEWM_HOME=/your/output/dir        # must be exported explicitly
export CUDA_VISIBLE_DEVICES=0
python train.py --config-name lewm_invdyn \
  wm.init_object_ckpt=/path/to/lewm_epoch_10_object.ckpt \
  'data.dataset.filenames=["/your/path/replica_trajectory_test/navdp_replica"]' \
  data.dataset.packed_cache.enabled=False \
  data.dataset.ram_cache.enabled=True data.dataset.ram_cache.target_clips=6000 \
  loader.batch_size=64 trainer.max_epochs=3 subdir=my_invdyn
```

## Results

Full table: [`results/inverse-dynamics-result.md`](results/inverse-dynamics-result.md).

### Closed loop (50 Replica pairs)

| Metric | pure (NavDP critic) | WM + inverse dynamics | Change | p |
|---|---|---|---|---|
| SR@1.5 | 78.0% | **82.0%** | **+4.0 pp** | 0.625 |
| SPL | 0.743 | **0.802** | +0.059 | — |
| Steps | 96 | **83** | **−13 steps** | — |

With only 50 pairs the success rate is not significant. However, **13 fewer steps and SPL +0.059** are consistent: the path is shorter and straighter.
This matches the training objective of inverse dynamics — forcing the latent state to encode pose change makes planning favor trajectories that are "actually getting closer".

At larger samples the effect does not persist: Replica 228 pairs is −2.6 pp (p=0.307) and Matterport3D 722 pairs is +0.7 pp (p=0.640), neither significant.

## Key conclusion: shorter, straighter paths, unchanged success rate

The clearest signal in the inverse-dynamics branch is path efficiency: SPL rose from 0.743 to 0.802 and average steps fell from 96 to 83. The directions agree, but both confidence intervals contain zero, so the effect is not significant. The success-rate change of +4.0 pp over 50 pairs (p=0.625) is likewise not significant. In short: arrival rate did not increase and path cost may have decreased, but the current sample is too small for a definitive conclusion.

Limitations:

- Inverse dynamics was trained for only 3 epochs (~75 seconds) — a diagnostic scale, not sufficient training.
- The closed-loop setup has only 50 pairs, giving very wide confidence intervals; a firm conclusion requires expanding to more than 200 pairs.
- The open-loop orientation evaluation was not rerun after the metric fix, so this version currently has no open-loop results.
- `brain_server.py` is identical to `1-fusion`; only the weights and the training-side code differ.

## Implementation notes

`policy_network.py` / `policy_backbone.py` in `navdp_lib/` use the **numpy interface compatible with `policy_agent.py`**:
the policy internally uses `np.concatenate` to concatenate the goal image with the current frame. Upstream has another `torch.cat` version, which conflicts with the way `policy_agent` passes numpy:
once switched, `/step` raises `TypeError: expected Tensor as element 0 in argument 0, but got numpy.ndarray` (HTTP 500).
The two files differ in only 3 places, `torch.cat` → `np.concatenate`; the network structures are identical.

## Weights — what is official and what you train

| File | Source |
|---|---|
| `weights/navdp-cross-modal.ckpt` | **Official NavDP release** (<https://github.com/Sage-PhysicalAI/NavDP>). Download it and place it here; it is not trained in this repository. |
| `weights/lewm_invdyn.ckpt` | **Train here** with `code/lewm_training/train.py` (inverse-dynamics loss enabled), warm-started from the fusion world model. The `inv_dyn_head` is stripped after training. |
| value head | **Train here** with `code/value_head/train_value_head_rollout.py`, as in `1-fusion`. |

`WB_WEIGHTS_DIR` points to the weight directory (default `<variant>/weights`); `WB_WM_CKPT` / `WB_VH_CKPT` override individual files. Scene datasets and trajectories are listed in the root README under "Datasets".

## One-click demo

```bash
bash demo/run.sh
```

Starts the service → sends one frame each for `pure` / `value_head` → writes output to `demo/vis/` → stops the service.
