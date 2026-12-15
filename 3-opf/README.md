# 3 · Orthogonal Factor Projection (OPF)

> Variant root. All paths in `code/` and `demo/` are relative to this directory.

On top of `1-fusion`, this variant adds **OPF** to the world model: the latent space is decomposed into several mutually orthogonal factor subspaces and regularized by an orthogonality loss,
so that different subspaces carry distinct variation factors (e.g. position change vs. orientation change), with the aim of making the "direction" dimension more readable.

## Directory layout

```
3-opf/
├── code/
│   ├── brain_server_opf.py        ★ the only inference service (`WB_NORM` defaults to `batch`, matching the OPF weights)
│   ├── (the remaining evaluation scripts are identical to 1-fusion)
│   └── lewm_training/
│       ├── train.py  jepa.py  module.py  utils.py
│       ├── opf.py                 OPF module (factorization interface + orthogonality loss)
│       ├── inv_dyn.py             Imported at the top level by train.py (not enabled in this version)
│       ├── ram_dataset.py  packed_dataset.py  fast_transforms.py
│       └── config/train/lewm_opf.yaml, lewm_opf_fs1.yaml + data/tworoom.yaml, tworoom_fs1.yaml
└── demo/
```

## Important normalization note

**The world-model weights in this version use BatchNorm1d** (`projector.net.1` contains `running_mean` in the checkpoint).
This version ships a single inference service, `brain_server_opf.py`, whose normalization layer is selected by `WB_NORM` with `batch` as the default,
which matches the weights. The generic `1-fusion` service, which hardcodes `nn.LayerNorm`, **is not shipped with this version**, so there is no risk of misuse.
If you need the baseline world model (LayerNorm), use `1-fusion` directly.

`brain_server_opf.py` selects the normalization via an environment variable:

```python
_NORM_MAP = {'batch': nn.BatchNorm1d, 'layer': nn.LayerNorm, 'none': None}
_norm_key = os.environ.get('WB_NORM', 'batch')      # default: batch
```

So **just run `brain_server_opf.py` directly and leave `WB_NORM` untouched** (the default is correct).

## Start the server

```bash
cd 3-opf
WB_PORT=8888 PYTHONDONTWRITEBYTECODE=1 python code/brain_server_opf.py
```

By default it loads `$WB_WEIGHTS_DIR/lewm_opf_fs1_epoch_10_object.ckpt` + `$WB_WEIGHTS_DIR/value_head_weights.pt` (`WB_WEIGHTS_DIR` defaults to `<variant>/weights`).
The startup log prints `[L0] projector/pred_proj norm_fn = <class 'torch.nn.modules.batchnorm.BatchNorm1d'>`, which confirms the normalization is correct.

Closed-loop evaluation is identical to `1-fusion`; simply replace the server with `brain_server_opf.py`.

**Retraining OPF (requires h5):**

```bash
cd 3-opf/code/lewm_training
export STABLEWM_HOME=/your/output/dir
python train.py --config-name lewm_opf_fs1 \
  'data.dataset.filenames=["/your/path/replica_trajectory_test/navdp_replica"]' \
  data.dataset.packed_cache.enabled=False \
  data.dataset.ram_cache.enabled=True \
  loader.batch_size=16 subdir=my_opf
```

## Results

The open-loop readout experiment was completed before the metric definition was fixed, and its numbers were not recomputed with the current package weights; the closed-loop paired evaluation was not rerun either. This version therefore has no performance numbers that hold under the current metric; validation remains pending.

## Limitations and open items

- **The closed loop was not re-evaluated after the fix.** OPF's closed-loop performance needs to be rerun with the paired procedure of `1-fusion` (~1 hour per 50 pairs).
- OPF's loss degenerates to "full-vector MSE" when `K·r == d` (number of factors × rank equals dimension), at which point the orthogonality constraint has no effect.
  When reporting OPF performance, the actual `K` and `r` used must be stated; otherwise the numbers cannot be interpreted.
- The only difference from `1-fusion` is the world model's training objective; the inference/evaluation code is identical. Results from the two versions can therefore be paired directly (using the same episode list).

## Implementation notes

`policy_network.py` / `policy_backbone.py` in `navdp_lib/` use the **numpy interface compatible with `policy_agent.py`**:
the policy internally uses `np.concatenate` to concatenate the goal image with the current frame. Upstream has another `torch.cat` version, which conflicts with the way `policy_agent` passes numpy:
once switched, `/step` raises `TypeError: expected Tensor as element 0 in argument 0, but got numpy.ndarray` (HTTP 500).
The two files differ in only 3 places, `torch.cat` → `np.concatenate`; the network structures are identical.

## Weights — what is official and what you train

| File | Source |
|---|---|
| `weights/navdp-cross-modal.ckpt` | **Official NavDP release** (<https://github.com/Sage-PhysicalAI/NavDP>). Download it and place it here; it is not trained in this repository. |
| `weights/lewm_opf_fs1_epoch_10_object.ckpt` | **Train here** with `code/lewm_training/train.py --config-name lewm_opf_fs1` (OPF loss enabled). Uses BatchNorm1d. |
| `weights/value_head_weights.pt` | **Train here** with `code/value_head/train_value_head.py`. Use `brain_server_opf.py` (`WB_NORM=batch`) to load this checkpoint. |

`WB_WEIGHTS_DIR` points to the weight directory (default `<variant>/weights`); `WB_WM_CKPT` / `WB_VH_CKPT` override individual files. Scene datasets and trajectories are listed in the root README under "Datasets".

## One-click demo

```bash
bash demo/run.sh
```

Starts the service → sends one frame each for `pure` / `value_head` → writes output to `demo/vis/` → stops the service.
