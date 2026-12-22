# Reproducibility: versions, normalization and verification

This page records the six-snapshot version history, the normalization matrix that caused the largest negative result, the verification we ran on the full workspace, and the limitations that remain.

## 1. Six snapshots, three public variants

The full project workspace has six code snapshots. The public repository publishes the three modified variants that can be reproduced from the included code.

| Snapshot | Change | Public variant |
|---|---|---|
| 01 | NavDP original | — |
| 02 | LeWM original | — |
| 03 | WMDP v1, initial | not published |
| 04 | WMDP v2, normalization fix, action-dimension fix, value-head reconnection | `1-fusion` |
| 05 | WMDP v3, v2 + inverse-dynamics auxiliary training | `2-inverse-dynamics` |
| 06 | WMDP v4, v2 + orthogonal factor projection (OPF) | `3-opf` |

v1 is not published because its results are invalid: the value head was scored with an inconsistent normalization path. Keeping it out avoids someone reproducing a bug and mistaking it for a property of the world model.

## 2. Normalization matrix

The normalization layer must match the checkpoint. A mismatch is silent: with `strict=False`, the affine parameters are dropped and nothing raises an error; the only symptom is that scores approach random ranking.

| Snapshot | Inference path | Normalization | Matching weights |
|---|---|---|---|
| 03 (not published) | `brain_server.py` | `norm_fn=None` (Identity) | historical real-frame value head; deliberately kept as the historical path |
| 04 → `1-fusion` | `brain_server.py` | LayerNorm (hard-coded) | `lewm_epoch_10` + `value_head_rollout_weights.pt` |
| 05 → `2-inverse-dynamics` | `brain_server.py` | LayerNorm (hard-coded) | `lewm_invdyn.ckpt` + value head |
| 06 → `3-opf` | `brain_server_opf.py` | `WB_NORM` selects `batch` by default (BatchNorm1d) | `lewm_opf_fs1_epoch_10` + `value_head_weights.pt` |

Check after loading: the list of missing keys should be empty. `brain_server_opf.py` prints the selected `norm_fn` at startup; `1-fusion` and `2-inverse-dynamics` use `brain_server.py`.

## 3. Verification in the full workspace

These checks were run on the six-snapshot workspace; the public repository ships the three variants and their demo/verify scripts.

- `verify.sh` is a static self-check (file integrity, syntax, module imports), about ten seconds and no GPU.
- `demo/run.sh` starts the service, sends one frame in both modes, writes plots and stops the service.
- All six snapshots started and returned trajectories.
- **`pure` mode was identical across the four WMDP snapshots** (same first waypoint and `critic_score`), which confirms that the baseline policy was not modified and the paired comparison is valid.
- **`value_head` mode selected different trajectories across versions** (03/04 selected the same one; 05 and 06 each selected a different one), which confirms that the world-model differences actually affect decisions.
- Startup time was 3–36 s (first cold start included module compilation); steady-state single-step latency was 0.42–0.68 s on the project's single-GPU machine. This is an engineering observation, not a hardware-normalized benchmark.
- The startup log for 06 printed `norm_fn = BatchNorm1d` and `missing=[] unexpected=[]`, matching its checkpoint.

## 4. Known limitations

- **HSSD was not rerun after the normalization fix.** The post-fix closed-loop results cover Replica and Matterport3D only.
- **Matterport3D fusion was evaluated on 400 of 722 episodes** in the partial run (55%); the full 722-pair rerun is −3.0 pp (SR p=0.063, SPL −0.042 significant).
- **OPF has no closed-loop result under the current metric.** The open-loop readout experiment predates the metric fix and has not been recomputed; the branch is a mechanism and training-side contribution, not a performance claim.
- **Inverse dynamics was trained for only 3 epochs** (~75 seconds), a diagnostic scale. The 50-pair run suggests shorter paths (SPL 0.743→0.802, 96→83 steps) but the success-rate change is not significant; the 228- and 722-pair runs are flat.
- **No real-robot evaluation.** All closed-loop results are in Habitat simulation; no sim-to-real transfer was tested.
- **Weights and datasets are not shipped.** The repository contains code, demo inputs and result tables. See the root README for how to obtain weights and data.
- **v1 results are invalid** because of the normalization bug and should not be cited as evidence about the world model.

## 5. What is deliberately not claimed

The repository does not claim a positive navigation gain, a state-of-the-art result, or a trained production controller. The contribution is the controlled evaluation, the direction-blind-spot diagnosis, the normalization root cause and the reusable measurement protocol.
