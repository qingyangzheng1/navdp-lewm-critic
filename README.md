# NavDP + LeWM: World-Model Critic for Image-Goal Navigation

**A closed-loop evaluation of world-model critics — and a diagnosis of why a better latent does not automatically make a better navigator.**

| At a glance | |
|---|---|
| **What** | Replace the built-in critic of **NavDP** (an image-goal navigation policy) — the module that scores candidate trajectories — with a value head from **LeWM** (Le World Model, a JEPA-based world model), then measure closed-loop navigation in Habitat. |
| **Headline** | No significant success-rate gain. The bottleneck is not world-model prediction but **direction read-out**: latent distance correlates with goal distance at **0.970**, yet direction error is **17.20°** (worse than the 15.68° trivial baseline). A geometric oracle that walks the shortest navmesh path reaches **96.5%** (environment ceiling 96.9%). |
| **Why it matters** | A reusable protocol for deciding whether a world model actually helps a policy: same-episode paired control, McNemar tests, and an honest analysis of negative results. |
| **Read next** | [中文版 README](README_zh.md) · [One-page summary](docs/onepager.md) · [Fusion results](1-fusion/results/fusion-result.md) |

> **TL;DR** — Negative result, positive methodology. The best variant is within noise: **+3.5 pp** success on Replica, with a significantly shorter terminal distance (133:85, p=0.001); the gain vanishes on Matterport3D and paths get longer. The diagnosis: a **direction blind spot**, not world-model quality.

## Documentation

- [One-page summary](docs/onepager.md) — the quick read.
- [Architecture and design](docs/architecture.md) — dual-scorer setup, inverse-dynamics head, OPF, version history.
- [Evaluation protocol](docs/evaluation.md) — pairing, metrics, statistics, noise calibration.
- [Findings](docs/findings.md) — all 15 routes, significance archive, control points, attribution.
- [Reproducibility](docs/reproducibility.md) — six snapshots, normalization matrix, verification, limitations.

---

## Key results

All gains use paired evaluation on the same episode and the same input frame, changing only the trajectory scorer. Significance is the McNemar exact test on SR@1.5 (α = 0.05); distance metrics are auxiliary.

| Experiment | Material | Pairs | SR@1.5 Δ | Significance |
|---|---|---|---|---|
| Fusion vs NavDP | Replica | 228 | **+3.5 pp** (72.4% → 75.9%) | SR p=0.152; terminal distance p=0.001 (133:85) |
| Fusion vs NavDP | Matterport3D | 400 | −0.5 pp | p=0.892; steps +12.4 (significant) |
| Fusion vs NavDP | Matterport3D (full rerun) | 722 | −3.0 pp | SR p=0.063; SPL −0.042 (significant) |
| Inverse dynamics (on vs off) | Matterport3D | 722 | +0.7 pp | p=0.640 |
| Orthogonal factor projection | — | — | — | mechanism + training-side only; no closed-loop result yet |

**Across 15 evaluated routes: 0 significant improvements, 4 significant degradations.**

The four significant degradations worth citing:

- Initial value head on Replica: **−6.1 pp** (p=0.020).
- Initial value head on HSSD: **−6.2 pp** (p=0.023).
- Multi-view direction estimation: **−25.7 pp** in the long-range bin (p=0.004).
- Stuck-recovery informative perturbation: **−10.1 pp**.

### Scope and numbers

Headline numbers are defined here so that the README, the project report and any résumé quote the same quantities.

| Number | Definition | Where to verify |
|---|---|---|
| **3 variants** | `1-fusion`, `2-inverse-dynamics`, `3-opf` — the three self-contained codebases in this repository | each variant folder |
| **6 runnable configurations** | 3 variants × 2 scorer modes: the original NavDP critic (`pure`) and the LeWM value head (`value_head`) | `run_parallel.sh` mode argument; `demo/run.sh` runs both modes |
| **15 evaluated routes** | 15 intervention routes evaluated in the project report: **10 output-layer + 3 structure/training + 2 control/exploration**; 0 significant improvements, 4 significant degradations | [Findings](docs/findings.md) |
| **1,600+ paired experiments** | the conservative count used in the project summary; the eight documented runs contain **3,018 pair evaluations** in total (228 + 400 + 722 + 246 + 422 + 722 + 228 + 50), and episode sets overlap between runs | [`fusion-result.md`](1-fusion/results/fusion-result.md), [`negative-results.md`](1-fusion/results/negative-results.md), [`inverse-dynamics-result.md`](2-inverse-dynamics/results/inverse-dynamics-result.md) |
| **0.970** | Pearson correlation between latent distance and goal distance after the normalization fix (open loop, `1-fusion`) | [`1-fusion/README.md`](1-fusion/README.md) |
| **17.20° / 15.68°** | direction read-out error vs. the trivial baseline | project report |

### Why it does not improve: the direction blind spot

The latent represents "where I am" very well — correlation between latent distance and goal distance is **0.970** — but has no path to turn that into "which way to go":

- Direction read-out error: **17.20°** (worse than the 15.68° trivial baseline).
- Replacing the goal image with the true relative position: **+17.1 pp** success.
- A geometric oracle walking the shortest navmesh path: **96.5%** success (environment ceiling: 96.9%).

Four control points locate the headroom:

| Baseline (NavDP pure) | Union of 4 selection strategies | Geometric oracle | Environment ceiling |
|---|---|---|---|
| 72.4% | 79.8% (lower bound) | 96.5% | 96.9% |

The selection stage has at least ~7.4 pp of headroom. The gap from the baseline to the geometric oracle is ~24 pp, but that oracle changes both the direction input and the execution itself, so it is an upper-bound reference rather than a pure readout gain. Fifteen output-layer interventions failed because they only reshuffle candidates inside a pool whose ceiling is unknown and probably low.

### Three methodological lessons

1. **Open-loop metrics can falsify but never confirm.** Open-loop correlation reached 0.97 after the bug fix, yet closed-loop success did not improve. Any gain must be confirmed by closed-loop paired evaluation.
2. **Small samples flip conclusions.** The same configuration went from +7.4 pp at 27 pairs to −6.1 pp at 246 pairs.
3. **"Not significant" is not "proven harmful."** With insufficient power the correct statement is "no gain observed", not "this route is invalid".

The largest negative result is also informative. Root cause of the **initial value head**: three inconsistent normalization paths silently dropped affine parameters (weights use LayerNorm, inference passed `None`/Identity, training used BatchNorm1d; `strict=False` loading reported nothing). After aligning them, open-loop correlation went from near-random to 0.97 and the closed-loop result moved from "significantly worse" to "on par / slightly better". This is the single most valuable debugging lesson in the project.

### Why this matters for embodied AI

- **World models must be judged closed-loop.** A latent that predicts distance almost perfectly (0.970) can still be useless for control; the paired protocol here catches exactly that gap.
- **Critics are policy evaluation.** The value head is the trajectory-scoring component used in reinforcement learning and imitation learning; replacing it cleanly isolates its effect on the policy.
- **Negative results are engineering evidence.** The normalization bug — three inconsistent paths plus a silent `strict=False` load — is a reusable lesson for any JEPA / world-model stack.
- **The evaluation harness transfers.** Same-episode pairing, McNemar exact tests and material × distance bins are task-agnostic; they apply to manipulation and VLA evaluation as well.

---

## Repository layout

Three runnable variants: the fusion baseline plus two extensions of it. Each variant supports two scorer modes (`pure` and `value_head`), i.e. six runnable configurations. The full project workspace contained six code snapshots (2 upstream + 4 modified); this repository publishes the three modified variants: **04 → `1-fusion`**, **05 → `2-inverse-dynamics`**, **06 → `3-opf`** (see [Reproducibility](docs/reproducibility.md)).

```
navdp-lewm-critic/
├── requirements.txt
├── 1-fusion/              NavDP + LeWM: replace critic with world-model value head
├── 2-inverse-dynamics/    1-fusion + inverse-dynamics auxiliary training task
└── 3-opf/                 1-fusion + orthogonal factor projection (OPF)
```

Each variant is self-contained: `code/`, `demo/`, training code, and (where available) `results/`, with its own `README.md` (what changed, how to train/evaluate, what numbers to expect).

### How the loop closes

Read the table above → open the variant that matches the claim → train → paired test → compare with the published numbers:

| To reproduce… | Open | Key code |
|---|---|---|
| +3.5 pp on Replica / ~0 on MP3D / the normalization fix | [`1-fusion/`](1-fusion/README.md) | `code/brain_server.py`, `code/compare_paired.py`, `code/value_head/` |
| Inverse-dynamics ablation (off vs on) | [`2-inverse-dynamics/`](2-inverse-dynamics/README.md) | `code/lewm_training/inv_dyn.py`, `code/lewm_training/train.py` |
| OPF mechanism (training-side) | [`3-opf/`](3-opf/README.md) | `code/lewm_training/opf.py`, `code/brain_server_opf.py` |

Each variant `README.md` gives the exact training command, inference entry point and paired-comparison command with input/output filenames. After training and paired evaluation you should get numbers in the same format as the table above — that is the intended loop: **claim → code → training → paired test → result**.

## Quick start

```bash
pip install -r requirements.txt
cd 1-fusion
# weights and data are not shipped; see "Weights and datasets" below
bash demo/run.sh          # start server -> one frame -> plots -> stop
```

Environment: Python 3.10+, PyTorch 2.4 (tested with CUDA 11.8). One GPU is enough for inference; training the 15M-parameter world model takes a few hours on a single GPU.
Closed-loop evaluation additionally requires Habitat-Lab / Habitat-Sim, which are not part of `requirements.txt`; install them following the official Habitat instructions and point `WB_PY_HABITAT` at that interpreter.

### Evaluation protocol

- **Paired control:** the same episode, the same input frame and the same seed; only the trajectory scorer changes. Reported runs use `--seeds 0`.
- **Primary metric:** SR@1.5. Significance is the McNemar exact test on discordant pairs (α = 0.05); distance metrics use a sign test.
- **Bins:** results are reported by material × distance so that an aggregate gain cannot hide a failure in one regime.

## Upstream projects

This repository re-implements and extends two open-source projects; their repositories are the authoritative source of the base policy, the world model, and the original trajectories:

- **NavDP** — *Learning Sim-to-Real Navigation Diffusion Policy with Privileged Information Guidance* (ICRA 2026). Code: <https://github.com/Sage-PhysicalAI/NavDP>. We reuse its image-goal diffusion policy and keep its built-in critic as the baseline.
- **LeWM (LeWorldModel)** — *Stable End-to-End Joint-Embedding Predictive Architecture from Pixels*. Code: <https://github.com/lucas-maes/le-wm> (MIT); project page: <https://le-wm.github.io/>; checkpoints and data: <https://huggingface.co/collections/quentinll/lewm>. We reuse its JEPA architecture as the world model.

Everything else — the three variants, the normalization fix, and all paired evaluations — is implemented in this repository.

## Weights and datasets

No large assets are shipped (weights ~1 GB; scene assets and trajectories ~800 GB). All three variants use the **same official NavDP policy checkpoint**; only the world-model weights differ.

### Weights per variant

| Variant | NavDP policy (official, not trained here) | LeWM world model + value head (train with this repository) |
|---|---|---|
| `1-fusion` | `navdp-cross-modal.ckpt` | `lewm_epoch_10_object.ckpt` + `value_head_rollout_weights.pt` |
| `2-inverse-dynamics` | `navdp-cross-modal.ckpt` | `lewm_invdyn.ckpt` + a value head retrained as in `1-fusion` (the inverse-dynamics head is stripped after training) |
| `3-opf` | `navdp-cross-modal.ckpt` | `lewm_opf_fs1_epoch_10_object.ckpt` + `value_head_weights.pt` (BatchNorm1d; load with `brain_server_opf.py`) |

**NavDP policy weights — official, not trained here.** Every inference server loads `weights/navdp-cross-modal.ckpt`. Obtain this checkpoint from the official NavDP release linked above and place it in `<variant>/weights/` (or point `WB_WEIGHTS_DIR` at the directory containing it). Our contribution begins *after* this policy: it is kept fixed and only the scoring of the 64 sampled trajectories changes.

**LeWM weights — train them yourself with the code here.** None of the world-model or value-head checkpoints listed above are distributed in this repository; each variant README gives the exact training command. The two later variants rebuild the world model from `1-fusion`:

- `2-inverse-dynamics` warm-starts from the fusion world model and fine-tunes with an inverse-dynamics auxiliary loss (`wm.inv_dyn.enabled=True`);
- `3-opf` retrains with orthogonal factor projection enabled (`wm.opf.enabled=True`). Its checkpoint uses BatchNorm1d and must be loaded with `brain_server_opf.py` (`WB_NORM=batch`), not the generic `brain_server.py` which hardcodes LayerNorm.

### Datasets

Closed-loop evaluation uses three Habitat scene datasets. They are public but each has its own access terms; **download them from the official sources below** (none are included here).

| Name in this repo | Full dataset name | Official source | Access |
|---|---|---|---|
| Replica | **Replica Dataset: A Digital Replica of Indoor Spaces** (Straub et al., 2019) | <https://github.com/facebookresearch/Replica-Dataset> | request form; includes a Habitat-compatible export |
| HSSD | **Habitat Synthetic Scenes Dataset (HSSD)** (Khanna et al., 2023) | project page <https://3dlg-hcvc.github.io/hssd/>; Habitat-ready copy <https://huggingface.co/datasets/hssd/hssd-hab> | gated on HuggingFace, CC BY-NC 4.0 |
| Matterport3D (MP3D) | **Matterport3D: Learning from RGB-D Data in Indoor Environments** (Chang et al., 3DV 2017) | <https://niessner.github.io/Matterport/>; download tool <https://github.com/niessner/Matterport> | academic access request; use `python download_mp.py --task habitat` plus the Habitat scene config |

Note: MP3D in this repository is **Matterport3D**, not the newer HM3D (Habitat-Matterport 3D Research Dataset). They are different datasets and are not interchangeable.

**Trajectories and episode definitions** come from the original NavDP release: `traj_data/<material>/<scene>/trajectory_<k>/` provides the start/goal poses and expert actions (~525 GB in total). Point `NAVDP_TRAJ_ROOT` at the directory containing `traj_data`; the placeholder in `wb_closedloop_eval.py` is `<REPO_ROOT>/<DATA_ROOT>/traj_data`.

**World-model training data** are HDF5 tables converted from those trajectories: `replica_trajectory_test/navdp_replica.h5`, `hssd_trajectory_test/navdp_hssd.h5`, and `matterport_trajectory_test/navdp_matterport.h5`. Override the placeholder paths in `lewm_training/config/train/data/tworoom.yaml` via `data.dataset.filenames=[...]`, or set `WB_H5` when training the value head. Habitat-Lab / Habitat-Sim are installed separately (<https://github.com/facebookresearch/habitat-lab>); point `WB_PY_HABITAT` at that interpreter.

`demo/` needs **no dataset** (it ships one episode's single frame) but it does need the weights above.

## Limitations

- **HSSD was not rerun after the normalization fix.** Post-fix closed-loop results cover Replica and Matterport3D only.
- **Matterport3D fusion was evaluated on 400 of 722 episodes** in the partial run (55%); the full 722-pair rerun is −3.0 pp (SR p=0.063, SPL −0.042 significant).
- **OPF has no closed-loop result under the current metric.** The branch is a mechanism and training-side contribution only.
- **Inverse dynamics was trained for 3 epochs as a diagnostic**; the 50-pair efficiency signal is not significant and the larger runs are flat.
- **Simulation only.** All closed-loop results are in Habitat; no real-robot or sim-to-real evaluation was performed.
- **v1 is not published** because its results came from a broken normalization path; see [Reproducibility](docs/reproducibility.md).

## Reports

- [One-page summary (中文)](docs/onepager.md) — the one-page version for a quick read.
- [Findings](docs/findings.md) — full route table, significance archive, control points and attribution.
- The full Chinese technical report (15 route comparisons, about 20 pages) is available on request; it is not committed to this repository.

## License

The repo builds on two upstream projects and **both licenses apply**:

- **NavDP** (ICRA 2026): CC BY-NC-SA 4.0 — non-commercial, share-alike, attribution
- **LeWM** (Le World Model): MIT

This repository is released under **CC BY-NC-SA 4.0**. Full text: <https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode>

## Citation

- NavDP: *NavDP: Learning Sim-to-Real Navigation Diffusion Policy with Privileged Information Guidance* (ICRA 2026)
- LeWM: *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels*
- Replica: *The Replica Dataset: A Digital Replica of Indoor Spaces* (arXiv:1906.05797, 2019)
- HSSD: *Habitat Synthetic Scenes Dataset* (3DLG-HCVC, 2023)
- Matterport3D: *Matterport3D: Learning from RGB-D Data in Indoor Environments* (3DV 2017)

## Disclaimer

For research and education only. Results are bounded by the datasets, scenes and evaluation protocol used and do not transfer directly to other robot platforms or the real world.
