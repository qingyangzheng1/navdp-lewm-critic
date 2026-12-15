# NavDP + LeWM: World-Model Critic for Image-Goal Navigation

Replace the built-in critic of **NavDP** (image-goal navigation policy) with a value head from **LeWM** (Le World Model, a JEPA-based world model), and measure whether closed-loop navigation improves.

> **TL;DR** — No primary metric improved significantly. The best variant is within noise: **+3.5 pp** success on Replica, with a significantly shorter terminal distance (133:85, p=0.001). On Matterport3D the gain vanishes and paths get longer. The bottleneck is not world-model prediction but **inferring travel direction from the goal image**: give the direction geometrically and success jumps from 72.4% to 96.5%.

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

The four negative results worth citing:

- Initial value head: **−6.1 pp** on Replica (p=0.020) and **−6.2 pp** on HSSD (p=0.023).
- Multi-view direction estimation: **−25.7 pp** in the long-range bin (p=0.004).
- Stuck-recovery informative perturbation: **−10.1 pp**.

### Why it does not improve: the direction blind spot

The latent represents "where I am" very well — correlation between latent distance and goal distance is **0.970** — but has no path to turn that into "which way to go":

- Direction read-out error: **17.20°** (worse than the 15.68° trivial baseline).
- Replacing the goal image with the true relative position: **+17.1 pp** success.
- A geometric oracle walking the shortest navmesh path: **96.5%** success (environment ceiling: 96.9%).

Four control points locate the headroom:

| Baseline (NavDP pure) | Union of 4 selection strategies | Geometric oracle | Environment ceiling |
|---|---|---|---|
| 72.4% | 79.8% (lower bound) | 96.5% | 96.9% |

The selection stage has at least ~7.4 pp of headroom, while the direction-input stage is ~24 pp away. Fifteen output-layer interventions failed because they only reshuffle candidates inside a pool whose ceiling is unknown and probably low.

### Three methodological lessons

1. **Open-loop metrics can falsify but never confirm.** Open-loop correlation reached 0.97 after the bug fix, yet closed-loop success did not improve. Any gain must be confirmed by closed-loop paired evaluation.
2. **Small samples flip conclusions.** The same configuration went from +7.4 pp at 27 pairs to −6.1 pp at 246 pairs.
3. **"Not significant" is not "proven harmful."** With insufficient power the correct statement is "no gain observed", not "this route is invalid".

The largest negative result is also informative. Root cause of the **initial value head**: three inconsistent normalization paths silently dropped affine parameters (weights use LayerNorm, inference passed `None`/Identity, training used BatchNorm1d; `strict=False` loading reported nothing). After aligning them, open-loop correlation went from near-random to 0.97 and the closed-loop result moved from "significantly worse" to "on par / slightly better". This is the single most valuable debugging lesson in the project.

---

## Repository layout

Three runnable variants: the fusion baseline plus two extensions of it.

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

## Weights and datasets

**Not included** (weights several GB, datasets ~800 GB, plus upstream licenses).

- **Weights**: put them anywhere and set `WB_WEIGHTS_DIR` (default `<variant>/weights`). Each variant README lists the required filenames. Train them with the training code here, request from the author for research use, or use the upstream checkpoints.
- **Datasets**: Replica, HSSD, Matterport3D — public, must be converted to Habitat format. Trajectory data comes from the official NavDP release.
- `demo/` needs **no dataset** (it ships one episode's single frame); it does need weights.

## License

The repo builds on two upstream projects and **both licenses apply**:

- **NavDP** (ICRA 2026): CC BY-NC-SA 4.0 — non-commercial, share-alike, attribution
- **LeWM** (Le World Model): MIT

This repository is released under **CC BY-NC-SA 4.0**. Full text: <https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode>

## Citation

- NavDP: *NavDP: Learning Sim-to-Real Navigation Diffusion Policy with Privileged Information Guidance* (ICRA 2026)
- LeWM: *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels*

## Disclaimer

For research and education only. Results are bounded by the datasets, scenes and evaluation protocol used and do not transfer directly to other robot platforms or the real world.
