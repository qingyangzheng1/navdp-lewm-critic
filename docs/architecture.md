# Architecture and design

This page describes the technical framework behind the three variants: what is replaced, how the two optional branches work, and how the versions relate. It is a condensed version of Chapters 2 and 6 of the project report.

Scope: the world model is used only as a trajectory scorer. The project does not change the NavDP backbone, does not retrain the policy, and does not use the world model for observation generation, mapping or exploration. The conclusions apply to this "latent rollout scoring" form and should not be extended to generative uses.

## 1. Two scorers, one policy

WMDP keeps the NavDP policy fixed and adds a second scoring path:

- **Policy:** the NavDP image-goal diffusion policy. For each decision step it samples **64 candidate trajectories**, each with **24 waypoints**.
- **`pure` mode:** the original NavDP critic scores the 64 candidates; this is the baseline.
- **`value_head` mode:** the LeWM value head scores the same candidates.
- The policy weights, the input frame and the candidate set are identical between modes. Only the scorer changes, so any difference can be attributed to the evaluation stage.

The world model is **LeWM** (Le World Model), a JEPA-based model. The encoder maps a frame to a **192-dimensional latent** and the predictor rolls the latent forward conditioned on actions. The value head scores a candidate trajectory by the distance between the predicted latent after that trajectory and the goal latent. The world model has about **15M parameters** and can be retrained on a single GPU in a few hours.

Why this isolates the evaluator: the NavDP critic is trained by supervised learning to imitate expert selection. Replacing it with a value head changes the scoring objective while leaving the policy, the candidate distribution and the controller untouched. Every paired comparison in this repository uses this controlled setup.

## 2. Inverse-dynamics auxiliary training (`2-inverse-dynamics`)

The branch targets the training objective. It adds a small head that predicts the action between two adjacent latent states. If the latent does not encode pose, the auxiliary head cannot converge; gradients therefore push pose information into the latent.

Motivation: arXiv:2610.03137 reports that in another control setting the LeWM latent is nearly insensitive to actions, cannot decode object position or actuator state, and multi-step rollouts are worse than reusing the current latent. Adding an inverse-dynamics auxiliary loss in encoder training raised task success from 0.003 to 0.35 in that work.

| Item | Setting |
|---|---|
| Input | Concatenation of two adjacent latent states, 192 × 2 = 384 |
| Hidden layers | 1024 → 512, GELU, LayerNorm between layers |
| Output | 16-dimensional action (a world-frame 4×4 pose flattened) |
| Parameters | about 0.93M |
| Loss | MSE on normalized labels, weight 0.5 |
| Inference cost | none; the head is used only during training and is stripped from the checkpoint |

Three data-pipeline choices:

| Choice | Setting | Reason |
|---|---|---|
| Label form | absolute world-frame pose (4×4 flattened), not relative displacement | avoids denormalization and matrix inversion; constrains the encoder more directly |
| Loss scale | labels normalized to zero mean and unit variance on the data side, same scale as predictions | MSE weight can be set in 0.1–1 without extra tuning |
| Boundaries | actions at sequence boundaries set to zero and excluded by a mask | prevents boundary samples from contaminating the loss |

The auxiliary head is not part of the inference graph: rollout and value computation do not pass through it, so deployment adds no latency and does not change the interface.

## 3. Orthogonal factor projection (`3-opf`)

The branch targets the latent structure. It decomposes the latent into several mutually orthogonal factors while keeping the original prediction objective.

Motivation: arXiv:2609.20800 argues that standard JEPA represents the target as a single whole embedding predicted by one path. When different components have different predictability, capacity is captured by easy components and hard but important components are squeezed out. Orthogonal Factor Projection (OPF) decomposes the latent into orthogonal factors with orthogonality and activity constraints.

The project's reading of the direction blind spot: the current world model is trained as a single 192-dimensional vector in which direction and distance are coupled. Distance is easy to predict and dominates capacity; direction is hard and is compressed below readability. Linear readout recovers distance (correlation 0.970) but not direction, consistent with this explanation.

Implementation uses the posterior-decomposition variant: the prediction head still outputs the full 192-dimensional latent, and both prediction and target are projected into a factor space spanned by an analysis basis, where the prediction error is computed.

| Item | Setting |
|---|---|
| Latent dimension `d` | 192 |
| Factors `K` / factor dimension `r` | 4 / 48, so `K·r = d`; orthogonal and complete |
| Prediction head output | full 192 dimensions, unchanged |
| Loss | factor-space MSE plus orthogonality and activity constraints |
| Regularization weights | orthogonality 1.0, target-encoder activity 1.0, context-encoder activity 0.0 |
| Training epochs | 10 |
| Inference cost | none; the basis is not used at inference |

Mathematical equivalence: when the basis is orthogonal and complete (`K·r = d`), the factor-space error equals the full-vector error (Proposition 1 of the paper). The prediction target therefore does not change; the method only adds constraints. Orthogonality requires the factor bases to be mutually orthogonal, and activity requires factor variance to stay above a lower bound of 0.1. In this configuration the context-encoder activity weight is set to 0 and the other hyperparameters keep the paper defaults.

The inference path is completely unchanged. The implementation is ported from the public Gen-Verse/JEPA-Anything project (MIT license).

## 4. Version history

The project produced six code snapshots: two upstream originals and four modified versions. This repository publishes the three modified variants that are meaningful for reproduction.

| Snapshot | Change | Status | Public variant |
|---|---|---|---|
| 01 | NavDP original | upstream baseline | — |
| 02 | LeWM original | upstream world model | — |
| 03 | WMDP v1, initial | value head connected with inconsistent normalization; results invalid | not published |
| 04 | WMDP v2, fixed | unify normalization, fix action dimension, reconnect value head | `1-fusion` |
| 05 | WMDP v3, inverse dynamics | v2 + auxiliary inverse-dynamics training | `2-inverse-dynamics` |
| 06 | WMDP v4, OPF | v2 + orthogonal factor projection | `3-opf` |

The v1 snapshot is intentionally left out: its negative results were produced by an implementation defect, not by the world model itself. See [Reproducibility](reproducibility.md) for the normalization matrix and the verification notes.

## Sources

- NavDP: *Learning Sim-to-Real Navigation Diffusion Policy with Privileged Information Guidance* (ICRA 2026), <https://github.com/Sage-PhysicalAI/NavDP>
- LeWM: *Stable End-to-End Joint-Embedding Predictive Architecture from Pixels*, <https://github.com/lucas-maes/le-wm>
- Inverse-dynamics reference: arXiv:2610.03137, *Keeping JEPA World Models Plannable When Little of the Frame Moves*
- OPF reference: arXiv:2609.20800, *JEPA-Anything: Learning Predictive Models across Different Worlds*
- OPF implementation: Gen-Verse/JEPA-Anything (MIT)
