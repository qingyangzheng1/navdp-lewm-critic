# Findings: negative results and attribution

This page collects the full route table, the significance archive, the four control points and the four-layer attribution from the project report. Raw paired tables for the main runs are in [fusion-result.md](../1-fusion/results/fusion-result.md), [negative-results.md](../1-fusion/results/negative-results.md) and [inverse-dynamics-result.md](../2-inverse-dynamics/results/inverse-dynamics-result.md).

## 1. Fifteen evaluated routes

Fifteen intervention routes were evaluated in total: ten at the output layer, three in structure/training, and two in control/exploration. None produced a significant improvement on the primary metric.

| Layer | Route | Result |
|---|---|---|
| Output | Preprocessing mismatch correction | no gain |
| Output | Selector re-ranking | no gain |
| Output | Geometric term | no gain |
| Output | Azimuth-head readout | no gain |
| Output | Goal-image wiring adjustment | no gain |
| Output | Zero-cost direction readout | no gain |
| Output | Frozen-backbone direction readout | no gain |
| Output | Hard displacement profile | no gain |
| Output | Color-domain gap correction | no gain |
| Output | Rendering fidelity improvement | no gain |
| Structure / training | Cross-material value-head retraining | −1.1 pp |
| Structure / training | Explicit direction feature concatenation | −3.9 pp |
| Structure / training | Multi-view direction estimation | −4.4 pp overall; −25.7 pp long-range |
| Control / exploration | Stuck-recovery informative perturbation | −10.1 pp |
| Control / exploration | Novelty reward | −0.9 pp |

The evidence strength is not uniform: several output-layer routes are small-sample screens. The common pattern is that every intervention added at the output layer failed, because it only re-ranks trajectories inside a candidate pool whose ceiling is unknown and probably low.

## 2. Significance archive

All changes were classified by the McNemar exact test on SR@1.5 (α = 0.05); distance metrics are auxiliary evidence.

| Classification | Change | Pairs | Primary metric Δ | Evidence |
|---|---|---|---:|---|
| Partial (primary n.s., auxiliary significant) | Value head (Replica) | 228 | +3.5 pp | SR p=0.152; terminal distance closer in 133 vs. farther in 85, p=0.001 |
| Not significant | Value head (Matterport3D) | 400 | −0.5 pp | p=0.892; steps +12.4, significantly worse |
| Not significant | Inverse-dynamics auxiliary training | 722 / 228 / 50 | +0.7 / −2.6 / +4.0 pp | all confidence intervals include zero |
| Not significant | Cross-material value head | 400 | −1.1 pp | confidence interval includes zero |
| Not significant | Explicit direction feature concatenation | 228 | −3.9 pp | confidence interval includes zero |
| Not significant | Multi-view direction estimation (overall) | 228 | −4.4 pp | confidence interval includes zero |
| Not significant | Novelty reward | 228 | −0.9 pp | confidence interval includes zero |
| Significantly worse | Initial value head (Replica) | 246 | −6.1 pp | p=0.020 |
| Significantly worse | Initial value head (HSSD) | 422 | −6.2 pp | p=0.023 |
| Significantly worse | Multi-view direction estimation (long-range) | 35 | −25.7 pp | p=0.004 |
| Significantly worse | Stuck-recovery informative perturbation | 228 | −10.1 pp | confidence interval excludes zero |

Summary: 0 significant improvements, 4 significant degradations, and 7 remaining changes that did not reach significance (one of them is the "partial" Replica value-head result). "Not significant" is not the same as "proven harmful"; with insufficient power the correct statement is that no gain was observed.

## 3. Four control points

These four numbers locate where the headroom is.

| Control point | SR@1.5 | Definition |
|---|---:|---|
| Baseline | 72.4% | the original NavDP critic on 228 episodes |
| Union of four selection strategies | 79.8% | union of `pure`, `value_head`, the geometric term and random-8 (182/228); a lower bound for a perfect selector, not an upper bound |
| Geometric oracle | 96.5% | knows the goal coordinates and walks the shortest navmesh path (`oracle_walker.py`, 220/228) |
| Environment ceiling | 96.9% | 221/228 episodes have a feasible path; 7 path-planning failures and 1 execution stuck |

Two cautions when quoting them:

- The union is a **lower bound**: it says "some selection strategy solves these episodes", not "the best possible selector reaches 79.8%". The true ceiling depends on the candidate pool.
- The geometric oracle changes the direction input and the execution itself. Replacing the goal image with the true relative position (+17.1 pp) also removes visual matching. Neither is a pure "direction readout" gain; the direction-blind-spot claim rests on the azimuth probe (17.20° vs. the 15.68° trivial baseline) and the open-loop/closed-loop gap.

## 4. Four-layer attribution

Why the world model did not improve closed-loop success:

1. **Training-objective mismatch.** The world model predicts the next latent, not which trajectory reaches the goal. The difference grows with horizon: an accurate latent does not imply a correct travel direction.
2. **Scene-distribution shift.** Training covers three materials with clearly different visual distributions. On real scans the latent is less separable and the value head's score discrimination drops, which may explain the Matterport3D tie and longer paths.
3. **Readout precision.** The value head sits after the latent and takes the latent plus the candidate trajectory. Position information exists (distance correlation 0.970), but it is distributed and the head cannot stably extract the direction component.
4. **Limited selection space.** Even the union of the four tried selection strategies reaches only 79.8% against a 72.4% baseline. The real ceiling depends on the candidate pool and is not determined by the data.

The primary loss is at the direction-input stage; the selection stage is a secondary constraint. The two are not contradictory: the fifteen output-layer interventions only reshuffle candidates inside the pool, while the direction-input stage changes what the candidate is scored against.

## 5. A three-level validation rule for representation changes

The OPF branch left a methodological rule that is more general than its result. A representation-level change should pass three checks before it can be called effective:

1. **Are the new factors active?** Do they carry information, or collapse to constants?
2. **Is direction readable?** Can a readout recover direction with error better than the trivial baseline?
3. **Does the closed loop improve?** With the new representation plugged back into decision-making, do success rate or path efficiency change?

OPF completed only part of this: the direction-readability experiment was not recomputed under the current metric and the closed-loop evaluation was not rerun. Claiming effectiveness after partial validation is a common failure mode in representation work. A related implementation detail: the orthogonality loss is underestimated by about 7× under bf16 and must be computed in higher precision, otherwise the training signal is silently weakened.

## 6. Bottom line

The result is a negative one with a positive methodology: no primary metric improved significantly, but the bottleneck was located to a specific stage (direction readout), the headroom was quantified with four control points, and the evaluation protocol was shown to be reproducible and sensitive to metric alignment.
