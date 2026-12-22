# Initial value head — negative results

Before the normalization paths were aligned, the value head was significantly worse than the original
NavDP critic on both materials. These runs document the defect that motivated the fix.

## Replica — 246 pairs

| Metric | NavDP pure | Initial value head | Difference | 95% CI | Significance |
|---|---|---|---|---|---|
| SR@1.5 | 76.0% | 69.9% | −6.1 pp | [−11.0, −1.2] | p = 0.020 |
| SPL | 0.730 | 0.681 | −0.049 | [−0.097, −0.003] | Significant |
| Terminal distance (m) | 1.807 | 2.179 | +0.372 | [+0.121, +0.635] | Significant |
| Closest distance (m) | 1.379 | 1.575 | +0.196 | [+0.098, +0.301] | Significant |

## HSSD — 422 pairs

| Metric | NavDP pure | Initial value head | Difference | 95% CI | Significance |
|---|---|---|---|---|---|
| SR@1.5 | 46.7% | 40.5% | −6.2 pp | [−11.1, −0.9] | p = 0.023 |
| SPL | 0.435 | 0.379 | −0.056 | [−0.103, −0.008] | Significant |
| Terminal distance (m) | 4.433 | 4.988 | +0.555 | [+0.088, +1.028] | Significant |
| Closest distance (m) | 2.498 | 2.755 | +0.257 | [+0.036, +0.481] | Significant |

## Matterport3D — 802 pairs

| Metric | NavDP pure | Initial value head | Difference | 95% CI | Significance |
|---|---|---|---|---|---|
| SR@1.5 | 62.7% | 60.5% | −2.2 pp | [−5.1, +0.6] | p = 0.148, not significant |
| SPL | 0.610 | 0.585 | −0.025 | [−0.051, +0.001] | Not significant (borderline) |
| Terminal distance (m) | 4.063 | 4.270 | +0.207 | [−0.156, +0.569] | Not significant |
| Steps | 132.7 | 134.5 | +1.76 | [−7.31, +10.88] | Not significant |

Success/failure discordance: pure-only success / value-head-only success = 78 : 60.
All three materials point in the same direction: the initial value head is worse than the original critic, significantly so on Replica and HSSD and non-significantly on Matterport3D.

**Root cause:** the projector / prediction projection used three inconsistent normalization paths —
LayerNorm in the checkpoint, Identity at inference, BatchNorm1d during training — and `strict=False`
loading silently discarded the affine parameters. After aligning all three paths, the open-loop
distance-regression correlation rose from near-random to 0.970 and the closed-loop result moved from
significantly worse to on par / slightly better on Replica.
