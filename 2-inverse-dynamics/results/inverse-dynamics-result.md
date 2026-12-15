# Inverse-dynamics result

Ablation of the inverse-dynamics auxiliary training task: the same world-model backbone and the same
closed-loop pipeline, with the auxiliary loss on or off. SR@1.5 is the primary metric (McNemar exact test, α = 0.05).

## Matterport3D — 722 pairs

| Metric | Inverse dynamics off | Inverse dynamics on | Difference | 95% CI | Significance |
|---|---|---|---|---|---|
| SR@1.5 | 55.4% | 56.1% | +0.7 pp | [−1.7, +3.0] | p = 0.640, not significant |
| SPL | 0.531 | 0.534 | +0.003 | [−0.017, +0.024] | Not significant |
| Terminal distance (m) | 4.344 | 4.252 | −0.093 | [−0.387, +0.201] | Not significant |
| Closest distance (m) | 2.963 | 2.840 | −0.123 | [−0.265, +0.014] | Not significant |
| Steps | 146.9 | 153.1 | +6.1 | [−1.3, +13.7] | Not significant |

Success/failure discordance: inverse-dynamics-only success / baseline-only success = **39 : 34** (73 discordant pairs).

## Replica — 228 pairs

| Metric | Inverse dynamics off | Inverse dynamics on | Difference | Significance |
|---|---|---|---|---|
| SR@1.5 | 76.3% | 73.7% | −2.6 pp | p = 0.307, not significant |
| SPL | 0.728 | 0.702 | −0.026 | Not significant |
| Steps | 97.3 | 101.2 | +3.9 | Not significant |

## Replica — 50 pairs

| Metric | NavDP pure | WM + inverse dynamics | Change | p |
|---|---|---|---|---|
| SR@1.5 | 78.0% | **82.0%** | **+4.0 pp** | 0.625 |
| SPL | 0.743 | **0.802** | +0.059 | — |
| Steps | 96 | **83** | **−13 steps** | — |

**Conclusion:** the inverse-dynamics branch shows no significant success-rate change at any sample size.
The 50-pair run suggests shorter, straighter paths (SPL +0.059, 13 fewer steps), but the interval is wide;
the 228-pair and 722-pair runs do not confirm a gain.
