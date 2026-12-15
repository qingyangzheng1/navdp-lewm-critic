# Fusion result

Paired closed-loop evaluation: the same episode and the same seed, changing only the trajectory scorer.
SR@1.5 is the primary metric (McNemar exact test, α = 0.05); distance metrics are auxiliary.

## Replica — 228 pairs

| Metric | NavDP pure | WM critic | Difference | Significance |
|---|---|---|---|---|
| SR@1.5 | 72.4% | **75.9%** | **+3.5 pp** | p = 0.152, not significant |
| Terminal distance | — | — | closer in 133 pairs vs. farther in 85 | p = 0.001 |

Success/failure discordance: WM-only success / pure-only success = **16 : 8**.
The success rate does not cross the 1.5 m threshold, but the terminal distance is significantly better:
the direction is broadly correct while the precision is insufficient to cross the success line.

## Matterport3D

| Subset | Pairs | NavDP pure SR | WM critic SR | Difference | Significance |
|---|---|---|---|---|---|
| Partial | 400 | 57.8% | 57.2% | −0.5 pp | p = 0.892; steps +12.4 (significant) |
| Full rerun | 722 | 58.4% | 55.4% | −3.0 pp | SR p = 0.063; SPL −0.042 (significant) |

Full-rerun details (722 pairs):

| Metric | NavDP pure | WM critic | Difference | 95% CI |
|---|---|---|---|---|
| SR@1.5 | 58.4% | 55.4% | −3.0 pp | [−6.1, +0.0] |
| SPL | 0.573 | 0.531 | −0.042 | [−0.071, −0.014] |
| Terminal distance (m) | 4.338 | 4.344 | +0.007 | [−0.382, +0.392] |
| Closest distance (m) | 2.783 | 2.963 | +0.181 | [+0.002, +0.363] |
| Steps | 142.8 | 146.9 | +4.1 | [−5.8, +14.1] |

## Combined

| Material | Pairs | NavDP pure SR | WM critic SR | Difference | p |
|---|---|---|---|---|---|
| Replica + Matterport3D | 628 | 63.06% | 64.01% | +0.96 pp | 0.572 |

**Conclusion:** no primary metric improves significantly. The only robust positive signal is Replica's
terminal distance; on Matterport3D the gain vanishes and paths become longer.
