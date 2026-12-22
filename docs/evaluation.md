# Evaluation protocol

Every number in this repository comes from paired closed-loop evaluation in Habitat. This page records the protocol, the metrics and the noise calibration behind the sample sizes.

The project asks three questions: **does** the value head improve navigation success, **where** does it work (material × distance), and if it does not work overall, **why** — which stage of the decision chain fails.

## Pairing

- The unit is an episode: a scene, a start pose and a goal pose.
- The two arms (`pure` and `value_head`) share the same episode, the same input frame, the same random seed and the same candidate set. Only the trajectory scorer changes.
- Reported runs use `--seeds 0`.
- Success is **SR@1.5**: the agent issues a stop command within 1.5 m of the goal, matching the official NavDP evaluation protocol.

## Metrics

| Metric | Meaning |
|---|---|
| SR@1.5 | success rate, primary metric |
| SPL | success weighted by path length, accounts for path efficiency |
| DTG / minDTG | terminal distance to goal / closest distance over the episode |
| Path length / steps | actual travelled distance / number of decision steps |
| Stuck count | episodes where displacement stays below a threshold for several consecutive steps |

## Statistics

- **Success:** McNemar exact test on discordant pairs, α = 0.05. Only episodes where the two arms disagree contribute.
- **Distance:** sign test on paired terminal distances. It uses the continuous values more fully than a binarized success indicator and can be significant when success rates are close.
- **Bins:** results are reported by material × start-to-goal distance, so an aggregate gain cannot hide a failure in one regime.

## Materials and distance bins

| Material | Nature | Role |
|---|---|---|
| Replica | semi-synthetic indoor scenes | main result; regular scenes, stable lighting |
| HSSD | synthetic indoor scenes | cross-validation; tests dependence on scene distribution |
| Matterport3D (MP3D) | real 3D scans | out-of-domain generalization |

Distance bins: short **< 4 m**, medium **4–7 m**, long **> 7 m**. The original expectation was that long-horizon tasks would depend more on accurate long-term prediction and therefore favor the world model. The results did not support this: the long-range bin was positive after the fix but significantly negative in the initial version, so it is the bin most sensitive to the evaluator's metric alignment.

## Noise and sample size

The same configuration was evaluated under different random seeds. Across seeds, the answer to "which arm ends closer to the goal" agreed on about **69%** of episodes (Replica 85/123; Matterport3D 276/401). In other words, roughly one third of episodes can flip their closer-arm verdict with the seed. A single run therefore has substantial intrinsic noise, and a batch must be large enough to average it out.

The clearest demonstration is early in the project: a 27-episode paired run gave **+7.4 pp** for the value head; expanding the same configuration to 246 episodes flipped it to **−6.1 pp** (p = 0.020). The lesson is not that one of the runs was "wrong", but that small paired samples can reverse the sign.

## What the protocol buys

Open-loop metrics can falsify a claim but cannot confirm one. After the normalization fix, latent distance correlated with goal distance at 0.97, yet closed-loop success did not improve. Any gain must therefore be confirmed by closed-loop paired evaluation; an open-loop improvement is a reason to run the closed-loop test, not evidence that the method works.
