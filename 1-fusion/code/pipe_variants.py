"""
Pipeline integration: two value-head variants used by brain_server.py

Background (identified bottleneck):
  - The value head computes the remaining distance only once at *a single step* of the world model rollout (rollout_step=6), using z_short;
    a single-point snapshot can be misleading -> Variant A uses "multi-step lookahead" to mitigate single-point bias.
  - Identified maximum bottleneck = "inferring direction from the target map" (PointGoal ablation +17.1pp). The original pipeline uses
    critic Top-8 pre-screening + value head rearrangement; the critic only cares about "whether it looks like a good trajectory," without explicitly caring about "whether it's moving toward the target."
    -> Variant B explicitly incorporates "direction features" into the value head input.

Both variants reuse existing components of brain_server:
- A pure reasoning-phase fusion, no retraining required (evaluate directly with mode="value_head_multi").
- B needs to train a new head, GoalValueHeadDir (evaluate with mode="value_head_dir", specify weights with WB_VH_DIR_CKPT).

brain_server.py imports this module with `from pipe_variants import ...`.
"""

import torch
import torch.nn as nn


# ============================================================
# Variant B: Directional Feature Enhanced Value Head
# ============================================================
class GoalValueHeadDir(nn.Module):
    """V(z_t, z_g, dir) -> Remaining distance (meters). Concatenates the "directional feature" onto GoalValueHead.

Directional feature dir = the normalized 192-dimensional vector of (z_g - z_t), whose literal meaning is
"In latent space, in which direction is the target relative to its current state?" — directly feed the "push direction" information into the readout layer.
Input dimension = 192*5 = 960 ([z_t, z_g, z_t-z_g, z_t*z_g, dir]).
    """

    def __init__(self, dim=192, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 5, hidden), nn.GELU(), nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2), nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, z_t, z_g, dir_feat):
        x = torch.cat([z_t, z_g, z_t - z_g, z_t * z_g, dir_feat], dim=-1)
        return self.net(x).squeeze(-1)


def dir_feat_from_rollout(z_futures, step_idx):
    """Directional feature during inference: Use the latent displacement of the rollout endpoint relative to step_idx to represent "where the candidate should go".
    z_futures : (N, T, 192)
    step_idx  : Take the step corresponding to z_short (consistent with the value head)
    Return (N, 192) normalized directional features
    """
    T = z_futures.shape[1]
    si = min(step_idx, T - 1)
    z_short = z_futures[:, si, :]
    z_end = z_futures[:, -1, :]
    d = z_end - z_short
    n = d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return d / n


# ============================================================
# Variant A: Multi-step lookahead value head cost (during inference, no retraining required)
# ============================================================
def score_value_head_multi(vh, z_futures, z_goal, steps=(3, 6, 9, 12), agg="mean"):
    """A) Multi-step lookahead: Compute remaining distances at multiple rollout steps and aggregate them to mitigate single-point bias.

    z_futures : (N, T, 192) candidate latent trajectories from the world model rollout
    z_goal   : (192,) or (N,192) target latent state
    steps    : Which rollout steps to use for computing remaining distances (should be <= T-1)
    agg      : "mean" average (gentle) / "worst" take the maximum (penalizes candidates that diverge midway)
    Return (N,) cost (lower is better, unit = value head-normalized remaining distance)
    """
    if z_goal.dim() == 1:
        z_goal = z_goal.unsqueeze(0).expand(z_futures.shape[0], -1)
    T = z_futures.shape[1]
    costs = []
    for s in steps:
        si = min(int(s), T - 1)
        z_s = z_futures[:, si, :]
        costs.append(vh(z_s, z_goal))          # (N,)
    costs = torch.stack(costs, dim=-1)         # (N, K)
    if agg == "worst":
        return costs.max(dim=-1).values
    return costs.mean(dim=-1)


# ============================================================
# Integration Notes (four modifications to brain_server.py; see pipe_integration_patch.py for details)
# ============================================================
# 1) Top-level import:
#      from pipe_variants import (GoalValueHeadDir, dir_feat_from_rollout,
#                                score_value_head_multi)
# 2) DualBrainPlanner.__init__: Add self.value_head_dir = None (filled by load_full_system)
# 3) load_full_system: Load GoalValueHeadDir using WB_VH_DIR_CKPT (same syntax as WB_VH_CKPT)
# 4) plan_best_action: After computing vh_cost and before the mode branch, add:
#      vh_cost_multi = score_value_head_multi(self.value_head, z_futures, z_goal,
#                                            steps=(3,6,9,12), agg="mean") if self.value_head else None
#      dir_feat = dir_feat_from_rollout(z_futures, step_idx) if self.value_head_dir else None
#      vh_cost_dir = self.value_head_dir(z_short, z_goal_exp, dir_feat) if self.value_head_dir else None
#    And inside the mode branch, add:
#      elif base_mode == "value_head_multi":  final_best_idx = _pick(vh_cost_multi, within_topk=True)
#      elif base_mode == "value_head_dir":    final_best_idx = _pick(vh_cost_dir,   within_topk=True)
