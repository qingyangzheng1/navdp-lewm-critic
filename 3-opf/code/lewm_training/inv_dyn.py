"""inv_dyn.py -- inverse dynamics / grounding auxiliary loss (new module, does not modify any existing files).

[What problem is this addressing]
  Measured results for the orientation head probe: reading the target direction from the latent pair (z_now, z_goal) in LeWM yields an error of 17.20 degrees,
  whereas feeding it to a naive baseline that always guesses straight ahead yields 15.68 degrees ⇒ there is no usable direction information in the latent representation.
Intra-family Work 2610.03137: Provide isomorphism evidence and point out that the root cause lies in the **encoder**:
"The latent states are almost insensitive to motion; they cannot recover position nor direction."

[How to fix this module]
Add an "inverse dynamics head": take two adjacent latent states (z_t, z_{t+1}) and backpropagate to infer the action label a_t for that step.
If "pose" is not encoded into z, this head will not learn well ⇒ gradients are forced to encode pose into the latent states.
★ Fundamental difference from routes that have been disabled: those add things at the **readout stage** (orientation head, reordering),
this module modifies what the encoder learns at the **training stage**.

[Why use "absolute pose" rather than "relative displacement"] 
The action column in this project stores **world-frame absolute pose** (flattened 4x4), not deltas.
Directly regressing this label: ① no need for denormalization/inverse matrix computation, zero extra pipeline;
                    ② it still forces z to encode pose (even more directly).
TODO (if signals are weak in the first round): switch to a delta pose variant — need to denormalize raw pose from nz,
Then compute the relative transformation T_{t+1} @ inv(T_t), and take its translation + yaw as the label.

[Key Details]
  · During training, batch["action"] has already been normalized to zero mean/unit variance by nz (the transform is on the dataset side);
    thus the label and prediction are on the same scale, and the MSE weight can directly be set to O(0.1–1).
  · At sequence boundaries, actions are set to 0 via nan_to_num; such rows are excluded with a mask to avoid contaminating the loss.
  · The head only takes effect during training; inference (rollout / criterion) does not pass through this module at all.

[Usage]
  In train.py: construct InvDynHead when cfg.wm.inv_dyn.enabled=True,
  add at the end of lejepa_forward:
      if inv_dyn_head is not None:
          output["inv_loss"] = inv_dyn_loss(inv_dyn_head, emb, batch["action"],
                                            cfg.wm.inv_dyn.weight)
          loss = loss + output["inv_loss"]
"""
import torch
import torch.nn as nn


class InvDynHead(nn.Module):
    """(z_t, z_{t+1}) -> a_t (normalized absolute pose label)."""

    def __init__(self, dim: int, out_dim: int, hidden: int = 1024, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, out_dim),
        )

    def forward(self, z_t: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_t, z_next], dim=-1))


def inv_dyn_loss(head, emb, action, weight: float = 0.5):
    """Inverse dynamics auxiliary loss.

    emb:    (B, T, D)   latent sequence (this module computes gradients w.r.t. z, so it is not detached)
action: (B, T, A) Normalized action label (same scale as training labels)
weight: Scalar weight
    """
    if emb.size(1) < 2:
        return emb.new_zeros(())

    z_t, z_next = emb[:, :-1], emb[:, 1:]
    n = z_next.size(1)
    tgt = action[:, :n].float()

    pred = head(z_t, z_next)                       # (B, T-1, A)
    per = (pred - tgt).pow(2).mean(dim=-1)         # (B, T-1)

    # Sequence boundary: action is set to 0 by nan_to_num; mask out these rows.
    mask = (tgt.abs().sum(dim=-1) > 1e-6).float()
    denom = mask.sum().clamp_min(1.0)

    return weight * (per * mask).sum() / denom
