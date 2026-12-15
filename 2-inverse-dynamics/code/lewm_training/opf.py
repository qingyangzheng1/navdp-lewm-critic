"""Orthogonal Factor Projection (OPF) for LeWM -- JEPA-Anything style.

Integration Instructions (How to Write into LeWM):
Adopt the "posterior decomposition" variant (which, when P is orthogonal and complete, is equivalent to the capacity-matching design of JEPA-Anything):
The prediction head still outputs the full d-dimensional latent pred_emb; we use the analysis basis P_k for both the prediction and the target.
Compute MSE after decomposition into the factor space. When P is orthogonal and complete (K*r == d), the factor-space MSE equals
Original full-vector MSE (Paper Proposition 1); therefore, the prediction objective remains entirely unchanged, and we only "add additionally" the OPF regularization.
(basis orthogonal constraints / target encoding factor active / context encoder active). Inference path
(criterion / rollout) Therefore, it remains byte-for-byte unchanged.

Note: This file is a faithful adaptation of jepa-anything-core (Gen-Verse/JEPA-Anything, MIT):
Loss math comes from losses.py; the decompose/compose of OrthogonalFactorProjection comes from
opf.py. The original formula and default hyperparameters (min_std=0.1, eps=1e-6, weight default 1.0) were preserved during copying.

Why it's useful for us:
The existing lewm_epoch_10 was trained with "single-block latent state," with direction/distance coupled into a 192-dimensional vector,
Distance can only be read linearly (it has been proven that direction cannot be read). OPF forcibly decomposes the latent state into K orthogonal factors + active constraints,
Reserve independent capacity for the "direction factor," enabling closed-loop reordering to potentially utilize direction. However, "readable != useful,"
A three-tier evidence chain (activity -> readability -> functionality/closed-loop) must be followed for validation; one cannot simply rely on an increase in readability.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


# ---------------------------------------------------------------------------
# Loss function (word-for-word translated from jepa-anything-core/src/jepa_anything_core/losses.py)
# ---------------------------------------------------------------------------

def _coordinate_variance(factors: Tensor) -> Tensor:
    """Total variance per (K, r) coordinate (correction=0). factors: (..., K, r)."""
    if factors.ndim < 3:
        raise ValueError(f"factors must have shape (..., K, r), got {tuple(factors.shape)}")
    sample_count = math.prod(factors.shape[:-2])
    if sample_count == 0:
        raise ValueError("factors must contain at least one sample")
    samples = factors.reshape(sample_count, factors.shape[-2], factors.shape[-1])
    if samples.dtype in (torch.float16, torch.bfloat16):
        samples = samples.float()
    centered = samples - samples.mean(dim=0, keepdim=True)
    return centered.square().mean(dim=0)


def projector_orthogonality_loss(basis: Tensor, *, reduction: str = "sum") -> Tensor:
    """sum_k ||P_k^T P_k - I||_F^2 + sum_{i<j} ||P_i^T P_j||_F^2. basis: (K, r, d).

    Requires K*r == d (full projection Gram loss).
    """
    if basis.ndim != 3:
        raise ValueError(f"basis must have shape (K, r, d), got {tuple(basis.shape)}")
    num_factors, factor_dim, state_dim = basis.shape
    if num_factors * factor_dim != state_dim:
        raise ValueError("complete projector Gram loss requires K * r == d")
    work = basis.float() if basis.dtype in (torch.float16, torch.bfloat16) else basis
    identity = torch.eye(factor_dim, device=work.device, dtype=work.dtype)
    within_grams = torch.einsum("kad,kbd->kab", work, work)
    within_penalties = (within_grams - identity).square().sum(dim=(-2, -1))
    cross_penalties: list[Tensor] = []
    for first in range(num_factors):
        for second in range(first + 1, num_factors):
            cross_gram = work[first] @ work[second].transpose(0, 1)
            cross_penalties.append(cross_gram.square().sum())
    penalties = (
        torch.cat((within_penalties, torch.stack(cross_penalties)))
        if cross_penalties
        else within_penalties
    )
    if reduction == "mean":
        return penalties.mean()
    if reduction == "sum":
        return penalties.sum()
    return penalties


def factor_activity_loss(
    factors: Tensor, *, min_std: float = 0.1, eps: float = 1e-6, reduction: str = "mean"
) -> Tensor:
    """Linear hinge max(0, min_std - std) per (K, r) coordinate, preventing factor collapse.

    A highly varianced coordinate cannot mask collapsed coordinates within the same factor (evaluated independently per coordinate).
    """
    if not math.isfinite(min_std) or min_std < 0:
        raise ValueError("min_std must be finite and non-negative")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    std = torch.sqrt(_coordinate_variance(factors) + eps)
    penalties = torch.relu(min_std - std)
    if reduction == "mean":
        return penalties.mean()
    if reduction == "sum":
        return penalties.sum()
    return penalties


def encoder_variance_loss(
    context_states: Tensor, *, min_std: float = 0.1, eps: float = 1e-6, reduction: str = "mean"
) -> Tensor:
    """Online encoder active lower bound: max(0, min_std - sqrt(Var)) applied to each dimension of (..., d)."""
    if not math.isfinite(min_std) or min_std < 0:
        raise ValueError("min_std must be finite and non-negative")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    samples = context_states.reshape(-1, context_states.shape[-1])
    if samples.dtype in (torch.float16, torch.bfloat16):
        samples = samples.float()
    centered = samples - samples.mean(dim=0, keepdim=True)
    variance = centered.square().mean(dim=0)
    penalties = torch.relu(min_std - torch.sqrt(variance + eps))
    if reduction == "mean":
        return penalties.mean()
    if reduction == "sum":
        return penalties.sum()
    return penalties


def factor_prediction_loss(predicted_factors: Tensor, target_factors: Tensor) -> Tensor:
    """MSE over (..., K, r). The target is not detached (per paper: basis/prediction gradients need to be propagated back through the target encoder)."""
    if predicted_factors.shape != target_factors.shape:
        raise ValueError(
            "predicted_factors and target_factors must have identical shapes, got "
            f"{tuple(predicted_factors.shape)} and {tuple(target_factors.shape)}"
        )
    diff = predicted_factors - target_factors
    if diff.dtype in (torch.float16, torch.bfloat16):
        diff = diff.float()
    return diff.square().mean()


# ---------------------------------------------------------------------------
# Analytic basis + projection
# ---------------------------------------------------------------------------

class FactorInterface(nn.Module):
    """Orthogonal factor analysis basis P_k (k=1..K), each P_k belonging to R^{d x r}.

Stored as an nn.Parameter `basis` with shape (K, r, d) (P_k^T stored row-wise, consistent with jepa-anything-core).
decompose(): z -> (K, r) factor coordinates (einsum).
compose(): (K, r) -> d uses the Moore-Penrose pseudoinverse (audit / optional recombination; not required for this posterior training variant).
    """

    def __init__(self, dim: int, K: int = 4, r: int | None = None, init: str = "eye",
                 learn_basis: bool = True):
        super().__init__()
        if r is None:
            r = dim // K
        if K * r != dim:
            raise ValueError(f"require K * r == dim, got {K} * {r} != {dim}")
        self.dim = dim
        self.K = K
        self.r = r
        if init == "eye":
            # Take the first K*r rows of the identity matrix and reshape to (K, r, d) -> orthogonal by initialization (orth_loss starting point ≈ 0)
            eye = torch.eye(dim)
            basis = eye[: K * r].reshape(K, r, dim).clone()
        elif init == "randn":
            basis = torch.randn(K, r, dim) * 0.02
        else:
            raise ValueError(f"unknown init {init!r}")
        if learn_basis:
            self.basis = nn.Parameter(basis)
        else:
            self.register_buffer("basis", basis)

    def decompose(self, z: Tensor) -> Tensor:
        """z: (..., d) -> (..., K, r)."""
        return torch.einsum("...d,krd->...kr", z, self.basis)

    def compose(self, f: Tensor) -> Tensor:
        """f: (..., K, r) -> (..., d) reassembled via the Moore-Penrose pseudoinverse P^T. For auditing purposes."""
        P = self.basis  # (K, r, d)
        Pflat = P.reshape(self.K * self.r, self.dim)
        Ppinv = torch.linalg.pinv(Pflat)  # (d, K*r)
        f_flat = f.reshape(*f.shape[:-2], self.K * self.r)
        return f_flat @ Ppinv

    # Convenient Packaging in Composite Targets
    def orth_loss(self) -> Tensor:
        return projector_orthogonality_loss(self.basis, reduction="sum")

    def factor_activity(self, factors: Tensor, min_std: float = 0.1) -> Tensor:
        return factor_activity_loss(factors, min_std=min_std)

    def enc_var(self, context_states: Tensor, min_std: float = 0.1) -> Tensor:
        return encoder_variance_loss(context_states, min_std=min_std)
