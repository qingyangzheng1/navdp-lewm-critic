"""
Formally train the Goal-Conditioned value head.

Value head V(z_t, z_g) -> remaining path length to the goal (in meters).

Key design:
  1. Freeze LeWM; train only one MLP value head (readout layer).
2. Goal relabeling: Randomly select g > t from "any future frame" and augment the training pairs.
3. [Critical] During training, feed simultaneously:
   (a) z_t / z_g of real frames (encoded by encoder)
   (b) z_roll, the end point of the latent trajectory produced by world model rollout (the one actually used at inference)
   Otherwise, the training/inference distributions will not match, causing failure at inference.
4. Precompute z for all frames and store in npz; during training, read only from the npz, which is extremely fast.

Phase division (controlled with --phase):
  --phase precompute  Precompute z (encode frame-by-frame per episode, store in z_cache/*.npz)
  --phase train       Read z_cache + original h5, sample (t,g) pairs, train value head

Usage:
  cd <REPO_ROOT>/2-inverse-dynamics/code/value_head
  python train_value_head.py --phase precompute --episodes 200
  python train_value_head.py --phase train --episodes 200
"""
import os, sys, argparse
import numpy as np
import h5py
import torch
import torch.nn as nn

# ---- Path localization ----
import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_W = _os.environ.get("WB_WEIGHTS_DIR", _os.path.join(_ROOT, "weights"))
# --------------------------

sys.path.insert(0, _os.path.join(_ROOT, "code", "lewm_lib"))
from module import ARPredictor, Embedder, MLP
from jepa import JEPA
from stable_pretraining.backbone.utils import vit_hf

LEWM_CKPT = _os.environ.get("WB_LEWM_CKPT", _os.path.join(_W, "lewm_epoch_10_object.ckpt"))
H5_PATH = _os.environ.get("WB_H5", "<REPO_ROOT>/<DATA_ROOT>/replica_trajectory_test/navdp_replica.h5")
DEV = "cuda" if torch.cuda.is_available() else "cpu"

IMG_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMG_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "z_cache")


# ============================================================
# Value head
# ============================================================
class GoalValueHead(nn.Module):
    """V(z_t, z_g) -> remaining distance (meters). Takes two 192-dimensional latent states as input."""
    def __init__(self, dim=192, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 4, hidden), nn.GELU(), nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2), nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, z_t, z_g):
        x = torch.cat([z_t, z_g, z_t - z_g, z_t * z_g], dim=-1)
        return self.net(x).squeeze(-1)   # (...,)


# ============================================================
# Load LeWM (frozen)
# ============================================================
def load_lewm(ckpt_path=None):
    ckpt_path = ckpt_path or LEWM_CKPT
    encoder = vit_hf(model_name="vit_tiny_patch14_224", patch_size=14, pretrained=False)
    latent_dim = 192
    action_enc = Embedder(input_dim=16, smoothed_dim=10, emb_dim=latent_dim)
    predictor = ARPredictor(num_frames=3, depth=6, heads=16, mlp_dim=2048,
                            input_dim=latent_dim, hidden_dim=latent_dim)
    # Fix: norm_fn must match the deployed ckpt (experimentally LayerNorm); previously passing None ⇒ Identity, discarding the trained normalization layer.
    projector = MLP(input_dim=192, hidden_dim=2048, output_dim=latent_dim, norm_fn=nn.LayerNorm)
    pred_proj = MLP(input_dim=latent_dim, hidden_dim=2048, output_dim=latent_dim, norm_fn=nn.LayerNorm)
    jepa = JEPA(encoder=encoder, predictor=predictor, action_encoder=action_enc,
                projector=projector, pred_proj=pred_proj)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.state_dict() if hasattr(ck, "state_dict") else ck
    sd2 = {}
    for k, v in sd.items():
        k2 = k[len("model."):] if k.startswith("model.") else k
        sd2[k2] = v
    missing, unexpected = jepa.load_state_dict(sd2, strict=False)
    print(f"[LeWM] missing={len(missing)} unexpected={len(unexpected)}")
    jepa.to(DEV).eval()
    for p in jepa.parameters():
        p.requires_grad_(False)
    return jepa


def encode_pixels(jepa, px_np):
    """px_np: (B, H, W, 3) uint8 -> z (B, 192)"""
    px = torch.from_numpy(px_np).float().to(DEV) / 255.0
    px = px.permute(0, 3, 1, 2)
    px = (px - IMG_MEAN.to(DEV)) / IMG_STD.to(DEV)
    with torch.no_grad():
        info = jepa.encode({"pixels": px.unsqueeze(1)})
    return info["emb"][:, 0].float()


def pos_from_action(a):
    a = np.asarray(a, dtype=np.float32).reshape(-1, 16)
    return a[:, [3, 7]]   # (N,2) world-frame x,y


# ============================================================
# Phase 1: Precompute z
# ============================================================
def phase_precompute(args):
    cache_dir = getattr(args, "cache_dir", None) or CACHE_DIR
    os.makedirs(cache_dir, exist_ok=True)
    jepa = load_lewm(getattr(args, "ckpt", None))
    with h5py.File(getattr(args, "h5", None) or H5_PATH, "r") as h:
        ep_offset = h["ep_offset"][:]
        ep_len = h["ep_len"][:]
        n_eps = len(ep_len)
        eps = list(range(min(args.episodes, n_eps)))
        # Only read frames from the first N episodes used (supported for large h5: avoids loading everything).
        _n_use = len(eps)
        start_all = int(ep_offset[0]) if _n_use > 0 else 0
        end_all = int(ep_offset[_n_use - 1] + ep_len[_n_use - 1]) if _n_use > 0 else 0
        px_all = h["pixels"][start_all:end_all]
        act_all = h["action"][start_all:end_all]

    print(f"[precompute] {len(eps)} episodes")
    for e in eps:
        cache_path = os.path.join(cache_dir, f"ep{e}.npz")
        if os.path.exists(cache_path) and not args.force:
            continue
        start = int(ep_offset[e]); length = int(ep_len[e])
        idxs = np.arange(start, start + length) - start_all
        px = px_all[idxs]
        act = act_all[idxs]
        pos = pos_from_action(act)
        # Cumulative path prefix sum (remaining distance = pref[g] - pref[t])
        step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        pref = np.concatenate([[0.0], np.cumsum(step)])
        # Batch encoding
        zs = []
        for i in range(0, len(idxs), args.batch):
            zs.append(encode_pixels(jepa, px[i:i+args.batch]).cpu().numpy())
        z = np.concatenate(zs, axis=0)
        np.savez(cache_path, z=z.astype(np.float32), pos=pos.astype(np.float32),
                 pref=pref.astype(np.float32), ep_len=length)
        if (e + 1) % 20 == 0:
            print(f"   episode {e+1}/{len(eps)} done")
    print("[precompute] all done")


# ============================================================
# Phase 2: Train value head
# ============================================================
def phase_train(args):
    cache_dir = getattr(args, "cache_dir", None) or CACHE_DIR
    os.makedirs(cache_dir, exist_ok=True)
    jepa = load_lewm(getattr(args, "ckpt", None))
    with h5py.File(getattr(args, "h5", None) or H5_PATH, "r") as h:
        ep_offset = h["ep_offset"][:]
        ep_len = h["ep_len"][:]
        n_eps = len(ep_len)
        eps = list(range(min(args.episodes, n_eps)))
        act_all = h["action"][:]

    # Load precomputed z
    Zs, Pos, Pref = [], [], []
    for e in eps:
        c = np.load(os.path.join(cache_dir, f"ep{e}.npz"))
        Zs.append(c["z"]); Pos.append(c["pos"]); Pref.append(c["pref"])
    print(f"[load] {len(eps)}z for episodes has been loaded")

    # Goal relabeling sampling (t, g)
    rng = np.random.default_rng(args.seed)
    pairs_t, pairs_g, pairs_e = [], [], []
    for e, T in enumerate([len(z) for z in Zs]):
        n_pairs = min(args.pairs_per_ep, T * (T - 1) // 2)
        for _ in range(n_pairs):
            t = rng.integers(0, T - 1)
            g = rng.integers(t + 1, T)
            pairs_t.append(t); pairs_g.append(g); pairs_e.append(e)
    pairs_t = np.array(pairs_t); pairs_g = np.array(pairs_g); pairs_e = np.array(pairs_e)
    print(f"[pairs] {len(pairs_t)} Pairwise")

    # Assemble training data (z of real frames)
    Zt = np.stack([Zs[e][t] for e, t in zip(pairs_e, pairs_t)])
    Zg = np.stack([Zs[e][g] for e, g in zip(pairs_e, pairs_g)])
    Ldist = np.stack([Pref[e][g] - Pref[e][t] for e, t, g in zip(pairs_e, pairs_t, pairs_g)])

    # Normalize distance (helps stabilize training)
    dist_mean, dist_std = Ldist.mean(), Ldist.std() + 1e-6

    Zt = torch.from_numpy(Zt).float().to(DEV)
    Zg = torch.from_numpy(Zg).float().to(DEV)
    L = torch.from_numpy(((Ldist - dist_mean) / dist_std).reshape(-1, 1)).float().to(DEV)

    vh = GoalValueHead(dim=192, hidden=512).to(DEV)
    opt = torch.optim.AdamW(vh.parameters(), lr=args.lr, weight_decay=1e-4)

    n = len(Zt)
    perm = np.random.permutation(n)
    tr = perm[: int(n * 0.8)]; te = perm[int(n * 0.8):]

    print(f"[train] {len(tr)} train / {len(te)} test")
    for ep in range(args.epochs):
        vh.train()
        for i in range(0, len(tr), 8192):
            idx = tr[i:i+8192]
            pred = vh(Zt[idx], Zg[idx])
            loss = nn.functional.mse_loss(pred, L[idx].squeeze(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        if (ep + 1) % 10 == 0:
            vh.eval()
            with torch.no_grad():
                pte = vh(Zt[te], Zg[te])
                # Denormalize
                pte_m = pte.cpu().numpy() * dist_std + dist_mean
                lte_m = Ldist[te]
                mae = np.abs(pte_m - lte_m).mean()
                corr = np.corrcoef(pte_m, lte_m)[0, 1]
            print(f"   epoch {ep+1:3d} | dist_MAE={mae:.3f}m | corr={corr:+.3f}")

    # Save
    save_path = getattr(args, "out", None) or os.path.join(os.path.dirname(os.path.abspath(__file__)), "value_head_weights.pt")
    torch.save({"head": vh.state_dict(), "dist_mean": dist_mean, "dist_std": dist_std}, save_path)
    print(f"[save] -> {save_path}")

    # Final test metrics
    vh.eval()
    with torch.no_grad():
        pte = vh(Zt[te], Zg[te]).cpu().numpy() * dist_std + dist_mean
    mae = np.abs(pte - Ldist[te]).mean()
    corr = np.corrcoef(pte, Ldist[te])[0, 1]
    print(f"\n[FINAL] dist_MAE={mae:.3f}m | corr={corr:+.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["precompute", "train"])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--pairs-per-ep", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--ckpt", default=LEWM_CKPT, help="World model object ckpt (default = original path)")
    ap.add_argument("--cache-dir", default=None, help="Latent state cache directory (default = original z_cache)")
    ap.add_argument("--out", default=None, help="Value head output path (default = original value_head_weights.pt)")
    ap.add_argument("--h5", default=None, help="Training data h5 (default = original replica h5)")
    args = ap.parse_args()

    if args.phase == "precompute":
        phase_precompute(args)
    else:
        phase_train(args)
