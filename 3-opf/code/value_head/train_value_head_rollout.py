"""
Rollout-enhanced value head training.

Building on the previous version (using only real-frame z), during training, feed [simultaneously]:
  (a) real-frame z_t / z_g (encoder's projector space)
  (b) z_roll, the endpoint of the hidden trajectory from the rollout (pred_proj space, the one actually used at inference)

Let the value head also learn to read "remaining distance" in the rollout space, eliminating distribution mismatch between training and inference.

Usage:
  cd .../value_head
  # z_cache must be available first (generated with train_value_head.py --phase precompute)
  python train_value_head_rollout.py --episodes 100 --epochs 80
"""
import os, sys, argparse
import numpy as np
import h5py
import torch
import torch.nn as nn
import torchvision.transforms as T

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
ACTION_NORM = _os.environ.get("WB_ACTION_NORM", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "action_norm.npz"))
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "z_cache")
DEV = "cuda" if torch.cuda.is_available() else "cpu"

transform_wm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


class GoalValueHead(nn.Module):
    def __init__(self, dim=192, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 4, hidden), nn.GELU(), nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2), nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
    def forward(self, z_t, z_g):
        x = torch.cat([z_t, z_g, z_t - z_g, z_t * z_g], dim=-1)
        return self.net(x).squeeze(-1)


def load_lewm():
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
    ck = torch.load(LEWM_CKPT, map_location="cpu", weights_only=False)
    sd = ck.state_dict() if hasattr(ck, "state_dict") else ck
    sd2 = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
    jepa.load_state_dict(sd2, strict=False)
    jepa.to(DEV).eval()
    for p in jepa.parameters():
        p.requires_grad_(False)
    return jepa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--pairs-per-ep", type=int, default=150)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    jepa = load_lewm()
    norm = np.load(ACTION_NORM)
    act_mean = torch.from_numpy(norm["mean"]).float().to(DEV)
    act_std = torch.from_numpy(norm["std"]).float().to(DEV)

    with h5py.File(H5_PATH, "r") as h:
        ep_offset = h["ep_offset"][:]
        ep_len = h["ep_len"][:]
        n_eps = len(ep_len)
        eps = list(range(min(args.episodes, n_eps)))
        px_all = h["pixels"][:]
        act_all = h["action"][:]

    H = 3  # history_size
    rng = np.random.default_rng(args.seed)

    # Collect training data
    Zt_real, Zg_real, Z_roll, Ldist = [], [], [], []
    print("[data] Sample (t,g) pairs + rollout ...")
    for e in eps:
        c = np.load(os.path.join(CACHE_DIR, f"ep{e}.npz"))
        z_cache = torch.from_numpy(c["z"]).float().to(DEV)
        pref = c["pref"]
        start = int(ep_offset[e]); length = int(ep_len[e])
        T = length
        n_pairs = min(args.pairs_per_ep, (T - H) * (T - H - 1) // 2)
        cnt = 0
        while cnt < n_pairs:
            t = int(rng.integers(H, T - 2))
            g = int(min(T - 1, t + rng.integers(4, args.horizon + 1)))
            if g <= t:
                continue
            true_dist = pref[g] - pref[t]
            z_t_real = z_cache[t]
            z_g_real = z_cache[g]

            # rollout: last 3 frames + action sequence action[t-H : g]
            px_hist = px_all[start + t - H: start + t]            # (H,224,224,3) uint8
            act_seq = act_all[start + t - H: start + g]           # (H+(g-t), 16)

            px_t = torch.from_numpy(px_hist).float().to(DEV) / 255.0
            px_t = px_t.permute(0, 3, 1, 2)                        # (H,3,H,W)
            px_t = transform_wm(px_t)                              # Normalization
            obs_wm = px_t.unsqueeze(0).unsqueeze(0)                # (1,1,H,3,H,W)

            act_t = (torch.from_numpy(act_seq).float().to(DEV) - act_mean) / act_std
            act_t = act_t.unsqueeze(0).unsqueeze(0)                # (1,1,T,16)

            with torch.no_grad():
                out = jepa.rollout({"pixels": obs_wm}, act_t, history_size=H)
            z_roll = out["predicted_emb"][0, 0, -1]                # (192,)

            Zt_real.append(z_t_real.cpu().numpy())
            Zg_real.append(z_g_real.cpu().numpy())
            Z_roll.append(z_roll.cpu().numpy())
            Ldist.append(true_dist)
            cnt += 1
        if (e + 1) % 20 == 0:
            print(f"   episode {e+1}/{len(eps)}")

    Zt_real = torch.from_numpy(np.stack(Zt_real)).float().to(DEV)
    Zg_real = torch.from_numpy(np.stack(Zg_real)).float().to(DEV)
    Z_roll = torch.from_numpy(np.stack(Z_roll)).float().to(DEV)
    L = np.array(Ldist).reshape(-1, 1)

    dist_mean, dist_std = L.mean(), L.std() + 1e-6
    Lt = torch.from_numpy(((L - dist_mean) / dist_std)).float().to(DEV).squeeze(-1)

    n = len(Zt_real)
    perm = np.random.permutation(n)
    tr = perm[: int(n * 0.85)]; te = perm[int(n * 0.85):]
    print(f"[train] {len(tr)} train / {len(te)} test")

    vh = GoalValueHead().to(DEV)
    opt = torch.optim.AdamW(vh.parameters(), lr=args.lr, weight_decay=1e-4)

    # Weights: real-frame loss weight 0.5, rollout loss weight 0.5 (adjustable)
    w_real, w_roll = 0.5, 0.5

    for ep in range(args.epochs):
        vh.train()
        for i in range(0, len(tr), 4096):
            idx = tr[i:i+4096]
            # Real-frame branch
            pred_real = vh(Zt_real[idx], Zg_real[idx])
            loss_real = nn.functional.mse_loss(pred_real, Lt[idx])
            # Rollout branch
            pred_roll = vh(Z_roll[idx], Zg_real[idx])
            loss_roll = nn.functional.mse_loss(pred_roll, Lt[idx])
            loss = w_real * loss_real + w_roll * loss_roll
            opt.zero_grad(); loss.backward(); opt.step()

        if (ep + 1) % 10 == 0:
            vh.eval()
            with torch.no_grad():
                r = vh(Zt_real[te], Zg_real[te]).cpu().numpy() * dist_std + dist_mean
                rr = vh(Z_roll[te], Zg_real[te]).cpu().numpy() * dist_std + dist_mean
                lte = L[te].reshape(-1)
                c_real = np.corrcoef(r, lte)[0, 1]
                c_roll = np.corrcoef(rr, lte)[0, 1]
            print(f"   epoch {ep+1:3d} | real corr={c_real:+.3f} | rollout corr={c_roll:+.3f}")

    # Save
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "value_head_rollout_weights.pt")
    torch.save({"head": vh.state_dict(), "dist_mean": dist_mean, "dist_std": dist_std}, save_path)
    print(f"[save] -> {save_path}")

    vh.eval()
    with torch.no_grad():
        r = vh(Zt_real[te], Zg_real[te]).cpu().numpy() * dist_std + dist_mean
        rr = vh(Z_roll[te], Zg_real[te]).cpu().numpy() * dist_std + dist_mean
        lte = L[te].reshape(-1)
        c_real = np.corrcoef(r, lte)[0, 1]
        c_roll = np.corrcoef(rr, lte)[0, 1]
    print(f"\n[FINAL] real corr={c_real:+.3f} | rollout corr={c_roll:+.3f}")


if __name__ == "__main__":
    main()
