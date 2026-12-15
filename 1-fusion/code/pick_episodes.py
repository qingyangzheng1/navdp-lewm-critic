"""Hierarchical sampling of closed-loop evaluation set (material generic): For each scene, take ≤k trajectories per "start-end distance" percentile, covering near/mid/far.
Output comma-separated string (can be fed directly to --episodes), and write to <out>.

Usage:
  python pick_episodes.py --material matterport --per-scene 10 --out eps_matterport.txt
  python pick_episodes.py --material replica     --per-scene 10 --out eps_replica.txt
"""
import argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--material", default="replica", choices=["replica", "hssd", "matterport"])
ap.add_argument("--csv", default=None)
ap.add_argument("--per-scene", type=int, default=10)
ap.add_argument("--lo", type=float, default=0.05)
ap.add_argument("--hi", type=float, default=0.95)
ap.add_argument("--out", default=None)
args = ap.parse_args()

csv = args.csv or f"traj_stats_{args.material}.csv"
out = args.out or f"eps_{args.material}.txt"

df = pd.read_csv(csv)
picked = []
print(f"{'scene':22s} {'n':>4s} {'take':>5s}  Distance range")
for sc, g in df.groupby("scene"):
    g = g.sort_values("dist").reset_index(drop=True)
    k = min(args.per_scene, len(g))
    qs = np.linspace(args.lo, args.hi, k)
    idxs = sorted({int(round(q * (len(g) - 1))) for q in qs})
    i = 0
    while len(idxs) < k and i < len(g):
        if i not in idxs:
            idxs.append(i)
        i += 1
    idxs = sorted(idxs)[:k]
    sub = g.iloc[idxs]
    picked.extend(f"{sc}/{r.traj}" for _, r in sub.iterrows())
    print(f"{sc:22s} {len(g):4d} {k:5d}  {sub.dist.min():.2f} ~ {sub.dist.max():.2f} m")

line = ",".join(picked)
with open(out, "w") as f:
    f.write(line + "\n")
print(f"\nTotal {len(picked)} trajectories -> {out}")

sel = df[df.apply(lambda r: f"{r.scene}/{r.traj}" in set(picked), axis=1)]
print("\nDistance bin statistics (thresholds at 4m / 7m):")
b = pd.cut(sel.dist, [0, 4, 7, 100], labels=["Short <4m", "Mid 4-7m", "Long >7m"])
print(b.value_counts().to_string())
print("Distance min/median/max = %.2f / %.2f / %.2f m" % (sel.dist.min(), sel.dist.median(), sel.dist.max()))
print("\n--episodes string:\n" + line)
