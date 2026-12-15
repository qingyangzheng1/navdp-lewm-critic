"""Pairwise analysis: pairwise comparison of the two A/B trajectory selectors under the same (scene, traj, seed).

Value: The seed mechanism ensures that within the same pair, both face **the same set of 64 candidates**, with differences arising solely from "which one to select",
thus allowing paired tests (McNemar / sign test / paired bootstrap), whose statistical power is significantly stronger than independent comparisons.

Usage:
  compare_paired.py --a wb_results/example_pure_merged.json \
                    --b wb_results/example_value_head_merged.json \
                    --label-a pure --label-b value_head \
                    --out wb_results/paired_comparison.md
"""
import argparse
import json
import math
import numpy as np
import pandas as pd


def load(p):
    with open(p) as f:
        d = json.load(f)
    return d.get("records", []), d.get("summary", {})


def mcnemar_exact(b, c):
    """Two-sided exact McNemar: whether directional differences are significant for inconsistent pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n) * 2.0
    return float(min(1.0, p))


def boot_ci(x, n=20000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (float('nan'), float('nan'))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bucket(d):
    if d < 4:
        return "Short (<4m)"
    if d < 7:
        return "Medium (4-7m)"
    return "Long (>7m)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--thresh", type=float, default=1.5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ra, sa = load(args.a)
    rb, sb = load(args.b)
    ka = lambda r: (r["scene"], r["traj"], int(r.get("seed", 0)))
    A = {ka(r): r for r in ra}
    B = {ka(r): r for r in rb}
    keys = sorted(set(A) & set(B))
    only_a = set(A) - set(B)
    only_b = set(B) - set(A)

    L = []
    L.append(f"# Pairwise comparison: {args.label_a} vs {args.label_b}\n")
    L.append(f"- File A ({args.label_a}): `{args.a}`, {len(ra)} entries")
    L.append(f"- File B ({args.label_b}): `{args.b}`, {len(rb)} entries")
    L.append(f"- **Pairs available: {len(keys)} pairs** (unique to A: {len(only_a)}, unique to B: {len(only_b)})")
    L.append(f"- Success threshold: distance < {args.thresh} m\n")

    if not keys:
        L.append("⚠️ No records available for pairing.")
        txt = "\n".join(L)
        print(txt)
        if args.out:
            open(args.out, "w").write(txt)
        return

    rows = []
    for k in keys:
        a, b = A[k], B[k]
        rows.append(dict(
            scene=k[0], traj=k[1], seed=k[2], d0=a["dist_start"],
            a_succ=float(a["dist_end"] < args.thresh), b_succ=float(b["dist_end"] < args.thresh),
            a_d=a["dist_end"], b_d=b["dist_end"],
            a_spl=a["spl"], b_spl=b["spl"],
            a_min=a["min_dist"], b_min=b["min_dist"],
            a_steps=a["steps"], b_steps=b["steps"],
            a_term=a["term"], b_term=b["term"],
        ))
    df = pd.DataFrame(rows)
    df["bucket"] = df.d0.map(bucket)

    # ---------- Overall ----------
    L.append("## 1. Overall (paired)\n")
    both = int(((df.a_succ == 1) & (df.b_succ == 1)).sum())
    neither = int(((df.a_succ == 0) & (df.b_succ == 0)).sum())
    a_only = int(((df.a_succ == 1) & (df.b_succ == 0)).sum())   # A Win
    b_only = int(((df.a_succ == 0) & (df.b_succ == 1)).sum())   # B Win
    p_sr = mcnemar_exact(a_only, b_only)
    L.append("| Metric | %s | %s | Pair Difference | 95%% CI | Significance |" % (args.label_a, args.label_b))
    L.append("|---|---|---|---|---|---|")

    def line(name, av, bv, fmt="{:.4f}", pct=True):
        d = np.asarray(bv) - np.asarray(av)
        lo, hi = boot_ci(d)
        sig = "**Significant**" if (lo > 0 or hi < 0) else "Not Significant"
        if pct:
            return (f"| {name} | {np.mean(av)*100:.1f}% | {np.mean(bv)*100:.1f}% | "
                    f"{np.mean(d)*100:+.1f} pp | [{lo*100:+.1f}, {hi*100:+.1f}] | {sig} |")
        return (f"| {name} | {np.mean(av):.3f} | {np.mean(bv):.3f} | "
                f"{np.mean(d):+.3f} | [{lo:+.3f}, {hi:+.3f}] | {sig} |")

    L.append(line(f"SR@{args.thresh:g}", df.a_succ, df.b_succ))
    L.append(line("SPL", df.a_spl, df.b_spl, pct=False))
    L.append(line("Final Distance to DTG (m)", df.a_d, df.b_d, pct=False))
    L.append(line("Closest Distance Throughout (m)", df.a_min, df.b_min, pct=False))
    L.append(line("Steps", df.a_steps, df.b_steps, pct=False))
    L.append("")
    L.append(f"**Success/Failure Four-Cell**: both successful {both} | both failed {neither} | "
             f"{args.label_a} only successful **{a_only}** | {args.label_b} only successful **{b_only}**")
    L.append(f"\n**McNemar Exact Test (SR)**: inconsistent pairs {a_only + b_only}, **p = {p_sr:.3f}**"
             f" → {'significant difference' if p_sr < 0.05 else 'no significant difference'} (α=0.05)\n")

    win = int((df.b_d < df.a_d - 1e-6).sum())
    lose = int((df.b_d > df.a_d + 1e-6).sum())
    L.append(f"**Distance Sign Test**: {args.label_b} closer {win} pairs | farther {lose} pairs | tied "
             f"{len(df) - win - lose} pairs → p = {mcnemar_exact(win, lose):.3f}\n")

    # ---------- Categorization ----------
    L.append("## 2. Categorization by Starting Distance\n")
    L.append("| Category | Count | %s SR | %s SR | Pair Difference | A Only Wins | B Only Wins | p |" %
             (args.label_a, args.label_b))
    L.append("|---|---|---|---|---|---|---|---|")
    for bk in ["Short (<4m)", "Medium (4-7m)", "Long (>7m)"]:
        sub = df[df.bucket == bk]
        if len(sub) == 0:
            continue
        ao = int(((sub.a_succ == 1) & (sub.b_succ == 0)).sum())
        bo = int(((sub.a_succ == 0) & (sub.b_succ == 1)).sum())
        L.append(f"| {bk} | {len(sub)} | {sub.a_succ.mean()*100:.1f}% | {sub.b_succ.mean()*100:.1f}% | "
                 f"{(sub.b_succ.mean()-sub.a_succ.mean())*100:+.1f} pp | {ao} | {bo} | "
                 f"{mcnemar_exact(ao, bo):.3f} |")
    L.append("")

    # ---------- Scenarios ----------
    L.append("## 3. By Scenario\n")
    L.append("| Scenario | Count | %s SR | %s SR | Difference | A Only Wins | B Only Wins |" % (args.label_a, args.label_b))
    L.append("|---|---|---|---|---|---|---|")
    for sc, g in df.groupby("scene"):
        ao = int(((g.a_succ == 1) & (g.b_succ == 0)).sum())
        bo = int(((g.a_succ == 0) & (g.b_succ == 1)).sum())
        L.append(f"| {sc} | {len(g)} | {g.a_succ.mean()*100:.1f}% | {g.b_succ.mean()*100:.1f}% | "
                 f"{(g.b_succ.mean()-g.a_succ.mean())*100:+.1f} pp | {ao} | {bo} |")
    L.append("")

    # ---------- Seed Consistency ----------
    if df.seed.nunique() > 1:
        L.append("## 4. Cross-seed Consistency (stability of per-trajectory conclusions across seeds)")
        piv = df.pivot_table(index=["scene", "traj"], columns="seed",
                             values="b_d", aggfunc="mean") - \
              df.pivot_table(index=["scene", "traj"], columns="seed", values="a_d", aggfunc="mean")
        agree = int((np.sign(piv.iloc[:, 0]) == np.sign(piv.iloc[:, -1])).sum())
        L.append(f"- Cases where \"which one is closer\" is consistent across seeds for the same trajectory: **{agree} / {len(piv)}**"
                 f" (consistency rate {agree/len(piv)*100:.0f}%)")
        L.append("")

    txt = "\n".join(L)
    print(txt)
    if args.out:
        with open(args.out, "w") as f:
            f.write(txt)
        print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
