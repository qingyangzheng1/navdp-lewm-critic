"""Merge closed-loop evaluation results from parallel shards, output global summary.
Usage: merge_closedloop.py --glob "wb_results/tag_mode_shard*.json" --out merged.json --title TAG/MODE
"""
import argparse
import glob
import json
import os
import numpy as np
import pandas as pd


def summarize(records, material="replica", mode="?", title=""):
    def sr(key, ths):
        if not records:
            return 0.0
        return float(np.mean([1.0 if r.get(key, r['dist_end']) <= ths else 0.0 for r in records]))

    return dict(
        title=title, material=material, mode=mode, n_episodes=len(records),
        SR05=sr('dist_end', 0.5), SR10=sr('dist_end', 1.0),
        SR15=sr('dist_end', 1.5), SR20=sr('dist_end', 2.0),
        mean_DTG=float(np.mean([r['dist_end'] for r in records])) if records else float('nan'),
        mean_minDTG=float(np.mean([r.get('min_dist', r['dist_end']) for r in records])) if records else float('nan'),
        SR15_min=sr('min_dist', 1.5), SR20_min=sr('min_dist', 2.0),
        mean_start_dist=float(np.mean([r['dist_start'] for r in records])) if records else float('nan'),
        mean_SPL=float(np.mean([r['spl'] for r in records])) if records else float('nan'),
        mean_pathlen=float(np.mean([r['traj_len'] for r in records])) if records else float('nan'),
        n_stuck=int(np.sum([r.get('stucked', 0) for r in records])),
        n_arrived=int(np.sum([r.get('arrived', 0) for r in records])),
        n_stopped=int(np.sum([r.get('stopped', 0) for r in records])),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    files = sorted(glob.glob(args.glob))
    if not files:
        raise SystemExit(f"No matching files: {args.glob}")

    records, mode, material = [], "?", "replica"
    for p in files:
        with open(p) as f:
            d = json.load(f)
        rs = d.get("records", [])
        records.extend(rs)
        s = d.get("summary", {})
        if s.get("mode"):
            mode = s["mode"]
        if s.get("material"):
            material = s["material"]
        print(f"  + {os.path.basename(p):40s} {len(rs):3d} entries")

    records.sort(key=lambda r: (r['scene'], r['traj']))
    summary = summarize(records, material, mode, args.title)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)

    csv_path = args.out.replace('.json', '.csv')
    df = pd.DataFrame(records)
    cols = ["scene", "traj", "dist_start", "dist_end", "min_dist", "success", "spl",
            "traj_len", "steps", "stopped", "stucked", "arrived"]
    df = df[[c for c in cols if c in df.columns]]
    df.to_csv(csv_path, index=False)

    print("\n==== Merge Summary (%s) ====" % args.title)
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
