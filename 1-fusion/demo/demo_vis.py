#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot the two planning trajectories from pure and value_head as a comparison diagram.

Place it in the demo/ directory and run directly (defaults to connecting to the local service on port 8888, using the demo data in the same directory):

    python demo_vis.py
    python demo_vis.py --port 8904 --out vis

Outputs (default written to this directory's vis/):
    birdseye.png   Top-down route map (comparison of two trajectories)
    pair.png       Start frame + target map + route map
    traj.mp4       Trajectory point-by-point growth animation
    traj.json      Raw coordinates and scores

Coordinate convention: trajectory[i] = (forward, right, θ), meters / radians, body frame, same format as NavDP candidates.

Two notes:
  * demo has only one RGB frame + one depth frame, so what is drawn is the **planned route**, not actual footage along the way;
  * The critic_score returned by /step is the **maximum value of the NavDP critic in the candidate pool**, not the score of the selected trajectory,
    so pure and value_head often report the same number; the legend uses the end-point coordinates for distinction.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = (("pure", "#1f77b4"), ("value_head", "#d62728"))
NOTE = ("critic_score from /step = max over the candidate pool (NavDP critic), "
        "not the score of the chosen trajectory")


def request_traj(url, demo, mode):
    requests.post(url + "/reset",
                  files={"goal_img": open(os.path.join(demo, "goal_last_rgb.jpg"), "rb")},
                  timeout=180)
    r = requests.post(url + "/step?mode=%s&seed=0" % mode,
                      files={"rgb": open(os.path.join(demo, "frame_000_rgb.jpg"), "rb"),
                             "depth": open(os.path.join(demo, "frame_000_depth.png"), "rb")},
                      timeout=300)
    r.raise_for_status()
    j = r.json()
    return np.asarray(j["trajectory"], dtype=float), float(j.get("critic_score", 0.0))


def draw(ax, data, title, xlim=None, ylim=None, legend=True):
    """data: {name: (traj, score, color)}; x-axis = right, y-axis = forward."""
    for name, (tr, score, color) in data.items():
        right, fwd = tr[:, 1], tr[:, 0]
        th = tr[:, 2] if tr.shape[1] > 2 else None
        ax.plot(right, fwd, "-o", color=color, ms=3.2, lw=2.0, zorder=3,
                label="%s   end (%.2f, %.2f) m" % (name, right[-1], fwd[-1]))
        ax.plot(right[0], fwd[0], "o", color=color, ms=8, mfc="white", mew=2, zorder=4)
        if th is not None:                      # End orientation (0 = straight ahead, clockwise)
            L = 0.14
            ax.annotate("", xy=(right[-1] + L * np.sin(th[-1]), fwd[-1] + L * np.cos(th[-1])),
                        xytext=(right[-1], fwd[-1]),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=2), zorder=4)
    ax.scatter([0], [0], marker="*", s=260, color="k", zorder=6, label="start (0, 0)")
    ax.set_xlabel("right (m)")
    ax.set_ylabel("forward (m)")
    ax.set_aspect("equal", adjustable="box")
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(alpha=0.3, ls="--")
    if legend:
        ax.legend(loc="best", fontsize=8.5, framealpha=0.9)
    ax.set_title(title, fontsize=11)


def fig_rgb(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8888)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--demo", default=None, help="demo data directory, default is the directory containing this script")
    ap.add_argument("--out", default=None, help="Output directory, default is the vis/ subdirectory under the directory containing this script")
    args = ap.parse_args()

    demo = os.path.abspath(args.demo) if args.demo else HERE
    out = os.path.abspath(args.out) if args.out else os.path.join(HERE, "vis")

    need = ["goal_last_rgb.jpg", "frame_000_rgb.jpg", "frame_000_depth.png"]
    missing = [f for f in need if not os.path.exists(os.path.join(demo, f))]
    if missing:
        print("[ERROR] Incomplete demo data: %s" % demo)
        print("        Missing: %s" % ", ".join(missing))
        print("        Specify the data directory with --demo, e.g. python demo_vis.py --demo /path/to/demo")
        sys.exit(1)

    url = "http://%s:%d" % (args.host, args.port)
    try:
        requests.get(url + "/", timeout=5)
    except Exception:
        print("[ERROR] Unable to connect to %s. Start the service first, or directly run run.sh in the same directory (which will start the service automatically)" % url)
        sys.exit(1)

    os.makedirs(out, exist_ok=True)
    print("demo: %s\nService: %s\nOutput: %s\n" % (demo, url, out))

    data, raw = {}, {}
    for mode, color in MODES:
        tr, sc = request_traj(url, demo, mode)
        data[mode] = (tr, sc, color)
        raw[mode] = {"trajectory": tr.tolist(), "critic_score": sc,
                     "end_forward_right": [float(tr[-1, 0]), float(tr[-1, 1])],
                     "note": "critic_score is max over candidate pool"}
        print("  %-11s Points=%d  Endpoint=(%.3f, %.3f) m  Final Heading=%.1f°  critic_score=%.6f"
              % (mode, len(tr), tr[-1, 0], tr[-1, 1], np.degrees(tr[-1, 2]), sc))

    allr = np.concatenate([v[0][:, 1] for v in data.values()])
    allf = np.concatenate([v[0][:, 0] for v in data.values()])
    pad = 0.2
    xlim = (min(allr.min(), 0) - pad, allr.max() + pad)
    ylim = (min(allf.min(), 0) - pad, allf.max() + pad)

    fig, ax = plt.subplots(figsize=(5.4, 5.4), dpi=150)
    draw(ax, data, "Selected 24-step trajectory", xlim, ylim)
    fig.text(0.02, 0.015, NOTE, fontsize=6.2, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    p1 = os.path.join(out, "birdseye.png")
    fig.savefig(p1); plt.close(fig)

    rgb = cv2.cvtColor(cv2.imread(os.path.join(demo, "frame_000_rgb.jpg")), cv2.COLOR_BGR2RGB)
    goal = cv2.cvtColor(cv2.imread(os.path.join(demo, "goal_last_rgb.jpg")), cv2.COLOR_BGR2RGB)
    fig = plt.figure(figsize=(11.5, 4.3), dpi=150)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.4, 1.4, 1.15])
    a0 = fig.add_subplot(gs[0, 0]); a0.imshow(rgb); a0.set_title("frame_000  (start)", fontsize=10); a0.axis("off")
    a1 = fig.add_subplot(gs[0, 1]); a1.imshow(goal); a1.set_title("goal_last  (target)", fontsize=10); a1.axis("off")
    a2 = fig.add_subplot(gs[0, 2]); draw(a2, data, "planned route (top view)", xlim, ylim)
    fig.text(0.02, 0.015, NOTE, fontsize=6.2, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    p2 = os.path.join(out, "pair.png")
    fig.savefig(p2); plt.close(fig)

    T = max(len(v[0]) for v in data.values())
    frames = []
    for i in range(2, T + 1):
        fig, ax = plt.subplots(figsize=(4.8, 4.8), dpi=110)
        draw(ax, {k: (v[0][:i], v[1], v[2]) for k, v in data.items()},
             "route   step %d / %d" % (i - 1, T - 1), xlim, ylim)
        fig.tight_layout()
        frames.append(fig_rgb(fig)); plt.close(fig)
    p3 = os.path.join(out, "traj.mp4")
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(p3, cv2.VideoWriter_fourcc(*"mp4v"), 6, (w, h))
    for f in frames:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()

    with open(os.path.join(out, "traj.json"), "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=1)

    print("\nOutputs:\n  %s\n  %s\n  %s (%d frames, top-down trajectory animation, not real footage)\n  %s"
          % (p1, p2, p3, len(frames), os.path.join(out, "traj.json")))


if __name__ == "__main__":
    main()
