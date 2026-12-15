"""ESDF (geometric traversability) query tool — shared by the server and offline tools.

Design highlights:
  1. Relies solely on numpy (the server runs in a minimal environment; does not introduce scipy / habitat).
  2. Grid mapping (calibrated via empirical testing, hit rate 95.3%):
        row = (z - z_min) / res
        col = (x - x_min) / res
     Out-of-bounds points return 0 (treated as impassable, receiving maximum penalty).
  3. Robot trajectory -> world coordinates:
        world_xy = agent_xy + local_x * fwd_xy + y_sign * local_y * right_xy
     y_sign defaults to -1 (NavDP trajectories use a "forward, left" right-handed coordinate system; habitat's right corresponds to +X local axis).
     Correctness is online verified by `self_check()` (the critic should be highly positively correlated with geometric safety).

Penalty definition (aligned with NavDP's official Eq.4 second term, paper V(τ) = γΣ(d^{m+1}−d^m) + λ(1/M)Σ I(d^m < 0.5)):
    penalty = mean_over_waypoints( d < tau )        # Hard threshold (default)
    penalty = mean_over_waypoints( clip(1 − d/tau) ) # Soft version (optional)
"""
import os
import numpy as np


def _zscore(x):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    mu, sd = x.mean(), x.std()
    if sd < 1e-9:
        return np.zeros_like(x)
    return (x - mu) / sd


class ESDFMap:
    """2D ESDF grid for a single scene."""

    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.path = path
        self.esdf = d["esdf_cm"].astype(np.float32) / 100.0   # (H, W) meters
        self.origin = np.asarray(d["origin"], dtype=np.float64)   # (x_min, z_min)
        self.res = float(d["res"])
        self.H, self.W = self.esdf.shape
        self.ground_y = float(d["ground_y"]) if "ground_y" in d else 0.0
        self.cover = float(d["cover"]) if "cover" in d else float("nan")

    def __repr__(self):
        return "<ESDFMap %s shape=%s res=%.2f origin=(%.2f,%.2f)>" % (
            os.path.basename(self.path), (self.H, self.W), self.res,
            self.origin[0], self.origin[1])

    def contains(self, x, z):
        return (self.origin[0] <= x <= self.origin[0] + self.W * self.res) and \
               (self.origin[1] <= z <= self.origin[1] + self.H * self.res)

    def query(self, x, z, outside=0.0):
        """Query the distance to the nearest obstacle at world (x, z) in meters. Supports scalars or arrays. Returns outside on out-of-bounds."""
        x = np.asarray(x, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        col = (x - self.origin[0]) / self.res
        row = (z - self.origin[1]) / self.res
        ic = np.clip(np.floor(col).astype(np.int64), 0, self.W - 1)
        ir = np.clip(np.floor(row).astype(np.int64), 0, self.H - 1)
        d = self.esdf[ir, ic]
        if np.isscalar(x) or x.ndim == 0:
            return float(d)
        oob = (col < 0) | (col >= self.W) | (row < 0) | (row >= self.H)
        if oob.any():
            d = np.where(oob, outside, d)
        return d.astype(np.float32)

    def query_xy(self, pts_xy, outside=0.0):
        """pts_xy: (..., 2) -> (...) distances."""
        p = np.asarray(pts_xy, dtype=np.float64)
        return self.query(p[..., 0], p[..., 1], outside=outside)


# ---------------------------------------------------------------- Coordinate Transformation
def local_traj_to_world(traj_local, agent_xy, fwd_xy, right_xy, y_sign=-1.0):
    """Local-body coordinate system trajectory -> habitat world (x, z) plane.

    traj_local : (N, T, 3) or (T, 3), with dimensions 0/1 being "front / left"
    agent_xy   : (2,) world coordinates (x, z)
    fwd_xy     : (2,) unit forward component of the agent in world (x, z) plane
    right_xy   : (2,) agent rightward component, same as above
    y_sign     : coefficient of local y (leftward) on right, default -1
    Returns (N, T, 2) world coordinates
    """
    t = np.asarray(traj_local, dtype=np.float64)
    single = (t.ndim == 2)
    if single:
        t = t[None, ...]
    lx = t[..., 0][..., None]
    ly = t[..., 1][..., None]
    a = np.asarray(agent_xy, dtype=np.float64).reshape(2)
    f = np.asarray(fwd_xy, dtype=np.float64).reshape(2)
    r = np.asarray(right_xy, dtype=np.float64).reshape(2)
    world = a.reshape(1, 1, 2) + lx * f.reshape(1, 1, 2) + y_sign * ly * r.reshape(1, 1, 2)
    return world[0] if single else world


def densify_polyline(pts, max_gap=0.1):
    """Densify a polyline by interpolation so adjacent-point spacing <= max_gap (m); returns (K, 2). For a single polyline."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    out = [pts[0]]
    for i, L in enumerate(seg):
        k = max(1, int(np.ceil(L / max_gap)))
        for j in range(1, k + 1):
            out.append(pts[i] + (pts[i + 1] - pts[i]) * (j / k))
    return np.asarray(out, dtype=np.float64)


def resample_batch(world, max_gap=0.15):
    """(N, T, 2) polyline -> (N, K, 2), uniformly resampled by arc length; K is determined by the longest trajectory.

    Must be batched and of equal length; otherwise, table lookup cannot be vectorized at once (candidate trajectories have different lengths).
    """
    w = np.asarray(world, dtype=np.float64)
    if w.ndim != 3:
        w = w.reshape(1, -1, 2)
    N, T, _ = w.shape
    if T < 2:
        return w
    seg = np.linalg.norm(np.diff(w, axis=1), axis=2)              # (N, T-1)
    s = np.concatenate([np.zeros((N, 1)), np.cumsum(seg, axis=1)], axis=1)   # (N, T)
    total = s[:, -1]
    K = int(max(2, np.ceil(float(total.max()) / max(max_gap, 1e-3)) + 1))
    tgt = np.linspace(0.0, 1.0, K)[None, :] * np.maximum(total, 1e-9)[:, None]  # (N, K)
    out = np.empty((N, K, 2), dtype=np.float64)
    for i in range(N):
        if total[i] < 1e-9:
            out[i, :, :] = w[i, 0:1, :]
            continue
        out[i, :, 0] = np.interp(tgt[i], s[i], w[i, :, 0])
        out[i, :, 1] = np.interp(tgt[i], s[i], w[i, :, 1])
    return out


def traj_penalty(esdf_map, traj_local, agent_xy, fwd_xy, right_xy,
                 y_sign=-1.0, tau=0.5, soft=False, densify=0,
                 outside=0.0, n_pts=0):
    """Compute the "obstacle-proximity degree" for each candidate trajectory.

    tau      : obstacle-proximity threshold (m). Official Eq.4 uses 0.5; can be reduced for small scenes.
    soft     : False -> mean(d < tau) (official hard threshold); True -> mean(clip(1 - d/tau, 0, 1))
    densify  : When >0, densify the trajectory at this interval (m); default 0 = no densification
    outside  : Distance threshold for boundary-crossing points (0 = consider impassable)
    n_pts    : When >0, use only the first n waypoints of the trajectory. **Important**: The total length of candidate trajectories can reach 6–8 m,
               far exceeding small scene dimensions; while MPC actually tracks only the first ~2 m per step (approximately the first 8 waypoints).
               Using the full length would generate a large number of "out-of-field false penalties"; therefore, by default only the first 8 points are used.
    Returns (penalty (N,), d_min (N,), d_mean (N,))
    """
    world = local_traj_to_world(traj_local, agent_xy, fwd_xy, right_xy, y_sign=y_sign)
    if n_pts and n_pts > 1:
        world = world[:, :int(n_pts), :]
    if densify and densify > 0:
        dense = resample_batch(world, max_gap=densify)
    else:
        dense = world
    d = np.asarray(esdf_map.query(dense[..., 0], dense[..., 1], outside=outside),
                   dtype=np.float32)

    if soft:
        pen = np.clip(1.0 - d / max(tau, 1e-6), 0.0, 1.0).mean(axis=1).astype(np.float64)
    else:
        pen = (d < tau).mean(axis=1).astype(np.float64)
    return pen, d.min(axis=1), d.mean(axis=1)


def fuse_cost(vh_cost, penalty, mu=1.0, use_vh=True, use_pen=True):
    """Fuses the value-head penalty with the geometric safety penalty (linearly weighted after z-score; lower is better)."""
    parts = []
    if use_vh and vh_cost is not None:
        parts.append(_zscore(vh_cost))
    if use_pen and penalty is not None:
        parts.append(mu * _zscore(penalty))
    if not parts:
        raise ValueError("fuse_cost: At least one penalty is required")
    out = parts[0]
    for p in parts[1:]:
        out = out + p
    return out


def find_esdf(cache_root, material, scene):
    """Locate the ESDF file for the positioning scene; return path or None."""
    if not scene:
        return None
    p = os.path.join(cache_root, material, scene + ".npz")
    return p if os.path.exists(p) else None


# ---------------------------------------------------------------- Stall Recovery: Visited Memory
def revisit_cost(traj_local, agent_xy, fwd_xy, right_xy, visited,
                 r=0.35, y_sign=1.0, n_pts=8, skip=4, min_pts=6, start_skip=None):
    """"Turning-back degree" of candidate trajectories: what proportion of waypoints fall back into the most recently traversed area (0–1; lower is better).

    Motivation: Full set experiments show that "blind perturbation" yields negative gains (pure random −3.1 pp), because the perturbation has no direction.
          The essence of a dead loop is "repeatedly traversing the same area"—give memory a direction: do not take detours.

    visited   : historical world coordinate sequence [(x, z), ...] (including the current step; external code should deduplicate to avoid local accumulation)
    skip      : exclude the most recent skip steps — nearby positions will naturally "move closer"; this does not count as turning back
    min_pts   : do not enable when memory contains fewer than this number of steps (return None; caller automatically falls back)
    start_skip: ★only count the portion **after the first start_skip waypoints** (half by default).
                Reason: Waypoints near the starting point are inevitably close to the agent's current position; including them would drown out the signal
    (Empirical test: when stuck, all 64 candidate costs are 0.250, std=0 → signal fails).
    r         : "Visited" determination radius (m)

    Returns an (N,) float32 array, or None.
    """
    past = visited[:-skip] if skip > 0 else list(visited)
    if past is None or len(past) < min_pts:
        return None
    world = local_traj_to_world(traj_local, agent_xy, fwd_xy, right_xy, y_sign=y_sign)
    if n_pts and n_pts > 1:
        world = world[:, :int(n_pts), :]
    if start_skip is None:
        start_skip = max(0, world.shape[1] // 2)
    if start_skip > 0:
        world = world[:, int(start_skip):, :]
    if world.shape[1] == 0:
        return None
    vis = np.asarray(past, dtype=np.float64).reshape(-1, 2)
    d = np.linalg.norm(world[:, :, None, :] - vis[None, None, :, :], axis=-1)   # (N,T,M)
    near = (d < r).any(axis=2)                                                  # (N,T)
    return near.mean(axis=1).astype(np.float32)


def novelty_min_dist(traj_local, agent_xy, fwd_xy, right_xy, visited,
                     y_sign=1.0, n_pts=8, skip=4, min_pts=6, start_skip=None):
    """    Novelty of candidate trajectories: the minimum distance to the "most recently traversed area" from the latter half of the trajectory (m; larger = more novel).

    Opposite polarity to revisit_cost: revisit penalizes the "proportion of positions falling back into old areas" (smaller is better),
    novelty rewards being "farthest from old areas" (larger = more novel). Motivation (failure analysis):
    58% of MP3D failures are "stuck against a wall with no movement," and the revisit rate in the failure group is significantly higher than that in the success group ⇒
    When stuck, one should move "in a direction not previously visited" (with information perturbation), rather than random perturbation / synthetic arcs.

    visited : Historical world coordinate sequence [(x, z), ...] (this function is insensitive to duplicate points and does not require deduplication)
    skip    : Exclude the most recent skip step (positions near the current location are inevitably close and do not count as "not novel")
    min_pts : Not enabled if memory is less than this number of steps (returns None; caller automatically falls back)
    start_skip: Only count the portion **after the first start_skip waypoints** (default: half) —
                Waypoints near the starting point are inevitably close to the current position; including them will drown out the signal.
    Returns a (N,) float32 array (the "most conservative novelty" for each candidate = min distance from the waypoints in the second half to history), or None.
    """
    past = visited[:-skip] if skip > 0 else list(visited)
    if past is None or len(past) < min_pts:
        return None
    world = local_traj_to_world(traj_local, agent_xy, fwd_xy, right_xy, y_sign=y_sign)
    if n_pts and n_pts > 1:
        world = world[:, :int(n_pts), :]
    if start_skip is None:
        start_skip = max(0, world.shape[1] // 2)
    if start_skip > 0:
        world = world[:, int(start_skip):, :]
    if world.shape[1] == 0:
        return None
    vis = np.asarray(past, dtype=np.float64).reshape(-1, 2)
    d = np.linalg.norm(world[:, :, None, :] - vis[None, None, :, :], axis=-1)   # (N,T,M)
    d_min = d.min(axis=2)                       # (N,T) Closest distance of each waypoint to history
    return d_min.min(axis=1).astype(np.float32)  # (N,) Most conservative novelty for each candidate


# ---------------------------------------------------------------- Stuck Recovery: Kinematic Judgment
def path_ratio(track, win):
    """(Net displacement / Distance traveled) over the most recent win steps. 1.0 = straight line throughout; →0 = circling in place.

    Used for stuckness detection in "conditional exit" — more aligned with the stuck pattern of NavDP than "whether one takes a detour"
    (Empirical observation: NavDP getting stuck means oscillating in place or being blocked, not looping back along the original path).
    track: [(x, z), ...] step-by-step recording (**do not deduplicate**, otherwise the actual path cannot be calculated)
    """
    if track is None or len(track) < win + 1:
        return 1.0
    seg = list(track[-(win + 1):])
    path = 0.0
    for i in range(len(seg) - 1):
        path += float(np.hypot(seg[i + 1][0] - seg[i][0], seg[i + 1][1] - seg[i][1]))
    net = float(np.hypot(seg[-1][0] - seg[0][0], seg[-1][1] - seg[0][1]))
    if path <= 1e-6:
        return 0.0
    return float(net / path)
