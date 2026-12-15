import os
import sys
import json
import math
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torchvision.transforms as T
from flask import Flask, request, jsonify

# ---- Path localization: resolve every path relative to this checkout ----
import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_W = _os.environ.get("WB_WEIGHTS_DIR", _os.path.join(_ROOT, "weights"))
# -------------------------------------------------------------


# The world model rollout consists of a large number of "small operators," and torch's default multithreading causes significant thread scheduling overhead.
# (Actual tests show that it consumes ~14 CPU cores by default, only 8% of the GPU, and ~1.3s per step). Limiting the number of threads is actually faster.
torch.set_num_threads(int(os.environ.get("WB_TORCH_THREADS", "4")))

# ============================================================
# ESDF (geometric passability) configuration – Add the "will it collide/is it passable" signal to the trajectory selector
# Align with the second term of the official NavDP Eq.4: V(τ) = γΣ(d^{m+1}−d^m) + λ·(1/M)Σ I(d^m < 0.5)
# In Replica, the measured distance from the expert trajectory to the wall is p10/p50 ≈ 0.22/0.40 m, so the default tau=0.30
# (It is considered "dangerous" only if it is closer to the wall than 90% of the expert trajectory points.)
# ============================================================
_WB_DIR = os.path.dirname(os.path.abspath(__file__))
ESDF_CACHE_ROOT = os.environ.get("WB_ESDF_CACHE", os.path.join(_ROOT, "esdf_cache"))
ESDF_TAU = float(os.environ.get("WB_ESDF_TAU", "0.25"))          # Obstacle proximity threshold (meters)
ESDF_MU = float(os.environ.get("WB_ESDF_MU", "1.0"))             # Geometric term weight (during fusion)
# The coefficient of the body's y-axis on the agent's rightward vector. Measured self-check (corr(critic,-pen) one-sided comparison) determination +1:
# The 0th/1st dimension of the NavDP sampling trajectory is "forward/right" in the body coordinate system, rather than "forward/left" in the textbook right-hand coordinate system.
ESDF_Y_SIGN = float(os.environ.get("WB_ESDF_Y_SIGN", "1"))
ESDF_DENSIFY = float(os.environ.get("WB_ESDF_DENSIFY", "0.15"))  # Trajectory densification interval (meters)
ESDF_SOFT = bool(int(os.environ.get("WB_ESDF_SOFT", "0")))       # 1=Soft penalty, 0=Official hard threshold
ESDF_NPTS = int(os.environ.get("WB_ESDF_NPTS", "8"))             # Use only the first n waypoints of the trajectory (MPC actual tracking range)
ESDF_DUMP = bool(int(os.environ.get("WB_ESDF_DUMP", "0")))       # 1=Save calibration data to disk

# ============================================================
# Revisit memory configuration – Used for "stuck recovery": Penalizes "going back to where you just went"
# Motivation: The full set of experiments shows that "blind perturbation" has a negative return (purely random −3.1pp),
#       Because the perturbation has no direction. The essence of an infinite loop is "repeatedly traversing the same area,"
#       So, give it a direction: if a candidate takes me back to a location I've recently visited, points will be deducted.
# Key points for implementation: The server itself accumulates the pose for each step (no changes are required on the client side), and it is cleared when /reset is executed.
# ============================================================
REVISIT_R = float(os.environ.get("WB_REVISIT_R", "0.35"))        # "Visited" determination radius (meters)
REVISIT_WIN = int(os.environ.get("WB_REVISIT_WIN", "40"))        # Memory window (last N steps)
REVISIT_SKIP = int(os.environ.get("WB_REVISIT_SKIP", "4"))       # Exclude the last N steps (normal if near the current location)
REVISIT_MU = float(os.environ.get("WB_REVISIT_MU", "1.0"))       # ∼ Head penalty weight (during fusion)
REVISIT_MIN = int(os.environ.get("WB_REVISIT_MIN", "6"))         # Not enabled when memory is less than N steps
REVISIT_DEBUG = bool(int(os.environ.get("WB_REVISIT_DEBUG", "0")))   # 1=Print each statistic (confirm that it is actually effective)

# ============================================================
# Exploration perturbation (novel) configuration – "Perturbation with information" version for recovery from deadlocks
# Differences from the three historical mechanisms:
#   recover = **Synthesize a fixed curve** when stuck → Eliminated by the three hard constraints of MPC (actual test)
#   revisit = **At each step**, penalize "turning back" → Does not address the issue (deadlock cost is 0 throughout; deadlock = being blocked, not taking a detour)
#   noturn  = Filter out zero-translation candidates → Disproven (filters out 0/64 candidates, identical to pure on a point-by-point basis)
#   novel   = **Only when stuck**, select from the candidate pool an option that "points in an unexplored direction" —— informative, executable
# Basis: 1 MP3D failure analysis: 58% hit a wall and stopped moving; revisit rate in the failure group was 0.75 vs. 0.67 in the success group (distributions almost do not overlap)
#       2 critic_rank5 can escape in the office_2 single case ("switching to another candidate" is itself a solution)
# ============================================================
NOVEL_MIN = int(os.environ.get("WB_NOVEL_MIN", "6"))       # Do not enable when the track is less than N steps
NOVEL_SKIP = int(os.environ.get("WB_NOVEL_SKIP", "4"))     # Exclude the most recent N steps (near the current position)
NOVEL_DEBUG = bool(int(os.environ.get("WB_NOVEL_DEBUG", "0")))   # 1=Print triggers and distributions

# ============================================================
# Conditional exit (recover) configuration – "Reactive" version of deadlock recovery
# Difference from revisit:
#   Revisit is **preventive** (each step penalizes "possible backtracking") → Actual tests do not match the issue (NavDP's deadlock is "local oscillation/blocking," not "taking a detour")
#   recover is **reactive** (only intervenes when a true stuck is detected) → Does not interfere with normal steps, only intervenes when necessary
# Basis for determination: The **net displacement** over the last N steps is below the threshold = stuck (similar to the official "30 steps displacement < 0.1m", but with a shorter window to intervene before the official termination)
#   ⚠️ Do not use the "net displacement/distance traveled" ratio: When the agent is stuck, it only moves a few centimeters and then stops. Both values are extremely small, and the ratio is actually ≈0.85 → undetectable.
#   ⚠️ The window must be < 30 steps of the client, otherwise the client will terminate the episode first, and the recovery will not be able to intervene in time.
# Recovery action: Output a "walk-and-turn" curved trajectory (turn N degrees + move forward D meters) to force the agent out of its current predicament.
#   ⚠️ Cannot just turn — The client's own "30-step displacement < 0.1m" stuck detection will still terminate due to the agent not moving (already tested and confirmed).
#   ⚠️ Cannot "reverse" — In MPC, v is bounded(0.0, v_max), and the linear velocity cannot be negative.
# ============================================================
RECOVER_WIN = int(os.environ.get("WB_RECOVER_WIN", "15"))            # Judgment window (steps)
RECOVER_DNET = float(os.environ.get("WB_RECOVER_DNET", "0.25"))      # Net displacement threshold within the window (meters)
RECOVER_RATIO = float(os.environ.get("WB_RECOVER_RATIO", "0.25"))    # Net displacement/distance threshold (alternative diagnosis)
RECOVER_MIN = int(os.environ.get("WB_RECOVER_MIN", "12"))            # At least this many steps must be taken before judgment begins
RECOVER_ANGLE = float(os.environ.get("WB_RECOVER_ANGLE", "90"))      # Recovery direction (system angle, degrees; ±90=lateral movement)
RECOVER_DIST = float(os.environ.get("WB_RECOVER_DIST", "2.0"))       # Recovery straight-line length (meters)
RECOVER_COOLDOWN = int(os.environ.get("WB_RECOVER_COOLDOWN", "8"))   # Number of cooling steps after recovery is complete
# ★ Recovery must **continue for multiple steps**: MPC only executes the first control variable (0.15s) for each step, and a single-step recovery can only turn 4.3°. The next frame is then turned back by NavDP.
#   (Actual test: Completely ineffective when lasting only 1 step). Hold for several steps to allow the steering to accumulate to an effective angle.
RECOVER_HOLD = int(os.environ.get("WB_RECOVER_HOLD", "20"))          # Number of steps to maintain the recovery trajectory after triggering

# ============================================================
# Degenerate candidate filtering (for pure_noturn) – **Primary cause** of getting stuck (confirmed by actual testing)
#   The official NavDP short trajectory filter **sets candidates with an "end point xy norm < 0.5" to pure rotation** (x=y=0).
#   If the highest critic score falls on this type of candidate → The reference for the client-side MPC is all (0,0) → The optimal control is (v,w)=(0,0)
#   → **The agent is completely frozen** (actual test on office_2/trajectory_16 shows v=w=0 for 20+ consecutive steps),
#   It is then deemed dead by the official criterion "displacement over 30 steps < 0.1m."
#   → Rule: The agent is not allowed to select a "zero translation" candidate when it is **far from the goal**; it is allowed when it has entered the arrival area (< WB_NEAR_GOAL).
#     (When approaching the endpoint, pure rotation is required for fine alignment, which is normal.)
# ============================================================
MIN_TRANSL = float(os.environ.get("WB_MIN_TRANSL", "0.30"))          # Lower limit of end-point displacement considered as "still moving forward" (meters)
NEAR_GOAL = float(os.environ.get("WB_NEAR_GOAL", "1.5"))             # No further filtering within this distance (meters)
TRANS_DEBUG = bool(int(os.environ.get("WB_TRANS_DEBUG", "1")))       # 1=Print degradation candidate filter log
RECOVER_DEBUG = bool(int(os.environ.get("WB_RECOVER_DEBUG", "1")))   # 1=Print trigger log

try:
    sys.path.append(_os.path.join(_ROOT, "code"))
    import esdf_query
    _HAS_ESDF_LIB = True
except Exception as _e:
    print(f"⚠️ ESDF tool failed to load (ESDF-related modes will be unavailable): {_e}")
    esdf_query = None
    _HAS_ESDF_LIB = False

# ============================================================
# Replication of the official policy_agent's input preprocessing (aligned with the original NavDP version)
# Key points: 1. Proportional scaling + letterboxing, **not** stretching; 2. Depth is only retained for 0.1~5 m, with the rest set to 0.
# Reference: process_image / process_depth in NavDP/baselines/navdp/policy_agent.py
# ============================================================
WB_IMAGE_SIZE = 224


def wb_process_image(img_rgb_uint8):
    """RGB: Letterbox to 224, return (224,224,3) float32, already divided by 255. The input must be RGB(H,W,3) uint8."""
    H, W = img_rgb_uint8.shape[:2]
    prop = float(WB_IMAGE_SIZE) / max(H, W)
    r = cv2.resize(img_rgb_uint8, (-1, -1), fx=prop, fy=prop)
    pw = max((WB_IMAGE_SIZE - r.shape[1]) // 2, 0)
    ph = max((WB_IMAGE_SIZE - r.shape[0]) // 2, 0)
    r = np.pad(r, ((ph, ph), (pw, pw), (0, 0)), mode='constant', constant_values=0)
    r = cv2.resize(r, (WB_IMAGE_SIZE, WB_IMAGE_SIZE))
    return r.astype(np.float32) / 255.0


# ============================================================================
# RGB preprocessing specific to the world model (LeWM)
# ============================================================================
# ★ Must be consistent with the preprocessing of LeWM **training data**: library creation scripts for three materials
#   (build_{replica,hssd,matterport}_trajectory.py) are all `cv2.resize(img, (224,224))`
#   —— That is, **direct stretching** (16:9 compressed into a square), not letterboxing.
#
#   And the wb_process_image above is the official letterbox (proportional scaling + black border padding) used for NavDP.
#   Actual test: The same frame passes through two paths, and the cosine similarity of the LeWM latent state is only **0.063** (almost orthogonal),
#   And the inter-frame cosine within the stretched domain is 0.445 → When feeding LeWM with letterbox, the latent state is **orthogonal** to the training domain.
#   The value head/old cost is equivalent to obtaining noise outside the distribution during inference (which explains "value_head ≈ random in the closed loop").
#   After changing the black borders to the edge color, the cosine immediately returns to 0.932 → The culprit is those two black borders.
#
#   WB_WM_STRETCH=0 can revert to the old behavior (used when reproducing historical data).
WB_WM_STRETCH = bool(int(os.environ.get("WB_WM_STRETCH", "1")))


def wb_process_image_wm(img_rgb_uint8):
    """LeWM-specific: **Stretch** to 224×224, then divide by 255 (consistent with training).

The input must be RGB(H,W,3) uint8. When WB_WM_STRETCH=0, revert to letterbox (old behavior).
    """
    if not WB_WM_STRETCH:
        return wb_process_image(img_rgb_uint8)
    r = cv2.resize(img_rgb_uint8, (WB_IMAGE_SIZE, WB_IMAGE_SIZE))
    return r.astype(np.float32) / 255.0


def wb_process_depth(dep_m):
    """Depth: letterbox to 224 (unit: meters), only retain 0.1~5 m. Returns (224, 224) float32."""
    d = dep_m.astype(np.float32).copy()
    d[d == np.inf] = 0
    H, W = d.shape[:2]
    prop = float(WB_IMAGE_SIZE) / max(H, W)
    r = cv2.resize(d, (-1, -1), fx=prop, fy=prop)
    pw = max((WB_IMAGE_SIZE - r.shape[1]) // 2, 0)
    ph = max((WB_IMAGE_SIZE - r.shape[0]) // 2, 0)
    r = np.pad(r, ((ph, ph), (pw, pw)), mode='constant', constant_values=0)
    r = cv2.resize(r, (WB_IMAGE_SIZE, WB_IMAGE_SIZE))
    r[r > 5.0] = 0
    r[r < 0.1] = 0
    return r


from pipe_variants import (GoalValueHeadDir, dir_feat_from_rollout,
                           score_value_head_multi)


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


# ---- Directional Reader (Privileged Distillation) ------------------------------------
# Motivation: The official imagegoal branch performs mean pooling on the goal image into a single 384-dimensional token; this token is **linearly readable**.
#       Relative pose (direction 7.1°, generalization to unseen scenes R² 0.43), but the official 3-dimensional `image_aux_head`
#       did not read it out (directional error ≈ ordinary). So, we train our own linear/MLP readout to read the same token.
#       The labels come from **privileged poses during the training period** (the teacher only appears during the training period), and only two images are used during testing → this does not violate the definition of imagegoal.
DIR_HEAD_PATH = os.environ.get(
    "WB_DIRHEAD",
    _os.path.join(_ROOT, "weights", "readout_head3.npz"))
if DIR_HEAD_PATH == "0":
    DIR_HEAD_PATH = None

# ---- Place Memory / Visual Place Recognition (VPR) Retrieval Configuration ------------------------------------
# Motivation: The single-frame "metric direction readout" closed loop has been proven to be ineffective; however, **retrieval** (relative comparison) performs extremely well in offline tests.
# Mechanism: At each step within an episode, the **rendered frame** is encoded and stored in memory (with world pose); the goal image is used for retrieval.
#       "Have I been to that target location?"; Hit → Treat the **pose of that frame in memory** as the target point,
#       and pass it to the validated PointGoal controller (ground truth PointGoal 89.5% vs. pure 72.4%).
# Key difference from pred: pred is a **learned metric regression** (no domain invariance, closed-loop collapse);
#       mem is **nearest neighbor retrieval** (relative comparison, in the same family as the 64 candidate re-ranking of the policy, more robust to domain differences).
MEM_TAU = float(os.environ.get("WB_MEM_TAU", "0.75"))        # Cosine similarity threshold (takeover condition)
MEM_MARGIN = float(os.environ.get("WB_MEM_MARGIN", "0.0"))   # **Relative margin** threshold s1-s2 (★ Main gating)
MEM_SKIP = int(os.environ.get("WB_MEM_SKIP", "2"))           # Exclude the last N frames stored (≈ last 0.2m)
MEM_MINMOVE = float(os.environ.get("WB_MEM_MINMOVE", "1.0"))  # The target point must be at least this far from the current position before taking over.
MEM_DMIN = float(os.environ.get("WB_MEM_DMIN", "0.08"))      # Minimum displacement interval for memory storage (meters)
MEM_SIGN = float(os.environ.get("WB_MEM_SIGN", "1"))         # Feed (forward, sign*right); consistent with pgfull

# ---- Rendered frame color calibration (optional) ----------------------------------------------------
# Motivation: The closed-loop current channel is **rendered in real time**, and there is a significant domain difference compared to the **recorded frames** used for training.
#       (Same pose pixels MAE 47/255, token cos 0.73). If this domain difference is mainly due to tone mapping,
#       A channel-by-channel affine rec ≈ a*ren + b can pull current back into the recorded domain.
# Usage: WB_RGB_CALIB=/path/domain_audit.json (contains a / b, 0-255 space)
#       ⚠️ Only applies to **/frames received by step (rendering)**, **does not apply to goal images (recording)**, and does not apply to WM paths.
_CALIB_A = None
_CALIB_B = None
_calib_path = os.environ.get("WB_RGB_CALIB", "")
if _calib_path and os.path.exists(_calib_path):
    try:
        _cj = json.load(open(_calib_path))
        _CALIB_A = np.asarray(_cj["a"], dtype=np.float32).reshape(1, 1, 3)
        _CALIB_B = (np.asarray(_cj["b"], dtype=np.float32).reshape(1, 1, 3) / 255.0)
        print("[calib] Color calibration loaded <- %s  a=%s b=%s"
              % (_calib_path, np.round(_CALIB_A.ravel(), 4), np.round(_CALIB_B.ravel() * 255, 2)))
    except Exception as _e:
        print("[calib] Loading failed: %r" % (_e,))


class DirReadout(nn.Module):
    """384-dimensional imagegoal fusion token -> (forward, right), in meters, **camera coordinate system**.

    Supports 4 trained weights:
      mlp       : Ordinary regression MLP (no uncertainty)
      mlp_nll   : **Recommended** Gaussian NLL training, with additional per-sample sigma provided for gating
      pca    <k>    : PCA-k + linear
      ridge_*   : Standardized spatial ridge regression
    Available methods:
WB_DIRHEAD=<path>  Change weight; WB_DIRHEAD=0 Disable
      WB_DIR_TAU=<float> Gating threshold: Do not take over when sigma_norm > TAU (return to imagegoal);
                         0 or negative = never gated. Median sigma measured in the retained scene: <=45° ~0.2, >70° ~2.5
    """

    def __init__(self, path):
        super().__init__()
        z = np.load(path, allow_pickle=True)
        self.kind = str(z["kind"][0])
        self.register_buffer("tok_mu", torch.tensor(z["mu"], dtype=torch.float32))
        self.register_buffer("tok_sd", torch.tensor(z["sd"], dtype=torch.float32))
        d = int(self.tok_mu.shape[0])
        if self.kind == "mlp_nll":
            # ⚠️ The structure must be exactly the same as M in the training script train_readout3.py (including the Dropout placeholder!),
            #    Otherwise, the layer numbers in state_dict will not match and will be silently discarded by strict=False — I've experienced this before.
            self.body = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.1),
                                      nn.Linear(512, 128), nn.GELU())
            self.mu = nn.Linear(128, 2)
            self.lv = nn.Linear(128, 2)
            sd_ = {k.replace("mlp::", ""): torch.tensor(v, dtype=torch.float32)
                   for k, v in z.items() if k.startswith("mlp::")}
            self._load_checked(sd_)
        elif self.kind == "mlp":
            self.f = nn.Sequential(nn.Linear(d, 256), nn.GELU(),
                                   nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 2))
            sd_ = {k.replace("mlp::", ""): torch.tensor(v, dtype=torch.float32)
                   for k, v in z.items() if k.startswith("mlp::")}
            self._load_checked(sd_)
        elif self.kind.startswith("pca"):
            self.register_buffer("Wp", torch.tensor(z["Wp"], dtype=torch.float32))
            self.register_buffer("mu_c", torch.tensor(z["mu_c"], dtype=torch.float32))
            self.register_buffer("W", torch.tensor(z["W"], dtype=torch.float32))
        else:
            self.register_buffer("W", torch.tensor(z["W"], dtype=torch.float32))
        self.eval()

    def _load_checked(self, sd_):
        """Load and **verify parameter keys**: Any missing/unexpected keys are considered fatal errors.

        ⚠️ You cannot simply use `load_state_dict(..., strict=False)` — it will silently ignore key name/layer number mismatches,
        This causes some layers to retain random initialization (this file therefore silently fails one round in the closed loop:
The body of the training script contains a Dropout placeholder (Linear at layers 0/3), while a
        Linear/0/2 structure, so body.3.* is completely discarded).
        """
        own = {k for k, _ in self.named_parameters()}
        missing = sorted(own - set(sd_))
        unexpected = sorted(set(sd_) - own)
        if missing or unexpected:
            raise RuntimeError("DirReadout weight mismatch: missing=%s unexpected=%s" % (missing, unexpected))
        self.load_state_dict(sd_, strict=False)

    def predict(self, tok):
        """Returns (mu(B,2), sigma(B,) or None). sigma is the total uncertainty proxy for this sample."""
        x = (tok - self.tok_mu) / self.tok_sd
        if self.kind == "mlp_nll":
            h = self.body(x)
            m = self.mu(h)
            s = torch.exp(0.5 * self.lv(h).clamp(-6.0, 4.0)).norm(dim=1)
            return m, s
        if self.kind == "mlp":
            return self.f(x), None
        if self.kind.startswith("pca"):
            zz = (x - self.mu_c) @ self.Wp
            zz = torch.cat([zz, torch.ones(zz.shape[0], 1, device=zz.device, dtype=zz.dtype)], dim=1)
            return zz @ self.W, None
        return x @ self.W, None

    def forward(self, tok):
        return self.predict(tok)[0]


class DualBrainPlanner:
    def __init__(self, navdp_model, world_model, value_head=None, value_head_dir=None,
                 dist_mean=0.0, dist_std=1.0, device='cuda'):
        self.navdp = navdp_model.to(device).eval()
        self.world_model = world_model.to(device).eval()
        self.value_head = value_head.to(device).eval() if value_head is not None else None
        self.value_head_dir = value_head_dir.to(device).eval() if value_head_dir is not None else None
        self.dist_mean = dist_mean
        self.dist_std = dist_std
        self.device = device
        # ---- Direction Readout (Privileged Distillation): Freeze imagegoal fusion token -> (forward, right) meters ----
        # This is the **only** path that can bypass the bottleneck of the official 3D aux head: the direction in the token is linearly readable.
        # WB_DIRHEAD=0 can be disabled; WB_DIR_SIGN=-1 flips the gy sign (used by convention for probes).
        self.dir_head = None
        self.dir_sign = float(os.environ.get("WB_DIR_SIGN", "1"))
        # Gate threshold: **do not take over** when sigma > tau (return to imagegoal policy).
        # Basis: empirical median of sigma in the retained scenario — ~0.10–0.35 when |bearing| <= 45°, ~2.47 when >70°;
        # AUC for detecting |bearing| > 70° = 0.922 (see train_readout3.py).
        self.dir_tau = float(os.environ.get("WB_DIR_TAU", "0.9"))
        self._dir_pred = None
        self._dir_sigma = None
        self._dir_gate_skip = False
        if DIR_HEAD_PATH and os.path.exists(DIR_HEAD_PATH):
            try:
                self.dir_head = DirReadout(DIR_HEAD_PATH).to(device)
                print("[dir_head] Loaded %s <- %s" % (self.dir_head.kind, DIR_HEAD_PATH))
            except Exception as e:
                print("[dir_head] Loading failed: %r" % (e,))
        # ---- Location memory (VPR retrieval): accumulated rendered-frame features within an episode + world pose ----
        self.mem_M = []          # list of (384,) float32, **L2 normalized**
        self.mem_p = []          # list of (x, z) world positions
        self._mem_gfeat = None   # goal map features (normalized), reset per episode
        self._mem_info = None    # Retrieval diagnostics for this step
        self.mem_sign = MEM_SIGN
        self.mem_tau = MEM_TAU
        self.mem_margin = MEM_MARGIN
        self.mem_skip = MEM_SKIP
        self.mem_minmove = MEM_MINMOVE
        self.mem_dmin = MEM_DMIN
        self.mem_trigger = 0     # Number of takeovers in this episode
        print("[mem] VPR retrieval ready tau=%.2f margin=%.3f skip=%d minmove=%.2f dmin=%.2f sign=%+.0f"
              % (self.mem_tau, self.mem_margin, self.mem_skip, self.mem_minmove,
                 self.mem_dmin, self.mem_sign))
        self.transform_wm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        # ---- ESDF: Geometric traversability cost (client must provide agent pose per frame) ----
        self.esdf = None            # ESDFMap instance; loaded by load_esdf() according to the scene
        self.esdf_scene = None
        self.esdf_tau = ESDF_TAU
        self.esdf_mu = ESDF_MU
        self.esdf_y_sign = ESDF_Y_SIGN
        self.esdf_densify = ESDF_DENSIFY
        self.esdf_npts = ESDF_NPTS
        self.esdf_soft = ESDF_SOFT
        self.esdf_stats = {"n": 0, "dmin_mean": float("nan"), "pen_mean": float("nan")}
        self.esdf_selfcheck_n = 0          # Number of self-checks performed (conclusion given after accumulating the first N checks)
        self.esdf_selfcheck_max = int(os.environ.get("WB_ESDF_SELFCHECK_N", "12"))
        self._sc_cur, self._sc_flip = [], []
        self._dump_n = 0
        # ---- Visited memory (for deadlock recovery; accumulated on the server, no client changes required)----
        self.visited = []                              # (x, z) traveled in this episode
        self.revisit_r = REVISIT_R
        self.revisit_win = REVISIT_WIN
        self.revisit_skip = REVISIT_SKIP
        self.revisit_mu = REVISIT_MU
        self.revisit_min = REVISIT_MIN
        # ---- Conditional exit (deadlock recovery, reactive)----
        self.track = []                    # (x, z) per step, **without deduplication** (true distance must be computed)
        self.recover_win = RECOVER_WIN
        self.recover_dnet = RECOVER_DNET
        self.recover_ratio = RECOVER_RATIO
        self.recover_min = RECOVER_MIN
        self.recover_angle = RECOVER_ANGLE
        self.recover_dist = RECOVER_DIST
        self.recover_cool_max = RECOVER_COOLDOWN
        self.recover_cooldown = 0
        self.recover_left = 0              # Remaining steps for **hold recovery** (>0: recovery trajectory returned at each step)
        self.recover_dir = None            # Recovery direction (**world-space** unit vector, locked once upon trigger)
        self.last_fwd = (1.0, 0.0)         # Most recent forward direction (world x-z)
        self.last_right = (0.0, 1.0)       # Most recent rightward direction (world x-z)
        self.recover_triggered = 0         # Number of triggers in this episode
        self.last_ratio = 1.0
        self.last_net = 99.0

    def reset_episode_memory(self):
        """At the start of each episode, clear visited memory and trajectory."""
        self.visited = []
        self.track = []
        self.recover_cooldown = 0
        self.recover_left = 0
        self.recover_dir = None
        self.recover_triggered = 0
        self.last_ratio = 1.0
        # Location memory (VPR): clear feature database and retrieval state
        self.mem_M = []
        self.mem_p = []
        self._mem_gfeat = None
        self._mem_info = None
        self.mem_trigger = 0

    # ------------------------------------------------------------------
    # Location memory (VPR retrieval)
    # ------------------------------------------------------------------
    def _mem_push(self, f, x, z):
        """Insertion: if too close to previous-frame position, do not store duplicate (keep database small and positions diverse). f must be normalized."""
        if self.mem_p:
            lx, lz = self.mem_p[-1]
            if math.hypot(x - lx, z - lz) < self.mem_dmin:
                return
        self.mem_M.append(f)
        self.mem_p.append((x, z))

    def _mem_pick(self, pose):
        """Retrieval: goal graph vs. memory database (exclude the most recent mem_skip frames).
Return (px, pz, s, dcur, j) or None.

⚠️ Gatekeeping cannot use **absolute** cosine similarity: offline calibration (mem_calib.py, 847,000 pairs) shows
The similarity distribution for “memory frames within 1.5m of the goal” and “outside 1.5m of the goal” is almost identical.
(Median 0.835 vs 0.796) — Indoor scenes are generally similar. Therefore, a **relative margin** is additionally calculated here.
margin = s1 − s2 (optimal vs suboptimal), and use it as the takeover condition."""
        n = len(self.mem_M)
        hi = n - self.mem_skip
        if hi < 1 or self._mem_gfeat is None:
            return None
        M = np.stack(self.mem_M[:hi])                 # (hi,384) Normalized
        sims = M @ self._mem_gfeat                    # Cosine
        j = int(np.argmax(sims))
        s = float(sims[j])
        px, pz = self.mem_p[j]
        dcur = math.hypot(px - float(pose[0]), pz - float(pose[1]))
        # Relative margin: the difference between "the suboptimal position that is far from the current optimal (>mem_skip frames away)" and,
        # and vs the mean of all memories (more stable)
        order = np.argsort(-sims)
        s2 = float(sims[order[1]]) if hi >= 2 else 0.0
        margin = s - s2
        selv = s - float(sims.mean())
        self._mem_info = dict(s=s, s2=s2, margin=margin, selv=selv,
                              dcur=dcur, j=j, n=hi, triggered=False)
        if s < self.mem_tau or margin < self.mem_margin or dcur < self.mem_minmove:
            return None
        return (px, pz, s, dcur, j)
        self.last_net = 99.0

    def _track_pose(self, pose):
        """Record position at each step (without deduplication) — used for jam detection (net window displacement); also keep track of the current forward/rightward direction."""
        if pose is None:
            return
        self.track.append((float(pose[0]), float(pose[1])))
        if len(self.track) > 200:
            self.track = self.track[-200:]
        if len(pose) >= 6:
            self.last_fwd = (float(pose[2]), float(pose[3]))
            self.last_right = (float(pose[4]), float(pose[5]))

    def _is_stuck(self):
        """Stuck check: **Net displacement** (meters) over the most recent `recover_win` steps < `recover_dnet` => Stuck.

Same origin as the official "30-step displacement < 0.1m", but uses a shorter window (default 15 steps) to act **before the client terminates**.
Returns (stuck: bool, net: float), with net in meters.
Fallback diagnostic ratio = net displacement / distance traveled (computed via esdf_query.path_ratio, not used in the decision).
        """
        if len(self.track) < self.recover_min + self.recover_win:
            return False, 1.0
        seg = self.track[-(self.recover_win + 1):]
        net = float(np.hypot(seg[-1][0] - seg[0][0], seg[-1][1] - seg[0][1]))
        if esdf_query is not None:
            self.last_ratio = esdf_query.path_ratio(self.track, self.recover_win)
        self.last_net = net
        return (net < self.recover_dnet), net

    def _make_recovery_traj(self, n=24):
        """Construct a recovery trajectory for "sideways displacement escape": a **straight line** in the local frame, oriented in the WB_RECOVER_ANGLE direction.

Traveled in local coordinates (forward, right, theta), in the same format as NavDP candidates, so MPC can directly follow it.

★★★ All three are hard constraints derived from reading the MPC source code and empirical testing (missing any one of them renders recovery completely ineffective):
  1) `make_ref_denser` **only interpolates x and y**, while the third dimension, orientation θ, **is entirely discarded** → writing θ is useless.
2) `find_reference_traj` takes only the forward-looking segment of **0.75 m** (`0.5*3*0.1=0.15 m` intervals × 6 points, sampled along arc length)
→ Only the **shape** of the first 0.75 m is valid for restoration.
3) ★ **Cannot hold an arc with constant curvature**: the v/w of MPC will stabilize at v_max/w_max, with linear velocity and angular velocity in a fixed ratio.
→ radius of the circle traced by the agent = v/w = 1 m; after completing one full circle and returning to the original position, net displacement ≈ 0,
It is still deemed failed by the client’s official criteria (a displacement of less than 0.1m over 30 steps). **Actual testing: holding down the button for 20 steps resulted in only one full rotation, while the process was terminated after 77 steps.**
→ Therefore, recovery must be "**first move in a certain direction, then go straight**": use **a straight line** as a reference,
With each step, the same direction in the world is expressed anew based on the **current pose** → this results in a natural convergence of the orientation as well as actual displacement.

Implementation: ★★ The recovery direction **must be locked to the world coordinate system** (select once upon trigger); at each step, only convert it to the current local body coordinate system before issuing commands.
   - If ±90° is re-expressed in the "current local body frame" at every step, the agent will forever chase a target that is always offset by 90° → spinning in place,
     never advancing (tested: v=0, w=0.5 gets stuck in place, stepped on).
   - After locking the world direction: ψ (the angle of the target direction relative to the local body frame) monotonically converges to 0 as the agent turns; once aligned, the agent **moves straight ahead**,
     producing actual displacement, thereby satisfying the client's criterion of "30 steps of displacement > 0.1 m".
   - The direction is taken as the "right" vector at the instant of trigger × ±1 (lateral movement, not backward: v is bounded(0, v_max) in MPC).
   - Alternate left and right (based on whether the trigger count is odd or even) to avoid colliding into the same side every time.
        """
        n_f = np.asarray(self.last_fwd, dtype=np.float64)
        n_r = np.asarray(self.last_right, dtype=np.float64)
        d = np.asarray(self.recover_dir if self.recover_dir is not None else n_f, dtype=np.float64)
        psi = float(np.arctan2(float(d @ n_r), float(d @ n_f)))     # Angle of the target direction relative to the local body frame
        t = np.arange(n, dtype=np.float32) / max(n - 1, 1)
        tr = np.zeros((n, 3), dtype=np.float32)
        tr[:, 0] = self.recover_dist * np.cos(psi) * t     # Front
        tr[:, 1] = self.recover_dist * np.sin(psi) * t     # Side
        tr[:, 2] = psi                                     # Facing direction (currently ignored by MPC; retained for future reuse)
        return torch.from_numpy(tr).to(self.device)

    def _note_pose(self, pose):
        """Record the current pose into visited memory (keep only the most recent `revisit_win` steps).

        ★ Deduplication: Skip if the distance to the previous recorded point is < r/2.
        Reason: When stuck, the agent hardly moves; without deduplication, the memory will be filled with the same point,
        causing "all candidates are close to history" → constant cost, std=0 → the entire signal becomes invalid (confirmed via testing).
        """
        if pose is None:
            return
        p = (float(pose[0]), float(pose[1]))
        if self.visited:
            q = self.visited[-1]
            thr = self.revisit_r * 0.5
            if (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < thr * thr:
                return
        self.visited.append(p)
        if len(self.visited) > self.revisit_win:
            self.visited = self.visited[-self.revisit_win:]

    def _revisit_costs(self, candidate_actions, pose):
        """The "turn-back degree" of candidate trajectories: what proportion of waypoints fall back into the most recently traversed area (the smaller, the better).

        Reference poses exclude the most recent `revisit_skip` steps (near the current position, which is normal to traverse).
        Return a torch tensor (N,); return None if memory is insufficient or data is abnormal (automatically falls back to original behavior).
        """
        if esdf_query is None or pose is None:
            return None
        if len(self.visited) < self.revisit_min + self.revisit_skip:
            return None
        try:
            agent_xy = np.array([pose[0], pose[1]], dtype=np.float64)
            fwd_xy = np.array([pose[2], pose[3]], dtype=np.float64)
            right_xy = np.array([pose[4], pose[5]], dtype=np.float64)
            traj_np = candidate_actions.detach().cpu().numpy().astype(np.float64)
            cost = esdf_query.revisit_cost(
                traj_np, agent_xy, fwd_xy, right_xy, self.visited,
                r=self.revisit_r, y_sign=self.esdf_y_sign,
                n_pts=self.esdf_npts, skip=self.revisit_skip, min_pts=self.revisit_min)
            if cost is None:
                return None
            if REVISIT_DEBUG:
                print("[revisit] mem=%d  cost mean=%.3f min=%.3f max=%.3f std=%.3f" % (
                    len(self.visited), float(cost.mean()), float(cost.min()),
                    float(cost.max()), float(cost.std())))
            return torch.from_numpy(np.asarray(cost, dtype=np.float32)).to(self.device)
        except Exception as e:
            print(f"[revisit] Calculation failed:{e}")
            return None

    def _novelty_costs(self, candidate_actions, pose):
        """The "novelty" of candidate trajectories (meters): the minimum distance of the latter half of waypoints from the "most recently traversed area"; larger values indicate greater novelty.

        Opposite polarity to `_revisit_costs`, sharing the coordinate transformation; use `self.track` (all steps, no deduplication—
Duplicate points do not affect the min distance). Return None on insufficient memory or exceptions (caller automatically falls back).
        """
        if esdf_query is None or pose is None:
            return None
        if len(self.track) < NOVEL_MIN + NOVEL_SKIP:
            return None
        try:
            agent_xy = np.array([pose[0], pose[1]], dtype=np.float64)
            fwd_xy = np.array([pose[2], pose[3]], dtype=np.float64)
            right_xy = np.array([pose[4], pose[5]], dtype=np.float64)
            traj_np = candidate_actions.detach().cpu().numpy().astype(np.float64)
            cost = esdf_query.novelty_min_dist(
                traj_np, agent_xy, fwd_xy, right_xy, list(self.track),
                y_sign=self.esdf_y_sign, n_pts=self.esdf_npts,
                skip=NOVEL_SKIP, min_pts=NOVEL_MIN)
            if cost is None:
                return None
            if NOVEL_DEBUG:
                print("[novel] track=%d  dist mean=%.3f min=%.3f max=%.3f std=%.3f" % (
                    len(self.track), float(cost.mean()), float(cost.min()),
                    float(cost.max()), float(cost.std())))
            return torch.from_numpy(np.asarray(cost, dtype=np.float32)).to(self.device)
        except Exception as e:
            print(f"[novel] Calculation failed:{e}")
            return None

    def load_esdf(self, material, scene):
        """Load the ESDF grid based on the scenario. Returns True/False; if it fails, ESDF-related modes automatically revert to their original behavior."""
        if not _HAS_ESDF_LIB or not scene:
            self.esdf, self.esdf_scene = None, None
            return False
        path = esdf_query.find_esdf(ESDF_CACHE_ROOT, material or "replica", scene)
        if path is None:
            print(f"⚠️ ESDF not found: material={material} scene={scene} (root={ESDF_CACHE_ROOT})")
            self.esdf, self.esdf_scene = None, None
            return False
        try:
            self.esdf = esdf_query.ESDFMap(path)
            self.esdf_scene = scene
            print(f"🧱 ESDF Loaded:{self.esdf}  tau={self.esdf_tau:.2f} mu={self.esdf_mu:.2f} "
                  f"y_sign={self.esdf_y_sign:+.0f} densify={self.esdf_densify:.2f}")
            return True
        except Exception as e:
            print(f"⚠️ ESDF Loading Failed{path}: {e}")
            self.esdf, self.esdf_scene = None, None
            return False

    def _esdf_costs(self, candidate_actions, pose, critic_np=None, y_sign=None):
        """The candidate trajectory of the object is transformed into the world frame to query the ESDF, and two Torch tensors representing (pen, d_min) are returned; if it is not available, (None, None) is returned.

During the first invocation, it is optional to perform a \"symbol self-check\": the critic in NavDP is trained using ESDF privilege information.
Therefore, candidates with a high critic (= safe) should have a lower degree of geometric occlusion.
Compare using corr(critic, -pen) under the two hypotheses of y_sign=+1 / -1, and adopt the one with the significantly larger value.
        """
        if self.esdf is None or pose is None or not _HAS_ESDF_LIB:
            return None, None
        if y_sign is None:
            y_sign = self.esdf_y_sign
        try:
            agent_xy = np.array([pose[0], pose[1]], dtype=np.float64)
            fwd_xy = np.array([pose[2], pose[3]], dtype=np.float64)
            right_xy = np.array([pose[4], pose[5]], dtype=np.float64)
            traj_np = candidate_actions.detach().cpu().numpy().astype(np.float64)

            def _pen(y_sign):
                p, dm, _ = esdf_query.traj_penalty(
                    self.esdf, traj_np, agent_xy, fwd_xy, right_xy,
                    y_sign=y_sign, tau=self.esdf_tau,
                    soft=self.esdf_soft, densify=self.esdf_densify,
                    n_pts=self.esdf_npts)
                return p, dm

            pen, dmin = _pen(y_sign)

            # ---- Symbol self-check (average of the first N samples, high noise per single sample)----
            # Counted only when "pen is discriminable under both symbol types", to avoid mistakenly treating nan as a conclusion when std=0.
            if self.esdf_selfcheck_n < self.esdf_selfcheck_max and critic_np is not None:
                try:
                    c = np.asarray(critic_np, dtype=np.float64).reshape(-1)
                    pen_flip, dmin_flip = _pen(-y_sign)
                    if (float(np.std(pen)) > 1e-9 and float(np.std(pen_flip)) > 1e-9
                            and float(np.std(c)) > 1e-9):
                        r_cur = float(np.corrcoef(c, -pen)[0, 1])
                        r_flip = float(np.corrcoef(c, -pen_flip)[0, 1])
                        self._sc_cur.append(r_cur)
                        self._sc_flip.append(r_flip)
                        self.esdf_selfcheck_n += 1
                        if self.esdf_selfcheck_n % 20 == 0:
                            mc, mf = float(np.mean(self._sc_cur)), float(np.mean(self._sc_flip))
                            ok = mc >= mf
                            print(f"[esdf] Symbol self-check  n={self.esdf_selfcheck_n:3d}  "
                                  f"y_sign={y_sign:+.0f}: corr(critic,-pen)={mc:+.3f} "
                                  f"vs reverse={mf:+.3f}  ->  "
                                  f"{'Current symbol is correct' if ok else '★Symbol may be reversed (suggest WB_ESDF_Y_SIGN=%+.0f)' % (-self.esdf_y_sign)}"
                                  f"  |  d_min median {np.median(dmin):.3f} m  pen mean {np.mean(pen):.3f}")
                except Exception as e:
                    print(f"[esdf] Self-check failed: {e}")
                    self.esdf_selfcheck_n = self.esdf_selfcheck_max

            # ---- Diagnostic logging (first few calls, for offline visualization to verify symbols and geometry)----
            if ESDF_DUMP and self._dump_n < int(os.environ.get("WB_ESDF_DUMP_N", "3")):
                try:
                    os.makedirs("/tmp/esdf_dump", exist_ok=True)
                    _dd = "/tmp/esdf_dump/%s_%02d.npz" % (self.esdf_scene or "unknown", self._dump_n)
                    np.savez_compressed(
                        _dd, traj=traj_np.astype(np.float32),
                        critic=np.asarray(critic_np, dtype=np.float32).reshape(-1),
                        pose=np.asarray(pose, dtype=np.float64),
                        pen=pen.astype(np.float32), dmin=np.asarray(dmin, dtype=np.float32))
                    self._dump_n += 1
                    print(f"[esdf] Diagnostic data logged -> {_dd}")
                except Exception as e:
                    print(f"[esdf] Logging failed: {e}")

            self.esdf_stats["n"] += 1
            self.esdf_stats["dmin_mean"] = float(np.mean(dmin))
            self.esdf_stats["pen_mean"] = float(np.mean(pen))
            return (torch.from_numpy(pen).float().to(self.device),
                    torch.from_numpy(dmin).float().to(self.device))
        except Exception as e:
            print(f"[esdf] Cost calculation failed: {e}")
            return None, None

    @torch.no_grad()
    def plan_best_action(self, obs_history, depth_history, goal_image=None, num_candidates=64,
                         stop_threshold=0.5, mode="value_head", pose=None, dist_to_goal=None,
                         goal_point=None, goal_mode="image",
                         obs_history_wm=None, goal_image_wm=None):
        """ImageGoal dual-brain fusion planning.

        pose: [x, z, fwd_x, fwd_z, right_x, right_z] (habitat world frame, x-z plane),
              provided by client; required only in ESDF-related modes. Falls back to original behavior if missing.
        dist_to_goal: current distance to goal (meters), provided by client; used only to decide "whether to allow zero-translation candidates".
        goal_point: [gx, gy] (relative target position in the **body frame**: gx=forward component, gy=lateral component),
                    corresponding to the official `goal = np.stack((goal_x, goal_y, 0), axis=1)` (navdp_server.py:78).
        goal_mode: "image" (default, official imagegoal) / "point" (PointGoal ablation, used to separate
                   the "target direction inference" and "control" problems) / "ip" (graph + point).
        obs_history_wm / goal_image_wm: **World Model-specific** inputs (stretch preprocessing, consistent with LeWM training).
                   When set to None, fallback to using obs_history / goal_image (previous behavior, which will result in distributions outside the latent state space).
        """
        B, H_len, C, H, W = obs_history.shape
        
        obs_nav_np = obs_history.permute(0, 1, 3, 4, 2).cpu().numpy()
        depth_nav_np = depth_history[:, -1].permute(0, 2, 3, 1).cpu().numpy()

        # ---- Target mode: point (for ablation; same as official navdp_server.py:78: (gx, gy, 0)) ----
        gp_t = None
        if goal_mode == "point" and goal_point is not None:
            gp = np.asarray(goal_point, dtype=np.float32).reshape(1, 2)
            gp_t = np.concatenate([gp, np.zeros((1, 1), dtype=np.float32)], axis=1)  # (1,3)

        # ---- Target mode: pred / predgate (server predicts the relative position of the target from two images itself; no ground truth is used in testing) ----
        # Freeze imagegoal fusion token -> DirReadout -> (forward, right) meters
        # Convention consistent with §9 empirical results: feed (gx, gy) = (forward, -right) to predict_pointgoal_action
        # predgate: when sigma > tau, **do not take over**, fall back to imagegoal — because estimation is unreliable when the target is outside the field of view
        # (offline experiment: error 42.9° when |bearing|>70°; only 4–6° when <=45°).
        self._dir_pred = None
        self._dir_sigma = None
        if goal_mode in ("pred", "predgate"):
            if self.dir_head is None:
                print("[dir_head] goal_mode=%s but reader not loaded -> degrade to image" % goal_mode)
            elif goal_image is None:
                print("[dir_head] goal_mode=%s but no goal image -> degrade to image" % goal_mode)
            else:
                try:
                    with torch.no_grad():
                        x6 = torch.cat([goal_image.to(self.device),
                                        obs_history[:, -1].to(self.device)], dim=1)  # (B,6,224,224)
                        tk = self.navdp.image_encoder.imagegoal_encoder \
                              .get_intermediate_layers(x6)[0].mean(dim=1)             # (B,384)
                        mu_o, sg_o = self.dir_head.predict(tk)
                    fr = mu_o[0].detach().cpu().numpy().astype(np.float32)
                    sg = None if sg_o is None else float(sg_o[0].detach().cpu())
                    self._dir_pred = (float(fr[0]), float(fr[1]))
                    self._dir_sigma = sg
                    if goal_mode == "predgate" and sg is not None \
                            and self.dir_tau > 0 and sg > self.dir_tau:
                        self._dir_gate_skip = True          # Do not take over -> gp_t remains None
                    else:
                        self._dir_gate_skip = False
                        gp = np.array([[float(fr[0]), float(self.dir_sign) * -float(fr[1])]],
                                      dtype=np.float32)
                        gp_t = np.concatenate([gp, np.zeros((1, 1), dtype=np.float32)], axis=1)
                except Exception as e:
                    print("[dir_head] Inference failed: %r" % (e,))

        # ---- Target modality: mem (location memory / VPR retrieval) ----
        # Encode the current **rendered frame** into the database at each step (with world pose); retrieve "have you been to that target location?" using the goal graph;
        # Match → target point = world position of that frame in memory → pass to predict_pointgoal_action.
        # Only use the pose already passed by the client (x,z,fwd,right); do not use any ground truth.
        self._dir_gate_skip = False
        if goal_mode == "mem":
            if goal_image is None or pose is None:
                print("[mem] goal_mode=mem but missing goal graph or pose -> fall back to image")
            else:
                try:
                    with torch.no_grad():
                        enc = self.navdp.rgbd_encoder.rgb_model
                        if self._mem_gfeat is None:
                            zg = enc.get_intermediate_layers(goal_image.to(self.device))[0]
                            g = zg.mean(dim=1)[0].detach().cpu().numpy().astype(np.float32)
                            self._mem_gfeat = g / max(float(np.linalg.norm(g)), 1e-9)
                        zc = enc.get_intermediate_layers(obs_history[:, -1].to(self.device))[0]
                        fc = zc.mean(dim=1)[0].detach().cpu().numpy().astype(np.float32)
                    fc = fc / max(float(np.linalg.norm(fc)), 1e-9)
                    self._mem_push(fc, float(pose[0]), float(pose[1]))
                    tgt = self._mem_pick(pose)
                    if tgt is not None:
                        px, pz, s, dcur, j = tgt
                        dx = px - float(pose[0])
                        dz = pz - float(pose[1])
                        f = dx * float(pose[2]) + dz * float(pose[3])
                        r = dx * float(pose[4]) + dz * float(pose[5])
                        gp = np.array([[f, self.mem_sign * r]], dtype=np.float32)
                        gp_t = np.concatenate([gp, np.zeros((1, 1), dtype=np.float32)], axis=1)
                        self.mem_trigger += 1
                        self._mem_info = dict(s=s, dcur=dcur, j=j, n=len(self.mem_M),
                                              f=f, r=r, triggered=True)
                except Exception as e:
                    print("[mem] Inference failed: %r" % (e,))

        if gp_t is not None:
            all_trajectory, critic_values, _, _ = self.navdp.predict_pointgoal_action(
                gp_t, obs_nav_np, depth_nav_np, sample_num=num_candidates
            )
            self._goal_mode_used = ("pred" if goal_mode == "pred" else
                                    "mem" if goal_mode == "mem" else "point")
        elif goal_mode == "ip" and goal_point is not None and goal_image is not None:
            goal_image_np = goal_image.permute(0, 2, 3, 1).cpu().numpy()
            all_trajectory, critic_values, _, _ = self.navdp.predict_ip_action(
                gp_t, goal_image_np, obs_nav_np, depth_nav_np, sample_num=num_candidates
            )
            self._goal_mode_used = "ip"
        elif goal_image is not None:
            goal_image_np = goal_image.permute(0, 2, 3, 1).cpu().numpy()
            all_trajectory, critic_values, _, _ = self.navdp.predict_imagegoal_action(
                goal_image_np, obs_nav_np, depth_nav_np, sample_num=num_candidates
            )
            self._goal_mode_used = "image"
        else:
            all_trajectory, critic_values, _, _ = self.navdp.predict_nogoal_action(
                obs_nav_np, depth_nav_np, sample_num=num_candidates
            )
            self._goal_mode_used = "nogoal"
            
        candidate_actions = torch.from_numpy(all_trajectory[0]).float().to(self.device)
        
        max_critic_score = float(critic_values.max())

        # ---- Visited memories / trajectories: first record the current pose (placed before the pure fast path to ensure accumulation in any mode) ----
        self._note_pose(pose)
        self._track_pose(pose)

        # ---- Conditional exit (stuck recovery, reactive): enabled only in *_recover mode ----
        # When stuck, do not follow candidate selection; directly return a "turn in place" trajectory to force disengagement.
        if mode.endswith("_recover"):
            # ★ First check whether it is in the "Maintain Recovery" phase: MPC executes only the first control input per step (0.15 s),
            #   single-step recovery can only turn about 4.3°, and it is tightened back by NavDP on the next frame (experimentally confirmed to be completely ineffective)
            #   → Must hold for several steps to let the steering accumulate.
            if self.recover_left > 0:
                self.recover_left -= 1
                return self._make_recovery_traj(), False, max_critic_score
            if self.recover_cooldown > 0:
                self.recover_cooldown -= 1
            else:
                _stuck, _net = self._is_stuck()
                if _stuck:
                    self.recover_left = RECOVER_HOLD
                    self.recover_cooldown = self.recover_cool_max
                    self.recover_triggered += 1
                    # ★ Lock the recovery direction in world coordinates: take the "rightward" direction at the trigger instant × left-right alternating sign
                    _sgn = 1.0 if (self.recover_triggered % 2 == 1) else -1.0
                    _r = np.asarray(self.last_right, dtype=np.float64)
                    self.recover_dir = (_sgn * _r).tolist()
                    if RECOVER_DEBUG:
                        print("[recover] ★Stuck detection (%d steps net displacement %.2f m < %.2f m, ratio %.2f)"
                              " → Maintain heading in world direction (%.2f, %.2f) for %d steps straight ahead (this episode, %dth time)" % (
                                  self.recover_win, _net, self.recover_dnet, self.last_ratio,
                                  RECOVER_HOLD, self.recover_dir[0], self.recover_dir[1],
                                  self.recover_triggered))
                    return self._make_recovery_traj(), False, max_critic_score

        # ---- Exploration perturbation (novel, condition-triggered): when stuck, switch to "novelty selection"----
        # Difference from recover: no trajectory synthesis, no intervention per step —— only on those steps where stuck is detected,
        # replace "which candidate to choose" from critic/vh with one pointing toward an unexplored direction (with informational perturbation).
        self.stuck_novel = False
        if mode.endswith("_novel"):
            _st, _net = self._is_stuck()
            self.stuck_novel = bool(_st)
            if _st and NOVEL_DEBUG:
                print("[novel] ★Stuck detection (%d steps net displacement %.2f m < %.2f m) → this time use novelty selection (track=%d steps)"
                      % (self.recover_win, _net, self.recover_dnet, len(self.track)))

        # ---- Degradation candidate mask: Candidates with end-point xy norm < MIN_TRANSL are treated as "zero translation" (official pure rotation trajectory)----
        # Select this → all MPC references become (0,0) → output (v,w)=(0,0) → agent completely freezes (confirmed main cause of freeze in tests)
        _cv_np = np.asarray(critic_values).reshape(-1).astype(np.float64)
        _tr_np = candidate_actions[:, -1, :2].detach().cpu().numpy().astype(np.float64)
        _trans = np.linalg.norm(_tr_np, axis=1)                     # (N,) End-point displacement (m)
        _moving = _trans >= MIN_TRANSL
        _near = (dist_to_goal is not None) and (float(dist_to_goal) < NEAR_GOAL)
        _allow_filter = (not _near) and bool(_moving.any())

        # ---- pure fast path: pure NavDP selects trajectories only based on its own critic, no world model required ----
        # Equivalent to the pure branch below final (argmax critic), but omits the entire WM rollout,
        # significantly reducing the handshake time for the pure baseline; does not affect behavior of other modes such as value_head.
        if mode == "pure":
            idx = int(np.argmax(_cv_np))
            return candidate_actions[idx], False, max_critic_score

        # ---- pure_noturn: pure + "do not select zero translation candidates when away from the goal"----
        # Only this point is changed; otherwise identical to pure, facilitating clear A/B effect comparison.
        if mode == "pure_noturn":
            if _allow_filter:
                _cv = np.where(_moving, _cv_np, -np.inf)
                idx = int(np.argmax(_cv))
                if TRANS_DEBUG:
                    print("[noturn] Filtered out %d/%d zero translation candidates (end-point displacement < %.2fm), selected #%d (end-point %.2fm)"
                          % (int((~_moving).sum()), len(_moving), MIN_TRANSL, idx, _trans[idx]))
            else:
                idx = int(np.argmax(_cv_np))
                if TRANS_DEBUG:
                    print("[noturn] Unfiltered (dist_to_goal=%s near goal=%s) → equivalent to pure"
                          % (dist_to_goal, _near))
            return candidate_actions[idx], False, max_critic_score

        # ---- ESDF geometric traversability cost (does not depend on the world model, computed independently of WM rollout)----
        # mode name ending with "_n" -> use the opposite y_sign (specifically for A/B testing whether the body coordinate sign is reversed)
        _flip = mode.endswith("_n") and mode[:-2] in ("critic_esdf", "value_head_esdf")
        esdf_y_sign = (-self.esdf_y_sign) if _flip else self.esdf_y_sign
        esdf_pen, esdf_dmin = self._esdf_costs(candidate_actions, pose,
                                               critic_np=critic_values, y_sign=esdf_y_sign)

        # ---- Visited memory cost (stuck recovery; does not depend on ESDF / world model)----
        revisit_cost = self._revisit_costs(candidate_actions, pose)
        # ---- Novelty cost (exploration perturbation; opposite polarity to revisit, larger distance = more novel)----
        novel_cost = self._novelty_costs(candidate_actions, pose)

        # 2. System 2 latent space inference
        #   ★ Must use "world model-specific" input (stretch preprocessing) — see the description in wb_process_image_wm.
        wm_history_len = 3
        _obs_wm_src = obs_history_wm if obs_history_wm is not None else obs_history
        _Bw = _obs_wm_src.shape[0]
        obs_wm = self.transform_wm(
            _obs_wm_src[:, -wm_history_len:].reshape(-1, C, H, W)
        ).view(_Bw, wm_history_len, C, H, W)
        actions_padded = F.pad(candidate_actions, (0, 13))
        info = {"pixels": obs_wm.unsqueeze(1).expand(-1, num_candidates, -1, -1, -1, -1)}
        info = self.world_model.rollout(info, actions_padded.unsqueeze(0), history_size=3)
        z_futures = info["predicted_emb"][0]   # (num_candidates, T, 192)

        # 3. Latent space cost calculation: compute both "value head cost" and "old cost" simultaneously, facilitating mode switching
        rollout_step = 6
        step_idx = min(rollout_step, z_futures.shape[1] - 1)
        z_short = z_futures[:, step_idx, :]                         # (num_candidates, 192)
        # goal latent state (follow the correct encode path, pass through projector)
        _goal_src = goal_image_wm if goal_image_wm is not None else goal_image
        goal_wm = self.transform_wm(_goal_src).to(self.device)      # (1,3,H,W)
        goal_info = self.world_model.encode({"pixels": goal_wm.unsqueeze(1)})  # (1,1,3,H,W)
        z_goal = goal_info["emb"][0, 0]                             # (192,)
        z_goal_exp = z_goal.unsqueeze(0).expand(num_candidates, -1)
        if self.value_head is not None and goal_image is not None:
            vh_cost = self.value_head(z_short, z_goal_exp)          # remaining distance to goal, smaller is better
        else:
            vh_cost = None
        # === ③ Variant A: Multi-step lookahead value head cost (inference phase, no retraining required) ===
        vh_cost_multi = None
        if self.value_head is not None and goal_image is not None:
            vh_cost_multi = score_value_head_multi(self.value_head, z_futures, z_goal_exp,
                                                  steps=(3, 6, 9, 12), agg="mean")
        # === ③ Variant B: Directional Feature-Enhanced Value Head Cost (requires WB_VH_DIR_CKPT to load GoalValueHeadDir)===
        vh_cost_dir = None
        if self.value_head_dir is not None and goal_image is not None:
            _dir = dir_feat_from_rollout(z_futures, step_idx)
            vh_cost_dir = self.value_head_dir(z_short, z_goal_exp, _dir)
        # Old cost (smoothness + 10*|z_final - z_goal|)
        step_diff = torch.norm(z_futures[:, 1:, :] - z_futures[:, :-1, :], p=2, dim=-1)
        smoothness_costs = step_diff.mean(dim=-1)
        dist_costs = torch.zeros(num_candidates, device=self.device)
        if goal_image is not None:
            z_final_preds = z_futures[:, -1, :]
            dist_costs = torch.norm(z_final_preds - z_goal, p=2, dim=-1)
        sm_mean, sm_std = smoothness_costs.mean(), smoothness_costs.std() + 1e-6
        dt_mean, dt_std = dist_costs.mean(), dist_costs.std() + 1e-6
        old_cost = (smoothness_costs - sm_mean) / sm_std + 10.0 * (dist_costs - dt_mean) / dt_std

        # ==========================================================
        # Joint dual-system decision: selected according to mode (aligned with the four strategies in open-loop cmp_valuehead.py)
        # ==========================================================
        navdp_critic_scores = torch.from_numpy(critic_values.copy()).float().to(self.device).view(-1)
        TOP_K = 8
        _, safe_indices = torch.topk(navdp_critic_scores, TOP_K)

        def _pick(cost_vec, within_topk):
            if cost_vec is None:
                cost_vec = old_cost
            cost_vec = cost_vec.view(-1)
            if within_topk:
                sub = cost_vec[safe_indices]
                return int(safe_indices[int(torch.argmin(sub))])
            return int(torch.argmin(cost_vec))

        # ---- Fusion cost: z-score(residual distance of value head) + mu * z-score(degree of geometric obstacle proximity) ----
        # Both terms are "lower is better". When the geometric term is missing or degenerate (identical values), it automatically degenerates to pure VH.
        esdf_usable = (esdf_pen is not None) and float(esdf_pen.std()) > 1e-9
        fused_cost = None
        if esdf_usable:
            base = vh_cost.detach().cpu().numpy() if vh_cost is not None else esdf_pen.detach().cpu().numpy()
            fused = esdf_query.fuse_cost(base, esdf_pen.detach().cpu().numpy(), mu=self.esdf_mu)
            fused_cost = torch.from_numpy(np.asarray(fused, dtype=np.float32)).to(self.device)

        # ---- Availability and fusion of visited memory cost (independent of ESDF)----
        rev_usable = (revisit_cost is not None) and float(revisit_cost.std()) > 1e-9
        novel_usable = (novel_cost is not None) and float(novel_cost.std()) > 1e-9
        fused_revisit = None
        if rev_usable:
            base_r = vh_cost.detach().cpu().numpy() if vh_cost is not None \
                else revisit_cost.detach().cpu().numpy()
            fr = esdf_query.fuse_cost(base_r, revisit_cost.detach().cpu().numpy(),
                                      mu=self.revisit_mu)
            fused_revisit = torch.from_numpy(np.asarray(fr, dtype=np.float32)).to(self.device)

        base_mode = mode[:-2] if _flip else mode
        # The *_recover suffix is only a marker for the above "conditional exit"; when falling into the selection logic, follow the base mode.
        if base_mode.endswith("_recover"):
            base_mode = base_mode[: -len("_recover")]
        if base_mode == "pure":
            final_best_idx = int(torch.argmax(navdp_critic_scores))
        elif base_mode == "pure_noturn":
            # For pure + away-from-goal, do not select the "zero translation" candidate (see MIN_TRANSL comments for details).
            if _allow_filter:
                _cv = np.where(_moving, _cv_np, -np.inf)
                final_best_idx = int(np.argmax(_cv))
            else:
                final_best_idx = int(torch.argmax(navdp_critic_scores))
        elif base_mode == "value_head_noturn":
            # For value_head + away-from-goal, do not select the "zero translation" candidate.
            _c = vh_cost
            if _allow_filter and vh_cost is not None:
                _c = vh_cost.clone()
                _c[~torch.from_numpy(_moving).to(self.device)] = float("inf")
            final_best_idx = _pick(_c, within_topk=True)
        elif base_mode == "value_head":
            final_best_idx = _pick(vh_cost, within_topk=True)
        elif base_mode == "value_head_multi":
            # ③ Variant A: Multi-step lookahead (mitigating single-point deviation)
            final_best_idx = _pick(vh_cost_multi, within_topk=True)
        elif base_mode == "value_head_dir":
            # ③ Variant B: Directional Feature-Enhanced Value Head (whether moving toward or away from the goal)
            final_best_idx = _pick(vh_cost_dir, within_topk=True)
        elif base_mode == "value_head64":
            final_best_idx = _pick(vh_cost, within_topk=False)
        elif base_mode == "old_cost":
            final_best_idx = _pick(old_cost, within_topk=True)
        elif base_mode == "old_cost64":
            final_best_idx = _pick(old_cost, within_topk=False)
        # ---- Added: Usage with geometric traversability (ESDF) ----
        elif base_mode == "critic_esdf":
            # Pure geometric safety priority (within critic Top-8), completely ignoring the world model.
            final_best_idx = _pick(esdf_pen, within_topk=True) if esdf_usable else _pick(vh_cost, within_topk=True)
        elif base_mode == "critic_esdf64":
            # Select the geometrically safest path among all candidates.
            final_best_idx = _pick(esdf_pen, within_topk=False) if esdf_usable else _pick(vh_cost, within_topk=False)
        elif base_mode == "critic_rand8":
            # ★ Control experiment: **Randomly** select one path within critic Top-8.
            # Used to separate the two interpretations: "geometric information is effective" vs. "simply no longer always selecting the critic's first-ranked path."
            # (/step has already called manual_seed per seed, so this randomness is also reproducible here.)
            final_best_idx = int(safe_indices[int(torch.randint(len(safe_indices), (1,)).item())])
        elif base_mode == "value_head_esdf":
            # ★ Main experiment: Value head + geometric safety (within critic Top-8)
            final_best_idx = _pick(fused_cost, within_topk=True) if fused_cost is not None else _pick(vh_cost, within_topk=True)
        elif base_mode == "value_head_esdf64":
            final_best_idx = _pick(fused_cost, within_topk=False) if fused_cost is not None else _pick(vh_cost, within_topk=False)
        # ---- Added: Stuck recovery (visited memory) ----
        elif base_mode == "critic_revisit":
            # Within critic Top-8, select the path that "looks back the least" (pure memory, ignoring world model/geometry).
            final_best_idx = _pick(revisit_cost, within_topk=True) if rev_usable else _pick(vh_cost, within_topk=True)
        elif base_mode == "value_head_revisit":
            # ★ Stuck recovery main experiment: World model + look-back penalty
            final_best_idx = _pick(fused_revisit, within_topk=True) if fused_revisit is not None else _pick(vh_cost, within_topk=True)
        elif base_mode == "revisit_only":
            # Select the path that looks back the least among all candidates (the most aggressive version, used to measure the upper bound of memory itself).
            final_best_idx = _pick(revisit_cost, within_topk=False) if rev_usable else _pick(vh_cost, within_topk=False)
        # ---- Added: Exploration perturbation (novel, conditionally triggered) ----
        elif base_mode == "pure_novel":
            # When stuck: select the highest novelty (safety guaranteed within critic Top-8); normally: critic argmax
            if getattr(self, "stuck_novel", False) and novel_usable:
                final_best_idx = _pick(-novel_cost, within_topk=True)
            else:
                final_best_idx = int(torch.argmax(navdp_critic_scores))
        elif base_mode == "value_head_novel":
            # When stuck: select novelty (highest, within critic Top-8); normally: select value_head
            if getattr(self, "stuck_novel", False) and novel_usable:
                final_best_idx = _pick(-novel_cost, within_topk=True)
            else:
                final_best_idx = _pick(vh_cost, within_topk=True)
        # ---- Added: critic ranking probe (to measure the effect curve of "relaxed greedy")----
        # mode = critic_rank2 / critic_rank3 / critic_rank5 ... directly take the Rth-ranked critic
        elif base_mode.startswith("critic_rank"):
            _r = 2
            _suf = base_mode[len("critic_rank"):]
            if _suf.isdigit():
                _r = max(1, int(_suf))
            _order = torch.argsort(navdp_critic_scores, descending=True)
            final_best_idx = int(_order[min(_r - 1, len(_order) - 1)])
        else:
            final_best_idx = _pick(vh_cost, within_topk=True)

        # NavDP does not have a stop semantics: the original `all_values.max() < stop_threshold` is "spinning in place to save itself",
        # and the official imagegoal default threshold is -3.0; in practice, the critic range (approximately -0.6~-0.09) hardly triggers it. Here it always returns False.
        return candidate_actions[final_best_idx], False, max_critic_score

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir) 
sys.path.append(_os.path.join(_ROOT, "code", "navdp_lib"))
sys.path.append(_os.path.join(_ROOT, "code", "lewm_lib"))

from policy_network import NavDP_Policy
from jepa import JEPA
from module import ARPredictor, Embedder, MLP
from stable_pretraining.backbone.utils import vit_hf

app = Flask(__name__)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
planner = None

memory_buffer = {'rgb': [], 'depth': [], 'rgb_wm': []}
goal_image_tensor = None
goal_image_wm_tensor = None      # World model-specific target map (stretch preprocessing, consistent with LeWM training)

def load_full_system():
    print("🧠 Awakening dual-brain server...")
    # Fix 1: use 16 for temporal_depth (the checkpoint has 16 layers; previously, 8 layers silently discarded half of them).
    sys1 = NavDP_Policy(image_size=224, memory_size=8, predict_size=24, temporal_depth=16, heads=8, token_dim=384).to(device)
    ckpt1 = torch.load(_os.path.join(_W, "navdp-cross-modal.ckpt"), map_location=device)
    sd1 = {k.replace('model.', '').replace('rgbd_encoder.rgb_', 'rgbd_encoder.rgb_model.').replace('rgbd_encoder.depth_', 'rgbd_encoder.depth_model.'): v for k, v in ckpt1.get('state_dict', ckpt1).items()}
    sys1.load_state_dict(sd1, strict=False)

    latent_dim = 192
    encoder = vit_hf(model_name="vit_tiny_patch14_224", patch_size=14, pretrained=False).to(device)
    action_enc = Embedder(input_dim=16, smoothed_dim=10, emb_dim=latent_dim).to(device)
    predictor = ARPredictor(num_frames=3, depth=6, heads=16, mlp_dim=2048, input_dim=latent_dim, hidden_dim=latent_dim).to(device)
    # Fix: projector/pred_proj must match the deployed ckpt (tested: ckpt is LayerNorm).
    # Previously, passing norm_fn=None caused the MLP to degenerate internally to Identity; the trained LayerNorm affine was silently discarded with strict=False,
    # leading inference latent space distribution to deviate from training. Here nn.LayerNorm is explicitly used, and no missing/unexpected warnings occur when reloading ckpt.
    projector = MLP(input_dim=192, hidden_dim=2048, output_dim=latent_dim, norm_fn=nn.LayerNorm).to(device)
    pred_proj = MLP(input_dim=latent_dim, hidden_dim=2048, output_dim=latent_dim, norm_fn=nn.LayerNorm).to(device)
    sys2 = JEPA(encoder, predictor, action_enc, projector, pred_proj).to(device)
    
    # Allowing WB_WM_CKPT to overwrite world model weights; if this variable is not set, it equals the original path with unchanged behavior.
    _wm_ckpt = os.environ.get("WB_WM_CKPT", _os.path.join(_W, "lewm_epoch_10_object.ckpt"))
    print(f"[WM] loading world model checkpoint: {_wm_ckpt}", flush=True)
    ckpt2 = torch.load(_wm_ckpt, map_location=device)
    sys2.load_state_dict({k.replace('model.', ''): v for k, v in (ckpt2.state_dict() if hasattr(ckpt2, 'state_dict') else ckpt2.get("state_dict", ckpt2)).items()}, strict=False)
    
    # Loading value head: defaults to the rollout version (fixes training/inference latent space misalignment, paired with the fixed norm_fn=LayerNorm).
    # To revert to the true-frame version, override with the WB_VH_CKPT environment variable to value_head_weights.pt.
    _vh_ckpt = os.environ.get(
        "WB_VH_CKPT",
        _os.path.join(_W, "value_head_rollout_weights.pt"))
    print(f"[VH] loading value head: {_vh_ckpt}", flush=True)
    vh = GoalValueHead().to(device)
    vh_ck = torch.load(_vh_ckpt, map_location=device)
    vh.load_state_dict(vh_ck["head"])
    vh.eval()
    dist_mean = float(vh_ck["dist_mean"])
    dist_std = float(vh_ck["dist_std"])
    print(f"🎯 Value head loaded (dist_mean={dist_mean:.2f}, dist_std={dist_std:.2f})")
    
    # ③ Variant B: Directional feature enhancement for value head (optional; if WB_VH_DIR_CKPT is not set, value_head_dir=None)
    vh_dir = None
    _vh_dir_ckpt = os.environ.get("WB_VH_DIR_CKPT", None)
    if _vh_dir_ckpt is not None:
        print(f"[VH-DIR] loading direction-augmented value head: {_vh_dir_ckpt}", flush=True)
        _vd = GoalValueHeadDir().to(device)
        _vd_ck = torch.load(_vh_dir_ckpt, map_location=device)
        _vd.load_state_dict(_vd_ck["head"])
        _vd.eval()
        vh_dir = _vd
        print(f"🎯 Directional Value Head loaded (dist_mean={float(_vd_ck['dist_mean']):.2f})")
    
    return DualBrainPlanner(sys1.eval(), sys2.eval(), value_head=vh, value_head_dir=vh_dir,
                            dist_mean=dist_mean, dist_std=dist_std, device=device)

@app.route('/reset', methods=['POST'])
def reset_episode():
    global memory_buffer, goal_image_tensor, goal_image_wm_tensor
    memory_buffer = {'rgb': [], 'depth': [], 'rgb_wm': []}

    file = request.files['goal_img']
    img_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)      # Maintain native resolution (client passes raw frames, no further pre-scaling)
    goal_224 = wb_process_image(img)                # NavDP: official letterbox + /255
    goal_image_tensor = torch.from_numpy(goal_224).permute(2, 0, 1).float().unsqueeze(0).to(device)
    goal_wm_224 = wb_process_image_wm(img)          # LeWM: stretch (consistent with training)
    goal_image_wm_tensor = torch.from_numpy(goal_wm_224).permute(2, 0, 1).float().unsqueeze(0).to(device)
    print(f"🔄 Memory reset, target image locked (input {img.shape[1]}x{img.shape[0]})")

    # Load ESDF by scene (geometric traversability).?scene=<id>&material=<replica|matterport|hssd>
    scene = request.args.get('scene')
    material = request.args.get('material', 'replica')
    if planner is not None:
        if scene:
            planner.load_esdf(material, scene)
        else:
            planner.esdf, planner.esdf_scene = None, None   # No scene specified -> ESDF-related mode falls back to original behavior
        planner.reset_episode_memory()   # Clear visited memory (new episode starts)
    return jsonify({"status": "success"})


import traceback
import logging

# Configure logging
logging.basicConfig(filename=_os.path.join(_ROOT, 'server_debug.log'), level=logging.DEBUG)

@app.route('/step', methods=['POST'])
def step():
    try:
        # ... (previous logic)
        global memory_buffer
        # 1. Receive image (native resolution, no stretching; preprocessing is handed over to the official letterbox pipeline)
        rgb_bytes = np.frombuffer(request.files['rgb'].read(), np.uint8)
        rgb = cv2.imdecode(rgb_bytes, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)          # (H,W,3) uint8, original aspect ratio
        rgb_224 = wb_process_image(rgb)                     # NavDP: letterbox + /255
        if _CALIB_A is not None:                            # Optional: pull rendered frame colors back to recording domain
            rgb_224 = np.clip(rgb_224 * _CALIB_A + _CALIB_B, 0.0, 1.0).astype(np.float32)
        rgb_t = torch.from_numpy(rgb_224).permute(2, 0, 1).float().contiguous()
        # ★ Dedicated to world model (stretch, consistent with LeWM training) — the two paths must be separated
        rgb_wm_224 = wb_process_image_wm(rgb)
        rgb_wm_t = torch.from_numpy(rgb_wm_224).permute(2, 0, 1).float().contiguous()

        # Depth: use official encoding (uint16 PNG, value = meters × 10000), to avoid misinterpretation of non-square maps
        depth_raw = request.files['depth'].read()
        depth_img = cv2.imdecode(np.frombuffer(depth_raw, np.uint8), cv2.IMREAD_UNCHANGED)
        dep_m = depth_img.astype(np.float32) / 10000.0      # -> meters
        dep_224 = wb_process_depth(dep_m)                   # letterbox + keep only 0.1–5 m
        depth_t = torch.from_numpy(dep_224).unsqueeze(0).float().contiguous()

        # 2. Memory queue maintenance (official: only for RGB queuing; when insufficient, **pad zeros at the front**, not copying the first frame)
        memory_buffer['rgb'].append(rgb_t)
        if len(memory_buffer['rgb']) > 8:
            memory_buffer['rgb'].pop(0)
        pad_len = 8 - len(memory_buffer['rgb'])
        hist_rgb = ([torch.zeros_like(rgb_t)] * pad_len + memory_buffer['rgb']) if pad_len > 0 \
            else memory_buffer['rgb']

        obs_h = torch.stack(hist_rgb).unsqueeze(0).to(device)

        # 2b. World model-specific memory queue (identical rules to above, only preprocessing differs)
        memory_buffer['rgb_wm'].append(rgb_wm_t)
        if len(memory_buffer['rgb_wm']) > 8:
            memory_buffer['rgb_wm'].pop(0)
        pad_len_wm = 8 - len(memory_buffer['rgb_wm'])
        hist_rgb_wm = ([torch.zeros_like(rgb_wm_t)] * pad_len_wm + memory_buffer['rgb_wm']) \
            if pad_len_wm > 0 else memory_buffer['rgb_wm']
        obs_h_wm = torch.stack(hist_rgb_wm).unsqueeze(0).to(device)
        # plan_best_action takes depth_history[:, -1] to obtain (B,1,H,W), so a 5-dimensional format (B,T,1,H,W) is required here
        depth_h = depth_t.unsqueeze(0).unsqueeze(0).to(device)   # The official implementation uses only the current-frame depth

        
        # 3. Dual-brain inference (mode is passed through via ?mode=, aligned with the open-loop four strategies: pure/value_head/value_head64/old_cost/old_cost64)
        mode = request.args.get('mode', 'value_head')
        # seed is passed through via ?seed=: under the same seed, the two modes retrieve **the same batch of 64 candidates**, forming paired comparisons
        seed = request.args.get('seed')
        if seed is not None:
            torch.manual_seed(int(seed))
        # Pose passing through (used only in ESDF-related modes): ?pose=x,z,fwd_x,fwd_z,right_x,right_z
        pose = None
        pose_s = request.args.get('pose')
        if pose_s:
            try:
                _v = [float(t) for t in pose_s.split(',')]
                if len(_v) == 6:
                    pose = _v
            except Exception:
                pose = None
        # Target distance passing through (used only in pure_noturn): ?dist=<meters>
        dist_q = None
        _ds = request.args.get('dist')
        if _ds:
            try:
                dist_q = float(_ds)
            except Exception:
                dist_q = None
        # Target mode and target point (for PointGoal ablation): ?goal_mode=point&goal=<gx>,<gy> (body coordinate system)
        goal_mode = request.args.get('goal_mode', 'image')
        goal_point = None
        _gs = request.args.get('goal')
        if _gs:
            try:
                _v = [float(t) for t in _gs.split(',')]
                if len(_v) == 2:
                    goal_point = _v
            except Exception:
                goal_point = None
        # Diagnostic-only: when goal_mode=pred, the client attaches the ground truth pg (gt_goal=forward, lateral) — **only print, never use**
        _gt_s = request.args.get('gt_goal')
        with torch.no_grad():
            pred_actions, is_stop, critic_score = planner.plan_best_action(
                obs_h, depth_h, goal_image=goal_image_tensor, stop_threshold=1, mode=mode,
                pose=pose, dist_to_goal=dist_q, goal_point=goal_point, goal_mode=goal_mode,
                obs_history_wm=obs_h_wm, goal_image_wm=goal_image_wm_tensor
            )
            pred_actions = pred_actions.cpu().numpy()

        if goal_mode in ("pred", "predgate") and planner._dir_pred is not None and _gt_s:
            try:
                _g = [float(t) for t in _gt_s.split(',')]
                _pa = np.degrees(np.arctan2(planner._dir_pred[1], planner._dir_pred[0]))
                _ga = np.degrees(np.arctan2(_g[1], _g[0]))
                _err = abs((_pa - _ga + 180.0) % 360.0 - 180.0)
                print("[dirprobe] mode=%s sigma=%s take=%s pred=(%.3f, %.3f) gt=(%.3f, %.3f) err_deg=%.1f"
                      % (goal_mode,
                         "na" if planner._dir_sigma is None else "%.2f" % planner._dir_sigma,
                         "N" if planner._dir_gate_skip else "Y",
                         planner._dir_pred[0], planner._dir_pred[1], _g[0], _g[1], _err), flush=True)
            except Exception:
                pass

        # Diagnostic-only (mem): the ground truth pg attached by the client (gt_goal=f, -r) **only for logs**.
        # d_gt = distance from current position to the ground truth target; d_tgt_true = distance from the **memory-retrieved target point** to the ground truth target
        # (the latter is a direct measure of "how accurate the retrieved target point is").
        if goal_mode == "mem" and planner._mem_info is not None and _gt_s and pose is not None:
            try:
                _g = [float(t) for t in _gt_s.split(',')]
                _f, _r = _g[0], -_g[1]                       # The client provides (f, -r).
                _gx = float(pose[0]) + _f * float(pose[2]) + _r * float(pose[4])
                _gz = float(pose[1]) + _f * float(pose[3]) + _r * float(pose[5])
                _mi = planner._mem_info
                _dgt = math.hypot(_f, _r)
                _px, _pz = planner.mem_p[_mi["j"]]
                _dtt = math.hypot(_px - _gx, _pz - _gz)
                print("[memprobe] take=%s s=%.4f s2=%.4f margin=%.4f selv=%.4f "
                      "n=%d d_now=%.2f d_mem=%.2f d_mem_to_goal=%.2f trig=%d"
                      % ("Y" if _mi.get("triggered") else "N", _mi["s"], _mi["s2"],
                         _mi["margin"], _mi["selv"], _mi["n"],
                         _dgt, _mi["dcur"], _dtt, planner.mem_trigger), flush=True)
            except Exception:
                pass
        
        # The official implementation does not apply any scaling (model output is used directly in meters). WB_TRAJ_SCALE defaults to 1.0 = aligned with the official version.
        scale = float(os.environ.get("WB_TRAJ_SCALE", "1.0"))
        trajectory_points = pred_actions * scale

        return jsonify({
            "trajectory": trajectory_points.tolist(),
            # The official NavDP API has only trajectory / all_trajectory / all_values, **no stop semantics**.
            # This is always False; the field is retained only for compatibility with old clients. Whether a round ends is determined by client/environment-side rules.
            "is_stop": False,
            "critic_score": float(critic_score)
        })

    except Exception as e:
        error_msg = traceback.format_exc()
        logging.error(f"Internal error: {error_msg}")
        return str(error_msg), 500


if __name__ == '__main__':
    planner = load_full_system()
    # The port can be specified by WB_PORT to facilitate parallel sharding across multiple instances (each instance bound to one GPU).
    _port = int(os.environ.get("WB_PORT", "8888"))
    print(f"🌐 The dual-brain HTTP server has been started, listening on port {_port}...")
    app.run(host='0.0.0.0', port=_port)
