"""
Closed-loop success/SPL evaluation aligned with the official NavDP protocol
(IsaacSim evaluation script + policy_agent preprocessing).

Protocol alignment:
1. Camera: resolution 480x270, hFOV 68° (consistent with the D435i internal parameters in traj_data); camera height is taken **per trajectory**
parquet's observation.camera_extrinsic z (calibrated using depth map cross-correlation: MAE 0.11 m / corr 0.98).
2. Observation: Send **native resolution** frames; letterboxing preprocessing is performed on the server (aligned with policy_agent.process_image).
3. Depth: Send a uint16 PNG according to the official encoding (value = meters × 10000).
4. Trajectory scale: no longer ×0.2 (server-side WB_TRAJ_SCALE defaults to 1.0; the model output is used directly as meters).
5. Control: MPC desired_v = v_max = w_max = 0.5 (the default --speed value in the official eval); integration step size 0.15 s
(Official sim.dt 0.01 × decimation 15).
6. Terminations (align with ImageNavTerminationsCfg in configs/tasks/wheeled_task.py):
Arrived = (dist < 1.0) and (actual speed < 0.5)
Stuck = Maximum displacement within the last 30 steps relative to the current position < 0.1 m
Timeout = 120 s → 800 steps
7. Metrics (aligned with eval_imagegoal_wheeled.py):
success = dist < 1.5 m at termination
   SPL     = clip(d0 / total distance, 0, 1) × success

Usage (requires a habitat environment; see README "Environment"):
  python -u wb_closedloop_eval.py
      --material replica --mode pure --port 8888 --episodes scene/traj,... \
      --out wb_results/xxx.json --trace
"""
import os
import glob
import sys
import argparse
import traceback
import json
import csv
from collections import deque
import cv2
import numpy as np
import requests
import quaternion
import pandas as pd

# ---- Path localization ----
import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
# --------------------------

sys.path.append(_os.path.join(_ROOT, "code", "navdp_lib"))
try:
    from utils_tasks.tracking_utils import MPC_Controller
except Exception:
    from tracking_utils import MPC_Controller

T_TRANSFORM = np.array([[1, 0, 0],
                        [0, 0, 1],
                        [0, -1, 0]], dtype=np.float32)

TRAJ_ROOT_BASE = _os.environ.get("NAVDP_TRAJ_ROOT", "<REPO_ROOT>/<DATA_ROOT>/traj_data")
ROOMMODEL_BASE = _os.environ.get("NAVDP_TRAJ_ROOT", "<REPO_ROOT>/<DATA_ROOT>/traj_data")
MAT_TAG = {"replica": "replica_d435i", "hssd": "hssd_d435i", "matterport": "matterport3d_d435i"}

# ---- Official alignment: camera / control / termination constants ----
CAM_RES = [270, 480]        # [H, W] of habitat; consistent with data 480x270 (16:9)
CAM_HFOV = 68.0             # Inverse calculation from data intrinsic parameters yields hFOV = 68.00°
CAM_H_DEFAULT = 1.25        # Fallback only when extrinsic cannot be read
DT = 0.15                   # Official control step size (s): sim.dt 0.01 × decimation 15
SPEED = 0.5                 # Official --speed default: desired_v = v_max = w_max = 0.5
ARRIVE_D = 1.0              # Termination reached: dist < 1.0 m
ARRIVE_V = 0.5              # Termination reached: speed < 0.5 m/s
STUCK_WIN = 30              # Stuck: window of 30 steps
STUCK_TH = 0.1              # Stuck: maximum displacement within the window < 0.1 m
TIMEOUT_S = 120.0           # Timeout 120 s
SUCCESS_D = 1.5             # Success criterion: dist < 1.5 m at termination


def robust_flatten(t):
    if isinstance(t, (list, tuple, np.ndarray)):
        out = []
        for x in t:
            out.extend(robust_flatten(x))
        return out
    return [float(t)]


def get_expert_poses(parquet_path):
    df = pd.read_parquet(parquet_path)
    poses = []
    for a in df['action']:
        mat = np.array(robust_flatten(a), dtype=np.float32).reshape(4, 4)
        poses.append(mat)
    return poses


def get_cam_h(parquet_path, default=CAM_H_DEFAULT):
    """Camera mounting height = translation z of observation.camera_extrinsic (calibrated and verified)."""
    try:
        df = pd.read_parquet(parquet_path)
        ce = np.array(robust_flatten(df['observation.camera_extrinsic'].iloc[0]), dtype=np.float32)
        h = float(ce.reshape(4, 4)[2, 3])
        if not np.isfinite(h) or h <= 0.02 or h > 3.0:
            return default
        return h
    except Exception:
        return default


# ---- Multi-material scene parsing (three roommodel layouts: Replica / MP3D / HSSD) ----
def resolve_scene(mat, room_root, scene):
    """Return (scene_id_or_mesh, navmesh_or_None, kind_tag).

    Replica: <scene>/habitat/mesh_semantic.ply   (+ .navmesh with same name)
    MP3D    : <scene>/<scene>.glb                 (+ same-name .navmesh, tiled, no habitat/ subdirectory)
HSSD: Flat shared pool scenes/<id>.scene_instance.json + objects/
-> Loaded via hssd-hab.scene_dataset_config.json (no navmesh in the library; needs to be reconstructed on-site)
    """
    if mat == "replica":
        mesh = os.path.join(room_root, scene, "habitat", "mesh_semantic.ply")
        if not os.path.exists(mesh):
            return None, None, "No mesh_semantic.ply"
        nm = mesh.replace(".ply", ".navmesh")
        if not os.path.exists(nm):
            nm = mesh.replace("mesh_semantic.ply", "info_semantic.navmesh")
        return mesh, (nm if os.path.exists(nm) else None), "ply"

    if mat == "matterport":
        mesh = os.path.join(room_root, scene, scene + ".glb")
        if not os.path.exists(mesh):
            return None, None, "None <scene>.glb"
        nm = os.path.join(room_root, scene, scene + ".navmesh")
        return mesh, (nm if os.path.exists(nm) else None), "glb"

    if mat == "hssd":
        cfg = os.path.join(room_root, "hssd-hab.scene_dataset_config.json")
        inst = os.path.join(room_root, "scenes", scene + ".scene_instance.json")
        if not os.path.exists(cfg):
            return None, None, "None hssd-hab.scene_dataset_config.json"
        if not os.path.exists(inst):
            return None, None, "No scenes/<id>.scene_instance.json"
        return scene, None, "hssd"

    return None, None, "Unknown Material %s" % mat


def setup_simulator(mesh_path, cam_h, navmesh=None, dataset_config=None):
    import habitat_sim
    backend_cfg = habitat_sim.SimulatorConfiguration()
    if dataset_config:
        # HSSD: Flat shared pool; scene instances must be loaded via scene_dataset_config.json.
        backend_cfg.scene_dataset_config_file = dataset_config
        backend_cfg.scene_id = mesh_path
    else:
        backend_cfg.scene_id = mesh_path

    rgb_sensor = habitat_sim.CameraSensorSpec()
    rgb_sensor.uuid = "color_sensor"
    rgb_sensor.sensor_type = habitat_sim.SensorType.COLOR
    rgb_sensor.resolution = list(CAM_RES)
    rgb_sensor.position = [0.0, float(cam_h), 0.0]
    rgb_sensor.hfov = CAM_HFOV

    depth_sensor = habitat_sim.CameraSensorSpec()
    depth_sensor.uuid = "depth_sensor"
    depth_sensor.sensor_type = habitat_sim.SensorType.DEPTH
    depth_sensor.resolution = list(CAM_RES)
    depth_sensor.position = [0.0, float(cam_h), 0.0]
    depth_sensor.hfov = CAM_HFOV

    agent_cfg = habitat_sim.AgentConfiguration()
    agent_cfg.sensor_specifications = [rgb_sensor, depth_sensor]

    sim = habitat_sim.Simulator(habitat_sim.Configuration(backend_cfg, [agent_cfg]))

    if navmesh is None:
        navmesh = mesh_path.replace('.ply', '.navmesh')
        if not os.path.exists(navmesh):
            navmesh = mesh_path.replace('mesh_semantic.ply', 'info_semantic.navmesh')
    loaded = bool(navmesh) and os.path.exists(navmesh) and sim.pathfinder.load_nav_mesh(navmesh)
    if not loaded:
        # The HSSD library does not contain the navmesh → rebuild on the fly (run only a small number of scenes, with acceptable cost)
        print("[nav] No navmesh, on-the-fly reconstruction (slower first time)...")
        try:
            sim.recompute_navmesh(sim.pathfinder, habitat_sim.NavMeshSettings())
            loaded = True
        except Exception as e:
            print("WARNING: Navmesh rebuild failed %s" % e)
    if not loaded:
        print("WARNING: NavMesh not loaded, collision constraints disabled")
    else:
        print(f"NavMesh loaded (camera height {cam_h:.3f}m, resolution {CAM_RES[1]}x{CAM_RES[0]}, hFOV {CAM_HFOV:g}°)")
    return sim


def encode_obs(sim):
    """Return (rgb_jpeg_bytes, depth_png_bytes). RGB native resolution; depth encoded in the official uint16 format (meters × 10000)."""
    obs = sim.get_sensor_observations()
    rgb = obs["color_sensor"][..., :3]
    _, rgb_enc = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    dep = np.asarray(obs["depth_sensor"], dtype=np.float32)
    dep = np.nan_to_num(dep, nan=0.0, posinf=0.0, neginf=0.0)
    dep_u16 = np.clip(dep * 10000.0, 0, 65535.0).astype(np.uint16)
    _, dep_enc = cv2.imencode('.png', dep_u16)
    return rgb_enc.tobytes(), dep_enc.tobytes(), rgb


def run_episode(sim, scene, traj_id, parquet_path, goal_bytes, server_url, mode,
                max_steps, trace_rows=None, dump_dir=None, arrive_d=ARRIVE_D,
                arrive_v=ARRIVE_V, timeout_s=TIMEOUT_S, success_d=SUCCESS_D,
                stuck_win=STUCK_WIN, stuck_th=STUCK_TH, seed_base=0, material="replica",
                send_pose=True, frame_dir=None, goal_mode="image", pg_mode=1):
    if frame_dir:
        os.makedirs(frame_dir, exist_ok=True)
    expert_poses = get_expert_poses(parquet_path)
    start_pose = expert_poses[0]
    goal_pose = expert_poses[-1]

    sim.reset()
    agent_state = sim.agents[0].get_state()

    parq_start_pos = start_pose[:3, 3]
    agent_state.position = T_TRANSFORM @ parq_start_pos
    rot_parq = start_pose[:3, :3]
    rot_world = T_TRANSFORM @ rot_parq @ T_TRANSFORM.T

    theta_pitch = -np.pi / 2.0
    R_local = np.array([[1, 0, 0],
                        [0, np.cos(theta_pitch), -np.sin(theta_pitch)],
                        [0, np.sin(theta_pitch), np.cos(theta_pitch)]], dtype=np.float32)
    agent_state.rotation = quaternion.from_rotation_matrix(rot_world @ R_local)
    agent_state.position = sim.pathfinder.snap_point(agent_state.position)
    sim.agents[0].set_state(agent_state)

    TRUE_GOAL = T_TRANSFORM @ goal_pose[:3, 3]
    cur = np.array(sim.agents[0].get_state().position)
    dist_start = float(np.linalg.norm(cur[[0, 2]] - TRUE_GOAL[[0, 2]]))

    # /reset Carry scene identifier: the server uses this to load the ESDF (geometric traversability) for the corresponding scene.
    requests.post(f"{server_url}/reset?scene={scene}&material={material}",
                  files={"goal_img": goal_bytes})

    prev = cur.copy()
    traj_len = 0.0
    last_dist = dist_start
    min_dist = dist_start
    speed = 0.0
    recent = deque(maxlen=stuck_win)   # Official lock window: records the most recent location
    recent.append(cur.copy())
    step = 0
    term = "running"
    max_steps = int(min(max_steps, np.ceil(timeout_s / DT)))

    for step in range(max_steps):
        rgb_b, dep_b, rgb_raw = encode_obs(sim)
        if dump_dir and step == 0:
            cv2.imwrite(os.path.join(dump_dir, f"obs_{scene}_{traj_id}.png"),
                        cv2.cvtColor(rgb_raw, cv2.COLOR_RGB2BGR))
            gimg = cv2.imdecode(np.frombuffer(goal_bytes, np.uint8), cv2.IMREAD_COLOR)
            cv2.imwrite(os.path.join(dump_dir, f"goal_{scene}_{traj_id}.png"), gimg)

        cur = np.array(sim.agents[0].get_state().position)
        dist = float(np.linalg.norm(cur[[0, 2]] - TRUE_GOAL[[0, 2]]))
        last_dist = dist

        if frame_dir:
            # Recording: Save one frame and burn the mode name / steps / distance to target into the image (to facilitate later composite comparison videos).
            _fr = cv2.cvtColor(rgb_raw, cv2.COLOR_RGB2BGR)
            _txt = "%s  |  step %d  |  dist_to_goal %.2f m" % (mode, step, dist)
            cv2.putText(_fr, _txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(_fr, _txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(os.path.join(frame_dir, "f%05d.jpg" % step), _fr,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])

        # Official Termination ①: Arrival (dist close enough and speed low enough)
        if (dist < arrive_d) and (speed < arrive_v) and step >= 5:
            term = "arrive"
            break

        try:
            _seed = int(seed_base) * 100000 + step
            # Pose passthrough (used only in ESDF-related modes on the server): agent world position + forward/right components in the x-z plane
            _q = "&dist=%.4f" % float(dist)
            try:
                _st = sim.agents[0].get_state()
                _fwd = quaternion.rotate_vectors(_st.rotation, np.array([0.0, 0.0, -1.0]))
                _rgt = quaternion.rotate_vectors(_st.rotation, np.array([1.0, 0.0, 0.0]))
                if send_pose:
                    _q += ("&pose=%.6f,%.6f,%.6f,%.6f,%.6f,%.6f" % (
                        float(_st.position[0]), float(_st.position[2]),
                        float(_fwd[0]), float(_fwd[2]),
                        float(_rgt[0]), float(_rgt[2])))
                # PointGoal ablation: relative position of the goal in the **local frame** (forward, lateral)
                # Align with official navdp_server.py:78's (goal_x, goal_y, 0) → here use (gx, gy)
                if goal_mode in ("point", "ip"):
                    _rel = np.asarray(TRUE_GOAL, dtype=np.float64) - np.asarray(_st.position, dtype=np.float64)
                    _f = float(_rel[0] * _fwd[0] + _rel[2] * _fwd[2])   # Forward component
                    _r = float(_rel[0] * _rgt[0] + _rel[2] * _rgt[2])   # "Right" direction component
                    if pg_mode == 1:
                        _gx, _gy = _f, _r
                    elif pg_mode == 2:
                        _gx, _gy = _f, -_r
                    elif pg_mode == 3:
                        _gx, _gy = _r, _f
                    else:
                        _gx, _gy = -_r, _f
                    _q += "&goal_mode=%s&goal=%.6f,%.6f" % (goal_mode, _gx, _gy)
                elif goal_mode in ("pred", "predgate", "mem"):
                    # Server computes target itself (pred = direction reader; mem = location memory retrieval); client does not provide ground truth.
                    # The following gt_goal is **only for log diagnostics** (server only prints, never participates in decision-making).
                    _rel = np.asarray(TRUE_GOAL, dtype=np.float64) - np.asarray(_st.position, dtype=np.float64)
                    _f = float(_rel[0] * _fwd[0] + _rel[2] * _fwd[2])
                    _r = float(_rel[0] * _rgt[0] + _rel[2] * _rgt[2])
                    _q += "&goal_mode=%s&gt_goal=%.6f,%.6f" % (goal_mode, _f, -_r)
            except Exception:
                pass
            res = requests.post(f"{server_url}/step?mode={mode}&seed={_seed}{_q}",
                                files={"rgb": rgb_b, "depth": dep_b}, timeout=60).json()
        except Exception as e:
            print(f"  [step] Request failed {e}")
            term = "error"
            break

        if 'trajectory' not in res:
            term = "error"
            break

        traj_local = np.array(res['trajectory'])
        if traj_local.ndim == 3:
            traj_local = traj_local[0]

        # Official: trajectory points are used directly as meters (no scaling); MPC speed cap = SPEED
        mpc = MPC_Controller(global_planed_traj=traj_local, desired_v=SPEED,
                             v_max=SPEED, w_max=SPEED)
        opt_u, _ = mpc.solve(np.array([0.0, 0.0, 0.0]))
        v = float(opt_u[1, 0])
        w = float(opt_u[1, 1])
        dx = v * DT
        dtheta = w * DT

        agent_state = sim.agents[0].get_state()
        rot_q = quaternion.from_rotation_vector([0, dtheta, 0])
        agent_state.rotation = agent_state.rotation * rot_q
        fwd = quaternion.rotate_vectors(agent_state.rotation, np.array([0.0, 0.0, -1.0]))
        tgt = agent_state.position + fwd * dx

        # Triple manifold lock: prevents wall penetration
        final = sim.pathfinder.try_step(agent_state.position, tgt)
        if not sim.pathfinder.is_navigable(final):
            final = agent_state.position
        snap = sim.pathfinder.snap_point(final)
        if not np.isnan(snap[0]):
            agent_state.position = snap
        sim.agents[0].set_state(agent_state)

        cur = np.array(agent_state.position)
        d_path = float(np.linalg.norm(cur[[0, 2]] - prev[[0, 2]]))
        traj_len += d_path
        prev = cur.copy()
        speed = d_path / DT                     # Actual speed (official uses actual root velocity; here converted via displacement)
        last_dist = float(np.linalg.norm(cur[[0, 2]] - TRUE_GOAL[[0, 2]]))
        min_dist = min(min_dist, last_dist)

        # Official termination ②: stuck (maximum displacement within the window relative to current position < 0.1 m)
        recent.append(cur.copy())
        if len(recent) >= stuck_win:
            mx = max(float(np.linalg.norm(cur[[0, 2]] - np.array(p)[[0, 2]])) for p in list(recent)[:-1])
            if mx < stuck_th:
                term = "stuck"
                if trace_rows is not None:
                    trace_rows.append(dict(scene=scene, traj=traj_id, step=step,
                                           x=float(cur[0]), y=float(cur[1]), z=float(cur[2]),
                                           dist_to_goal=last_dist, v=v, w=w, speed=speed,
                                           d_path=d_path, critic=float(res.get('critic_score', 0.0))))
                break

        if trace_rows is not None:
            trace_rows.append(dict(scene=scene, traj=traj_id, step=step,
                                   x=float(cur[0]), y=float(cur[1]), z=float(cur[2]),
                                   dist_to_goal=last_dist, v=v, w=w, speed=speed,
                                   d_path=d_path, critic=float(res.get('critic_score', 0.0))))
    else:
        term = "timeout"    # If neither of the first two conditions is triggered after completing a full loop → timeout

    success = float(last_dist < success_d)
    spl = float(np.clip(dist_start / max(traj_len, 1e-6), 0, 1) * success) if traj_len > 0 else 0.0
    return dict(scene=scene, traj=traj_id, seed=int(seed_base),
                dist_start=dist_start, dist_end=last_dist,
                min_dist=min_dist, success=success, spl=spl, traj_len=traj_len,
                steps=int(step), term=term)


def parse_episodes(s):
    out = []
    for tok in s.split(','):
        tok = tok.strip()
        if not tok:
            continue
        sc, tj = (tok.split('/', 1) + [None])[:2]
        out.append((sc, tj))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--material", default="replica", choices=["replica", "hssd", "matterport"])
    ap.add_argument("--scenes", default="all")
    ap.add_argument("--episodes", default=None)
    ap.add_argument("--max-traj", type=int, default=5)
    ap.add_argument("--port", type=int, default=8888)
    ap.add_argument("--mode", default="pure",
                    choices=["pure", "value_head", "value_head64", "old_cost", "old_cost64",
                             "critic_esdf", "critic_esdf64", "critic_rand8",
                             "critic_revisit", "value_head_revisit", "revisit_only",
                             "critic_rank2", "critic_rank3", "critic_rank4", "critic_rank5",
                             "pure_recover", "value_head_recover", "critic_rand8_recover",
                             "value_head_esdf", "value_head_esdf64",
                             "critic_esdf_n", "value_head_esdf_n",
                             "pure_noturn", "value_head_noturn", "value_head_multi", "value_head_dir",
                             "pure_novel", "value_head_novel"])
    ap.add_argument("--no-pose", action="store_true",
                    help="Do not send agent pose to the server (ESDF-related modes will degrade to original behavior)")
    # ---- Target Modality Ablation (PointGoal): Used to separate the "target direction inference" and "control" problems ----
    ap.add_argument("--goal-mode", default="image",
                    choices=["image", "point", "ip", "pred", "predgate", "mem"],
                    help="image=official imagegoal (default); point=using target relative position (ablation); ip=image + point;"
                         "pred=server uses a direction reader to predict the target relative position from two images (no ground truth for testing);"
                         "predgate=same as above but with uncertainty gating (return to imagegoal when sigma > WB_DIR_TAU);"
                         "mem=server uses memory/VPR to retrieve and locate the target (no ground truth for testing)")
    ap.add_argument("--pg-mode", type=int, default=1, choices=[1, 2, 3, 4],
                    help="PointGoal input convention (body frame mapping unknown; try all 4 and pick the best):"
                         "1=(forward,+right) 2=(forward,-right) 3=(+right,forward) 4=(-right,forward)")
    ap.add_argument("--record", default=None,
                    help="Record RGB frames at each step into this directory (subdirectories per mode), for post-hoc synthesis of demo videos")
    ap.add_argument("--max-steps", type=int, default=800)
    ap.add_argument("--seeds", default="0", help="Comma-separated list of random seeds; run each episode once per seed")
    ap.add_argument("--arrive-d", type=float, default=ARRIVE_D)
    ap.add_argument("--arrive-v", type=float, default=ARRIVE_V)
    ap.add_argument("--success-d", type=float, default=SUCCESS_D)
    ap.add_argument("--timeout-s", type=float, default=TIMEOUT_S)
    ap.add_argument("--stuck-win", type=int, default=STUCK_WIN)
    ap.add_argument("--stuck-th", type=float, default=STUCK_TH)
    ap.add_argument("--cam-h", type=float, default=None, help="Camera height override (default: extract extrinsic z per trajectory)")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--dump-first", action="store_true", help="Save the first-frame observation and target image for each episode for visual alignment")
    ap.add_argument("--out", default="closedloop_results.json")
    args = ap.parse_args()

    mat_tag = MAT_TAG[args.material]
    traj_root = f"{TRAJ_ROOT_BASE}/{mat_tag}"
    room_root = f"{ROOMMODEL_BASE}/{mat_tag}_roommodel"
    server_url = f"http://127.0.0.1:{args.port}"

    plan = {}
    if args.episodes:
        for sc, tj in parse_episodes(args.episodes):
            plan.setdefault(sc, [])
            if tj:
                plan[sc].append(tj)
    else:
        scenes = sorted([d for d in os.listdir(traj_root)
                         if os.path.isdir(os.path.join(traj_root, d))]) if args.scenes == "all" \
            else args.scenes.split(",")
        for sc in scenes:
            sdir = os.path.join(traj_root, sc)
            if not os.path.isdir(sdir):
                print(f"[skip] No scene{sc}")
                continue
            plan[sc] = sorted([d for d in os.listdir(sdir) if d.startswith("trajectory_")])[:args.max_traj]

    records = []
    trace_rows = [] if args.trace else None
    prog_path = args.out.replace('.json', '.progress.jsonl')
    trace_path = args.out.replace('.json', '_trace.csv')
    trace_header_written = False
    with open(prog_path, 'w'):
        pass
    if args.trace:
        with open(trace_path, 'w'):
            pass
    dump_dir = None
    if args.dump_first:
        dump_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "dump_first")
        os.makedirs(dump_dir, exist_ok=True)

    for scene, trajs in plan.items():
        mesh, navmesh_path, kind = resolve_scene(args.material, room_root, scene)
        if mesh is None:
            print(f"[skip] {scene}: {kind}")
            continue
        dataset_config = None
        if kind == "hssd":
            dataset_config = os.path.join(room_root, "hssd-hab.scene_dataset_config.json")
        if not trajs:
            trajs = sorted([d for d in os.listdir(os.path.join(traj_root, scene))
                            if d.startswith("trajectory_")])[:args.max_traj]

        # Group by camera height: Rebuild the sim only when the height changes (official camera height is randomized per trajectory); run each trajectory once for each seed.
        seeds = [int(x) for x in str(args.seeds).split(",") if str(x).strip() != ""]
        groups = {}
        for tj in trajs:
            pq = glob.glob(os.path.join(traj_root, scene, tj, "data", "chunk-000", "episode_*.parquet"))
            if not pq:
                continue
            h = args.cam_h if args.cam_h is not None else get_cam_h(pq[0])
            for sd in seeds:
                groups.setdefault(round(h, 4), []).append((tj, pq[0], sd))

        print(f"[scene] {scene}  ({len(trajs)}Track(s) ×{len(seeds)} seed, {len(groups)}Group Camera Height)")
        for cam_h, items in groups.items():
            try:
                sim = setup_simulator(mesh, cam_h, navmesh=navmesh_path, dataset_config=dataset_config)
            except Exception as exc:
                print(f"  [err] {scene} scene loading failed (cam_h={cam_h}): {exc}")
                traceback.print_exc()
                continue
            for traj_id, parquet, sd in items:
                tbase = os.path.join(traj_root, scene, traj_id)
                rgb_files = sorted(
                    glob.glob(os.path.join(tbase, "videos", "chunk-000", "observation.images.rgb", "*.jpg")),
                    key=lambda x: int(os.path.basename(x).split('.')[0]))
                if not rgb_files:
                    print(f"  [skip] {scene}/{traj_id}: No RGB")
                    continue
                goal_bytes = open(rgb_files[-1], 'rb').read()      # Native resolution, send bytes directly

                n_before = len(trace_rows) if trace_rows is not None else 0
                try:
                    rec = run_episode(sim, scene, traj_id, parquet, goal_bytes,
                                      server_url, args.mode, args.max_steps,
                                      trace_rows=trace_rows, dump_dir=dump_dir,
                                      arrive_d=args.arrive_d, arrive_v=args.arrive_v,
                                      timeout_s=args.timeout_s, success_d=args.success_d,
                                      stuck_win=args.stuck_win, stuck_th=args.stuck_th,
                                      seed_base=sd, material=args.material,
                                      send_pose=not args.no_pose,
                                      goal_mode=args.goal_mode, pg_mode=args.pg_mode,
                                      frame_dir=(os.path.join(args.record, args.mode)
                                                 if args.record else None))
                except Exception as e:
                    print(f"  [err] {scene}/{traj_id}: {e}")
                    traceback.print_exc()
                    continue
                records.append(rec)
                with open(prog_path, 'a') as pf:
                    pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                # Incremental Write-Through: Even if the subsequent habitat C++ crashes, completed results are not lost.
                with open(args.out, 'w') as _jf:
                    json.dump({"records": records}, _jf)
                if args.trace and trace_rows is not None and len(trace_rows) > n_before:
                    new_rows = trace_rows[n_before:]
                    with open(trace_path, 'a', newline='') as tf:
                        wr = csv.DictWriter(tf, fieldnames=list(new_rows[0].keys()))
                        if not trace_header_written:
                            wr.writeheader()
                            trace_header_written = True
                        wr.writerows(new_rows)
                print(f"  {scene}/{traj_id}@s{rec['seed']}: start={rec['dist_start']:.2f} "
                      f"end={rec['dist_end']:.2f} min={rec['min_dist']:.2f} "
                      f"success={rec['success']:.0f} spl={rec['spl']:.3f} "
                      f"path={rec['traj_len']:.2f}m steps={rec['steps']} term={rec['term']}")
            sim.close()

    def frac(key, ths):
        if not records:
            return 0.0
        return float(np.mean([1.0 if r.get(key, r['dist_end']) <= ths else 0.0 for r in records]))

    summary = dict(
        material=args.material, mode=args.mode, n_episodes=len(records),
        SR15=frac('dist_end', 1.5), SR10=frac('dist_end', 1.0),
        SR_min15=frac('min_dist', 1.5),
        mean_DTG=float(np.mean([r['dist_end'] for r in records])) if records else float('nan'),
        mean_minDTG=float(np.mean([r['min_dist'] for r in records])) if records else float('nan'),
        mean_SPL=float(np.mean([r['spl'] for r in records])) if records else float('nan'),
        mean_pathlen=float(np.mean([r['traj_len'] for r in records])) if records else float('nan'),
        mean_start_dist=float(np.mean([r['dist_start'] for r in records])) if records else float('nan'),
        n_arrive=int(np.sum([r['term'] == 'arrive' for r in records])),
        n_stuck=int(np.sum([r['term'] == 'stuck' for r in records])),
        n_timeout=int(np.sum([r['term'] == 'timeout' for r in records])),
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)
    with open(args.out.replace('.json', '.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=["scene", "traj", "seed", "dist_start", "dist_end",
                                          "min_dist", "success", "spl", "traj_len", "steps", "term"])
        w.writeheader()
        for r in records:
            w.writerow(r)

    print("\n==== Closed-loop Evaluation Summary (Aligned with Official Stance) ====")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"Results saved ->{args.out}")


if __name__ == "__main__":
    main()
