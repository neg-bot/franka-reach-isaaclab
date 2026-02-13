# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""
Zero-action agent with robust camera debug for Isaac Lab 5.1.

What it does:
- Creates env from --task
- Forces cameras enabled in cfg (best-effort)
- Prints available sensor keys
- If a camera is present, steps once to render and saves RGB to disk

Run:
  python scripts/zero_agent.py --task Template-FrankaPickPlace-v0 --num_envs 8 --enable_cameras
"""

import argparse
import os
import torch
from isaaclab.app import AppLauncher

# -----------------------------------------------------------------------------
# Torch safety flags (harmless if unsupported)
# -----------------------------------------------------------------------------
try:
    torch._C._jit_set_nvfuser_enabled(False)
    torch._C._jit_override_can_fuse_on_gpu(False)
    torch._C._jit_set_profiling_executor(False)
    torch._C._jit_set_profiling_mode(False)
except Exception:
    pass

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--disable_fabric", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

# -----------------------------------------------------------------------------
# Launch Isaac Sim
# -----------------------------------------------------------------------------
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# -----------------------------------------------------------------------------
# Imports requiring Kit runtime
# -----------------------------------------------------------------------------
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import FrankaReach.tasks  # noqa: F401, E402
if hasattr(FrankaReach.tasks, "register_tasks"):
    FrankaReach.tasks.register_tasks()


def _force_enable_cameras(env_cfg) -> None:
    """Best-effort enabling of cameras depending on Isaac Lab cfg structure."""
    # Most ManagerBasedRLEnvCfg expose enable_cameras at the top-level
    if hasattr(env_cfg, "enable_cameras"):
        env_cfg.enable_cameras = True

    # Some configs tuck camera enabling under sim / viewer; keep as best-effort
    if hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "render_interval"):
        # render every step for debugging
        env_cfg.sim.render_interval = 1


def main() -> None:
    env_cfg = parse_env_cfg(
        args.task,
        device=args.device,
        num_envs=args.num_envs,
        use_fabric=not args.disable_fabric,
    )

    # Force cameras on (even if EnvCfg forgot it)
    _force_enable_cameras(env_cfg)

    env = gym.make(args.task, cfg=env_cfg)

    # Reset initializes scene + sensors (if enabled correctly)
    env.reset()
    
    # Print sensor keys FIRST (this is the ground truth)
    sensors = env.unwrapped.scene.sensors
    print("\n[DEBUG] scene.sensors keys:")
    try:
        print(list(sensors.keys()))
    except Exception:
        print(sensors)

    # Try to pick the camera
    cam_key = None
    if isinstance(sensors, dict):
        if "third_person_camera" in sensors:
            cam_key = "third_person_camera"
        else:
            # fallback: pick the first sensor that looks like a camera
            for k in sensors.keys():
                # simple heuristic: many people name cameras with "camera"
                if "camera" in k.lower():
                    cam_key = k
                    break

    if cam_key is None:
        print(
            "\n[ERROR] No camera sensor found in scene.sensors.\n"
            "This means the camera is not being instantiated by the environment.\n"
            "Fix must be in the ENV CFG (enable_cameras + correct CameraCfg placement).\n"
        )
        env.close()
        return

    cam = sensors[cam_key]
    print(f"\n[INFO] Using camera key: '{cam_key}'")
    print("[DEBUG] CameraData fields:", [f for f in dir(cam.data) if not f.startswith("_")])

    # Step once to force rendering
    with torch.inference_mode():
        actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        env.step(actions)

    # Isaac Lab 5.1: your earlier debug showed cam.data.output exists
    if not hasattr(cam.data, "output") or "rgb" not in cam.data.output:
        print("\n[ERROR] Camera does not provide output['rgb']. Available output keys:")
        if hasattr(cam.data, "output"):
            try:
                print(list(cam.data.output.keys()))
            except Exception:
                print(cam.data.output)
        env.close()
        return

    rgb = cam.data.output["rgb"]  # (N, H, W, 3)
    img = rgb[0].detach().cpu().numpy()

    # Normalize to uint8 if needed
    if img.dtype != np.uint8:
        # If float in [0,1], scale
        img = (img * 255.0).clip(0, 255).astype(np.uint8)

    out_path = os.path.abspath("third_person_camera_env0.png")
    Image.fromarray(img).save(out_path)
    print(f"\n[INFO] Saved camera image to: {out_path}")
    print(f"[INFO] Image shape: {img.shape}, dtype: {img.dtype}")

    # Keep sim alive
    while simulation_app.is_running():
        with torch.inference_mode():
            env.step(actions)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
