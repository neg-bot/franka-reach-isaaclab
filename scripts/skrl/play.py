# Copyright (c) 2022-2025
# SPDX-License-Identifier: BSD-3-Clause

"""
Play / evaluate a vision-based PPO agent trained with skrl.
Compatible with Dict observations (e.g. proprio + camera).
"""

import argparse
import sys
import os
import random

from isaaclab.app import AppLauncher

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Play PPO agent (vision-based, skrl).")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--steps", type=int, default=2000)
parser.add_argument("--video", action="store_true")

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

# -----------------------------------------------------------------------------
# Launch Isaac Sim
# -----------------------------------------------------------------------------
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -----------------------------------------------------------------------------
# Imports AFTER Isaac Sim launch
# -----------------------------------------------------------------------------
import gymnasium as gym
import torch
import copy

from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.memories.torch import RandomMemory

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab.utils.assets import retrieve_file_path

import isaaclab_tasks  # noqa
from isaaclab_tasks.utils.hydra import hydra_task_config

# Your task
import FrankaReach.tasks  # noqa
FrankaReach.tasks.register_tasks()

# Your custom CNN models
from vision_model import VisionPolicy, VisionValue

# -----------------------------------------------------------------------------
# Utils
# -----------------------------------------------------------------------------
def to_device(obs, device):
    """Recursively move dict observations to torch tensors."""
    if isinstance(obs, torch.Tensor):
        return obs.to(device)
    if isinstance(obs, dict):
        return {k: to_device(v, device) for k, v in obs.items()}
    return torch.as_tensor(obs, device=device)


def _force_enable_cameras(env_cfg) -> None:
    # Ensure cameras are enabled
    if hasattr(env_cfg, "enable_cameras"):
        env_cfg.enable_cameras = True
    # Ensure render runs frequently enough to update camera buffers
    if hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "render_interval"):
        env_cfg.sim.render_interval = 1


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
@hydra_task_config(args_cli.task, "skrl_cfg_entry_point")
def main(env_cfg, agent_cfg):

    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    env_cfg.seed = args_cli.seed

    # IMPORTANT: match zero_agent behavior
    _force_enable_cameras(env_cfg)

    env = gym.make(
        args_cli.task,
        cfg=env_cfg,
        render_mode="rgb_array" if args_cli.video else None,
    )

    # MARL → single agent
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    env = SkrlVecEnvWrapper(env, ml_framework="torch")

    device = torch.device(env_cfg.sim.device)

    # Models
    policy = VisionPolicy(env.observation_space, env.action_space, device=device)
    value = VisionValue(env.observation_space, env.action_space, device=device)

    # PPO config
    ppo_cfg = copy.deepcopy(PPO_DEFAULT_CONFIG)
    ppo_cfg.update(agent_cfg["agent"])
    ppo_cfg["learning_rate_scheduler"] = None
    ppo_cfg["state_preprocessor"] = None
    ppo_cfg["value_preprocessor"] = None

    memory = RandomMemory(
        memory_size=ppo_cfg["rollouts"],
        num_envs=env.num_envs,
        device=device,
    )

    agent = PPO(
        models={"policy": policy, "value": value},
        memory=memory,
        cfg=ppo_cfg,
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=device,
    )

    ckpt = retrieve_file_path(args_cli.checkpoint)
    print(f"[INFO] Loading checkpoint: {ckpt}")
    agent.load(ckpt)
    agent.set_running_mode("eval")

    obs, _ = env.reset()

    # Sanity check
    if isinstance(obs, dict) and "camera_rgb" not in obs:
        raise RuntimeError(
            f"'camera_rgb' missing from observations. Keys: {list(obs.keys())}. "
            "Cameras likely not enabled or CameraCfg not instantiated."
        )

    for t in range(args_cli.steps):
        obs_t = to_device(obs, device)

        actions, _, _ = agent.act(
    obs_t,
    timestep=t,
    timesteps=args_cli.steps,
)

        obs, rewards, terminated, truncated, info = env.step(actions)

        done = terminated.any() if torch.is_tensor(terminated) else terminated
        if done:
            obs, _ = env.reset()

    env.close()

# -----------------------------------------------------------------------------
if __name__ == "__main__":
    main()
    simulation_app.close()

