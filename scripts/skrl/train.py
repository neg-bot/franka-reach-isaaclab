# Copyright (c) 2022-2025, The Isaac Lab Project Developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Script to train RL agent with skrl (vision-based PPO).

This version avoids skrl's YAML model instantiators (Runner) and instead builds
a custom CNN policy/value in Python, which is required for Dict observations
(e.g., joint vectors + camera_rgb).
"""

import argparse
import sys
import random
import os
import logging
from datetime import datetime

from isaaclab.app import AppLauncher

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Train a vision-based PPO agent with skrl.")
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--video_interval", type=int, default=2000)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--distributed", action="store_true", default=False)
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--export_io_descriptors", action="store_true", default=False)
parser.add_argument("--ml_framework", type=str, default="torch", choices=["torch"])
parser.add_argument("--algorithm", type=str, default="PPO", choices=["PPO"])

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# enable cameras if recording video
if args_cli.video:
    args_cli.enable_cameras = True

# clear Hydra args from sys.argv
sys.argv = [sys.argv[0]] + hydra_args

# -----------------------------------------------------------------------------
# Launch Isaac Sim
# -----------------------------------------------------------------------------
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -----------------------------------------------------------------------------
# Imports after Isaac launch
# -----------------------------------------------------------------------------
import copy
import gymnasium as gym
import torch

import skrl
from packaging import version

from skrl.memories.torch import RandomMemory
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.trainers.torch import SequentialTrainer

from isaaclab.envs import (
    DirectMARLEnv,
    DirectRLEnvCfg,
    DirectMARLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.skrl import SkrlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

# FORCE TASK REGISTRATION
import FrankaReach.tasks  # noqa: F401
FrankaReach.tasks.register_tasks()

# scheduler/preprocessors must be callables for manual PPO
from skrl.resources.schedulers.torch import KLAdaptiveLR
from skrl.resources.preprocessors.torch import RunningStandardScaler

# Your custom models (must handle Dict obs with "camera_rgb")
# vision_model.py must define VisionPolicy and VisionValue
from vision_model import VisionPolicy, VisionValue

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Version check
# -----------------------------------------------------------------------------
SKRL_VERSION = "1.4.3"
if version.parse(skrl.__version__) < version.parse(SKRL_VERSION):
    raise RuntimeError(f"skrl>={SKRL_VERSION} required (found {skrl.__version__})")

# -----------------------------------------------------------------------------
# Config entry point (IsaacLab uses this to load the agent yaml)
# -----------------------------------------------------------------------------
agent_cfg_entry_point = "skrl_cfg_entry_point"


@hydra_task_config(args_cli.task, agent_cfg_entry_point)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: dict):
    # -------------------------------------------------------------------------
    # Environment overrides
    # -------------------------------------------------------------------------
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    if getattr(args_cli, "device", None) is not None:
        env_cfg.sim.device = args_cli.device

    # multi-gpu training config (optional; keep consistent with IsaacLab)
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"

    # seed
    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    seed = args_cli.seed if args_cli.seed is not None else agent_cfg.get("seed", 42)
    agent_cfg["seed"] = seed
    env_cfg.seed = seed

    # max iterations -> timesteps
    if args_cli.max_iterations:
        agent_cfg.setdefault("trainer", {})
        agent_cfg.setdefault("agent", {})
        rollouts = agent_cfg.get("agent", {}).get("rollouts", 32)
        agent_cfg["trainer"]["timesteps"] = args_cli.max_iterations * rollouts

    # -------------------------------------------------------------------------
    # Logging paths
    # -------------------------------------------------------------------------
    # Agent YAML is still loaded via hydra; we keep its experiment folder structure
    exp_dir = agent_cfg.get("agent", {}).get("experiment", {}).get("directory", "experiment")
    log_root = os.path.abspath(os.path.join("logs", "skrl", exp_dir))
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_ppo_torch")

    # Ensure experiment dict exists
    agent_cfg.setdefault("agent", {})
    agent_cfg["agent"].setdefault("experiment", {})
    agent_cfg["agent"]["experiment"]["directory"] = log_root
    agent_cfg["agent"]["experiment"]["experiment_name"] = run_name

    run_dir = os.path.join(log_root, run_name)
    os.makedirs(os.path.join(run_dir, "params"), exist_ok=True)

    dump_yaml(os.path.join(run_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(run_dir, "params", "agent.yaml"), agent_cfg)

    # -------------------------------------------------------------------------
    # Create environment
    # -------------------------------------------------------------------------
    env = gym.make(
        args_cli.task,
        cfg=env_cfg,
        render_mode="rgb_array" if args_cli.video else None,
    )

    # MARL -> single agent for PPO
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # video wrapper
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(run_dir, "videos"),
            "step_trigger": lambda s: s % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap for skrl
    env = SkrlVecEnvWrapper(env, ml_framework="torch")

    # -------------------------------------------------------------------------
    # Build custom models + PPO manually (no Runner)
    # -------------------------------------------------------------------------
    sim_device = getattr(env_cfg, "sim", None).device if hasattr(env_cfg, "sim") else "cpu"
    if isinstance(sim_device, str) and "cuda" in sim_device:
        device = torch.device(sim_device)
    else:
        device = torch.device("cpu")

    # IMPORTANT: your VisionPolicy/VisionValue MUST accept Dict observations
    policy = VisionPolicy(env.observation_space, env.action_space, device=device)
    value = VisionValue(env.observation_space, env.action_space, device=device)

    # Memory
    rollouts = agent_cfg.get("agent", {}).get("rollouts", 32)
    num_envs = getattr(env, "num_envs", None)
    if num_envs is None:
        # fallback for wrappers
        num_envs = getattr(env.unwrapped, "num_envs", 1)

    memory = RandomMemory(memory_size=rollouts, num_envs=num_envs, device=device)

    # PPO config: start from defaults, then apply YAML agent settings
    ppo_cfg = copy.deepcopy(PPO_DEFAULT_CONFIG)

    # agent_cfg["agent"] usually contains YAML keys + also "class"
    yaml_agent_cfg = dict(agent_cfg.get("agent", {}))
    yaml_agent_cfg.pop("class", None)  # important: not valid for PPO_DEFAULT_CONFIG.update

    ppo_cfg.update(yaml_agent_cfg)
    ppo_cfg["seed"] = seed

    # Ensure experiment info is present for logging/checkpointing
    ppo_cfg.setdefault("experiment", {})
    ppo_cfg["experiment"]["directory"] = agent_cfg["agent"]["experiment"]["directory"]
    ppo_cfg["experiment"]["experiment_name"] = agent_cfg["agent"]["experiment"]["experiment_name"]

    # -------------------------------------------------------------------------
    # Convert YAML strings (Runner-style) into callables (manual PPO-style)
    # -------------------------------------------------------------------------

    # learning rate scheduler
    if isinstance(ppo_cfg.get("learning_rate_scheduler"), str):
        name = ppo_cfg["learning_rate_scheduler"]
        if name == "KLAdaptiveLR":
            ppo_cfg["learning_rate_scheduler"] = KLAdaptiveLR
        else:
            ppo_cfg["learning_rate_scheduler"] = None
            ppo_cfg["learning_rate_scheduler_kwargs"] = None

    # preprocessors
    if isinstance(ppo_cfg.get("state_preprocessor"), str):
        name = ppo_cfg["state_preprocessor"]
        if name == "RunningStandardScaler":
            ppo_cfg["state_preprocessor"] = RunningStandardScaler
        else:
            ppo_cfg["state_preprocessor"] = None
            ppo_cfg["state_preprocessor_kwargs"] = None

    if isinstance(ppo_cfg.get("value_preprocessor"), str):
        name = ppo_cfg["value_preprocessor"]
        if name == "RunningStandardScaler":
            ppo_cfg["value_preprocessor"] = RunningStandardScaler
        else:
            ppo_cfg["value_preprocessor"] = None
            ppo_cfg["value_preprocessor_kwargs"] = None

    # -------------------------------------------------------------------------
    # Create PPO agent
    # -------------------------------------------------------------------------
    agent = PPO(
        models={"policy": policy, "value": value},
        memory=memory,
        cfg=ppo_cfg,
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=device,
    )

    # Resume checkpoint
    if args_cli.checkpoint:
        ckpt = retrieve_file_path(args_cli.checkpoint)
        print(f"[INFO] Loading checkpoint: {ckpt}")
        agent.load(ckpt)

    # -------------------------------------------------------------------------
    # Trainer config (remove YAML-only keys)
    # -------------------------------------------------------------------------
    trainer_cfg = dict(agent_cfg.get("trainer", {}))
    trainer_cfg.pop("class", None)  # YAML convenience key; not used by SequentialTrainer

    # IMPORTANT: SequentialTrainer expects agents as a list in most skrl examples
    trainer = SequentialTrainer(cfg=trainer_cfg, env=env, agents=[agent])
    trainer.train()

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()

