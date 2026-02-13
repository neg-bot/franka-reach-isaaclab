# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

# Register Gym environments (versioned IDs only)

gym.register(
    id="Template-FrankaPickPlace-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        # IMPORTANT: must match the real class name in frankareach_env_cfg.py
        "env_cfg_entry_point": (
            "FrankaReach.tasks.manager_based.frankareach.frankareach_env_cfg:FrankaPickPlaceEnvCfg"
        ),
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)
gym.register(
    id="Template-FrankaPickPlace-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":
        "FrankaReach.tasks.manager_based.frankareach.frankareach_env_cfg:FrankaPickPlaceEnvCfg",
        "skrl_cfg_entry_point":
        "FrankaReach.tasks.manager_based.frankareach.agents:skrl_ppo_cfg.yaml",
    },
)

