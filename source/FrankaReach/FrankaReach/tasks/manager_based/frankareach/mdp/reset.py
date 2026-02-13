import torch
from isaaclab.managers import SceneEntityCfg

def reset_joints_to_default(env, asset_cfg: SceneEntityCfg):
    asset = env.scene[asset_cfg.name]
    default_pos = asset.data.default_joint_pos
    asset.set_joint_positions(default_pos)
    asset.set_joint_velocities(torch.zeros_like(default_pos))
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
