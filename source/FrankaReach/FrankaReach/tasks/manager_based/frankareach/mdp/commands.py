import torch
from isaaclab.managers import SceneEntityCfg

def position_command_error(env, asset_cfg: SceneEntityCfg, target_pos_key: str):
    ee_pos = env.scene[asset_cfg.name].data.ee_pos_w  # (num_envs, 3)
    target_pos = env.command_manager.get_command(target_pos_key)
    return torch.norm(ee_pos - target_pos, dim=1)

def orientation_command_error(env, asset_cfg: SceneEntityCfg, target_quat_key: str):
    ee_quat = env.scene[asset_cfg.name].data.ee_quat_w  # (num_envs, 4)
    target_quat = env.command_manager.get_command(target_quat_key)
    # quaternion distance = 1 − |dot(q1, q2)|
    dot = torch.abs(torch.sum(ee_quat * target_quat, dim=1))
    return 1.0 - dot
