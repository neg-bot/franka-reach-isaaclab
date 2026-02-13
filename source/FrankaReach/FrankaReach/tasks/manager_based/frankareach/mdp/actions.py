import torch
from isaaclab.managers.action_manager import ActionTerm

class JointPositionActionCfg(ActionTerm):
    def __init__(self, asset_name: str, joint_names: list[str], scale: float = 1.0):
        super().__init__()
        self.asset_name = asset_name
        self.joint_names = joint_names
        self.scale = scale

    def __call__(self, env, actions: torch.Tensor):
        asset = env.scene[self.asset_name]
        target = actions * self.scale
        asset.set_joint_position_target(target)
