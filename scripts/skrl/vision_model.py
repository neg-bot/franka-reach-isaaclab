# scripts/skrl/vision_model.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from skrl.models.torch import Model
from skrl.models.torch.gaussian import GaussianMixin
from skrl.models.torch.deterministic import DeterministicMixin
from skrl.utils.spaces.torch import unflatten_tensorized_space


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _get(states: dict, key: str) -> torch.Tensor:
    if key not in states:
        raise KeyError(f"Missing observation key: '{key}'. Available keys: {list(states.keys())}")
    return states[key]


def _get_states(observation_space, states):
    """
    TRAINING:
      - skrl passes flattened tensor -> unflatten to dict
    PLAY:
      - play.py passes dict directly -> use as is
    """
    if isinstance(states, torch.Tensor):
        return unflatten_tensorized_space(observation_space, states)
    if isinstance(states, dict):
        return states
    raise TypeError(f"Unsupported states type: {type(states)}")


# -----------------------------------------------------------------------------
# Policy (Gaussian)
# -----------------------------------------------------------------------------
class VisionPolicy(GaussianMixin, Model):
    def __init__(
        self,
        observation_space,
        action_space,
        device,
        clip_actions=False,
        clip_log_std=True,
        min_log_std=-20.0,
        max_log_std=2.0,
        initial_log_std=0.0,
        image_key="camera_rgb",
        image_size=(84, 84),
    ):
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(
            self,
            clip_actions=clip_actions,
            clip_log_std=clip_log_std,
            min_log_std=min_log_std,
            max_log_std=max_log_std,
            reduction="sum",
        )

        self.image_key = image_key
        self.image_size = image_size

        # CNN encoder for vision
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=8, stride=4),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2),
            nn.ELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

        # Vector encoder (lazy to adapt automatically)
        self.vec = nn.Sequential(
            nn.LazyLinear(128),
            nn.ELU(),
        )

        # Fusion + head
        self.fuse = nn.Sequential(
            nn.LazyLinear(256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
        )

        self.mean = nn.Linear(256, self.num_actions)
        self.log_std_parameter = nn.Parameter(
            torch.full((self.num_actions,), float(initial_log_std)), requires_grad=True
        )

    def compute(self, inputs, role=""):
        states = _get_states(self.observation_space, inputs.get("states"))

        # Image: (B,H,W,3) -> (B,3,H,W)
        img = _get(states, self.image_key).to(self.device)
        if img.dtype != torch.float32:
            img = img.float()
        img = img / 255.0
        img = img.permute(0, 3, 1, 2)
        img = F.interpolate(img, size=self.image_size, mode="bilinear", align_corners=False)

        # Vector observations
        v = torch.cat(
            [
                _get(states, "joint_pos"),
                _get(states, "joint_vel"),
                _get(states, "cube_cmd"),
                _get(states, "place_cmd"),
                _get(states, "actions"),
            ],
            dim=-1,
        ).to(self.device)

        z_img = self.cnn(img)
        z_vec = self.vec(v)

        z = torch.cat([z_img, z_vec], dim=-1)
        z = self.fuse(z)

        mean = self.mean(z)
        return mean, self.log_std_parameter, {}


# -----------------------------------------------------------------------------
# Value (Deterministic)
# -----------------------------------------------------------------------------
class VisionValue(DeterministicMixin, Model):
    def __init__(
        self,
        observation_space,
        action_space,
        device,
        clip_actions=False,
        image_key="camera_rgb",
        image_size=(84, 84),
    ):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions=clip_actions)

        self.image_key = image_key
        self.image_size = image_size

        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=8, stride=4),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2),
            nn.ELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

        self.vec = nn.Sequential(
            nn.LazyLinear(128),
            nn.ELU(),
        )

        self.fuse = nn.Sequential(
            nn.LazyLinear(256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
        )

        self.v = nn.Linear(256, 1)

    def compute(self, inputs, role=""):
        states = _get_states(self.observation_space, inputs.get("states"))

        img = _get(states, self.image_key).to(self.device)
        if img.dtype != torch.float32:
            img = img.float()
        img = img / 255.0
        img = img.permute(0, 3, 1, 2)
        img = F.interpolate(img, size=self.image_size, mode="bilinear", align_corners=False)

        v = torch.cat(
            [
                _get(states, "joint_pos"),
                _get(states, "joint_vel"),
                _get(states, "cube_cmd"),
                _get(states, "place_cmd"),
                _get(states, "actions"),
            ],
            dim=-1,
        ).to(self.device)

        z_img = self.cnn(img)
        z_vec = self.vec(v)

        z = torch.cat([z_img, z_vec], dim=-1)
        z = self.fuse(z)

        value = self.v(z)
        return value, {}

