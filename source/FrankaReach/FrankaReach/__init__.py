# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Python module serving as a project/extension template.
"""

# Register Gym environments.
from .tasks import *

# Register UI extensions.
#from .ui_extension_example import *
try:
    import omni.ext  # only exists inside Isaac Sim Kit
    from .ui_extension_example import *  # noqa: F401,F403
except ModuleNotFoundError:
    # Allow importing FrankaReach (e.g., tasks/configs) outside Kit
    pass

