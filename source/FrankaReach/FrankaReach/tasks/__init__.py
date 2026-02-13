# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Package containing task implementations for the extension."""

##
# Register Gym environments (delayed).
##

_BLACKLIST_PKGS = ["utils", ".mdp"]


def register_tasks():
    """Register all task configurations.

    Must be called AFTER SimulationApp / AppLauncher is instantiated.
    """
    from isaaclab_tasks.utils import import_packages
    import_packages(__name__, _BLACKLIST_PKGS)
