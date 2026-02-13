import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
    TerminationTermCfg as DoneTerm,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab_tasks.manager_based.manipulation.reach import mdp

from isaaclab.sim.spawners.sensors import PinholeCameraCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim.spawners.materials import PreviewSurfaceCfg
from isaaclab.assets import RigidObjectCfg



# ============================================================
# SCENE CONFIG
# ============================================================
@configclass
class FrankaPickPlaceSceneCfg(InteractiveSceneCfg):

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    robot_table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/RobotTable",
        spawn=sim_utils.CuboidCfg(
            size=(0.7, 0.7, 0.2),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.10)),
    )

    cube_table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/CubeTable",
        spawn=sim_utils.CuboidCfg(
            size=(0.6, 0.6, 0.2),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.45, 0.0, 0.10)),
    )

    robot = FRANKA_PANDA_CFG.replace(
    prim_path="{ENV_REGEX_NS}/Robot",

    # put physics overrides inside spawn
    spawn=FRANKA_PANDA_CFG.spawn.replace(
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=12,
            solver_velocity_iteration_count=6,
            sleep_threshold=0.005,
            stabilization_threshold=0.002,
        ),
    ),

    init_state=FRANKA_PANDA_CFG.init_state.replace(
        pos=(0.0, 0.0, 0.0),
        joint_pos={
            "panda_joint1": 0.0,
            "panda_joint2": -0.6,
            "panda_joint3": 0.0,
            "panda_joint4": -2.2,
            "panda_joint5": 0.0,
            "panda_joint6": 2.6,
            "panda_joint7": 0.8,
            "panda_finger_joint.*": 0.04,
        },
    ),
)
    cube = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Cube",
    spawn=sim_utils.CuboidCfg(
        size=(0.04, 0.04, 0.04),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            kinematic_enabled=True
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        physics_material=sim_utils.RigidBodyMaterialCfg(),
        visual_material=PreviewSurfaceCfg(
            diffuse_color=(0.0, 0.0, 1.0),
            roughness=0.4,
            metallic=0.0,
        ),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.45, 0.0, 0.22)),
)

    # Lighting
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=3000.0,
            color=(1.0, 1.0, 1.0),
        ),
    )

    # Tripod visuals
    #tripod_stand = AssetBaseCfg(
        #prim_path="{ENV_REGEX_NS}/ThirdPersonTripodStand",
        #spawn=sim_utils.CylinderCfg(radius=0.02, height=0.70),
        #init_state=AssetBaseCfg.InitialStateCfg(pos=(1.20, 0.0, 0.35)),
    #)

    #tripod_head = AssetBaseCfg(
        #prim_path="{ENV_REGEX_NS}/ThirdPersonTripodHead",
        #spawn=sim_utils.CuboidCfg(size=(0.06, 0.04, 0.03)),
        #init_state=AssetBaseCfg.InitialStateCfg(pos=(1.20, 0.0, 0.70)),
    #)

    # ============================================================
    # THIRD-PERSON CAMERA  <-- MUST BE INSIDE THIS CLASS
    # ============================================================
    third_person_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/ThirdPersonCamera",
        width=320,
        height=180,
        data_types=["rgb"],
        update_period=0.0,
        spawn=PinholeCameraCfg(
            focal_length=18.0,
            focus_distance=500.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 2000.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(1.9, 0.0, 1.35),
            rot=(0.0, -0.300, 0.0, 0.954),
            convention="world",
        ),
    )


# ============================================================
# ACTIONS
# ============================================================
@configclass
class ActionsCfg:
    arm_action = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[
            "panda_joint1",
            "panda_joint2",
            "panda_joint3",
            "panda_joint4",
            "panda_joint5",
            "panda_joint6",
            "panda_joint7",
        ],
        scale=0.05,
        use_default_offset=True,
    )

    gripper_action = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_finger_joint1", "panda_finger_joint2"],
        scale=0.6,
        use_default_offset=True,
    )


# ============================================================
# COMMANDS
# ============================================================
@configclass
class CommandsCfg:
    cube_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name="panda_hand",
        debug_vis=True,
        resampling_time_range=(6.0, 8.0),
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.40, 0.50),
            pos_y=(-0.05, 0.05),
            pos_z=(0.25, 0.35),
            roll=(0.0, 0.0),
            pitch=(1.57, 1.57),
            yaw=(-3.14, 3.14),
        ),
    )

    place_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name="panda_hand",
        debug_vis=True,
        resampling_time_range=(4.0, 4.0),
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.20, 0.30),
            pos_y=(0.20, 0.30),
            pos_z=(0.20, 0.30),
            roll=(0.0, 0.0),
            pitch=(1.57, 1.57),
            yaw=(-3.14, 3.14),
        ),
    )


# ============================================================
# OBSERVATIONS
# ============================================================
# ============================================================
# CAMERA OBSERVATION FUNCTION
# ============================================================
def camera_rgb_observation(env, sensor_name="third_person_camera"):
    """
    Returns RGB image from camera sensor.
    Shape: (num_envs, H, W, 3), values in [0, 255]
    """
    cam = env.scene.sensors[sensor_name]
    return cam.data.output["rgb"]

@configclass
class PolicyCfg(ObsGroup):
    joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
    cube_cmd = ObsTerm(func=mdp.generated_commands, params={"command_name": "cube_pose"})
    place_cmd = ObsTerm(func=mdp.generated_commands, params={"command_name": "place_pose"})
    actions = ObsTerm(func=mdp.last_action)

    # ---- Vision observation (NEW) ----
    camera_rgb = ObsTerm(
        func=camera_rgb_observation,
        params={"sensor_name": "third_person_camera"},
    )

    def __post_init__(self):
        # Do NOT corrupt vision
        self.enable_corruption = False

        # CRITICAL:
        # Images cannot be concatenated with vectors
        self.concatenate_terms = False


@configclass
class ObservationsCfg:
    policy: PolicyCfg = PolicyCfg()

# ============================================================
# EVENTS
# ============================================================
@configclass
class EventCfg:
    reset_joints = EventTermCfg(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.7, 1.3),
            "velocity_range": (0.0, 0.0),
        },
    )

    reset_cube_pose = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("cube"),
            "pose_range": {
                "pos": {
                    "x": (-0.05, 0.05),
                    "y": (-0.05, 0.05),
                    "z": (0.0, 0.0),
                },
                "rot": {
                    "roll": (0.0, 0.0),
                    "pitch": (0.0, 0.0),
                    "yaw": (-0.5, 0.5),
                },
            },
            "velocity_range": {
                "linear": (0.0, 0.0),
                "angular": (0.0, 0.0),
            },
        },
    )
# ============================================================
# REWARDS
# ============================================================
@configclass
class RewardsCfg:
    reach_cube = RewTerm(
        func=mdp.position_command_error,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["panda_hand"]),
            "command_name": "cube_pose",
        },
    )

    reach_cube_precise = RewTerm(
        func=mdp.position_command_error,
        weight=-8.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["panda_hand"]),
            "command_name": "cube_pose",
        },
    )

    hand_acc = RewTerm(
        func=mdp.body_lin_acc_l2,
        weight=-0.02,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["panda_hand"])},
    )

    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.0001)

    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.0002,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


# ============================================================
# TERMINATIONS
# ============================================================
@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


# ============================================================
# CURRICULUM
# ============================================================
@configclass
class CurriculumCfg:
    reach_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={"term_name": "reach_cube", "weight": -1.0, "num_steps": 8000},
    )


# ============================================================
# FINAL ENV CONFIG
# ============================================================
@configclass
class FrankaPickPlaceEnvCfg(ManagerBasedRLEnvCfg):
    scene: FrankaPickPlaceSceneCfg = FrankaPickPlaceSceneCfg(
        num_envs=8,
        env_spacing=2.0,
    )

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        # REQUIRED for sensors
        self.enable_cameras = True

        self.decimation = 6
        self.sim.dt = 1.0 / 60.0
        self.sim.render_interval = self.decimation

        self.episode_length_s = 6.0

        self.viewer.eye = (3.0, 3.0, 3.0)
        self.viewer.lookat = (0.0, 0.0, 0.0)
