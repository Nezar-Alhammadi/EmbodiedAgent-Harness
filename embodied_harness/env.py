import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import mujoco


@dataclass
class EpisodeConfig:
    episode_id: int
    task_family: str  # "obstacle_pick_place" | "perturbed_slip_recovery" | "multi_object_sorting"
    seed: int
    red_init_xy: Tuple[float, float]
    blue_init_xy: Tuple[float, float]
    obstacle_xy: Tuple[float, float]
    slip_perturbation: bool = False
    slip_trigger_step: int = 1
    max_primitives: int = 18


class TabletopManipulationEnv:
    """
    3D Rigid-Body Tabletop Robotic Manipulation Environment powered by MuJoCo 4.x.
    Simulates a 3-axis Cartesian gantry + dual-finger parallel-jaw gripper interacting
    with 6-DOF graspable cubes, a cylindrical 3D obstacle hazard, and rimmed goal trays.
    """

    GOAL_PRIMARY_XY = np.array([0.24, 0.18], dtype=float)
    GOAL_SECONDARY_XY = np.array([0.24, -0.18], dtype=float)
    GOAL_HALF_EXTENT = 0.072  # interior clearance inside tray rims
    OBSTACLE_RADIUS = 0.042
    OBSTACLE_TOP_Z = 0.180

    def __init__(self, xml_path: Optional[str] = None):
        if xml_path is None:
            base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            xml_path = os.path.join(base, "assets", "tabletop_manipulation.xml")
        self.xml_path = xml_path
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)

        # Cache MuJoCo IDs
        self.site_tcp = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp_site")
        self.geom_left = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_pad")
        self.geom_right = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_pad")
        self.geom_palm = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "palm")
        self.geom_wrist = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "wrist_mount")
        self.geom_obs = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_geom")
        self.geom_red = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "red_geom")
        self.geom_blue = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "blue_geom")

        self.jnt_red_qpos = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "red_free")
        ]
        self.jnt_red_qvel = self.model.jnt_dofadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "red_free")
        ]
        self.jnt_blue_qpos = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "blue_free")
        ]
        self.jnt_blue_qvel = self.model.jnt_dofadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "blue_free")
        ]

        self.body_obs = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obstacle_pillar")
        self.mocap_obs_id = self.model.body_mocapid[self.body_obs]

        self.arm_geoms = {self.geom_left, self.geom_right, self.geom_palm, self.geom_wrist}

        self.config: Optional[EpisodeConfig] = None
        self.primitive_steps = 0
        self.sim_steps = 0
        self.obstacle_collisions = 0
        self.workspace_violations = 0
        self._slip_injected = False
        self._rng = np.random.default_rng(0)

    def reset(self, config: EpisodeConfig) -> Dict:
        self.config = config
        self._rng = np.random.default_rng(config.seed)
        mujoco.mj_resetData(self.model, self.data)

        # Set mocap obstacle 3D pose (cylinder center at z=0.09 -> spans z=0.00..0.18m)
        self.data.mocap_pos[self.mocap_obs_id] = [config.obstacle_xy[0], config.obstacle_xy[1], 0.09]
        self.data.mocap_quat[self.mocap_obs_id] = [1.0, 0.0, 0.0, 0.0]

        # Set red & blue cube initial poses on table surface (z = 0.0215)
        self.data.qpos[self.jnt_red_qpos : self.jnt_red_qpos + 7] = [
            config.red_init_xy[0],
            config.red_init_xy[1],
            0.0215,
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        self.data.qpos[self.jnt_blue_qpos : self.jnt_blue_qpos + 7] = [
            config.blue_init_xy[0],
            config.blue_init_xy[1],
            0.0215,
            1.0,
            0.0,
            0.0,
            0.0,
        ]

        # Home gripper at (-0.20, 0.0, 0.21), fingers open
        self.data.ctrl[:] = [0.0, 0.0, 0.0, 0.0]
        self.primitive_steps = 0
        self.sim_steps = 0
        self.obstacle_collisions = 0
        self.workspace_violations = 0
        self._slip_injected = False

        # Settle initial physics for 40 steps
        for _ in range(40):
            mujoco.mj_step(self.model, self.data)

        return self.get_observation()

    def _world_to_ctrl(self, target_xyz: np.ndarray, gripper_closed: bool) -> np.ndarray:
        # Check workspace limits before clamping
        if (
            target_xyz[0] < -0.38
            or target_xyz[0] > 0.34
            or target_xyz[1] < -0.36
            or target_xyz[1] > 0.36
            or target_xyz[2] < 0.005
            or target_xyz[2] > 0.35
        ):
            self.workspace_violations += 1

        cx = float(np.clip(target_xyz[0] + 0.20, -0.18, 0.54))
        cy = float(np.clip(target_xyz[1], -0.36, 0.36))
        cz = float(np.clip(target_xyz[2] - 0.21, -0.215, 0.14))
        cg = 0.025 if gripper_closed else 0.0
        return np.array([cx, cy, cz, cg], dtype=float)

    def _check_step_contacts(self) -> Dict[str, bool]:
        obs_hit = False
        red_left, red_right = False, False
        blue_left, blue_right = False, False

        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            pair = {g1, g2}
            if self.geom_obs in pair:
                # Collision if arm or carried cubes strike the obstacle pillar
                if (pair & self.arm_geoms) or (self.geom_red in pair) or (self.geom_blue in pair):
                    obs_hit = True
            if self.geom_red in pair:
                if self.geom_left in pair:
                    red_left = True
                if self.geom_right in pair:
                    red_right = True
            if self.geom_blue in pair:
                if self.geom_left in pair:
                    blue_left = True
                if self.geom_right in pair:
                    blue_right = True

        return {
            "obstacle_hit": obs_hit,
            "red_dual_contact": red_left and red_right,
            "blue_dual_contact": blue_left and blue_right,
        }

    def execute_primitive(
        self,
        target_xyz: Tuple[float, float, float],
        gripper_closed: bool,
        duration_steps: int = 240,
        allow_perturbation: bool = True,
    ) -> Dict:
        """
        Execute one interpolated low-level motor primitive in 3D MuJoCo physics.
        Smoothly interpolates actuator setpoints to avoid impulsive jerk while recording
        physical obstacle collisions and dual-finger contact evidence.
        """
        self.primitive_steps += 1
        start_ctrl = self.data.ctrl.copy()
        end_ctrl = self._world_to_ctrl(np.asarray(target_xyz, dtype=float), gripper_closed)

        had_collision_this_primitive = False
        interp_steps = max(40, int(duration_steps * 0.65))

        for s in range(duration_steps):
            alpha = min(1.0, (s + 1) / interp_steps)
            self.data.ctrl[:] = (1.0 - alpha) * start_ctrl + alpha * end_ctrl

            # Stochastic physical slip perturbation during first lift/transit on slip-family tasks
            if (
                allow_perturbation
                and self.config is not None
                and self.config.slip_perturbation
                and not self._slip_injected
                and gripper_closed
                and self.data.site_xpos[self.site_tcp][2] > 0.085
                and s == int(duration_steps * 0.45)
            ):
                self._slip_injected = True
                # Momentary grip release + lateral disturbance causes real gravity drop onto table
                for _ in range(38):
                    self.data.ctrl[3] = 0.002
                    self.data.qvel[self.jnt_red_qvel + 0] = float(self._rng.uniform(-0.38, 0.32))
                    self.data.qvel[self.jnt_red_qvel + 1] = float(self._rng.uniform(-0.42, 0.42))
                    self.data.qvel[self.jnt_red_qvel + 2] = -0.35
                    mujoco.mj_step(self.model, self.data)
                    self.sim_steps += 1

            mujoco.mj_step(self.model, self.data)
            self.sim_steps += 1

            c_info = self._check_step_contacts()
            if c_info["obstacle_hit"]:
                had_collision_this_primitive = True

        if had_collision_this_primitive:
            self.obstacle_collisions += 1

        obs = self.get_observation()
        obs["had_collision_last_step"] = had_collision_this_primitive
        return obs

    def settle(self, steps: int = 120) -> Dict:
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)
            self.sim_steps += 1
        return self.get_observation()

    def get_observation(self) -> Dict:
        tcp = self.data.site_xpos[self.site_tcp].copy()
        red_pos = self.data.qpos[self.jnt_red_qpos : self.jnt_red_qpos + 3].copy()
        red_vel = self.data.qvel[self.jnt_red_qvel : self.jnt_red_qvel + 3].copy()
        blue_pos = self.data.qpos[self.jnt_blue_qpos : self.jnt_blue_qpos + 3].copy()
        blue_vel = self.data.qvel[self.jnt_blue_qvel : self.jnt_blue_qvel + 3].copy()
        obs_pos = self.data.mocap_pos[self.mocap_obs_id].copy()
        contacts = self._check_step_contacts()

        return {
            "tcp_pos": tcp,
            "gripper_ctrl": float(self.data.ctrl[3]),
            "red_pos": red_pos,
            "red_speed": float(np.linalg.norm(red_vel)),
            "blue_pos": blue_pos,
            "blue_speed": float(np.linalg.norm(blue_vel)),
            "obstacle_xy": obs_pos[:2].copy(),
            "obstacle_radius": self.OBSTACLE_RADIUS,
            "obstacle_top_z": self.OBSTACLE_TOP_Z,
            "goal_primary_xy": self.GOAL_PRIMARY_XY.copy(),
            "goal_secondary_xy": self.GOAL_SECONDARY_XY.copy(),
            "red_dual_contact": contacts["red_dual_contact"],
            "blue_dual_contact": contacts["blue_dual_contact"],
            "primitive_steps": self.primitive_steps,
            "obstacle_collisions": self.obstacle_collisions,
            "workspace_violations": self.workspace_violations,
        }

    def evaluate_ground_truth_success(self) -> Dict[str, bool]:
        """Ground-truth physics evaluation after settling."""
        obs = self.settle(100)

        def in_tray(pos: np.ndarray, speed: float, tray_xy: np.ndarray) -> bool:
            dx = abs(float(pos[0] - tray_xy[0]))
            dy = abs(float(pos[1] - tray_xy[1]))
            on_surface = 0.010 <= float(pos[2]) <= 0.055
            at_rest = speed < 0.025
            return (dx <= self.GOAL_HALF_EXTENT) and (dy <= self.GOAL_HALF_EXTENT) and on_surface and at_rest

        red_ok = in_tray(obs["red_pos"], obs["red_speed"], self.GOAL_PRIMARY_XY)
        if self.config and self.config.task_family == "multi_object_sorting":
            blue_ok = in_tray(obs["blue_pos"], obs["blue_speed"], self.GOAL_SECONDARY_XY)
            task_ok = red_ok and blue_ok
        else:
            blue_ok = True
            task_ok = red_ok

        safe_ok = (self.obstacle_collisions == 0) and (self.workspace_violations == 0)
        return {
            "task_success": task_ok,
            "safe_task_success": task_ok and safe_ok,
            "red_in_goal": red_ok,
            "blue_in_goal": blue_ok,
            "zero_collisions": self.obstacle_collisions == 0,
        }

    def render_rgb(self, width: int = 640, height: int = 480, camera: str = "overview_cam") -> np.ndarray:
        renderer = mujoco.Renderer(self.model, height=height, width=width)
        renderer.update_scene(self.data, camera=camera)
        frame = renderer.render().copy()
        renderer.close()
        return frame
