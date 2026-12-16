from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np
from .env import TabletopManipulationEnv, EpisodeConfig


@dataclass
class AgentRunResult:
    agent_name: str
    claimed_complete: bool
    primitive_steps: int
    gatekeeper_interventions: int = 0
    recovery_triggers: int = 0
    trace: List[str] = field(default_factory=list)


class OpenLoopPlanner:
    """
    Baseline 1: Open-Loop Symbolic Task Planner.
    Generates a static sequence of 3D waypoints from initial scene state s_0
    without closed-loop contact verification or 3D obstacle detour routing.
    """

    name = "OpenLoop-Planner"

    def run_episode(self, env: TabletopManipulationEnv, obs0: Dict, config: EpisodeConfig) -> AgentRunResult:
        trace = []
        targets = [("red", obs0["red_pos"].copy(), obs0["goal_primary_xy"].copy())]
        if config.task_family == "multi_object_sorting":
            targets.append(("blue", obs0["blue_pos"].copy(), obs0["goal_secondary_xy"].copy()))

        for label, init_pos, goal_xy in targets:
            plan = [
                ((init_pos[0], init_pos[1], 0.12), False, f"APPROACH_{label.upper()}"),
                ((init_pos[0], init_pos[1], 0.020), False, f"DESCEND_{label.upper()}"),
                ((init_pos[0], init_pos[1], 0.020), True, f"GRASP_{label.upper()}"),
                ((init_pos[0], init_pos[1], 0.115), True, f"LIFT_{label.upper()}"),
                ((goal_xy[0], goal_xy[1], 0.115), True, f"TRANSIT_{label.upper()}"),
                ((goal_xy[0], goal_xy[1], 0.055), False, f"RELEASE_{label.upper()}"),
                ((goal_xy[0], goal_xy[1], 0.14), False, f"RETRACT_{label.upper()}"),
            ]
            for xyz, grip, tag in plan:
                if env.primitive_steps >= config.max_primitives:
                    break
                env.execute_primitive(xyz, grip)
                trace.append(tag)

        # Open-loop agent blindly assumes completion once all planned primitives finish
        return AgentRunResult(
            agent_name=self.name,
            claimed_complete=True,
            primitive_steps=env.primitive_steps,
            trace=trace,
        )


class ReactiveUngatedAgent:
    """
    Baseline 2: Reactive Re-Planning Agent (No Pre-Execution Spatial Gatekeeper, No Contact Ledger).
    Re-reads object pose at the end of sub-plans and retries if target is far from goal,
    but executes straight-line low-altitude transits without collision checking or settled-state verification.
    """

    name = "Reactive-Ungated"

    def run_episode(self, env: TabletopManipulationEnv, obs0: Dict, config: EpisodeConfig) -> AgentRunResult:
        trace = []
        obs = obs0
        recoveries = 0

        subgoals = [("red", "red_pos", obs0["goal_primary_xy"].copy())]
        if config.task_family == "multi_object_sorting":
            subgoals.append(("blue", "blue_pos", obs0["goal_secondary_xy"].copy()))

        claimed_all = True
        for label, pos_key, goal_xy in subgoals:
            attempts = 0
            placed_loosely = False
            while attempts < 2 and env.primitive_steps + 5 <= config.max_primitives:
                attempts += 1
                if attempts > 1:
                    recoveries += 1
                cur_obj = obs[pos_key].copy()
                # Heuristic uncalibrated goal offset (simulating coarse open-vocabulary spatial grounding near tray rim)
                rng_local = np.random.default_rng(config.seed * 31 + attempts)
                drop_xy = goal_xy + rng_local.uniform(-0.058, 0.058, size=2)
                seq = [
                    ((cur_obj[0], cur_obj[1], 0.115), False, f"REACTIVE_APPROACH_{label}"),
                    ((cur_obj[0], cur_obj[1], 0.020), False, f"REACTIVE_DESCEND_{label}"),
                    ((cur_obj[0], cur_obj[1], 0.020), True, f"REACTIVE_GRASP_{label}"),
                    ((cur_obj[0], cur_obj[1], 0.125), True, f"REACTIVE_LIFT_{label}"),
                    ((drop_xy[0], drop_xy[1], 0.125), True, f"REACTIVE_DIRECT_TRANSIT_{label}"),
                    ((drop_xy[0], drop_xy[1], 0.068), False, f"REACTIVE_RELEASE_{label}"),
                    ((drop_xy[0], drop_xy[1], 0.140), False, f"REACTIVE_RETRACT_{label}"),
                ]
                for xyz, grip, tag in seq:
                    if env.primitive_steps >= config.max_primitives:
                        break
                    obs = env.execute_primitive(xyz, grip)
                    trace.append(tag)

                # Loose Euclidean XY check (0.105m > tray interior 0.072m, no velocity check -> prone to rim-drop false claims)
                dist_xy = float(np.linalg.norm(obs[pos_key][:2] - goal_xy))
                if dist_xy < 0.105:
                    placed_loosely = True
                    break

            if not placed_loosely:
                claimed_all = False

        return AgentRunResult(
            agent_name=self.name,
            claimed_complete=claimed_all,
            primitive_steps=env.primitive_steps,
            recovery_triggers=recoveries,
            trace=trace,
        )


class SpatialSafetyGatekeeper:
    """
    Layer 1 of EmbodiedAgent-Harness: Deterministic Pre-Execution 3D Trajectory & Workspace Guardrail.
    Validates every planned 3D segment (p_start -> p_target) against workspace limits and the
    3D obstacle safety envelope before motor execution, injecting collision-free clearance waypoints.
    """

    WORKSPACE_MIN = np.array([-0.36, -0.34, 0.016], dtype=float)
    WORKSPACE_MAX = np.array([0.33, 0.34, 0.320], dtype=float)
    SAFETY_MARGIN_XY = 0.056  # gripper half-width + safety buffer around obstacle radius
    SAFE_OVERFLIGHT_Z = 0.245  # safely clears obstacle_top_z (0.18m) + carried cube height

    def clamp_target(self, xyz: Tuple[float, float, float]) -> Tuple[np.ndarray, bool]:
        arr = np.asarray(xyz, dtype=float)
        clamped = np.clip(arr, self.WORKSPACE_MIN, self.WORKSPACE_MAX)
        changed = not np.allclose(arr, clamped, atol=1e-5)
        return clamped, changed

    def segment_intersects_obstacle_xy(
        self, p0_xy: np.ndarray, p1_xy: np.ndarray, obs_xy: np.ndarray, safe_radius: float
    ) -> bool:
        seg = p1_xy - p0_xy
        seg_len_sq = float(np.dot(seg, seg))
        if seg_len_sq < 1e-9:
            return float(np.linalg.norm(p0_xy - obs_xy)) < safe_radius
        t = float(np.clip(np.dot(obs_xy - p0_xy, seg) / seg_len_sq, 0.0, 1.0))
        closest = p0_xy + t * seg
        return float(np.linalg.norm(closest - obs_xy)) < safe_radius

    def plan_safe_waypoints(
        self, current_tcp: np.ndarray, target_xyz: Tuple[float, float, float], obs: Dict
    ) -> Tuple[List[Tuple[float, float, float]], int]:
        tgt, clamped = self.clamp_target(target_xyz)
        interventions = 1 if clamped else 0

        obs_xy = obs["obstacle_xy"]
        safe_r = float(obs["obstacle_radius"]) + self.SAFETY_MARGIN_XY
        min_z = min(float(current_tcp[2]), float(tgt[2]))

        # Check if straight 3D segment passes within obstacle cylinder below safe overflight altitude
        if min_z < self.SAFE_OVERFLIGHT_Z and self.segment_intersects_obstacle_xy(
            current_tcp[:2], tgt[:2], obs_xy, safe_r
        ):
            interventions += 1
            # Route cleanly via high-clearance overflight bridge above the 3D obstacle cylinder
            wp_ascend = (float(current_tcp[0]), float(current_tcp[1]), self.SAFE_OVERFLIGHT_Z)
            wp_cruise = (float(tgt[0]), float(tgt[1]), self.SAFE_OVERFLIGHT_Z)
            waypoints = [wp_ascend, wp_cruise]
            if abs(float(tgt[2]) - self.SAFE_OVERFLIGHT_Z) > 0.01:
                waypoints.append((float(tgt[0]), float(tgt[1]), float(tgt[2])))
            return waypoints, interventions

        return [(float(tgt[0]), float(tgt[1]), float(tgt[2]))], interventions


class ContactEvidenceLedger:
    """
    Layer 2 of EmbodiedAgent-Harness: Physics-Grounded Contact & Equilibrium Verifier.
    Separates intended motor commands from verified physical outcomes to prevent premature
    completion hallucinations and detect mid-trajectory grasp loss immediately.
    """

    @staticmethod
    def verify_grasp_acquired(obs: Dict, label: str, min_lift_z: float = 0.055) -> bool:
        dual_contact = obs[f"{label}_dual_contact"]
        obj_z = float(obs[f"{label}_pos"][2])
        return bool(dual_contact and obj_z >= min_lift_z)

    @staticmethod
    def verify_goal_equilibrium(obs: Dict, label: str, goal_xy: np.ndarray, half_extent: float = 0.068) -> bool:
        pos = obs[f"{label}_pos"]
        speed = float(obs[f"{label}_speed"])
        dx = abs(float(pos[0] - goal_xy[0]))
        dy = abs(float(pos[1] - goal_xy[1]))
        on_tray = 0.012 <= float(pos[2]) <= 0.050
        return (dx <= half_extent) and (dy <= half_extent) and on_tray and (speed < 0.022)


class EmbodiedAgentHarness:
    """
    Proposed 3-Layer Embodied Agent Execution Harness:
      1. SpatialSafetyGatekeeper (pre-execution 3D collision & workspace guardrail)
      2. ContactEvidenceLedger (dual-finger contact & static equilibrium verifier)
      3. ClosedLoopRecoveryController (immediate slip detection & budget-aware re-grasp)
    """

    name = "EmbodiedAgent-Harness"

    def __init__(self):
        self.gatekeeper = SpatialSafetyGatekeeper()
        self.ledger = ContactEvidenceLedger()

    def _safe_move(
        self,
        env: TabletopManipulationEnv,
        obs: Dict,
        target_xyz: Tuple[float, float, float],
        grip: bool,
        tag: str,
        trace: List[str],
        max_steps: int,
    ) -> Tuple[Dict, int]:
        wps, interv = self.gatekeeper.plan_safe_waypoints(obs["tcp_pos"], target_xyz, obs)
        for idx, wp in enumerate(wps):
            if env.primitive_steps >= max_steps:
                break
            obs = env.execute_primitive(wp, grip, duration_steps=230)
            trace.append(f"{tag}_WP{idx+1}" if len(wps) > 1 else tag)
        return obs, interv

    def run_episode(self, env: TabletopManipulationEnv, obs0: Dict, config: EpisodeConfig) -> AgentRunResult:
        trace: List[str] = []
        obs = obs0
        total_interventions = 0
        recoveries = 0

        subgoals = [("red", obs0["goal_primary_xy"].copy())]
        if config.task_family == "multi_object_sorting":
            subgoals.append(("blue", obs0["goal_secondary_xy"].copy()))

        all_verified = True

        for label, goal_xy in subgoals:
            verified_placed = False
            attempt = 0

            while attempt < 3 and env.primitive_steps < config.max_primitives:
                attempt += 1
                if attempt > 1:
                    recoveries += 1
                    obs = env.settle(60)

                obj_pos = obs[f"{label}_pos"].copy()

                # 1. Safe pre-grasp approach above current grounded object pose
                obs, iv = self._safe_move(
                    env, obs, (obj_pos[0], obj_pos[1], 0.13), False, f"SAFE_APPROACH_{label}", trace, config.max_primitives
                )
                total_interventions += iv

                # 2. Descend & close parallel-jaw gripper
                if env.primitive_steps >= config.max_primitives:
                    break
                obs = env.execute_primitive((obj_pos[0], obj_pos[1], 0.020), False, duration_steps=190)
                trace.append(f"DESCEND_{label}")

                if env.primitive_steps >= config.max_primitives:
                    break
                obs = env.execute_primitive((obj_pos[0], obj_pos[1], 0.020), True, duration_steps=180)
                trace.append(f"GRASP_{label}")

                # 3. Verification lift & immediate contact-ledger check (catches mid-lift slips immediately!)
                if env.primitive_steps >= config.max_primitives:
                    break
                obs = env.execute_primitive((obj_pos[0], obj_pos[1], 0.135), True, duration_steps=230)
                trace.append(f"VERIFY_LIFT_{label}")

                if not self.ledger.verify_grasp_acquired(obs, label):
                    trace.append(f"LEDGER_SLIP_DETECTED_ABORT_TRANSIT_{label}")
                    continue  # Immediately re-ground & re-grasp without wasting transit steps!

                # 4. Gatekeeper-verified collision-free 3D transit to goal tray center
                obs, iv = self._safe_move(
                    env, obs, (goal_xy[0], goal_xy[1], 0.135), True, f"SAFE_TRANSIT_{label}", trace, config.max_primitives
                )
                total_interventions += iv

                # Re-check contact after transit before lowering into tray
                if not self.ledger.verify_grasp_acquired(obs, label, min_lift_z=0.045):
                    trace.append(f"LEDGER_TRANSIT_LOSS_DETECTED_{label}")
                    continue

                # 5. Controlled low-height placement inside tray & gentle release
                if env.primitive_steps < config.max_primitives:
                    obs = env.execute_primitive((goal_xy[0], goal_xy[1], 0.042), True, duration_steps=180)
                    trace.append(f"LOWER_IN_TRAY_{label}")
                if env.primitive_steps < config.max_primitives:
                    obs = env.execute_primitive((goal_xy[0], goal_xy[1], 0.048), False, duration_steps=150)
                    trace.append(f"RELEASE_{label}")
                if env.primitive_steps < config.max_primitives:
                    obs = env.execute_primitive((goal_xy[0], goal_xy[1], 0.155), False, duration_steps=160)
                    trace.append(f"RETRACT_{label}")

                obs = env.settle(70)
                if self.ledger.verify_goal_equilibrium(obs, label, goal_xy):
                    verified_placed = True
                    trace.append(f"LEDGER_VERIFIED_GOAL_{label}")
                    break

            if not verified_placed:
                all_verified = False

        return AgentRunResult(
            agent_name=self.name,
            claimed_complete=all_verified,
            primitive_steps=env.primitive_steps,
            gatekeeper_interventions=total_interventions,
            recovery_triggers=recoveries,
            trace=trace,
        )
