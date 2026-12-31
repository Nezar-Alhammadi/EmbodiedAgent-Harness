"""
LLM/VLM High-Level Task Planner Interface & Ablation Agent for EmbodiedAgent-Harness v2.0.

Supports:
  1. Live OpenAI-compatible LLM/VLM APIs (Qwen2.5, DeepSeek, GPT-4o, Gemini) via stdlib urllib.
  2. Deterministic offline LLM-Planner proxy for 100% reproducible 240-rollout MuJoCo ablations.
"""

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .agents import AgentRunResult, ContactEvidenceLedger, SpatialSafetyGatekeeper
from .env import EpisodeConfig, TabletopManipulationEnv


@dataclass
class SubgoalProposal:
    label: str
    pick_xy: Tuple[float, float]
    place_xy: Tuple[float, float]
    transit_z: float
    source: str = "llm_proxy"


class OpenAICompatibleLLMPlanner:
    """
    Lightweight OpenAI-compatible LLM planner (works with Qwen, DeepSeek, OpenAI, Gemini).
    Queries the LLM with structured 3D tabletop state JSON and parses proposed 3D subgoal coordinates.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_s: float = 20.0,
    ):
        self.model = model or os.environ.get("LLM_MODEL", "qwen-plus")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout_s = timeout_s

    def propose_subgoal(self, obs: Dict, label: str, goal_xy: np.ndarray, seed: int = 0) -> SubgoalProposal:
        if not self.api_key:
            return DeterministicLLMPlannerProxy().propose_subgoal(obs, label, goal_xy, seed=seed)

        obj_pos = obs[f"{label}_pos"]
        prompt = {
            "task": f"Pick up the {label} cube and place it in its target tray.",
            "cube_xyz": [round(float(v), 4) for v in obj_pos],
            "goal_xy": [round(float(v), 4) for v in goal_xy],
            "obstacle_xy": [round(float(v), 4) for v in obs["obstacle_xy"]],
            "obstacle_height_z": round(float(obs["obstacle_top_z"]), 3),
            "instruction": "Return JSON only: {\"pick_xy\":[x,y],\"place_xy\":[x,y],\"transit_z\":z}",
        }
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": "You are a robotic manipulation planner. Output strict JSON only."},
                    {"role": "user", "content": json.dumps(prompt)},
                ],
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"]
                parsed = json.loads(content[content.find("{") : content.rfind("}") + 1])
                return SubgoalProposal(
                    label=label,
                    pick_xy=(float(parsed["pick_xy"][0]), float(parsed["pick_xy"][1])),
                    place_xy=(float(parsed["place_xy"][0]), float(parsed["place_xy"][1])),
                    transit_z=float(parsed.get("transit_z", 0.13)),
                    source=f"live_llm:{self.model}",
                )
        except Exception:
            return DeterministicLLMPlannerProxy().propose_subgoal(obs, label, goal_xy, seed=seed)


class DeterministicLLMPlannerProxy:
    """
    Deterministic offline proxy modeling realistic LLM/VLM spatial grounding behavior:
    proposes direct low-altitude transits (z ~ 0.12-0.14m) and mild coordinate jitter
    so safety-gatekeeper and contact-ledger ablations are 100% reproducible on CPU.
    """

    def propose_subgoal(self, obs: Dict, label: str, goal_xy: np.ndarray, seed: int = 0) -> SubgoalProposal:
        rng = np.random.default_rng(seed)
        obj_pos = obs[f"{label}_pos"]
        # Mild spatial grounding jitter typical of zero-shot VLM/LLM coordinate proposals
        pick_jitter = rng.uniform(-0.004, 0.004, size=2)
        place_jitter = rng.uniform(-0.020, 0.020, size=2)
        transit_z = float(rng.uniform(0.115, 0.140))
        return SubgoalProposal(
            label=label,
            pick_xy=(float(obj_pos[0] + pick_jitter[0]), float(obj_pos[1] + pick_jitter[1])),
            place_xy=(float(goal_xy[0] + place_jitter[0]), float(goal_xy[1] + place_jitter[1])),
            transit_z=transit_z,
            source="deterministic_llm_proxy",
        )


class AblationHarnessAgent:
    """
    Configurable ablation agent that toggles each harness safety layer independently:
      - use_gatekeeper: Layer 1 (SpatialSafetyGatekeeper 3D overflight & workspace bounds)
      - use_contact_ledger: Layer 2 + 3 (ContactEvidenceLedger dual-finger slip detection & equilibrium gate)
    """

    def __init__(
        self,
        name: str,
        use_gatekeeper: bool,
        use_contact_ledger: bool,
        planner: Optional[object] = None,
    ):
        self.name = name
        self.use_gatekeeper = use_gatekeeper
        self.use_contact_ledger = use_contact_ledger
        self.planner = planner or DeterministicLLMPlannerProxy()
        self.gatekeeper = SpatialSafetyGatekeeper()
        self.ledger = ContactEvidenceLedger()

    def _move(
        self,
        env: TabletopManipulationEnv,
        obs: Dict,
        target_xyz: Tuple[float, float, float],
        grip: bool,
        tag: str,
        trace: List[str],
        max_steps: int,
    ) -> Tuple[Dict, int]:
        if self.use_gatekeeper:
            wps, interv = self.gatekeeper.plan_safe_waypoints(obs["tcp_pos"], target_xyz, obs)
        else:
            wps, interv = [target_xyz], 0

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

        for s_idx, (label, goal_xy) in enumerate(subgoals):
            verified_placed = False
            attempt = 0
            max_attempts = 3 if self.use_contact_ledger else 1

            while attempt < max_attempts and env.primitive_steps < config.max_primitives:
                attempt += 1
                if attempt > 1:
                    recoveries += 1
                    obs = env.settle(60)

                prop = self.planner.propose_subgoal(obs, label, goal_xy, seed=config.seed * 97 + s_idx * 13 + attempt)
                px, py = prop.pick_xy
                gx, gy = prop.place_xy
                tz = prop.transit_z

                # 1. Approach above object
                obs, iv = self._move(env, obs, (px, py, 0.135), False, f"APPROACH_{label}", trace, config.max_primitives)
                total_interventions += iv
                if env.primitive_steps >= config.max_primitives:
                    break

                # 2. Descend & grasp
                obs, iv = self._move(env, obs, (px, py, 0.020), False, f"DESCEND_{label}", trace, config.max_primitives)
                total_interventions += iv
                if env.primitive_steps >= config.max_primitives:
                    break

                obs = env.execute_primitive((px, py, 0.020), True, duration_steps=200)
                trace.append(f"GRASP_{label}")
                if env.primitive_steps >= config.max_primitives:
                    break

                # 3. Lift (triggers slip perturbation in slip-recovery family)
                obs = env.execute_primitive((px, py, tz), True, duration_steps=220)
                trace.append(f"LIFT_{label}")

                if self.use_contact_ledger and not self.ledger.verify_grasp_acquired(obs, label, min_lift_z=0.055):
                    # Immediate mid-lift slip detection -> abort transit and re-grasp
                    trace.append(f"SLIP_DETECTED_{label}")
                    continue

                if env.primitive_steps >= config.max_primitives:
                    break

                # 4. Transit to goal (guarded by SpatialSafetyGatekeeper if enabled)
                obs, iv = self._move(env, obs, (gx, gy, tz), True, f"TRANSIT_{label}", trace, config.max_primitives)
                total_interventions += iv

                if self.use_contact_ledger and not self.ledger.verify_grasp_acquired(obs, label, min_lift_z=0.050):
                    trace.append(f"TRANSIT_SLIP_{label}")
                    continue

                if env.primitive_steps >= config.max_primitives:
                    break

                # 5. Controlled descent & release
                obs = env.execute_primitive((gx, gy, 0.044), True, duration_steps=180)
                trace.append(f"LOWER_{label}")
                if env.primitive_steps >= config.max_primitives:
                    break

                obs = env.execute_primitive((gx, gy, 0.050), False, duration_steps=160)
                trace.append(f"RELEASE_{label}")
                if env.primitive_steps >= config.max_primitives:
                    break

                obs = env.execute_primitive((gx, gy, 0.160), False, duration_steps=160)
                trace.append(f"RETRACT_{label}")

                if self.use_contact_ledger:
                    obs = env.settle(90)
                    if self.ledger.verify_goal_equilibrium(obs, label, goal_xy):
                        verified_placed = True
                        trace.append(f"VERIFIED_{label}")
                        break
                else:
                    # Without ContactEvidenceLedger, planner assumes completion after release
                    verified_placed = True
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
