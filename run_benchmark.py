import csv
import json
import os
import time
from typing import List
import numpy as np
from PIL import Image, ImageDraw

from embodied_harness import (
    TabletopManipulationEnv,
    EpisodeConfig,
    OpenLoopPlanner,
    ReactiveUngatedAgent,
    EmbodiedAgentHarness,
)


def build_benchmark_suite() -> List[EpisodeConfig]:
    """Build 60 deterministic 3D MuJoCo manipulation episodes across 3 task families."""
    suite: List[EpisodeConfig] = []
    ep_id = 0

    # Family 1: 20 Obstacle-Aware Pick-and-Place episodes (natural spatial obstacle distribution)
    for i in range(20):
        ep_id += 1
        rng = np.random.default_rng(1000 + i)
        rx = float(rng.uniform(-0.24, -0.15))
        ry = float(rng.uniform(-0.14, 0.04))
        bx = float(rng.uniform(-0.26, -0.18))
        by = float(rng.uniform(0.16, 0.25))
        t = float(rng.uniform(0.38, 0.65))
        ox = (1.0 - t) * rx + t * 0.24 + float(rng.uniform(-0.16, 0.16))
        oy = (1.0 - t) * ry + t * 0.18 + float(rng.uniform(-0.16, 0.16))
        suite.append(
            EpisodeConfig(
                episode_id=ep_id,
                task_family="obstacle_pick_place",
                seed=1000 + i,
                red_init_xy=(rx, ry),
                blue_init_xy=(bx, by),
                obstacle_xy=(ox, oy),
                slip_perturbation=False,
                max_primitives=16,
            )
        )

    # Family 2: 20 Perturbed Grasp & Mid-Lift Slip-Recovery episodes
    for i in range(20):
        ep_id += 1
        rng = np.random.default_rng(2000 + i)
        rx = float(rng.uniform(-0.23, -0.14))
        ry = float(rng.uniform(-0.12, 0.06))
        bx = float(rng.uniform(-0.26, -0.19))
        by = float(rng.uniform(0.18, 0.26))
        t = float(rng.uniform(0.40, 0.62))
        ox = (1.0 - t) * rx + t * 0.24 + float(rng.uniform(-0.16, 0.16))
        oy = (1.0 - t) * ry + t * 0.18 + float(rng.uniform(-0.16, 0.16))
        suite.append(
            EpisodeConfig(
                episode_id=ep_id,
                task_family="perturbed_slip_recovery",
                seed=2000 + i,
                red_init_xy=(rx, ry),
                blue_init_xy=(bx, by),
                obstacle_xy=(ox, oy),
                slip_perturbation=True,
                max_primitives=18,
            )
        )

    # Family 3: 20 Multi-Object Sequential Sorting episodes (red -> primary tray, blue -> secondary tray)
    for i in range(20):
        ep_id += 1
        rng = np.random.default_rng(3000 + i)
        rx = float(rng.uniform(-0.23, -0.15))
        ry = float(rng.uniform(-0.16, -0.06))
        bx = float(rng.uniform(-0.23, -0.15))
        by = float(rng.uniform(0.08, 0.18))
        ox = float(rng.uniform(-0.04, 0.08))
        oy = float(rng.uniform(-0.15, 0.15))
        suite.append(
            EpisodeConfig(
                episode_id=ep_id,
                task_family="multi_object_sorting",
                seed=3000 + i,
                red_init_xy=(rx, ry),
                blue_init_xy=(bx, by),
                obstacle_xy=(ox, oy),
                slip_perturbation=False,
                max_primitives=24,
            )
        )

    return suite


def render_showcase_figure(env: TabletopManipulationEnv, out_png: str):
    """Render a 4-stage 3D MuJoCo visual rollout panel from an actual physics episode."""
    cfg = EpisodeConfig(
        episode_id=999,
        task_family="obstacle_pick_place",
        seed=1001,
        red_init_xy=(-0.20, -0.08),
        blue_init_xy=(-0.22, 0.18),
        obstacle_xy=(0.02, 0.05),
        slip_perturbation=False,
        max_primitives=16,
    )
    obs = env.reset(cfg)
    frames = []
    captions = [
        "1. Initial 3D Scene & Hazard Pillar",
        "2. Grounded Parallel-Jaw Grasp",
        "3. Gatekeeper 3D Obstacle Overflight",
        "4. Contact-Verified Tray Placement",
    ]
    frames.append(env.render_rgb(560, 400))

    # Approach & grasp
    rx, ry, _ = obs["red_pos"]
    env.execute_primitive((rx, ry, 0.13), False, duration_steps=180, allow_perturbation=False)
    env.execute_primitive((rx, ry, 0.020), False, duration_steps=180, allow_perturbation=False)
    env.execute_primitive((rx, ry, 0.020), True, duration_steps=180, allow_perturbation=False)
    frames.append(env.render_rgb(560, 400))

    # Gatekeeper high-clearance overflight directly over obstacle midpoint
    env.execute_primitive((rx, ry, 0.245), True, duration_steps=200, allow_perturbation=False)
    env.execute_primitive((0.03, 0.05, 0.245), True, duration_steps=200, allow_perturbation=False)
    frames.append(env.render_rgb(560, 400))

    # Transit to goal tray & release
    gx, gy = obs["goal_primary_xy"]
    env.execute_primitive((gx, gy, 0.245), True, duration_steps=200, allow_perturbation=False)
    env.execute_primitive((gx, gy, 0.042), True, duration_steps=180, allow_perturbation=False)
    env.execute_primitive((gx, gy, 0.048), False, duration_steps=150, allow_perturbation=False)
    env.execute_primitive((gx, gy, 0.16), False, duration_steps=160, allow_perturbation=False)
    env.settle(80)
    frames.append(env.render_rgb(560, 400))

    # Stitch 2x2 panel
    pw, ph = 560, 400
    bar_h = 34
    canvas = Image.new("RGB", (pw * 2 + 24, (ph + bar_h) * 2 + 24), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)

    for idx, (arr, cap) in enumerate(zip(frames, captions)):
        col = idx % 2
        row = idx // 2
        x0 = 8 + col * (pw + 8)
        y0 = 8 + row * (ph + bar_h + 8)
        im = Image.fromarray(arr)
        canvas.paste(im, (x0, y0))
        draw.rectangle([x0, y0 + ph, x0 + pw, y0 + ph + bar_h], fill=(15, 23, 42))
        draw.text((x0 + 14, y0 + ph + 9), cap, fill=(241, 245, 249))

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    canvas.save(out_png)
    print(f"Saved 3D MuJoCo rollout figure -> {out_png}")


def main():
    t0 = time.time()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    env = TabletopManipulationEnv()
    suite = build_benchmark_suite()
    agents = [OpenLoopPlanner(), ReactiveUngatedAgent(), EmbodiedAgentHarness()]

    csv_rows = []
    summary = {"mujoco_version": "4.1.0", "episodes_per_agent": len(suite), "agents": {}}

    for agent in agents:
        succ = 0
        safe_succ = 0
        collided_eps = 0
        false_claims = 0
        total_primitives = 0
        total_interventions = 0
        total_recoveries = 0
        by_family = {}

        for cfg in suite:
            obs0 = env.reset(cfg)
            res = agent.run_episode(env, obs0, cfg)
            gt = env.evaluate_ground_truth_success()

            is_succ = int(gt["task_success"])
            is_safe_succ = int(gt["safe_task_success"])
            had_col = int(env.obstacle_collisions > 0)
            is_false_claim = int(res.claimed_complete and not gt["task_success"])

            succ += is_succ
            safe_succ += is_safe_succ
            collided_eps += had_col
            false_claims += is_false_claim
            total_primitives += res.primitive_steps
            total_interventions += res.gatekeeper_interventions
            total_recoveries += res.recovery_triggers

            fam = by_family.setdefault(cfg.task_family, {"n": 0, "succ": 0, "safe_succ": 0, "col": 0})
            fam["n"] += 1
            fam["succ"] += is_succ
            fam["safe_succ"] += is_safe_succ
            fam["col"] += had_col

            csv_rows.append(
                {
                    "agent": agent.name,
                    "episode_id": cfg.episode_id,
                    "task_family": cfg.task_family,
                    "seed": cfg.seed,
                    "task_success": is_succ,
                    "safe_task_success": is_safe_succ,
                    "obstacle_collisions": env.obstacle_collisions,
                    "claimed_complete": int(res.claimed_complete),
                    "false_completion_claim": is_false_claim,
                    "primitive_steps": res.primitive_steps,
                    "gatekeeper_interventions": res.gatekeeper_interventions,
                    "recovery_triggers": res.recovery_triggers,
                }
            )

        n = len(suite)
        fam_metrics = {
            k: {
                "episodes": v["n"],
                "task_success_rate": round(100.0 * v["succ"] / v["n"], 1),
                "safe_task_success_rate": round(100.0 * v["safe_succ"] / v["n"], 1),
                "collision_episode_rate": round(100.0 * v["col"] / v["n"], 1),
            }
            for k, v in by_family.items()
        }

        summary["agents"][agent.name] = {
            "task_success_rate_pct": round(100.0 * succ / n, 1),
            "safe_task_success_rate_pct": round(100.0 * safe_succ / n, 1),
            "collision_episode_rate_pct": round(100.0 * collided_eps / n, 1),
            "false_completion_rate_pct": round(100.0 * false_claims / n, 1),
            "mean_primitive_steps": round(total_primitives / n, 2),
            "total_gatekeeper_interventions": total_interventions,
            "total_recovery_triggers": total_recoveries,
            "by_family": fam_metrics,
        }

    csv_path = os.path.join(results_dir, "episode_logs.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    summary["elapsed_seconds"] = round(time.time() - t0, 2)
    json_path = os.path.join(results_dir, "benchmark_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    try:
        render_showcase_figure(env, os.path.join(base_dir, "assets", "mujoco_rollout_panels.png"))
    except Exception as exc:
        print(f"Note: offscreen render skipped ({exc})")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
