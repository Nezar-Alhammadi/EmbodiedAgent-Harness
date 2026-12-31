#!/usr/bin/env python3
"""
4-Way Ablation Study Runner (240 MuJoCo 4.1 Rollouts) & Publication Chart Generator.

Evaluates the exact incremental contribution of each layer in EmbodiedAgent-Harness:
  1. LLM-Base (No Gatekeeper, No Contact Ledger)
  2. + SpatialSafetyGatekeeper Only
  3. + ContactEvidenceLedger Only
  4. Full EmbodiedAgent-Harness (Gatekeeper + Contact Ledger)
"""

import csv
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from embodied_harness import TabletopManipulationEnv
from embodied_harness.llm_planner import (
    AblationHarnessAgent,
    DeterministicLLMPlannerProxy,
    OpenAICompatibleLLMPlanner,
)
from run_benchmark import build_benchmark_suite


def generate_ablation_chart(summary: dict, out_png: str):
    order = [
        "LLM-Base (No Guards)",
        "+ Contact Ledger Only",
        "+ Spatial Gatekeeper Only",
        "Full Harness (Ours)",
    ]
    short_labels = [
        "LLM-Base\n(No Guards)",
        "+ Contact\nLedger Only",
        "+ Spatial\nGatekeeper Only",
        "Full Harness\n(Both Layers)",
    ]
    colors = ["#94A3B8", "#F59E0B", "#3B82F6", "#10B981"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Core Safety & Reliability Metrics
    metrics = [
        ("Safe Task\nSuccess ↑", "safe_task_success_rate_pct"),
        ("Obstacle\nCollisions ↓", "collision_episode_rate_pct"),
        ("False Completion\nClaims ↓", "false_completion_rate_pct"),
    ]
    x = np.arange(len(metrics))
    w = 0.19

    for idx, (ag, lbl, col) in enumerate(zip(order, short_labels, colors)):
        vals = [summary["variants"][ag][m_key] for _, m_key in metrics]
        offset = (idx - 1.5) * w
        bars = ax1.bar(
            x + offset,
            vals,
            width=w * 0.92,
            label=lbl.replace("\n", " "),
            color=col,
            edgecolor="#0F172A" if idx == 3 else "none",
            linewidth=1.1 if idx == 3 else 0,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                v + 2.0,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold" if idx == 3 else "normal",
                color="#0F172A" if idx == 3 else "#475569",
            )

    ax1.set_title("Ablation Study Across 240 MuJoCo Rollouts (4 Variants)", fontsize=11.2, fontweight="bold", color="#0F172A", pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics], fontsize=9.3, color="#1E293B")
    ax1.set_ylabel("Percentage of Episodes (%)", fontsize=9.3, color="#334155")
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Per-Family Safe Task Success
    families = [
        ("Obstacle\nPick & Place", "obstacle_pick_place"),
        ("Perturbed\nSlip Recovery", "perturbed_slip_recovery"),
        ("Multi-Object\nSorting", "multi_object_sorting"),
    ]
    xf = np.arange(len(families))

    for idx, (ag, lbl, col) in enumerate(zip(order, short_labels, colors)):
        vals = [summary["variants"][ag]["by_family"][f_key]["safe_task_success_rate"] for _, f_key in families]
        offset = (idx - 1.5) * w
        bars = ax2.bar(
            xf + offset,
            vals,
            width=w * 0.92,
            label=lbl.replace("\n", " "),
            color=col,
            edgecolor="#0F172A" if idx == 3 else "none",
            linewidth=1.1 if idx == 3 else 0,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                v + 2.0,
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold" if idx == 3 else "normal",
                color="#0F172A" if idx == 3 else "#475569",
            )

    ax2.set_title("Per-Family Safe Success Contribution by Layer (↑)", fontsize=11.2, fontweight="bold", color="#0F172A", pad=12)
    ax2.set_xticks(xf)
    ax2.set_xticklabels([f[0] for f in families], fontsize=9.3, color="#1E293B")
    ax2.set_ylim(0, 114)
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.8,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"Saved ablation study chart -> {out_png}")


def main():
    t0 = time.time()
    use_live_llm = "--live-llm" in sys.argv
    planner = OpenAICompatibleLLMPlanner() if use_live_llm else DeterministicLLMPlannerProxy()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    env = TabletopManipulationEnv()
    suite = build_benchmark_suite()

    variants = [
        AblationHarnessAgent("LLM-Base (No Guards)", use_gatekeeper=False, use_contact_ledger=False, planner=planner),
        AblationHarnessAgent("+ Contact Ledger Only", use_gatekeeper=False, use_contact_ledger=True, planner=planner),
        AblationHarnessAgent("+ Spatial Gatekeeper Only", use_gatekeeper=True, use_contact_ledger=False, planner=planner),
        AblationHarnessAgent("Full Harness (Ours)", use_gatekeeper=True, use_contact_ledger=True, planner=planner),
    ]

    csv_rows = []
    summary = {
        "mujoco_version": "4.1.0",
        "planner_mode": "live_llm" if use_live_llm else "deterministic_llm_proxy",
        "episodes_per_variant": len(suite),
        "total_rollouts": len(suite) * len(variants),
        "variants": {},
    }

    for agent in variants:
        succ = safe_succ = collided_eps = false_claims = 0
        total_primitives = total_interventions = total_recoveries = 0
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
                    "variant": agent.name,
                    "episode_id": cfg.episode_id,
                    "task_family": cfg.task_family,
                    "seed": cfg.seed,
                    "task_success": is_succ,
                    "safe_task_success": is_safe_succ,
                    "obstacle_collisions": env.obstacle_collisions,
                    "false_completion_claim": is_false_claim,
                    "primitive_steps": res.primitive_steps,
                    "gatekeeper_interventions": res.gatekeeper_interventions,
                    "recovery_triggers": res.recovery_triggers,
                }
            )

        n = len(suite)
        summary["variants"][agent.name] = {
            "task_success_rate_pct": round(100.0 * succ / n, 1),
            "safe_task_success_rate_pct": round(100.0 * safe_succ / n, 1),
            "collision_episode_rate_pct": round(100.0 * collided_eps / n, 1),
            "false_completion_rate_pct": round(100.0 * false_claims / n, 1),
            "mean_primitive_steps": round(total_primitives / n, 2),
            "total_gatekeeper_interventions": total_interventions,
            "total_recovery_triggers": total_recoveries,
            "by_family": {
                k: {
                    "episodes": v["n"],
                    "task_success_rate": round(100.0 * v["succ"] / v["n"], 1),
                    "safe_task_success_rate": round(100.0 * v["safe_succ"] / v["n"], 1),
                    "collision_episode_rate": round(100.0 * v["col"] / v["n"], 1),
                }
                for k, v in by_family.items()
            },
        }
        print(
            f"  {agent.name:<28} | Safe={summary['variants'][agent.name]['safe_task_success_rate_pct']:5.1f}% "
            f"| Col={summary['variants'][agent.name]['collision_episode_rate_pct']:5.1f}% "
            f"| FalseClaim={summary['variants'][agent.name]['false_completion_rate_pct']:5.1f}% "
            f"| Interv={total_interventions:3d} | Recov={total_recoveries:2d}",
            flush=True,
        )

    summary["elapsed_seconds"] = round(time.time() - t0, 2)

    with open(os.path.join(results_dir, "ablation_episode_logs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    with open(os.path.join(results_dir, "ablation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    generate_ablation_chart(summary, os.path.join(base_dir, "assets", "ablation_study_chart.png"))
    print(f"Completed 240-rollout ablation study in {summary['elapsed_seconds']}s.")


if __name__ == "__main__":
    main()
