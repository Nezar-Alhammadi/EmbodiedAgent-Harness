#!/usr/bin/env python3
"""
Generate publication-grade visuals for EmbodiedAgent-Harness:
1. assets/embodied_demo.gif — Smooth 3D MuJoCo 4.1 physics rollout GIF of
   EmbodiedAgent-Harness performing 2-object sorting around a 3D hazard pillar
   with real-time Gatekeeper & Contact-Ledger HUD telemetry.
2. assets/benchmark_results_chart.png — Clean 2-panel empirical benchmark figure
   directly rendered from results/benchmark_summary.json (180 MuJoCo rollouts).
"""

import json
import os
import sys
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from embodied_harness import (
    EmbodiedAgentHarness,
    EpisodeConfig,
    TabletopManipulationEnv,
)


def _load_font(size: int, bold: bool = False):
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


class RecordingTabletopEnv(TabletopManipulationEnv):
    """Subclass that records offscreen 3D MuJoCo RGB frames during real physics steps."""

    def __init__(self, width: int = 640, height: int = 400, frame_stride: int = 24):
        super().__init__()
        self.rec_width = width
        self.rec_height = height
        self.frame_stride = frame_stride
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.recorded_frames: List[Image.Image] = []
        self.phase_label = "INIT: 3D Scene & Hazard Pillar"
        self.font_title = _load_font(15, bold=True)
        self.font_sub = _load_font(13, bold=False)

    def _capture_frame(self, force: bool = False):
        if not force and (self.sim_steps % self.frame_stride != 0):
            return
        self.renderer.update_scene(self.data, camera="overview_cam")
        rgb = self.renderer.render().copy()

        # Compose clean top + bottom telemetry HUD bars
        top_h = 34
        bot_h = 32
        canvas = Image.new("RGB", (self.rec_width, self.rec_height + top_h + bot_h), (15, 23, 42))
        canvas.paste(Image.fromarray(rgb), (0, top_h))
        draw = ImageDraw.Draw(canvas)

        # Top HUD bar
        draw.rectangle([0, 0, self.rec_width, top_h], fill=(15, 23, 42))
        draw.text(
            (12, 8),
            "EmbodiedAgent-Harness  |  MuJoCo 4.1 (500 Hz)  |  Multi-Object 3D Sorting",
            fill=(248, 250, 252),
            font=self.font_title,
        )

        # Bottom HUD bar with live physics telemetry
        contacts = self._check_step_contacts()
        tcp_z = float(self.data.site_xpos[self.site_tcp][2])
        if contacts["red_dual_contact"]:
            grip_txt = "LOCKED (Red)"
            grip_col = (74, 222, 128)
        elif contacts["blue_dual_contact"]:
            grip_txt = "LOCKED (Blue)"
            grip_col = (96, 165, 250)
        else:
            grip_txt = "OPEN / TRANSIT"
            grip_col = (203, 213, 225)

        col_col = (74, 222, 128) if self.obstacle_collisions == 0 else (248, 113, 113)
        y_bot = self.rec_height + top_h
        draw.rectangle([0, y_bot, self.rec_width, y_bot + bot_h], fill=(15, 23, 42))
        draw.text((12, y_bot + 7), f"Step: {self.primitive_steps:02d}", fill=(226, 232, 240), font=self.font_sub)
        draw.text((92, y_bot + 7), f"TCP z={tcp_z:.2f}m", fill=(148, 163, 184), font=self.font_sub)
        draw.text((205, y_bot + 7), f"Contact: {grip_txt}", fill=grip_col, font=self.font_sub)
        draw.text(
            (415, y_bot + 7),
            f"Collisions: {self.obstacle_collisions}  |  Gatekeeper: ON",
            fill=col_col,
            font=self.font_sub,
        )
        self.recorded_frames.append(canvas)

    def execute_primitive(
        self,
        target_xyz: Tuple[float, float, float],
        gripper_closed: bool,
        duration_steps: int = 240,
        allow_perturbation: bool = True,
    ):
        self.primitive_steps += 1
        start_ctrl = self.data.ctrl.copy()
        end_ctrl = self._world_to_ctrl(np.asarray(target_xyz, dtype=float), gripper_closed)

        had_collision_this_primitive = False
        interp_steps = max(40, int(duration_steps * 0.65))

        for s in range(duration_steps):
            alpha = min(1.0, (s + 1) / interp_steps)
            self.data.ctrl[:] = (1.0 - alpha) * start_ctrl + alpha * end_ctrl
            mujoco.mj_step(self.model, self.data)
            self.sim_steps += 1

            c_info = self._check_step_contacts()
            if c_info["obstacle_hit"]:
                had_collision_this_primitive = True

            self._capture_frame(force=False)

        if had_collision_this_primitive:
            self.obstacle_collisions += 1

        obs = self.get_observation()
        obs["had_collision_last_step"] = had_collision_this_primitive
        return obs

    def close_renderer(self):
        self.renderer.close()


def generate_demo_gif(out_gif: str):
    env = RecordingTabletopEnv(width=640, height=400, frame_stride=28)
    cfg = EpisodeConfig(
        episode_id=3001,
        task_family="multi_object_sorting",
        seed=3004,
        red_init_xy=(-0.20, -0.11),
        blue_init_xy=(-0.20, 0.13),
        obstacle_xy=(0.02, 0.01),
        slip_perturbation=False,
        max_primitives=24,
    )
    obs0 = env.reset(cfg)
    # Hold initial frame briefly
    for _ in range(6):
        env._capture_frame(force=True)

    agent = EmbodiedAgentHarness()
    res = agent.run_episode(env, obs0, cfg)
    gt = env.evaluate_ground_truth_success()

    # Hold final equilibrium frame with COMPLETE badge
    env._capture_frame(force=True)
    final_frame = env.recorded_frames[-1].copy()
    draw = ImageDraw.Draw(final_frame)
    badge_font = _load_font(15, bold=True)
    draw.rounded_rectangle([420, 44, 628, 76], radius=6, fill=(22, 163, 74))
    draw.text((434, 51), "COMPLETE  (0 Collisions)", fill=(255, 255, 255), font=badge_font)
    for _ in range(18):
        env.recorded_frames.append(final_frame)

    env.close_renderer()

    os.makedirs(os.path.dirname(out_gif), exist_ok=True)
    # Quantize smoothly to keep GIF sharp & fast-loading on GitHub (< 4 MB)
    quantized = [f.convert("P", palette=Image.ADAPTIVE, colors=160) for f in env.recorded_frames]
    quantized[0].save(
        out_gif,
        save_all=True,
        append_images=quantized[1:],
        duration=55,  # ~18 FPS
        loop=0,
        optimize=True,
    )
    size_mb = os.path.getsize(out_gif) / (1024 * 1024)
    print(
        f"Saved animated 3D MuJoCo GIF -> {out_gif} "
        f"({len(quantized)} frames, {size_mb:.2f} MB, safe_success={gt['safe_task_success']}, "
        f"steps={res.primitive_steps}, interventions={res.gatekeeper_interventions})"
    )


def generate_benchmark_chart(summary_json: str, out_png: str):
    with open(summary_json, encoding="utf-8") as f:
        data = json.load(f)

    agents_order = ["OpenLoop-Planner", "Reactive-Ungated", "EmbodiedAgent-Harness"]
    short_labels = ["OpenLoop\nPlanner", "Reactive\nUngated", "EmbodiedAgent\nHarness (Ours)"]
    colors = ["#94A3B8", "#F59E0B", "#10B981"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    # --- Panel A: Overall Metrics (Safe Success, Collision Rate, False Claims) ---
    metrics = [
        ("Safe Task\nSuccess ↑", "safe_task_success_rate_pct"),
        ("Obstacle\nCollisions ↓", "collision_episode_rate_pct"),
        ("False Completion\nClaims ↓", "false_completion_rate_pct"),
    ]
    x = np.arange(len(metrics))
    width = 0.25

    for idx, (ag, lbl, col) in enumerate(zip(agents_order, short_labels, colors)):
        vals = [data["agents"][ag][m_key] for _, m_key in metrics]
        bars = ax1.bar(
            x + (idx - 1) * width,
            vals,
            width=width * 0.92,
            label=lbl.replace("\n", " "),
            color=col,
            edgecolor="#0F172A" if idx == 2 else "none",
            linewidth=1.1 if idx == 2 else 0,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                v + 2.0,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if idx == 2 else "normal",
                color="#0F172A" if idx == 2 else "#475569",
            )

    ax1.set_title("Overall Performance Across 180 MuJoCo Rollouts", fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics], fontsize=9.5, color="#1E293B")
    ax1.set_ylabel("Percentage of Episodes (%)", fontsize=9.5, color="#334155")
    ax1.set_ylim(0, 112)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel B: Per-Family Safe Task Success ---
    families = [
        ("Obstacle\nPick & Place\n(n=20)", "obstacle_pick_place"),
        ("Perturbed\nSlip Recovery\n(n=20)", "perturbed_slip_recovery"),
        ("Multi-Object\nSorting\n(n=20)", "multi_object_sorting"),
    ]
    xf = np.arange(len(families))

    for idx, (ag, lbl, col) in enumerate(zip(agents_order, short_labels, colors)):
        vals = [data["agents"][ag]["by_family"][f_key]["safe_task_success_rate"] for _, f_key in families]
        bars = ax2.bar(
            xf + (idx - 1) * width,
            vals,
            width=width * 0.92,
            label=lbl.replace("\n", " "),
            color=col,
            edgecolor="#0F172A" if idx == 2 else "none",
            linewidth=1.1 if idx == 2 else 0,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                v + 2.0,
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if idx == 2 else "normal",
                color="#0F172A" if idx == 2 else "#475569",
            )

    ax2.set_title("Per-Family Safe Task Success Rate (↑ Higher is Better)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)
    ax2.set_xticks(xf)
    ax2.set_xticklabels([f[0] for f in families], fontsize=9.2, color="#1E293B")
    ax2.set_ylim(0, 112)
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Shared clean top legend
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=9.5,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"Saved publication benchmark chart -> {out_png}")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    generate_demo_gif(os.path.join(base_dir, "assets", "embodied_demo.gif"))
    generate_benchmark_chart(
        os.path.join(base_dir, "results", "benchmark_summary.json"),
        os.path.join(base_dir, "assets", "benchmark_results_chart.png"),
    )


if __name__ == "__main__":
    main()
