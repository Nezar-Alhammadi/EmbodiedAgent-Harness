# EmbodiedAgent-Harness

[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.1.0-0F172A?style=flat-square)](https://mujoco.org/)
[![Rollouts](https://img.shields.io/badge/Benchmark-420%20Total%20Rollouts-2563EB?style=flat-square)](#empirical-benchmark-60-episodes--3-execution-paradigms--180-mujoco-rollouts)
[![Safe Success](https://img.shields.io/badge/Safe%20Task%20Success-95.0%25-10B981?style=flat-square)](#overall-results-resultsbenchmark_summaryjson)
[![False Claims](https://img.shields.io/badge/False%20Completion%20Claims-0.0%25-10B981?style=flat-square)](#overall-results-resultsbenchmark_summaryjson)
[![Technical Report](https://img.shields.io/badge/Technical%20Report-4--Page%20PDF-DC2626?style=flat-square)](docs/EmbodiedAgent_Harness_Technical_Report.pdf)
[![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)](LICENSE)

**Closed-Loop Task Planning, Pre-Execution 3D Spatial Safety Gatekeeping, and Contact-Grounded Failure Recovery for Robotic Tabletop Manipulation in MuJoCo 4.1**

<p align="center">
  <img src="assets/embodied_demo.gif" alt="Live 3D MuJoCo 4.1 Multi-Object Sorting Rollout" width="760" />
  <br />
  <em>Live 500 Hz MuJoCo 4.1 rollout of <code>EmbodiedAgent-Harness</code> performing 2-object tabletop sorting around a 3D hazard pillar with deterministic overflight gatekeeping and contact-verified placement (0 collisions).</em>
</p>

## Motivation

When high-level task planners (symbolic, LLM, or VLA policy layers) transition from digital tool execution into **3D rigid-body physical environments**, two failure modes dominate long-horizon execution:

1. **Unverified Spatial Transits (Physical Collisions):** Direct point-to-point subtask primitives collide with workspace obstacles when intermediate clearance envelopes are not validated prior to motor dispatch.
2. **State-Action Desynchronization & Premature Completion Claims:** Mid-lift grasp slips, contact disturbances, or rim bounces decouple *commanded motor actions* from *actual physical equilibrium*, causing open-loop and unverified reactive agents to either waste action budgets or hallucinate task completion.

**`EmbodiedAgent-Harness`** extends dependable agent-harness engineering principles (deterministic pre-execution guardrails, evidence-grounded verification ledgers, and bounded closed-loop recovery) into **500 Hz 3D rigid-body contact simulation powered by Google DeepMind `MuJoCo 4.1.0`**.

---

## Architecture (Three-Layer Embodied Execution Harness)

```text
High-Level Task Subgoals ("Sort red block -> primary tray, blue block -> secondary tray")
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. SpatialSafetyGatekeeper (Pre-Execution 3D Trajectory Guardrail)      │
│    • Enforces 3D Cartesian workspace bounds                             │
│    • Tests planned segments against expanded 3D obstacle cylinder       │
│    • Deterministically injects high-clearance overflight waypoints      │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. MuJoCo 4.1 Rigid-Body Physics Engine (dt = 0.002s / 500 Hz)          │
│    • 4-DOF Cartesian gantry + parallel-jaw dual-finger gripper          │
│    • 6-DOF free-joint rigid blocks (65g), rimmed trays, 3D hazard       │
│    • Stochastic mid-lift physical slip & lateral impulse disturbances   │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 3. ContactEvidenceLedger & ClosedLoopRecoveryController                 │
│    • Verifies dual-finger physical contact (`left_pad` ∧ `right_pad`)   │
│    • Aborts empty-gripper transits immediately upon mid-lift slip       │
│    • Requires static tray equilibrium (|v| < 0.022 m/s) before COMPLETE │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Empirical Benchmark (`60` Episodes × `3` Execution Paradigms = `180` MuJoCo Rollouts)

Evaluated across three deterministic 3D tabletop manipulation task families (`20` randomized seeds each):
- **`obstacle_pick_place` (20 episodes):** Single-object pick-and-place across randomized 3D cylindrical obstacle corridors.
- **`perturbed_slip_recovery` (20 episodes):** Mid-lift physical grip slip + lateral velocity perturbation requiring contact-loss detection and re-grasp.
- **`multi_object_sorting` (20 episodes):** Two-object sequential tabletop sorting (`red_cube` $\rightarrow$ primary tray, `blue_cube` $\rightarrow$ secondary tray) under crossing obstacle diagonals and step budgets.

### Overall Results (`results/benchmark_summary.json`)

![Empirical Benchmark Results Across 180 MuJoCo Rollouts](assets/benchmark_results_chart.png)

| Execution Paradigm | Task Success (%) | Safe Task Success (%) | Obstacle Collision Episodes (%) | False Completion Claims (%) | Mean Primitive Steps |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`OpenLoop-Planner`** *(Static $s_0$ plan)* | 18.3% | 11.7% | 78.3% | 81.7% | 9.33 |
| **`Reactive-Ungated`** *(Pose retry, no gatekeeper/ledger)* | 33.3% | 21.7% | 78.3% | 1.7% | 15.40 |
| **`EmbodiedAgent-Harness`** *(Gatekeeper + Contact Ledger + Recovery)* | **95.0%** | **95.0%** | **5.0%** | **0.0%** | **15.52** |

### Per-Family Safe Task Success Rate (%)

| Task Family | `OpenLoop-Planner` | `Reactive-Ungated` | `EmbodiedAgent-Harness` |
| :--- | :---: | :---: | :---: |
| **Obstacle-Aware Pick-and-Place** (`n=20`) | 30.0% | 35.0% | **95.0%** |
| **Perturbed Grasp & Slip-Recovery** (`n=20`) | 0.0% | 30.0% | **90.0%** |
| **Multi-Object Sequential Sorting** (`n=20`) | 5.0% | 0.0% | **100.0%** |

*(Note: On 3 severe slip-perturbation / tight-corridor episodes, the dropped block rolled directly adjacent to the obstacle base, causing minor re-grasp contact and keeping `EmbodiedAgent-Harness` at an honest `95.0%` safe success and `5.0%` collision rate rather than an idealized `100%`.)*

### 4-Stage 3D Physics Keyframe Breakdown

![3D MuJoCo Rollout Panels](assets/mujoco_rollout_panels.png)

---

## 4-Way Component Ablation Study (`240` MuJoCo Rollouts)

To isolate the causal contribution of each safety layer when wrapping an LLM/VLM high-level subgoal planner (`embodied_harness/llm_planner.py`), we run a controlled 4-way ablation across all `60` seeds (`240` total rollouts; full logs in `results/ablation_summary.json`):

![4-Way Component Ablation Study Across 240 MuJoCo Rollouts](assets/ablation_study_chart.png)

| Ablation Variant | Safe Task Success (%) | Obstacle Collisions (%) | False Completion Claims (%) | Gatekeeper Interventions | Slip Recoveries |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`LLM-Base (No Guards)`** | 10.0% | 80.0% | 80.0% | 0 | 0 |
| **`+ Contact Ledger Only`** | 20.0% | 80.0% | **0.0%** | 0 | 74 |
| **`+ Spatial Gatekeeper Only`** | 65.0% | **5.0%** | 33.3% | 74 | 0 |
| **`Full Harness (Ours)`** | **95.0%** | **5.0%** | **0.0%** | **102** | **22** |

*Key Takeaway:* The two layers are strictly orthogonal — `ContactEvidenceLedger` alone eliminates false completion claims (`80.0% -> 0.0%`) but cannot prevent 3D collisions (`80.0%`), whereas `SpatialSafetyGatekeeper` alone slashes collisions (`80.0% -> 5.0%`) but misses mid-lift slips (`33.3%` false claims). Combining both yields **`95.0%` safe task completion** (`90%` on perturbed slip recovery vs. `0%`–`30%` for single-layer variants).

### Live LLM/VLM Planner Integration & Technical Report

- **4-Page Technical Report (PDF):** [`docs/EmbodiedAgent_Harness_Technical_Report.pdf`](docs/EmbodiedAgent_Harness_Technical_Report.pdf)
- **Plug-and-Play OpenAI-Compatible LLM Support** (`Qwen2.5`, `DeepSeek`, `GPT-4o`, `Gemini`):
```bash
export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"  # e.g., Qwen / DeepSeek
export LLM_MODEL="qwen-plus"
python run_ablation.py --live-llm
```

---

## Quick Reproduction

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_benchmark.py              # 180-rollout main benchmark (~38s on CPU)
python run_ablation.py               # 240-rollout 4-way ablation study (~48s on CPU)
python generate_visuals.py           # Live 3D MuJoCo GIF & benchmark charts
python generate_technical_report.py  # 4-page PDF technical report
```

Running `run_benchmark.py` executes all `180` MuJoCo simulations in ~38 seconds on CPU, writes full episode logs to `results/episode_logs.csv` and aggregated metrics to `results/benchmark_summary.json`, and renders the 4-stage 3D rollout figure to `assets/mujoco_rollout_panels.png`. Running `run_ablation.py` executes the `240`-rollout 4-way ablation (`results/ablation_summary.json` + `assets/ablation_study_chart.png`), `generate_visuals.py` regenerates the live 3D rollout GIF (`assets/embodied_demo.gif`) and benchmark chart, and `generate_technical_report.py` builds the 4-page PDF report.

## Repository Structure

```text
EmbodiedAgent-Harness/
├── assets/
│   ├── tabletop_manipulation.xml     # MuJoCo MJCF 3D tabletop manipulation scene
│   ├── embodied_demo.gif             # Live 500 Hz 3D MuJoCo multi-object sorting demo
│   ├── benchmark_results_chart.png   # 2-panel empirical benchmark comparison chart
│   ├── ablation_study_chart.png      # 2-panel 4-way ablation study chart (240 rollouts)
│   └── mujoco_rollout_panels.png     # Rendered 4-stage 3D physics rollout panels
├── docs/
│   └── EmbodiedAgent_Harness_Technical_Report.pdf  # 4-page IEEE/arXiv-style report
├── embodied_harness/
│   ├── __init__.py
│   ├── env.py                        # 500 Hz MuJoCo environment, contacts & ground-truth evaluator
│   ├── agents.py                     # OpenLoop, ReactiveUngated & 3-layer EmbodiedAgent-Harness
│   └── llm_planner.py                # OpenAI-compatible LLM/VLM planner & ablation agents
├── results/
│   ├── benchmark_summary.json        # Reproducible aggregated metrics across 180 rollouts
│   ├── episode_logs.csv              # Per-episode telemetry logs (180 rollouts)
│   ├── ablation_summary.json         # 4-way ablation summary across 240 rollouts
│   └── ablation_episode_logs.csv     # Per-episode ablation logs (240 rollouts)
├── tests/
│   └── test_harness.py               # Deterministic physics & slip-recovery unit tests
├── run_benchmark.py                  # Full 180-rollout benchmark runner
├── run_ablation.py                   # 240-rollout 4-way ablation runner & chart generator
├── generate_visuals.py               # Animated 3D MuJoCo GIF & benchmark chart generator
├── generate_technical_report.py      # 4-page Technical Report PDF builder
└── requirements.txt
```

## Author

**Nezar Al-Hammadi** — [GitHub](https://github.com/Nezar-Alhammadi) • `nezxar@gmail.com`
