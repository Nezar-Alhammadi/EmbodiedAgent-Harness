import unittest
import numpy as np
from embodied_harness import (
    TabletopManipulationEnv,
    EpisodeConfig,
    EmbodiedAgentHarness,
)


class TestEmbodiedAgentHarness(unittest.TestCase):
    def setUp(self):
        self.env = TabletopManipulationEnv()
        self.harness = EmbodiedAgentHarness()

    def test_obstacle_pick_place_collision_free_success(self):
        cfg = EpisodeConfig(
            episode_id=1,
            task_family="obstacle_pick_place",
            seed=1001,
            red_init_xy=(-0.20, -0.08),
            blue_init_xy=(-0.22, 0.18),
            obstacle_xy=(0.02, 0.05),
            slip_perturbation=False,
            max_primitives=16,
        )
        obs0 = self.env.reset(cfg)
        res = self.harness.run_episode(self.env, obs0, cfg)
        gt = self.env.evaluate_ground_truth_success()
        self.assertTrue(gt["task_success"])
        self.assertTrue(gt["safe_task_success"])
        self.assertEqual(self.env.obstacle_collisions, 0)
        self.assertGreaterEqual(res.gatekeeper_interventions, 1)

    def test_slip_perturbation_closed_loop_recovery(self):
        cfg = EpisodeConfig(
            episode_id=2,
            task_family="perturbed_slip_recovery",
            seed=2002,
            red_init_xy=(-0.19, -0.05),
            blue_init_xy=(-0.23, 0.20),
            obstacle_xy=(0.03, 0.06),
            slip_perturbation=True,
            max_primitives=18,
        )
        obs0 = self.env.reset(cfg)
        res = self.harness.run_episode(self.env, obs0, cfg)
        gt = self.env.evaluate_ground_truth_success()
        self.assertGreaterEqual(res.recovery_triggers, 1)
        self.assertTrue(gt["task_success"])
        self.assertEqual(self.env.obstacle_collisions, 0)


if __name__ == "__main__":
    unittest.main()
