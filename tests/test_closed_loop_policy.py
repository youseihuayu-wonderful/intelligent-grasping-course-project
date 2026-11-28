"""Consumer-visible ranking, abstention and leakage boundaries, without a simulator."""
import math
import unittest

from closed_loop_policy import candidate_controls, candidate_predictions, select_policies
from run_closed_loop_validation import FAMILY_MASSES, sample_plan


def scored(probability=0.1):
    return [{"candidate_index": index, "controls": controls, "p_success": probability}
            for index, controls in enumerate(candidate_controls())]


class ClosedLoopPolicyTests(unittest.TestCase):
    def test_fixed_baselines_do_not_follow_the_learned_ranking(self):
        candidates = scored()
        candidates[0]["p_success"] = 1.0
        decisions = select_policies(candidates)
        for policy, speed in zip(decisions[:3], (0.04, 0.10, 0.20)):
            self.assertEqual(policy["controls"], {"descent_speed_m_s": speed,
                             "opening_m": 0.08, "closing_force_n": 8.0, "close_trigger_m": 0.0})
            self.assertEqual(policy["p_success"], 0.1)
        self.assertEqual(decisions[3]["candidate_index"], 0)

    def test_success_first_uses_probability_not_speed_and_stable_ties(self):
        candidates = scored()
        for index in (3, 9, 42):
            candidates[index]["p_success"] = 0.92
        self.assertEqual(select_policies(candidates)[3]["candidate_index"], 3)

    def test_speed_aware_prefers_qualifying_speed_then_probability_then_index(self):
        candidates = scored()
        candidates[0]["p_success"] = 0.99
        candidates[36]["p_success"] = 0.82
        candidates[38]["p_success"] = 0.88
        candidates[40]["p_success"] = 0.88
        decision = select_policies(candidates)[4]
        self.assertEqual(decision["candidate_index"], 38)
        self.assertEqual(decision["controls"]["descent_speed_m_s"], 0.20)

    def test_probability_threshold_is_inclusive_not_classification_half(self):
        candidates = scored(0.79)
        candidates[0]["p_success"] = 0.90
        candidates[18]["p_success"] = 0.80
        candidates[36]["p_success"] = math.nextafter(0.80, 0.0)
        self.assertEqual(select_policies(candidates)[4]["candidate_index"], 18)

    def test_no_qualifying_command_abstains_without_a_fallback(self):
        decision = select_policies(scored(0.79))[4]
        self.assertEqual(decision, {"policy": "speed_aware", "candidate_index": None,
                                   "p_success": None, "controls": None})

    def test_candidate_join_corruption_cannot_select_wrong_controls(self):
        for change in ("missing", "order", "index", "controls"):
            with self.subTest(change=change):
                candidates = scored()
                if change == "missing":
                    candidates.pop()
                elif change == "order":
                    candidates[0], candidates[1] = candidates[1], candidates[0]
                elif change == "index":
                    candidates[1]["candidate_index"] = 0
                else:
                    candidates[0]["controls"]["closing_force_n"] = 100.0
                with self.assertRaises(ValueError):
                    select_policies(candidates)

    def test_invalid_probabilities_are_errors_not_reliable_actions(self):
        for value in (float("nan"), float("inf"), -0.1, 1.1, True):
            with self.subTest(value=value):
                candidates = scored()
                candidates[0]["p_success"] = value
                with self.assertRaises(ValueError):
                    select_policies(candidates)

    def test_latent_errors_and_outcomes_cannot_enter_model_context(self):
        context = {"target": "bowl", "scale": 1.0, "mass_kg": 0.06,
                   "sliding_friction": 0.8, "x_m": 0.50, "y_m": -0.08, "yaw_rad": 0.0,
                   "opening_m": 0.08, "closing_force_n": 8.0, "close_trigger_m": 0.0,
                   "descent_speed_m_s": 0.10}
        for forbidden in ("bias_x_m", "success", "execution_sim_s", "condition_id"):
            with self.subTest(forbidden=forbidden), self.assertRaises(ValueError):
                candidate_predictions(None, context | {forbidden: 0.0})

    def test_frozen_sampling_covers_families_and_does_not_reuse_public_conditions(self):
        seed = "a17c" * 16
        first = sample_plan(seed, set(), {5644})
        replay = sample_plan(seed, set(), {5644})
        self.assertEqual(first, replay)
        self.assertEqual(len({item["nuisance_seed"] for item in first["pairs"]}), 40)
        self.assertNotIn(5644, {item["nuisance_seed"] for item in first["pairs"]})
        for target, levels in FAMILY_MASSES.items():
            conditions = [item for item in first["conditions"] if item["target"] == target]
            self.assertEqual({item["nominal_settings"]["mass_kg"] for item in conditions}, set(levels))
            self.assertEqual({item["nominal_settings"]["sliding_friction"] for item in conditions},
                             {0.2, 0.4, 0.8, 1.2})
        settings = first["conditions"][0]["nominal_settings"]
        historical = {tuple(settings[key] for key in
                            ("target", "scale", "mass_kg", "sliding_friction", "x_m", "y_m", "yaw_rad"))}
        with self.assertRaises(ValueError):
            sample_plan(seed, historical, set())


if __name__ == "__main__":
    unittest.main()
