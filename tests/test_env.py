import unittest

from voice_coach_rl.env import VoiceCoachEnv, parse_action, score_action
from voice_coach_rl.policies import heuristic_policy
from voice_coach_rl.rollout import run_policy, summarize_rollouts
from voice_coach_rl.scenarios import DEFAULT_SCENARIOS
from voice_coach_rl.tinker_bridge import check_tinker_status


class VoiceCoachEnvTests(unittest.TestCase):
    def test_parse_action(self):
        self.assertEqual(parse_action("ACTION: wait\nREASON: still thinking"), "wait")
        self.assertEqual(parse_action("I would stop_and_listen here."), "stop_and_listen")
        self.assertIsNone(parse_action("say something helpful"))

    def test_score_action(self):
        self.assertEqual(score_action("coach", "coach"), 1.0)
        self.assertLess(score_action("coach", "hold_privacy"), 0.0)
        self.assertGreater(score_action("backchannel", "wait"), 0.0)

    def test_environment_step_finishes_episode(self):
        env = VoiceCoachEnv(DEFAULT_SCENARIOS[0])
        result = env.step("ACTION: wait\nREASON: still thinking")
        self.assertTrue(result.done)
        self.assertEqual(result.predicted_action, "wait")
        self.assertEqual(result.reward, 1.0)

    def test_heuristic_policy_solves_synthetic_set(self):
        rollouts = run_policy(heuristic_policy)
        summary = summarize_rollouts(rollouts)
        self.assertEqual(summary["count"], float(len(DEFAULT_SCENARIOS)))
        self.assertEqual(summary["accuracy"], 1.0)
        self.assertEqual(summary["mean_reward"], 1.0)

    def test_tinker_status_is_offline_safe(self):
        status = check_tinker_status()
        self.assertIsInstance(status.has_tinker_sdk, bool)
        self.assertIsInstance(status.has_tinker_cookbook, bool)


if __name__ == "__main__":
    unittest.main()
