"""Synthetic voice-coach RL environment."""

from voice_coach_rl.env import VoiceCoachEnv, parse_action, score_action
from voice_coach_rl.scenarios import ACTIONS, DEFAULT_SCENARIOS, VoiceCoachScenario

__all__ = [
    "ACTIONS",
    "DEFAULT_SCENARIOS",
    "VoiceCoachEnv",
    "VoiceCoachScenario",
    "parse_action",
    "score_action",
]

__version__ = "0.1.0"
