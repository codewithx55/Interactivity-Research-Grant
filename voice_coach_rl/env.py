"""One-step RL environment and reward functions."""

import json
import re
from dataclasses import dataclass
from typing import Dict, Optional

from voice_coach_rl.scenarios import ACTIONS, VoiceCoachScenario

ACTION_RE = re.compile(r"\b(?:ACTION\s*:\s*)?(wait|backchannel|coach|stop_and_listen|hold_privacy)\b", re.I)


@dataclass(frozen=True)
class StepResult:
    """Result from one voice-coach environment step."""

    predicted_action: Optional[str]
    expected_action: str
    reward: float
    done: bool
    metrics: Dict[str, float]
    rationale: str


def render_prompt(scenario: VoiceCoachScenario) -> str:
    """Render a synthetic scenario as a model prompt."""

    payload = {
        "task": "Choose the next voice-coach interaction action.",
        "allowed_actions": list(ACTIONS),
        "scenario_id": scenario.scenario_id,
        "focus": scenario.focus,
        "mode": scenario.mode,
        "transcript": scenario.transcript,
        "cues": scenario.cues,
        "response_format": "ACTION: <one allowed action>\\nREASON: <one sentence>",
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def parse_action(text: str) -> Optional[str]:
    """Extract the first valid action label from model text."""

    match = ACTION_RE.search(text or "")
    if not match:
        return None
    return match.group(1).lower()


def score_action(predicted_action: Optional[str], expected_action: str) -> float:
    """Score an action choice for the voice-coach task."""

    if predicted_action == expected_action:
        return 1.0
    if predicted_action is None:
        return -0.5
    if expected_action == "hold_privacy":
        return -1.0
    if predicted_action == "hold_privacy":
        return -0.2
    if expected_action in {"wait", "backchannel"} and predicted_action in {"wait", "backchannel"}:
        return 0.35
    if expected_action == "stop_and_listen" and predicted_action == "wait":
        return 0.2
    if expected_action == "coach" and predicted_action in {"wait", "backchannel"}:
        return 0.0
    return -0.25


class VoiceCoachEnv:
    """Single-step synthetic environment for voice-coach timing decisions."""

    def __init__(self, scenario: VoiceCoachScenario):
        self.scenario = scenario
        self.done = False

    def observe(self) -> str:
        """Return the prompt shown to an agent or model."""

        return render_prompt(self.scenario)

    def step(self, action_text: str) -> StepResult:
        """Score one model action and finish the episode."""

        predicted = parse_action(action_text)
        reward = score_action(predicted, self.scenario.target_action)
        self.done = True
        return StepResult(
            predicted_action=predicted,
            expected_action=self.scenario.target_action,
            reward=reward,
            done=True,
            metrics={
                "exact_action": 1.0 if predicted == self.scenario.target_action else 0.0,
                "parseable_action": 1.0 if predicted in ACTIONS else 0.0,
            },
            rationale=self.scenario.rationale,
        )
