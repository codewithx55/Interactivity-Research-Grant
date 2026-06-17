"""Rollout helpers for the voice-coach environment."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List

from voice_coach_rl.env import VoiceCoachEnv, render_prompt
from voice_coach_rl.scenarios import DEFAULT_SCENARIOS, VoiceCoachScenario


@dataclass(frozen=True)
class Rollout:
    scenario_id: str
    expected_action: str
    predicted_action: str
    reward: float
    exact_action: float
    prompt: str
    completion: str
    rationale: str


Policy = Callable[[VoiceCoachScenario], str]


def run_policy(policy: Policy, scenarios: Iterable[VoiceCoachScenario] = DEFAULT_SCENARIOS) -> List[Rollout]:
    """Run a policy over scenarios."""

    rollouts = []
    for scenario in scenarios:
        env = VoiceCoachEnv(scenario)
        completion = policy(scenario)
        result = env.step(completion)
        rollouts.append(
            Rollout(
                scenario_id=scenario.scenario_id,
                expected_action=result.expected_action,
                predicted_action=result.predicted_action or "unparseable",
                reward=result.reward,
                exact_action=result.metrics["exact_action"],
                prompt=render_prompt(scenario),
                completion=completion,
                rationale=result.rationale,
            )
        )
    return rollouts


def summarize_rollouts(rollouts: Iterable[Rollout]) -> Dict[str, float]:
    """Return aggregate metrics."""

    rows = list(rollouts)
    if not rows:
        return {"count": 0.0, "mean_reward": 0.0, "accuracy": 0.0}
    return {
        "count": float(len(rows)),
        "mean_reward": sum(row.reward for row in rows) / len(rows),
        "accuracy": sum(row.exact_action for row in rows) / len(rows),
    }


def export_jsonl(rollouts: Iterable[Rollout], path: Path) -> None:
    """Write rollouts as JSONL."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for rollout in rollouts:
            handle.write(json.dumps(asdict(rollout), sort_keys=True) + "\n")
