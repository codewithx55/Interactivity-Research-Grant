"""Optional bridge from the offline env to Tinker Cookbook RL primitives."""

import importlib.util
import os
import shutil
from dataclasses import dataclass
from typing import Any

from voice_coach_rl.env import parse_action, render_prompt
from voice_coach_rl.scenarios import ACTIONS, get_scenario


@dataclass(frozen=True)
class TinkerStatus:
    has_tinker_sdk: bool
    has_tinker_cookbook: bool
    has_tinker_cli: bool
    has_api_key: bool


def check_tinker_status() -> TinkerStatus:
    """Check optional Tinker dependencies without importing or calling the API."""

    return TinkerStatus(
        has_tinker_sdk=importlib.util.find_spec("tinker") is not None,
        has_tinker_cookbook=importlib.util.find_spec("tinker_cookbook") is not None,
        has_tinker_cli=shutil.which("tinker") is not None,
        has_api_key=bool(os.environ.get("TINKER_API_KEY")),
    )


def format_tinker_status(status: TinkerStatus) -> str:
    """Render dependency status for the CLI."""

    lines = [
        "Tinker readiness",
        "tinker SDK: %s" % ("yes" if status.has_tinker_sdk else "no"),
        "tinker-cookbook: %s" % ("yes" if status.has_tinker_cookbook else "no"),
        "tinker CLI: %s" % ("yes" if status.has_tinker_cli else "no"),
        "TINKER_API_KEY: %s" % ("set" if status.has_api_key else "missing"),
        "",
        "Offline demo works without Tinker.",
        "When access is ready: uv pip install tinker tinker-cookbook && export TINKER_API_KEY=...",
    ]
    return "\n".join(lines)


def build_problem_env_class() -> Any:
    """Build a Tinker Cookbook ProblemEnv subclass for this task.

    This function imports tinker_cookbook lazily so normal offline tests do not
    need Tinker installed.
    """

    try:
        from tinker_cookbook.rl.problem_env import ProblemEnv
    except ImportError as exc:
        raise RuntimeError(
            "tinker-cookbook is not installed. Install optional Tinker dependencies first."
        ) from exc

    class VoiceCoachProblemEnv(ProblemEnv):  # type: ignore[misc, valid-type]
        """Tinker Cookbook environment for a synthetic voice-coach decision."""

        def __init__(self, scenario_id: str, renderer: Any, **kwargs: Any):
            super().__init__(renderer, **kwargs)
            self.scenario = get_scenario(scenario_id)

        def get_question(self) -> str:
            return render_prompt(self.scenario)

        def check_answer(self, sample_str: str) -> bool:
            return parse_action(sample_str) == self.scenario.target_action

        def check_format(self, sample_str: str) -> bool:
            return parse_action(sample_str) in ACTIONS

        def get_reference_answer(self) -> str:
            return "ACTION: %s" % self.scenario.target_action

    return VoiceCoachProblemEnv
