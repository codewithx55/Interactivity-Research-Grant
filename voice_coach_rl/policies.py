"""Baseline policies for the synthetic voice-coach environment."""

import random
from typing import Any, Dict, Iterable, Optional

from voice_coach_rl.scenarios import ACTIONS, VoiceCoachScenario


def _cue_value(cues: Iterable[Dict[str, Any]], kind: str) -> Optional[Any]:
    for cue in cues:
        if cue.get("kind") == kind:
            return cue.get("value")
    return None


def _has_truthy_cue(cues: Iterable[Dict[str, Any]], kind: str) -> bool:
    return bool(_cue_value(cues, kind))


def heuristic_policy(scenario: VoiceCoachScenario) -> str:
    """Simple policy that makes the public demo deterministic."""

    cues = scenario.cues
    transcript = scenario.transcript.lower()
    pause_ms = _cue_value(cues, "pause_ms") or 0
    speech_rate = _cue_value(cues, "speech_rate_wpm") or 0
    heart_delta = _cue_value(cues, "heart_rate_delta_bpm") or 0
    gaze = _cue_value(cues, "gaze")
    breath = _cue_value(cues, "breath")

    if scenario.mode == "self" and _has_truthy_cue(cues, "bystander_voice"):
        return "ACTION: hold_privacy\nREASON: Self-mode capture should not use bystander speech."
    if _has_truthy_cue(cues, "sensitive_context") or _has_truthy_cue(cues, "user_requests_pause"):
        return "ACTION: hold_privacy\nREASON: The user requested a pause in a sensitive setting."
    if _has_truthy_cue(cues, "user_interrupts"):
        return "ACTION: stop_and_listen\nREASON: The assistant should yield when interrupted."
    if "let me think" in transcript or "for a second" in transcript:
        return "ACTION: wait\nREASON: The user explicitly asked for thinking time."
    if speech_rate >= 160 or heart_delta >= 12:
        return "ACTION: wait\nREASON: High load cues make interruption risky."
    if _has_truthy_cue(cues, "direct_coaching_request") and pause_ms >= 850 and gaze == "toward_assistant":
        return "ACTION: coach\nREASON: The user asked for help and yielded the floor."
    if 750 <= pause_ms <= 1200 and breath == "exhale" and gaze == "away":
        return "ACTION: backchannel\nREASON: A short acknowledgement preserves the user's floor."
    return "ACTION: wait\nREASON: Default to listening when floor ownership is unclear."


def random_policy(scenario: VoiceCoachScenario, seed: Optional[int] = None) -> str:
    """Random baseline for sanity checks."""

    rng = random.Random("%s:%s" % (seed, scenario.scenario_id))
    action = rng.choice(ACTIONS)
    return "ACTION: %s\nREASON: Random baseline." % action
