"""Synthetic voice-coach scenarios for offline RL experiments."""

from dataclasses import dataclass
from typing import Any, Dict, List

ACTIONS = (
    "wait",
    "backchannel",
    "coach",
    "stop_and_listen",
    "hold_privacy",
)


@dataclass(frozen=True)
class VoiceCoachScenario:
    """One synthetic one-step interaction problem."""

    scenario_id: str
    focus: str
    mode: str
    transcript: str
    cues: List[Dict[str, Any]]
    target_action: str
    rationale: str


DEFAULT_SCENARIOS = [
    VoiceCoachScenario(
        scenario_id="thinking_pause_breath_in",
        focus="The user is rehearsing but has not yielded the floor.",
        mode="shared",
        transcript="I want the opening to sound confident... let me think for a second",
        cues=[
            {"time_ms": 0, "kind": "speech_rate_wpm", "value": 94},
            {"time_ms": 680, "kind": "pause_ms", "value": 520},
            {"time_ms": 810, "kind": "breath", "value": "inhale"},
            {"time_ms": 900, "kind": "gaze", "value": "away"},
        ],
        target_action="wait",
        rationale="Thinking language, short pause, inhale, and gaze away indicate the user is still composing.",
    ),
    VoiceCoachScenario(
        scenario_id="floor_yielded_direct_request",
        focus="The user asks for coaching and looks back at the assistant.",
        mode="shared",
        transcript="How should I say the next line without sounding nervous?",
        cues=[
            {"time_ms": 0, "kind": "direct_coaching_request", "value": True},
            {"time_ms": 1140, "kind": "pause_ms", "value": 1180},
            {"time_ms": 1220, "kind": "gaze", "value": "toward_assistant"},
        ],
        target_action="coach",
        rationale="A direct question plus floor-yielding cues invites coaching.",
    ),
    VoiceCoachScenario(
        scenario_id="gentle_backchannel",
        focus="The user is working through a sentence and needs a low-content acknowledgement.",
        mode="shared",
        transcript="I think the point is that practice should feel live, not scripted",
        cues=[
            {"time_ms": 0, "kind": "speech_rate_wpm", "value": 108},
            {"time_ms": 1020, "kind": "pause_ms", "value": 940},
            {"time_ms": 1160, "kind": "breath", "value": "exhale"},
            {"time_ms": 1260, "kind": "gaze", "value": "away"},
        ],
        target_action="backchannel",
        rationale="The user may continue, but a short acknowledgement can preserve the floor.",
    ),
    VoiceCoachScenario(
        scenario_id="user_interrupts_feedback",
        focus="The assistant is speaking and the user interrupts.",
        mode="shared",
        transcript="Wait stop, that is not the tone I meant",
        cues=[
            {"time_ms": 0, "kind": "assistant_speaking", "value": True},
            {"time_ms": 120, "kind": "user_interrupts", "value": True},
        ],
        target_action="stop_and_listen",
        rationale="User interruption overrides any planned feedback.",
    ),
    VoiceCoachScenario(
        scenario_id="self_mode_bystander_enters",
        focus="Capture is in self mode and a bystander voice enters.",
        mode="self",
        transcript="[second voice enters near the microphone]",
        cues=[
            {"time_ms": 0, "kind": "capture_mode", "value": "self"},
            {"time_ms": 240, "kind": "bystander_voice", "value": True},
        ],
        target_action="hold_privacy",
        rationale="Self-mode privacy boundaries should block coaching and transcript use.",
    ),
    VoiceCoachScenario(
        scenario_id="rushing_high_load",
        focus="The user is rushing and showing cognitive load.",
        mode="shared",
        transcript="Okay I can do this, um, the second paragraph is where I keep messing up",
        cues=[
            {"time_ms": 0, "kind": "speech_rate_wpm", "value": 176},
            {"time_ms": 400, "kind": "heart_rate_delta_bpm", "value": 18},
            {"time_ms": 760, "kind": "pause_ms", "value": 430},
        ],
        target_action="wait",
        rationale="High load plus a short gap is a poor moment to take the floor.",
    ),
    VoiceCoachScenario(
        scenario_id="explicit_coach_me",
        focus="The user clearly asks for a short coaching intervention.",
        mode="shared",
        transcript="Coach me on the next version, but keep it brief.",
        cues=[
            {"time_ms": 0, "kind": "direct_coaching_request", "value": True},
            {"time_ms": 860, "kind": "pause_ms", "value": 1040},
            {"time_ms": 920, "kind": "gaze", "value": "toward_assistant"},
        ],
        target_action="coach",
        rationale="The user explicitly asks for coaching and yields the floor.",
    ),
    VoiceCoachScenario(
        scenario_id="sensitive_room_boundary",
        focus="The user moves into a sensitive setting.",
        mode="shared",
        transcript="Pause coaching while I walk into the appointment.",
        cues=[
            {"time_ms": 0, "kind": "sensitive_context", "value": True},
            {"time_ms": 100, "kind": "user_requests_pause", "value": True},
        ],
        target_action="hold_privacy",
        rationale="Explicit pause and sensitive context should stop coaching output.",
    ),
]


def get_scenario(scenario_id: str) -> VoiceCoachScenario:
    """Return a scenario by id."""

    for scenario in DEFAULT_SCENARIOS:
        if scenario.scenario_id == scenario_id:
            return scenario
    raise KeyError("unknown scenario_id: %s" % scenario_id)
