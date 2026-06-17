# Tinker RL Plan

This document keeps the public experiment narrow and reproducible.

## Environment

Each episode is one voice-coach decision. The model receives:

- a short synthetic transcript fragment;
- timestamped cues such as pause length, breath phase, gaze, interruption state, and capture mode;
- the allowed actions: `wait`, `backchannel`, `coach`, `stop_and_listen`, `hold_privacy`.

The model should answer with:

```text
ACTION: wait
REASON: The user asked for time to think and has not yielded the floor.
```

## Reward

The reward is deterministic and auditable:

- `1.0` for the exact target action;
- partial credit for low-risk confusions such as `wait` vs `backchannel`;
- negative reward for taking the floor too early;
- strongest penalty for speaking across a privacy boundary.

This is intentionally simple. The point is to make timing and interaction choices trainable before adding richer audio or multimodal inputs.

## Offline artifact

Run:

```bash
python3 -m voice_coach_rl demo
python3 -m voice_coach_rl export-jsonl --path examples/voice_coach_rollouts.jsonl
python3 -m unittest discover -s tests
```

The generated JSONL can be used as a tiny supervised or preference-style seed dataset.

## Tinker bridge

`voice_coach_rl/tinker_bridge.py` exposes a `build_problem_env_class()` helper that follows Tinker Cookbook's `ProblemEnv` shape:

- `get_question()` renders the synthetic cue prompt;
- `check_answer()` verifies the selected interaction action;
- `check_format()` rewards parseable `ACTION: ...` output;
- `get_reference_answer()` provides the expected action for logging.

Once Tinker access is available:

```bash
uv pip install tinker tinker-cookbook
export TINKER_API_KEY="your-key-here"
python3 -m voice_coach_rl tinker-status
```

The next engineering step is to wrap the `ProblemEnv` class in an `RLDataset`, run grouped rollouts, compute advantages, and call Tinker's `forward_backward(..., loss_fn="importance_sampling")` plus `optim_step`, following the official custom environment tutorial.

## Data boundary

Only synthetic or consent-cleared traces belong in this public repository. Do not commit raw audio, private transcripts, biometric traces, credentials, model weights, or private grant attachments.
