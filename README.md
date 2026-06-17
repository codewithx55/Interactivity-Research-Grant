# Interactivity Research Grant Artifact

Public-safe starter artifact for a real-time interactivity grant application.

This repository contains a tiny synthetic reinforcement-learning environment for a voice coach. The task is intentionally simple: given timestamped voice/interaction cues, decide whether the assistant should `wait`, `backchannel`, `coach`, `stop_and_listen`, or `hold_privacy`.

The default path is fully offline and uses only synthetic data. No raw audio, private transcripts, API keys, grant paperwork, or internal project notes are included.

## Why this exists

The experiment turns "good voice interaction" into a small measurable decision problem:

- Did the assistant wait while the user was still thinking?
- Did it give a low-friction backchannel instead of taking the floor?
- Did it coach only after the user yielded the floor or asked for help?
- Did it stop when interrupted?
- Did it hold privacy when capture boundaries changed?

That maps cleanly onto a Tinker-style RL workflow: define an environment, sample candidate actions, score rewards, and fine-tune against the reward signal.

## Quick start

```bash
python3 -m voice_coach_rl demo
python3 -m unittest discover -s tests
python3 -m voice_coach_rl export-jsonl --path examples/voice_coach_rollouts.jsonl
python3 -m voice_coach_rl tinker-status
```

Expected demo result:

```text
Voice Coach RL Demo
policy: heuristic
scenarios: 8
mean_reward: 1.000
accuracy: 1.000
```

## Optional Tinker path

Tinker is optional for this repo. The offline environment is the proof artifact; the Tinker bridge shows how to connect the same task to Tinker Cookbook's custom RL environment pattern.

Install Tinker tools only when you have access:

```bash
uv pip install tinker tinker-cookbook
export TINKER_API_KEY="your-key-here"
python3 -m voice_coach_rl tinker-status
```

Relevant official docs:

- Tinker quickstart: https://tinker-docs.thinkingmachines.ai/tinker/quickstart/
- Custom RL environment tutorial: https://tinker-docs.thinkingmachines.ai/tutorials/cookbook-abstractions/custom-environment/
- Tinker Cookbook: https://github.com/thinking-machines-lab/tinker-cookbook

## Files

- `voice_coach_rl/scenarios.py`: synthetic cue scenarios.
- `voice_coach_rl/env.py`: one-step RL environment and reward function.
- `voice_coach_rl/policies.py`: baseline heuristic and random policies.
- `voice_coach_rl/rollout.py`: rollout/evaluation/export helpers.
- `voice_coach_rl/tinker_bridge.py`: optional Tinker Cookbook `ProblemEnv` bridge.
- `tests/test_env.py`: offline unit tests.
- `docs/tinker_rl_plan.md`: public training plan and next steps.

## Public data boundary

Committed data must stay synthetic or explicitly consent-cleared. Do not commit raw recordings, private transcripts, biometrics, credentials, API keys, generated checkpoints, or private application materials.
