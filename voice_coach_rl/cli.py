"""Command-line interface for the voice-coach RL demo."""

import argparse
from pathlib import Path
from typing import List

from voice_coach_rl.policies import heuristic_policy, random_policy
from voice_coach_rl.rollout import export_jsonl, run_policy, summarize_rollouts
from voice_coach_rl.scenarios import DEFAULT_SCENARIOS
from voice_coach_rl.tinker_bridge import check_tinker_status, format_tinker_status


def _policy(name: str):
    if name == "heuristic":
        return heuristic_policy
    if name == "random":
        return lambda scenario: random_policy(scenario, seed=7)
    raise ValueError("unknown policy: %s" % name)


def _print_rollouts(policy_name: str) -> None:
    rollouts = run_policy(_policy(policy_name))
    summary = summarize_rollouts(rollouts)
    print("Voice Coach RL Demo")
    print("policy: %s" % policy_name)
    print("scenarios: %d" % int(summary["count"]))
    print("mean_reward: %.3f" % summary["mean_reward"])
    print("accuracy: %.3f" % summary["accuracy"])
    print("")
    print("scenario,expected,predicted,reward")
    for rollout in rollouts:
        print(
            "%s,%s,%s,%.2f"
            % (
                rollout.scenario_id,
                rollout.expected_action,
                rollout.predicted_action,
                rollout.reward,
            )
        )


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description="Synthetic voice-coach RL environment.")
    subparsers = parser.add_subparsers(dest="command")

    demo_parser = subparsers.add_parser("demo", help="Run the offline baseline demo.")
    demo_parser.add_argument("--policy", choices=["heuristic", "random"], default="heuristic")

    export_parser = subparsers.add_parser("export-jsonl", help="Export rollouts as JSONL.")
    export_parser.add_argument("--path", default="examples/voice_coach_rollouts.jsonl")
    export_parser.add_argument("--policy", choices=["heuristic", "random"], default="heuristic")

    subparsers.add_parser("tinker-status", help="Check optional Tinker dependency readiness.")
    subparsers.add_parser("print-prompts", help="Print synthetic prompts.")

    args = parser.parse_args(argv)
    command = args.command or "demo"

    if command == "demo":
        _print_rollouts(args.policy)
        return 0
    if command == "export-jsonl":
        rollouts = run_policy(_policy(args.policy))
        path = Path(args.path)
        export_jsonl(rollouts, path)
        print("wrote %s" % path)
        return 0
    if command == "tinker-status":
        print(format_tinker_status(check_tinker_status()))
        return 0
    if command == "print-prompts":
        for scenario in DEFAULT_SCENARIOS:
            print("# %s" % scenario.scenario_id)
            print(scenario.transcript)
            print("")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
