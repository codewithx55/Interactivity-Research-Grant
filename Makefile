.PHONY: demo test export tinker-status

demo:
	python3 -m voice_coach_rl demo

test:
	python3 -m unittest discover -s tests

export:
	python3 -m voice_coach_rl export-jsonl --path examples/voice_coach_rollouts.jsonl

tinker-status:
	python3 -m voice_coach_rl tinker-status
