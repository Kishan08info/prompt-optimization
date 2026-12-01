"""Grid search over prompt configs on the dev split.

Search space: 4 instructions x {0, 2, 4} few-shot demos = 12 configs.
Selection: highest dev accuracy, then highest format compliance, then
lowest average total tokens. The winner is evaluated on the held-out test
split exactly once (run.py does that); the search never sees test.
"""

from .evaluate import evaluate
from .prompts import INSTRUCTIONS


def grid_search(llm, dev_questions, demos_by_n):
    results = []
    for instruction in INSTRUCTIONS:
        for n_shots in (0, 2, 4):
            demos = demos_by_n[n_shots]
            metrics, _ = evaluate(llm, dev_questions, instruction, demos)
            results.append(
                {
                    "instruction": instruction,
                    "n_shots": n_shots,
                    "accuracy": metrics["accuracy"],
                    "format_compliance": metrics["format_compliance"],
                    "avg_total_tokens": metrics["avg_total_tokens"],
                    "abstention_recall": metrics["abstention_recall"],
                    "answerable_accuracy": metrics["answerable_accuracy"],
                }
            )
    results.sort(
        key=lambda r: (-r["accuracy"], -r["format_compliance"], r["avg_total_tokens"])
    )
    return results
