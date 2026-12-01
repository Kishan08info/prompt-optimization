"""Full prompt-optimization pipeline.

Baseline (v0-plain, 0 shots) -> bootstrap few-shot demos from the train
split -> grid search 12 prompt configs on dev -> evaluate the winner once
on the held-out test split -> write results + prompt card + chart.

Everything is deterministic (no RNG): re-running reproduces the metric
fields byte-identically (latency is wall-clock and excluded from that
guarantee). Token costs use assumed rates of $2.50 / 1M input tokens and
$10 / 1M output tokens; they model relative cost, they are not a bill.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.corpus import load_corpus, load_eval_set, project_root  # noqa: E402
from src.evaluate import evaluate, score_answer  # noqa: E402
from src.mock_llm import MockLLM  # noqa: E402
from src.optimize import grid_search  # noqa: E402
from src.prompts import INSTRUCTIONS, bootstrap_demos  # noqa: E402

INPUT_USD_PER_MTOK = 2.50
OUTPUT_USD_PER_MTOK = 10.00


def cost_usd(rows):
    in_tok = sum(r["input_tokens"] for r in rows)
    out_tok = sum(r["output_tokens"] for r in rows)
    return round(
        in_tok / 1_000_000 * INPUT_USD_PER_MTOK
        + out_tok / 1_000_000 * OUTPUT_USD_PER_MTOK,
        6,
    )


def main():
    root = project_root()
    out_dir = root / "results"
    out_dir.mkdir(exist_ok=True)

    sentences = load_corpus(root / "data" / "corpus.json")
    questions = load_eval_set(root / "data" / "eval_set.json")
    train = [q for q in questions if q["split"] == "train"]
    dev = [q for q in questions if q["split"] == "dev"]
    test = [q for q in questions if q["split"] == "test"]

    llm = MockLLM(sentences)

    # 1. Baseline on every split.
    base_train, _ = evaluate(llm, train, "v0-plain", [])
    base_dev, _ = evaluate(llm, dev, "v0-plain", [])
    base_test, base_test_rows = evaluate(llm, test, "v0-plain", [])

    # 2. Bootstrap few-shot demos from the train split (DSPy-style).
    def baseline_answer_fn(question, instruction, demos):
        result = llm.answer(question, instruction, demos)
        correct, _ = score_answer(
            next(q for q in train if q["question"] == question),
            result["answer"],
            result["abstained"],
        )
        return {"correct": correct}

    demos, n_boot, n_gold = bootstrap_demos(train, baseline_answer_fn, want=4)
    demos_by_n = {0: [], 2: demos[:2], 4: demos[:4]}

    # 3. Grid search on dev.
    search = grid_search(llm, dev, demos_by_n)
    winner = search[0]

    # 4. Winner on the held-out test split, once.
    win_test, win_test_rows = evaluate(
        llm, test, winner["instruction"], demos_by_n[winner["n_shots"]]
    )
    win_dev, _ = evaluate(
        llm, dev, winner["instruction"], demos_by_n[winner["n_shots"]]
    )

    summary = {
        "corpus": {"docs": 12, "sentences": len(sentences)},
        "eval_set": {
            "n": len(questions),
            "train": len(train),
            "dev": len(dev),
            "test": len(test),
        },
        "bootstrap": {
            "demos": [d["question"] for d in demos],
            "n_bootstrapped": n_boot,
            "n_gold": n_gold,
        },
        "baseline": {
            "config": {"instruction": "v0-plain", "n_shots": 0},
            "train": base_train,
            "dev": base_dev,
            "test": base_test,
            "test_cost_usd": cost_usd(base_test_rows),
        },
        "search": search,
        "winner": {
            "config": {
                "instruction": winner["instruction"],
                "instruction_text": INSTRUCTIONS[winner["instruction"]],
                "n_shots": winner["n_shots"],
                "demos": demos_by_n[winner["n_shots"]],
            },
            "dev": win_dev,
            "test": win_test,
            "test_cost_usd": cost_usd(win_test_rows),
        },
        "assumed_pricing_usd_per_mtok": {
            "input": INPUT_USD_PER_MTOK,
            "output": OUTPUT_USD_PER_MTOK,
        },
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "search_results.json").write_text(json.dumps(search, indent=2) + "\n")
    (out_dir / "per_query.json").write_text(
        json.dumps(
            {"baseline_test": base_test_rows, "winner_test": win_test_rows}, indent=2
        )
        + "\n"
    )
    prompt_card = {
        "name": "northwind-support-qa",
        "version": "1.0.0",
        "instruction": winner["instruction"],
        "instruction_text": INSTRUCTIONS[winner["instruction"]],
        "n_shots": winner["n_shots"],
        "demos": demos_by_n[winner["n_shots"]],
        "dev_accuracy": win_dev["accuracy"],
        "test_accuracy": win_test["accuracy"],
        "baseline_test_accuracy": base_test["accuracy"],
        "avg_total_tokens_per_question": win_test["avg_total_tokens"],
        "abstention_recall_test": win_test["abstention_recall"],
    }
    (out_dir / "prompt_card.json").write_text(json.dumps(prompt_card, indent=2) + "\n")

    _chart(out_dir, search, winner)

    print(f"corpus: 12 docs, {len(sentences)} sentences; eval set: {len(questions)} questions "
          f"(train {len(train)} / dev {len(dev)} / test {len(test)})")
    print(f"bootstrap demos: {n_boot} bootstrapped + {n_gold} gold")
    print(f"baseline test accuracy: {base_test['accuracy']:.3f} "
          f"(answerable {base_test['answerable_accuracy']:.3f}, "
          f"abstention recall {base_test['abstention_recall']:.3f}, "
          f"format {base_test['format_compliance']:.3f})")
    print(f"winner: {winner['instruction']} + {winner['n_shots']} shots, "
          f"dev accuracy {win_dev['accuracy']:.3f}")
    print(f"winner test accuracy: {win_test['accuracy']:.3f} "
          f"(answerable {win_test['answerable_accuracy']:.3f}, "
          f"abstention recall {win_test['abstention_recall']:.3f}, "
          f"format {win_test['format_compliance']:.3f})")
    print(f"winner test by type: {win_test['by_type_accuracy']}")
    print(f"test cost: baseline ${summary['baseline']['test_cost_usd']:.6f} vs "
          f"winner ${summary['winner']['test_cost_usd']:.6f} "
          f"({len(test)} questions, assumed pricing)")
    return summary


def _chart(out_dir, search, winner):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping chart")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"v0-plain": "#7f7f7f", "v1-strict": "#1f77b4",
              "v2-reason": "#2ca02c", "v3-detailed": "#d62728"}
    for row in search:
        ax.scatter(row["avg_total_tokens"], row["accuracy"],
                   color=colors[row["instruction"]], s=90, zorder=3)
        ax.annotate(f"{row['instruction']}\n{row['n_shots']} shots",
                    (row["avg_total_tokens"], row["accuracy"]),
                    fontsize=7, ha="center", va="bottom")
    ax.scatter(winner["avg_total_tokens"], winner["accuracy"],
               facecolors="none", edgecolors="black", s=220, linewidths=1.5, zorder=4)
    ax.set_xlabel("Avg total tokens per question (dev)")
    ax.set_ylabel("Dev accuracy")
    ax.set_title("Prompt configs: accuracy vs token cost (dev, n=13)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy_vs_tokens.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
