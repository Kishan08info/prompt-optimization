"""Scoring for prompt-optimization runs (stdlib only).

A question is correct when:
- it is answerable and every token of the gold answer appears as a whole
  token in the model's answer (stemmed, case-insensitive, "$" and commas
  stripped), or
- it is unanswerable and the model abstained ("I don't know").

Format compliance: the answer is short (<= 6 tokens) and correct, or an
abstention. Token costs use the disclosed assumed rates in run.py.
"""

from .corpus import tokenize
from .mock_llm import ABSTAIN_ANSWER


def _norm_tokens(text):
    return [t for t in tokenize(text.replace("$", "").replace("%", ""))]


def score_answer(question, answer, abstained):
    """Return (correct, format_ok) for one answered question."""
    gold = question.get("gold")
    if gold is None:
        correct = abstained
        format_ok = abstained
        return correct, format_ok
    if abstained:
        return False, False
    gold_tokens = _norm_tokens(gold)
    ans_tokens = _norm_tokens(answer)
    correct = all(t in ans_tokens for t in gold_tokens)
    format_ok = correct and len(ans_tokens) <= 6
    return correct, format_ok


def evaluate(llm, questions, instruction_name, demos):
    """Run one prompt config over a question list. Returns (metrics, rows)."""
    rows = []
    for q in questions:
        result = llm.answer(q["question"], instruction_name, demos)
        correct, format_ok = score_answer(q, result["answer"], result["abstained"])
        rows.append(
            {
                "id": q["id"],
                "type": q["type"],
                "split": q["split"],
                "question": q["question"],
                "gold": q["gold"],
                "answer": result["answer"],
                "evidence": result["evidence"],
                "top_score": result["top_score"],
                "abstained": result["abstained"],
                "used_reasoning": result["used_reasoning"],
                "correct": correct,
                "format_ok": format_ok,
                "input_tokens": result["input_tokens"],
                "output_tokens": result["output_tokens"],
                "latency_ms": result["latency_ms"],
            }
        )
    return summarize(rows), rows


def summarize(rows):
    n = len(rows)
    answerable = [r for r in rows if r["gold"] is not None]
    unanswerable = [r for r in rows if r["gold"] is None]
    by_type = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r)
    return {
        "n": n,
        "accuracy": round(sum(r["correct"] for r in rows) / n, 4) if n else 0.0,
        "answerable_accuracy": round(
            sum(r["correct"] for r in answerable) / len(answerable), 4
        )
        if answerable
        else 0.0,
        "abstention_recall": round(
            sum(r["correct"] for r in unanswerable) / len(unanswerable), 4
        )
        if unanswerable
        else 0.0,
        "format_compliance": round(sum(r["format_ok"] for r in rows) / n, 4) if n else 0.0,
        "avg_input_tokens": round(sum(r["input_tokens"] for r in rows) / n, 1) if n else 0.0,
        "avg_total_tokens": round(
            sum(r["input_tokens"] + r["output_tokens"] for r in rows) / n, 1
        )
        if n
        else 0.0,
        "median_latency_ms": round(
            sorted(r["latency_ms"] for r in rows)[len(rows) // 2], 3
        )
        if n
        else 0.0,
        "by_type_accuracy": {
            t: round(sum(r["correct"] for r in rs) / len(rs), 4)
            for t, rs in sorted(by_type.items())
        },
        "by_type_n": {t: len(rs) for t, rs in sorted(by_type.items())},
    }
