"""Tests for the prompt-optimization project.

Every check runs against the real code and the real data files; nothing
here asserts a number that was not produced by a run of the pipeline.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.corpus import load_corpus, load_eval_set, project_root  # noqa: E402
from src.evaluate import evaluate, score_answer  # noqa: E402
from src.mock_llm import MockLLM  # noqa: E402
from src.optimize import grid_search  # noqa: E402
from src.prompts import INSTRUCTIONS, bootstrap_demos, build_prompt  # noqa: E402

ROOT = project_root()


def _llm():
    return MockLLM(load_corpus(ROOT / "data" / "corpus.json"))


def _questions():
    return load_eval_set(ROOT / "data" / "eval_set.json")


def test_corpus_and_eval_set_shape():
    sentences = load_corpus(ROOT / "data" / "corpus.json")
    questions = _questions()
    assert len(sentences) == 44
    assert len(questions) == 36
    splits = {q["split"] for q in questions}
    assert splits == {"train", "dev", "test"}
    types = {q["type"] for q in questions}
    assert types == {"factual", "comparison", "multi-hop", "unanswerable"}
    assert sum(1 for q in questions if q["gold"] is None) == 7
    assert all(q["gold"] is not None for q in questions if q["type"] != "unanswerable")


def test_retrieval_finds_gold_sentence():
    llm = _llm()
    top = llm.index.search("How much does the Growth plan cost per month?", top_k=1)
    assert "Growth" in top[0][1]["text"] and "$99" in top[0][1]["text"]
    top = llm.index.search("How many seats does the Growth plan include?", top_k=1)
    assert "25 seats" in top[0][1]["text"]


def test_abstain_rule_only_with_strict_instruction():
    llm = _llm()
    q = "Who is the CEO of Northwind Analytics?"
    plain = llm.answer(q, "v0-plain", [])
    assert not plain["abstained"], "v0 has no abstain rule, so it guesses"
    strict = llm.answer(q, "v1-strict", [])
    assert strict["abstained"] and strict["answer"] == "I don't know"


def test_no_false_abstention_on_answerable():
    llm = _llm()
    for q in _questions():
        if q["gold"] is None:
            continue
        result = llm.answer(q["question"], "v1-strict", [])
        assert not result["abstained"], f"false abstention on {q['id']}: {q['question']}"


def test_format_mode_returns_just_the_value():
    llm = _llm()
    plain = llm.answer("How much does the Growth plan cost per month?", "v0-plain", [])
    assert len(plain["answer"].split()) > 6, "plain prompt returns the whole sentence"
    strict = llm.answer("How much does the Growth plan cost per month?", "v1-strict", [])
    assert strict["answer"] == "$99"


def test_few_shot_teaches_format():
    llm = _llm()
    demos = [{"question": "How much does the Starter plan cost per month?", "answer": "$29"}]
    demos = demos * 2  # 2 demos -> format mode even with the plain instruction
    result = llm.answer("How much does the Growth plan cost per month?", "v0-plain", demos)
    assert result["answer"] == "$99"


def test_reasoning_second_pass_fixes_multihop_when_first_hop_has_no_value():
    llm = _llm()
    q20 = "How many seats does the plan with a 1-year data retention include?"
    plain = llm.answer(q20, "v1-strict", [])
    assert plain["answer"] == "Data is retained for 1 year on the Growth plan."
    reasoned = llm.answer(q20, "v2-reason", [])
    assert reasoned["used_reasoning"] is True
    assert reasoned["answer"] == "25"


def test_reasoning_hop_fires_but_can_land_wrong():
    llm = _llm()
    # q22: the hop fires (first hop has no uptime value) but the second hop
    # lands on the seats sentence, which also has no uptime value.
    q22 = "What uptime SLA does the plan with 25 seats have?"
    result = llm.answer(q22, "v2-reason", [])
    assert result["used_reasoning"] is True
    assert result["answer"] == "The Growth plan includes 25 seats."


def test_wrong_number_in_cue_sentence_never_triggers_hop():
    llm = _llm()
    # q32: extraction finds "$29" in the cue sentence, so it looks like a
    # success and the hop never fires -- documented limitation.
    q32 = "What is the CSV export limit for the plan that costs $29 per month?"
    result = llm.answer(q32, "v2-reason", [])
    assert result["used_reasoning"] is False
    assert result["answer"] == "$29"


def test_scorer_token_containment_not_substring():
    # "1,000" must not match an answer of "10,000" (substring trap).
    q = {"gold": "1,000"}
    correct, _ = score_answer(q, "10,000", False)
    assert not correct
    correct, _ = score_answer(q, "1,000", False)
    assert correct


def test_scorer_unanswerable_needs_abstention():
    q = {"gold": None}
    assert score_answer(q, "I don't know", True)[0] is True
    assert score_answer(q, "Some guess", False)[0] is False


def test_bootstrap_demos_come_from_train_and_are_correct():
    llm = _llm()
    questions = _questions()
    train = [q for q in questions if q["split"] == "train"]

    def answer_fn(question, instruction, demos):
        result = llm.answer(question, instruction, demos)
        q = next(x for x in train if x["question"] == question)
        correct, _ = score_answer(q, result["answer"], result["abstained"])
        return {"correct": correct}

    demos, n_boot, n_gold = bootstrap_demos(train, answer_fn, want=4)
    assert len(demos) == 4
    assert n_boot + n_gold == 4
    assert all(d["source"] in ("bootstrapped", "gold") for d in demos)


def test_grid_search_winner_beats_baseline_on_dev():
    llm = _llm()
    questions = _questions()
    train = [q for q in questions if q["split"] == "train"]
    dev = [q for q in questions if q["split"] == "dev"]

    def answer_fn(question, instruction, demos):
        result = llm.answer(question, instruction, demos)
        q = next(x for x in train if x["question"] == question)
        correct, _ = score_answer(q, result["answer"], result["abstained"])
        return {"correct": correct}

    demos, _, _ = bootstrap_demos(train, answer_fn, want=4)
    demos_by_n = {0: [], 2: demos[:2], 4: demos[:4]}
    search = grid_search(llm, dev, demos_by_n)
    assert len(search) == 12
    base_dev, _ = evaluate(llm, dev, "v0-plain", [])
    assert search[0]["accuracy"] >= base_dev["accuracy"]
    assert search[0]["accuracy"] > 0.5, "winner should clear half the dev set"


def test_prompt_build_includes_instruction_and_demos():
    demos = [{"question": "Q1", "answer": "A1"}]
    prompt = build_prompt("v1-strict", demos, "What is X?")
    assert "Answer only using the documents" in prompt
    assert "Q: Q1" in prompt and "A: A1" in prompt
    assert prompt.endswith("Q: What is X?\nA:")


def test_all_four_instructions_exist():
    assert set(INSTRUCTIONS) == {"v0-plain", "v1-strict", "v2-reason", "v3-detailed"}


def test_determinism_two_runs_identical_metrics():
    llm = _llm()
    dev = [q for q in _questions() if q["split"] == "dev"]
    m1, rows1 = evaluate(llm, dev, "v2-reason", [])
    m2, rows2 = evaluate(llm, dev, "v2-reason", [])
    assert m1["accuracy"] == m2["accuracy"]
    assert [r["answer"] for r in rows1] == [r["answer"] for r in rows2]


def test_summary_json_schema_after_run():
    path = ROOT / "results" / "summary.json"
    assert path.exists(), "run run.py before this test"
    summary = json.loads(path.read_text())
    assert summary["eval_set"]["n"] == 36
    assert summary["winner"]["test"]["accuracy"] >= summary["baseline"]["test"]["accuracy"]
    assert set(summary["winner"]["config"]) >= {"instruction", "instruction_text", "n_shots", "demos"}
    assert len(summary["search"]) == 12
