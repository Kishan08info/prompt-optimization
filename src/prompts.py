"""Prompt variants and prompt building (stdlib only).

Four instruction variants, ordered from bare to fully specified. Each variant
is a real string that goes into the mock LLM's prompt; the mock reads the
same switches the instruction names (abstain rule, format rule, reasoning,
synonyms), so the effect of a prompt change is measured, not asserted.

DSPy-style bootstrapping: few-shot demos are chosen from the TRAIN split by
running the baseline prompt and keeping the questions it already answers
correctly; any shortfall is filled with gold Q->A pairs, labelled as such.
"""

INSTRUCTIONS = {
    "v0-plain": "Answer the question.",
    "v1-strict": (
        "Answer only using the documents. "
        "If the documents do not contain the answer, say: I don't know. "
        "Answer with just the value."
    ),
    "v2-reason": (
        "First list the relevant facts from the documents, then answer. "
        "Answer only using the documents. "
        "If the documents do not contain the answer, say: I don't know. "
        "Answer with just the value."
    ),
    "v3-detailed": (
        "First list the relevant facts from the documents, then answer. "
        "Consider synonyms when matching the question to the documents, "
        "for example cost means price and limit means cap. "
        "Answer only using the documents. "
        "If the documents do not contain the answer, say: I don't know. "
        "Answer with just the value."
    ),
}

# Switches each instruction turns on inside the mock LLM. The mock reads
# these flags; the instruction text above is what a human would write, the
# flags are the mock's (documented) stand-in for "the model follows it".
INSTRUCTION_FLAGS = {
    "v0-plain": {"abstain": False, "format": False, "reasoning": False, "synonyms": False},
    "v1-strict": {"abstain": True, "format": True, "reasoning": False, "synonyms": False},
    "v2-reason": {"abstain": True, "format": True, "reasoning": True, "synonyms": False},
    "v3-detailed": {"abstain": True, "format": True, "reasoning": True, "synonyms": True},
}

SYNONYMS = {
    "cost": ["price"],
    "price": ["cost"],
    "limit": ["cap", "maximum"],
    "cap": ["limit"],
    "seats": ["users"],
    "users": ["seats"],
    "guarantee": ["refund"],
    "refund": ["guarantee"],
    "uptime": ["availability"],
    "availability": ["uptime"],
    "trial": ["free"],
    "retention": ["retained", "kept"],
    "retained": ["retention"],
    "support": ["help"],
    "chat": ["support"],
    "monthly": ["month"],
    "month": ["monthly"],
    "longer": ["long"],
    "long": ["longer"],
}


def build_prompt(instruction_name, demos, question):
    """Assemble the full prompt text the mock LLM receives."""
    parts = [INSTRUCTIONS[instruction_name]]
    for demo in demos:
        parts.append(f"Q: {demo['question']}\nA: {demo['answer']}")
    parts.append(f"Q: {question}\nA:")
    return "\n\n".join(parts)


def bootstrap_demos(train_questions, answer_fn, want=4):
    """Pick few-shot demos from the train split.

    Runs the baseline (v0-plain, 0 shots) over the train split and keeps the
    answerable questions it answers correctly, formatted as Q -> gold answer.
    Shortfall is filled with gold Q->A pairs from the remaining train
    questions, flagged as gold demos. Returns (demos, n_bootstrapped, n_gold).
    """
    demos, bootstrapped, gold = [], 0, 0
    for q in train_questions:
        if len(demos) >= want:
            break
        if q["gold"] is None:
            continue
        result = answer_fn(q["question"], "v0-plain", [])
        if result["correct"]:
            demos.append({"question": q["question"], "answer": q["gold"], "source": "bootstrapped"})
            bootstrapped += 1
    for q in train_questions:
        if len(demos) >= want:
            break
        if q["gold"] is None:
            continue
        if any(d["question"] == q["question"] for d in demos):
            continue
        demos.append({"question": q["question"], "answer": q["gold"], "source": "gold"})
        gold += 1
    return demos, bootstrapped, gold
