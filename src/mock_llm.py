"""Deterministic stand-in LLM for prompt-optimization experiments.

The "model" is a BM25 extractive QA over the corpus sentences. Its behaviour
changes with the prompt config in documented, mechanical ways -- this is the
stand-in for "the model follows the prompt":

- abstain rule: if the top evidence sentence shares fewer than 2 content
  tokens with the question, answer "I don't know" instead of guessing.
- format rule (or >= 2 few-shot demos): extract just the value from the
  evidence sentence instead of returning the whole sentence.
- reasoning: a second retrieval pass that fires only when the first hop's
  sentence contains no extractable value for the question. It re-asks the
  question plus the plan name(s) from the first hop, excluding the first
  hop's sentence, so it must find a DIFFERENT sentence -- the second hop
  of a multi-hop question. Three earlier designs were tried and dropped
  (see README): expand with all distinctive tokens, re-ask with only
  uncovered terms, bridge-only without exclusion -- all drifted or did
  nothing.
- synonyms: expand the query with the synonym map from prompts.py.

With a real LLM the magnitudes would differ; the optimization loop, the
metrics and the comparisons are real. The mock's limits are disclosed in
the README (it cannot do genuine comparison reasoning, and lexical
retrieval caps paraphrase handling).
"""

import re
import time

from .corpus import Bm25Index, content_tokens, tokenize
from .prompts import INSTRUCTION_FLAGS, SYNONYMS, build_prompt

ABSTAIN_MIN_OVERLAP = 2
ABSTAIN_ANSWER = "I don't know"

PRICE_RE = re.compile(r"\$\s?[\d,]+(?:\.\d+)?")
PERCENT_RE = re.compile(r"\d+(?:\.\d+)?\s*%")
DAYS_RE = re.compile(r"(\d+)[- ]days?\b", re.IGNORECASE)
NUMBER_RE = re.compile(r"[\d,]+(?:\.\d+)?")
PLANS = ("Starter", "Growth", "Enterprise")


def estimate_tokens(text):
    """Rough token estimate: ~1.33 tokens per word. Disclosed estimate."""
    return round(len(text.split()) * 1.33)


class MockLLM:
    def __init__(self, sentences):
        self.index = Bm25Index(sentences)

    # -- retrieval ------------------------------------------------------
    def _retrieve(self, question, flags):
        query = question
        if flags["synonyms"]:
            extra = []
            for tok in tokenize(question):
                extra.extend(SYNONYMS.get(tok, []))
            if extra:
                query = question + " " + " ".join(extra)
        return self.index.search(query, top_k=3)

    def _reasoning_pass(self, question, first_pass):
        """Second pass: bridge-entity expansion, excluding the first hop.

        Fires only when the first hop's sentence contains no extractable
        value for the question -- i.e. the first hop found the cue but
        not the answer. The second query is the original question plus
        the plan name(s) from the first hop, and the first hop's sentence
        is excluded so the pass must find a DIFFERENT sentence. Earlier
        designs were tried and dropped (see README): expanding with every
        distinctive token from the top-3, re-asking with only the
        uncovered question terms (both drifted the query and lowered dev
        accuracy), and bridge-only expansion without exclusion (never
        changed the top sentence -- the bridge term also appears in the
        first-hop sentence, so it could not demote it).
        """
        top_text = first_pass[0][1]["text"]
        bridge = [p for p in PLANS if p.lower() in top_text.lower()]
        expanded = question + (" " + " ".join(bridge) if bridge else "")
        ranked = [pair for pair in self.index.search(expanded, top_k=4)
                  if pair[1]["text"] != top_text]
        return ranked[:3] if ranked else first_pass

    # -- answer extraction ----------------------------------------------
    def _extract_value(self, sentence, question):
        """Extract just the value from an evidence sentence, or None when
        the sentence contains no value of the type the question asks for.
        None is the trigger for the reasoning second pass.

        Branches are ordered by the question's wh-phrase (what it asks
        for), not by nouns in subordinate clauses: "How many seats does
        the plan with a 1-year retention include?" asks for seats, even
        though it also mentions retention.
        """
        text = sentence["text"]
        q = question.lower()
        if "which plan" in q:
            for plan in PLANS:
                if plan.lower() in text.lower():
                    return plan
            return None
        if "how many seat" in q:
            m = re.search(r"([\d,]+)\s+seats?\b", text, re.IGNORECASE)
            return m.group(1) if m else None
        if "uptime" in q or "sla" in q:
            m = PERCENT_RE.search(text)
            return m.group(0) if m else None
        if "how much" in q or "cost" in q or "price" in q:
            m = PRICE_RE.search(text)
            return m.group(0) if m else None
        if "how long" in q or "trial" in q or "guarantee" in q or "retention" in q:
            m = DAYS_RE.search(text)
            return m.group(0) if m else None
        if "seat" in q:
            m = re.search(r"([\d,]+)\s+seats?\b", text, re.IGNORECASE)
            return m.group(1) if m else None
        if "api" in q or "export" in q or "row" in q:
            m = NUMBER_RE.search(text)
            return m.group(0) if m else None
        m = NUMBER_RE.search(text)
        return m.group(0) if m else None

    # -- main call ------------------------------------------------------
    def answer(self, question, instruction_name, demos):
        """Answer one question under a prompt config.

        Returns a dict with the answer, evidence, prompt text, token
        estimates and latency. Deterministic: no randomness anywhere.
        """
        flags = INSTRUCTION_FLAGS[instruction_name]
        prompt = build_prompt(instruction_name, demos, question)
        started = time.perf_counter()

        first_pass = self._retrieve(question, flags)
        top_score, top_sent = first_pass[0]

        # Abstention: only when the instruction says to abstain, and only
        # when the first-pass evidence shares fewer than 2 content tokens
        # with the question. A reasoning hop can only ADD evidence, so the
        # first pass decides abstention; after a hop the answer sentence
        # legitimately shares few question tokens.
        first_overlap = len(
            set(content_tokens(question)) & set(tokenize(top_sent["text"]))
        )
        abstained = False
        if flags["abstain"] and first_overlap < ABSTAIN_MIN_OVERLAP:
            answer = ABSTAIN_ANSWER
            abstained = True
            used_reasoning = False
        else:
            format_mode = flags["format"] or len(demos) >= 2
            if format_mode:
                answer = self._extract_value(top_sent, question)
                used_reasoning = False
                if answer is None and flags["reasoning"]:
                    # First hop found the cue but not the answer: try a
                    # second hop for a different sentence.
                    second_pass = self._reasoning_pass(question, first_pass)
                    if second_pass[0][1]["text"] != top_sent["text"]:
                        used_reasoning = True
                        top_score, top_sent = second_pass[0]
                        answer = self._extract_value(top_sent, question)
                if answer is None:
                    # No value in either hop: return the evidence
                    # sentence so the miss is visible, not hidden.
                    answer = top_sent["text"]
            else:
                answer = top_sent["text"]
                used_reasoning = False

        latency_ms = (time.perf_counter() - started) * 1000.0
        return {
            "answer": answer,
            "evidence": top_sent["text"],
            "top_score": round(top_score, 4),
            "abstained": abstained,
            "used_reasoning": used_reasoning,
            "prompt": prompt,
            "input_tokens": estimate_tokens(prompt),
            "output_tokens": estimate_tokens(answer),
            "latency_ms": round(latency_ms, 3),
        }
