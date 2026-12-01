# Prompt Optimization for LLM Apps

A DSPy-style prompt optimizer for a support-QA assistant: it searches over
prompt configs (instruction × few-shot count), measures each one on a
held-out dev set, and ships the winner as a versioned **prompt card** with
its measured accuracy, abstention rate, format compliance and token cost.

> **Honest labelling:** all data is synthetic (fictional company
> "Northwind Analytics"). The "LLM" is a deterministic, stdlib-only
> BM25 extractive-QA stand-in — there is no LLM API key and no real model
> call anywhere. The optimization loop, the metrics and the comparisons
> are real: every number below comes from an actual run of `run.py`.
> With a real LLM the magnitudes would differ, but the workflow
> (search → measure → select → regression-test) is the same. This is a
> portfolio skill demo, NOT work experience.

## Business question

Support-QA prompts are usually written once and never measured. Which
prompt actually answers best — a bare question, a strict "answer only
from the docs" instruction, a reasoning instruction, detailed synonyms,
few-shot examples — and what does each one cost in tokens? This project
answers that by measurement instead of by taste.

## What it does

- **Mock LLM** (`src/mock_llm.py`): a deterministic BM25 extractive QA
  whose behaviour changes with the prompt in documented, mechanical ways:
  - *abstain rule* — if the best evidence shares < 2 content tokens with
    the question, answer "I don't know" instead of guessing.
  - *format rule* — extract just the value (e.g. `$99`) instead of
    returning the whole sentence.
  - *reasoning* — a second retrieval hop that fires only when the first
    hop's sentence contains no extractable value for the question; it
    re-asks the question plus the plan name from the first hop, excluding
    the first hop's sentence, so it must find a *different* sentence.
  - *synonyms* — query-side synonym expansion (cost↔price,
    monthly↔month, retention↔retained, …).
- **Bootstrapping** (`src/prompts.py`): few-shot demos are chosen from
  the train split DSPy-style — run the baseline prompt, keep the train
  questions it already answers correctly, format them as Q→A demos.
  4 demos were bootstrapped, 0 needed gold fallbacks.
- **Grid search** (`src/optimize.py`): 4 instructions × {0, 2, 4} shots
  = 12 configs, ranked on dev by accuracy, then format compliance,
  then token cost. The winner is evaluated on the held-out test split
  exactly once.
- **Prompt card** (`results/prompt_card.json`): the shipped artifact —
  instruction text, shot count, demos, and measured dev/test metrics.

## Data

- `data/corpus.json` — 12 hand-written synthetic docs (44 sentences):
  pricing, seats, API limits, exports, refunds, uptime, support,
  retention, security/SSO, integrations, onboarding, plan features.
- `data/eval_set.json` — 36 hand-written questions: 12 train / 13 dev /
  11 test; types factual (12), comparison (8), multi-hop (8),
  unanswerable (7). Gold answers are exact values (`$99`, `25`,
  `99.9%`, `14 days`) or `null` for unanswerable.

## Results (real numbers from `run.py`)

| Config (dev, n=13) | Accuracy | Abstention recall | Format | Avg tokens/q |
|---|---:|---:|---:|---:|
| **v2-reason, 0 shots — WINNER** | **0.846** | 1.000 | 0.846 | 58.6 |
| v3-detailed, 0 shots | 0.846 | 1.000 | 0.846 | 82.4 |
| v2-reason, 2 shots | 0.846 | 1.000 | 0.846 | 90.4 |
| v1-strict, 0 shots | 0.692 | 1.000 | 0.692 | 47.0 |
| v0-plain, 0 shots — baseline | 0.462 | 0.000 | 0.231 | 28.0 |

Held-out test (n=11), winner vs baseline:

| | Accuracy | Answerable | Abstention recall | Format | Avg tokens/q | Cost* |
|---|---:|---:|---:|---:|---:|---:|
| Baseline v0-plain | 0.636 | 0.778 | 0.000 | 0.000 | 32.3 | $0.002005 |
| **Winner v2-reason** | **0.818** | 0.778 | **1.000** | **0.818** | 59.8 | $0.001840 |

\* Cost uses assumed rates of $2.50 / 1M input tokens and $10 / 1M output
tokens; it models relative cost, it is not a bill. The winner costs
*less* in total than the baseline here only because its short "just the
value" answers outweigh its longer prompt — the per-question token count
is higher (59.8 vs 32.3).

Winner by question type: dev — factual 1.000, comparison 0.667,
multi-hop 0.667, unanswerable 1.000. Test — factual 1.000, comparison
1.000, multi-hop 0.333, unanswerable 1.000.

### What the search actually found

1. **The strict instruction is most of the win.** Adding "answer only
   using the documents, say I don't know otherwise, answer with just the
   value" lifts dev accuracy 0.462 → 0.692 and takes abstention recall
   from 0.000 to 1.000. The baseline guesses on every unanswerable
   question; the strict prompt abstains on all of them.
2. **The reasoning hop is the rest.** It fixes multi-hop questions whose
   first hop finds the cue but not the answer (dev q20: "How many seats
   does the plan with a 1-year retention include?" — first hop finds the
   retention sentence, second hop finds the seats sentence, answer `25`).
   Dev 0.692 → 0.846.
3. **Few-shot demos add nothing here.** At every instruction, 2-shot and
   4-shot tie 0-shot accuracy and cost more tokens, so the optimizer
   never selects them. The format rule in the instruction already teaches
   the format; the demos are redundant on this task.
4. **Synonyms add nothing here either.** v3 ties v2 on accuracy at every
   shot count and costs more tokens, so it is never selected. The corpus
   vocabulary mostly matches the questions already.
5. **The dev winner does not fully carry to test.** v2 scores 0.818 on
   test — the same as v1-strict's test score — because the two test
   multi-hop misses fail for different reasons than the dev ones (below).
   That is the honest read: on 11 test questions the reasoning gain is
   inside the noise, and the prompt card reports both numbers.

### Remaining misses (all real, all in `results/per_query.json`)

- **Dev q17** (comparison, "Which plan has longer data retention,
  Starter or Growth?") — lexical retrieval cannot compare two values;
  it returns the Starter retention sentence. Needs comparison logic,
  not a better prompt.
- **Dev q22 / test q34** (multi-hop) — the second hop fires but lands
  on the wrong sentence (the seats sentence outranks the uptime/trial
  sentence on shared terms).
- **Test q32** ("What is the CSV export limit for the plan that costs
  $29 per month?") — extraction finds `$29` in the cue sentence, so it
  *looks* like a success and the second hop never fires. A wrong value
  in the right-shaped sentence is the hardest failure mode here.

One failure mode the hop *does* fix, for contrast: dev q13 asks for the
"monthly price" of the Starter plan, but the docs say "costs $29 per
month" — a vocabulary mismatch. The first hop lands on a wrong Starter
sentence with no price in it, so the hop fires and the second hop finds
the pricing sentence (`$29`).

### Failed attempts (kept in the code history of the design)

- TF-IDF cosine retrieval: a function word like "of" looked rare in a
  44-sentence corpus and dominated scores; short sentences won ties
  even when they shared fewer query terms. Replaced with BM25 +
  stopword filtering.
- Reasoning as "expand with every distinctive token from the top-3
  sentences": drifted the query and *lowered* dev accuracy.
- Reasoning as "re-ask with only the question terms the first hop did
  not cover": the leftover rare token (e.g. "limit") hijacked retrieval
  and flipped previously-correct factual answers.
- Reasoning as "bridge-only expansion without exclusion": never changed
  the top sentence, because the bridge term also appears in the
  first-hop sentence. The shipped version excludes the first hop.

## Run it

```bash
pip install -r requirements.txt   # pytest, matplotlib
python run.py                     # baseline -> bootstrap -> search -> test
python -m pytest tests/ -q        # 17 checks
```

`run.py` writes `results/summary.json`, `results/search_results.json`,
`results/per_query.json`, `results/prompt_card.json` and
`results/accuracy_vs_tokens.png`. Re-running from scratch reproduces
all metric fields and per-query answers identically (latency excluded —
it is wall-clock).

## Repo layout

```
run.py                  full pipeline (baseline -> bootstrap -> search -> test)
src/corpus.py           corpus loading, BM25 index, tokenize/stopwords
src/prompts.py          4 instruction variants, prompt builder, bootstrapping
src/mock_llm.py         deterministic stand-in LLM (abstain/format/reason/synonyms)
src/evaluate.py         scoring: accuracy, abstention, format, tokens, latency
src/optimize.py         grid search over 12 prompt configs on dev
data/corpus.json        12 synthetic docs, 44 sentences
data/eval_set.json      36 questions (train 12 / dev 13 / test 11)
tests/test_prompt_opt.py  17 pytest checks
results/                generated outputs (summary, search, per-query, prompt card, chart)
```

## Limitations (disclosed, not hidden)

- The mock LLM is a BM25 stand-in, not a real model: it cannot do
  genuine comparison reasoning, paraphrase beyond the synonym map, or
  any reasoning the prompt does not mechanically encode. Magnitudes
  would differ with a real LLM.
- 36 questions / 13 dev / 11 test is a small eval set — a one-question
  swing moves test accuracy by ~0.09. The dev/test gap above is the
  proof: treat the numbers as direction, not as a benchmark.
- Token counts are word-count estimates (~1.33 tokens/word), and costs
  use assumed rates. Latency is mock latency (sub-millisecond), not
  model latency.
- The "just the value" extractor is pattern-based (prices, percents,
  days, seat counts, plan names); it cannot extract values it has no
  pattern for, and it can return a wrong number from the right-shaped
  sentence (test q32).
