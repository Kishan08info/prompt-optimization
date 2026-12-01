"""Corpus loading and BM25 sentence retrieval (stdlib only).

The corpus is a small set of hand-written synthetic docs about a fictional
company ("Northwind Analytics"). Retrieval is BM25 over sentences -- the
same stand-in approach used in project 29. It is a stand-in for an
embedding retriever, not a production component.
"""

import json
import math
import re
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?")


def _stem(tok):
    """Light suffix strip so 'costs' matches 'cost', 'seats' matches 'seat'."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text):
    """Lowercase word tokens; keeps numbers like 99.9 and 10,000 as one token.

    Tokens are lightly stemmed so morphological variants match (costs/cost).
    Applied identically to corpus sentences and questions.
    """
    text = text.lower().replace(",", "")
    return [_stem(t) for t in TOKEN_RE.findall(text)]


STOPWORDS = {
    "what", "who", "whom", "whose", "which", "when", "where", "why", "how",
    "is", "are", "was", "were", "do", "does", "did", "can", "could", "would",
    "the", "a", "an", "of", "on", "in", "for", "to", "and", "or", "with",
    "per", "than", "then", "by", "at", "from", "it",
    "its", "there", "here", "this", "that", "these", "those", "have", "has",
    "had", "be", "been", "not", "no", "yes", "if", "so", "as",
}

COMPANY_TOKENS = {"northwind", "analytic"}


def content_tokens(text):
    """Question tokens that carry meaning: stemmed, minus stopwords and the
    company name (which appears in many sentences and proves nothing)."""
    return [t for t in tokenize(text) if t not in STOPWORDS and t not in COMPANY_TOKENS]


def load_corpus(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    sentences = []
    for doc in data["docs"]:
        for sent in re.split(r"(?<=[.!?])\s+", doc["text"].strip()):
            sent = sent.strip()
            if sent:
                sentences.append(
                    {"doc_id": doc["doc_id"], "title": doc["title"], "text": sent}
                )
    return sentences


def load_eval_set(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["questions"]


class Bm25Index:
    """BM25 retrieval over sentences (k1=1.2, b=0.75), built once and reused.

    BM25 instead of raw TF-IDF cosine: cosine divided by the sentence norm,
    so short sentences won ties even when they shared fewer query terms
    ("Enterprise exports have no row limit" beat the Growth CSV sentence
    that shared twice as many terms). BM25's length term handles this
    without a cosine denominator. Stopwords are dropped from the index:
    in a 44-sentence corpus a function word like "of" can look rare and
    dominate scores. Both are standard practice, not eval-specific.
    """

    def __init__(self, sentences, k1=1.2, b=0.75):
        self.sentences = sentences
        self.n = len(sentences)
        self.k1 = k1
        self.b = b
        df = {}
        self.tf = []
        self.doc_len = []
        for sent in sentences:
            tokens = [t for t in tokenize(sent["text"]) if t not in STOPWORDS]
            counts = {}
            for tok in tokens:
                counts[tok] = counts.get(tok, 0) + 1
            self.tf.append(counts)
            self.doc_len.append(len(tokens))
            for tok in counts:
                df[tok] = df.get(tok, 0) + 1
        self.avg_len = sum(self.doc_len) / self.n
        self.idf = {
            tok: math.log((self.n - c + 0.5) / (c + 0.5) + 1)
            for tok, c in df.items()
        }

    def search(self, query, top_k=3):
        """Return [(score, sentence), ...] ranked by BM25."""
        q_tokens = [t for t in tokenize(query) if t not in STOPWORDS]
        scored = []
        for i, sent in enumerate(self.sentences):
            counts = self.tf[i]
            dl = self.doc_len[i]
            score = 0.0
            for tok in set(q_tokens):
                if tok not in counts:
                    continue
                tf = counts[tok]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avg_len)
                score += self.idf[tok] * tf * (self.k1 + 1) / denom
            scored.append((score, sent))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored[:top_k]


def project_root():
    return Path(__file__).resolve().parent.parent
