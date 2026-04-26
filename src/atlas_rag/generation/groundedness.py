from __future__ import annotations

import re

from atlas_rag.core.utils import split_sentences, tokenize
from atlas_rag.domain.models import Citation


def score_groundedness(answer_text: str, citations: list[Citation]) -> float:
    if not answer_text:
        return 0.0
    if not citations:
        return 0.0

    label_to_quote = {citation.label: set(tokenize(citation.quote)) for citation in citations}
    supported = 0
    total = 0

    for sentence in split_sentences(answer_text):
        plain_sentence = re.sub(r"\[(C\d+)\]", "", sentence).strip()
        sentence_tokens = set(tokenize(plain_sentence))
        if not sentence_tokens:
            continue
        total += 1

        labels = re.findall(r"\[(C\d+)\]", sentence)
        if not labels:
            continue

        best_overlap = 0.0
        for label in labels:
            quote_tokens = label_to_quote.get(label, set())
            overlap = len(sentence_tokens & quote_tokens) / max(1, len(sentence_tokens))
            best_overlap = max(best_overlap, overlap)
        if best_overlap >= 0.20:
            supported += 1

    return round(supported / max(1, total), 4)
