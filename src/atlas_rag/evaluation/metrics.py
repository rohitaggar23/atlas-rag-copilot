from __future__ import annotations

import math
import re
from statistics import mean

from atlas_rag.core.utils import tokenize
from atlas_rag.domain.models import RetrievedChunk


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if normalize_text(prediction) == normalize_text(reference) else 0.0


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = 0
    ref_counts = {}
    for token in ref_tokens:
        ref_counts[token] = ref_counts.get(token, 0) + 1
    for token in pred_tokens:
        available = ref_counts.get(token, 0)
        if available > 0:
            common += 1
            ref_counts[token] = available - 1
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def keyword_recall(prediction: str, required_keywords: list[str]) -> float:
    if not required_keywords:
        return 1.0
    prediction_lc = prediction.lower()
    hits = sum(1 for keyword in required_keywords if keyword.lower() in prediction_lc)
    return hits / len(required_keywords)


def unique_document_ranking(results: list[RetrievedChunk], k: int) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for result in results:
        document_id = result.chunk.document_id
        if document_id in seen:
            continue
        seen.add(document_id)
        ordered.append(document_id)
        if len(ordered) >= k:
            break
    return ordered


def recall_at_k(results: list[RetrievedChunk], relevant_document_ids: set[str], k: int) -> float:
    if not relevant_document_ids:
        return 0.0
    retrieved = set(unique_document_ranking(results, k))
    return 1.0 if retrieved & relevant_document_ids else 0.0


def mrr_at_k(results: list[RetrievedChunk], relevant_document_ids: set[str], k: int) -> float:
    for rank, document_id in enumerate(unique_document_ranking(results, k), start=1):
        if document_id in relevant_document_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(results: list[RetrievedChunk], relevant_document_ids: set[str], k: int) -> float:
    unique_docs = unique_document_ranking(results, k)
    dcg = 0.0
    for rank, document_id in enumerate(unique_docs, start=1):
        if document_id in relevant_document_ids:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant_document_ids), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def average(values: list[float]) -> float:
    return mean(values) if values else 0.0
