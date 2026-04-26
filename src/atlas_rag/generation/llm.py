from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

import requests

from atlas_rag.core.settings import Settings
from atlas_rag.core.utils import STOPWORDS, split_sentences, tokenize
from atlas_rag.domain.models import RetrievedChunk
from atlas_rag.generation.prompts import build_chat_messages


class LLMClient(ABC):
    @abstractmethod
    def generate_structured_answer(
        self,
        query: str,
        context: list[RetrievedChunk],
        max_citations: int,
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def generate_hypothetical_passage(self, query: str) -> str:
        raise NotImplementedError


class ExtractiveLLMClient(LLMClient):
    def generate_structured_answer(
        self,
        query: str,
        context: list[RetrievedChunk],
        max_citations: int,
    ) -> dict[str, Any]:
        query_text = query.lower()
        query_tokens = {token for token in tokenize(query) if token not in STOPWORDS}
        candidates: list[dict[str, Any]] = []

        for result in context:
            title_tokens = {token for token in tokenize(result.chunk.title) if token not in STOPWORDS}
            for sentence in split_sentences(result.chunk.text):
                sentence_text = sentence.lower()
                sentence_tokens = {token for token in tokenize(sentence) if token not in STOPWORDS}
                if not sentence_tokens:
                    continue

                lexical_overlap = len(query_tokens & sentence_tokens) / max(1, len(query_tokens))
                title_overlap = len(query_tokens & title_tokens) / max(1, len(query_tokens))
                phrase_bonus = 1.0 if query_text.rstrip("?") in sentence_text else 0.0

                control_bonus = 0.0
                time_bonus = 0.0
                code_exec_bonus = 0.0
                containment_bonus = 0.0

                if any(term in query_text for term in ["control", "controls", "required", "must"]):
                    if any(
                        term in sentence_text
                        for term in ["must", "required", "allow", "sandbox", "restrict", "approval", "control"]
                    ):
                        control_bonus = 1.0

                if any(term in query_text for term in ["when", "how long", "how often", "how quickly", "deadline"]):
                    if any(
                        term in sentence_text
                        for term in ["within", "before", "after", "day", "days", "hour", "hours", "minute", "minutes", "month", "quarter", "annually"]
                    ):
                        time_bonus = 1.0

                if "execute code" in query_text or "code execution" in query_text:
                    if any(
                        term in sentence_text
                        for term in ["sandbox", "allow-listed", "allowlisted", "auditable", "resource limits", "credentials", "tool invocation"]
                    ):
                        code_exec_bonus = 1.0

                if "containment" in query_text and "containment" in sentence_text:
                    containment_bonus = 1.0

                score = (
                    0.32 * lexical_overlap
                    + 0.08 * title_overlap
                    + 0.05 * phrase_bonus
                    + 0.15 * control_bonus
                    + 0.10 * time_bonus
                    + 0.20 * code_exec_bonus
                    + 0.20 * containment_bonus
                    + 0.10 * result.final_score
                )
                if score <= 0:
                    continue
                candidates.append(
                    {
                        "sentence": sentence.strip(),
                        "score": score,
                        "chunk": result.chunk,
                        "document_id": result.chunk.document_id,
                    }
                )

        if not candidates:
            return {
                "answer": "I could not find enough grounded evidence in the indexed corpus to answer this confidently.",
                "limitations": [
                    "No relevant evidence was retrieved from the current index.",
                    "Try rephrasing the question or ingesting more documents.",
                ],
                "citations": [],
            }

        candidates.sort(key=lambda row: row["score"], reverse=True)
        top_score = candidates[0]["score"]
        filtered = [row for row in candidates if row["score"] >= max(0.18, 0.55 * top_score)]
        if not filtered:
            filtered = candidates[:1]

        answer_sentences: list[str] = []
        citations: list[dict[str, Any]] = []
        seen_sentences: set[str] = set()

        for row in filtered:
            sentence_key = row["sentence"].strip().lower()
            if sentence_key in seen_sentences:
                continue
            if citations and row["score"] < 0.80 * top_score:
                continue

            label = f"C{len(citations) + 1}"
            cleaned_sentence = row["sentence"].strip()
            if not cleaned_sentence.endswith((".", "!", "?")):
                cleaned_sentence += "."
            answer_sentences.append(f"{cleaned_sentence} [{label}]")
            citations.append(
                {
                    "label": label,
                    "chunk_id": row["chunk"].chunk_id,
                    "document_id": row["chunk"].document_id,
                    "title": row["chunk"].title,
                    "quote": cleaned_sentence,
                    "score": round(float(row["score"]), 4),
                }
            )
            seen_sentences.add(sentence_key)
            if len(citations) >= min(max_citations, 3):
                break

        return {
            "answer": " ".join(answer_sentences),
            "limitations": [
                "The offline extractive answerer summarizes only high-overlap evidence.",
                "Switch llm_provider to a chat-completions model for more abstractive synthesis.",
            ],
            "citations": citations,
        }

    def generate_hypothetical_passage(self, query: str) -> str:
        return (
            f"This passage explains the policy, thresholds, ownership, controls, and timelines related to: {query}. "
            "It highlights definitions, mandatory approvals, monitoring triggers, and evidence requirements."
        )


class ChatCompletionsLLMClient(LLMClient):
    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def generate_structured_answer(
        self,
        query: str,
        context: list[RetrievedChunk],
        max_citations: int,
    ) -> dict[str, Any]:
        messages = build_chat_messages(query, context)
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=180,
        )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        return self._parse_json(content)

    def generate_hypothetical_passage(self, query: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Write a short hypothetical passage that would answer the user question. Do not mention sources.",
                },
                {"role": "user", "content": query},
            ],
            "temperature": 0.2,
        }
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()

    def _parse_json(self, content: str) -> dict[str, Any]:
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end != -1:
                return json.loads(content[start : end + 1])
            raise


def build_llm_client(settings: Settings) -> LLMClient:
    provider = settings.llm_provider.lower()
    if provider == "extractive":
        return ExtractiveLLMClient()
    if provider == "chat_completions":
        if not settings.remote_api_key:
            raise ValueError("ATLAS_REMOTE_API_KEY or remote_api_key must be set for chat_completions.")
        return ChatCompletionsLLMClient(
            base_url=settings.remote_base_url,
            api_key=settings.remote_api_key,
            model=settings.llm_model,
        )
    raise ValueError(f"Unsupported llm provider: {settings.llm_provider}")
