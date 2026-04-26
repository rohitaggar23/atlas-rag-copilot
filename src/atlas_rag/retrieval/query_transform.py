from __future__ import annotations

import re

from atlas_rag.core.settings import Settings
from atlas_rag.core.utils import dedupe_preserve_order


class QueryTransformer:
    def __init__(self, llm_client, settings: Settings) -> None:
        self.llm_client = llm_client
        self.settings = settings

    def expand(self, query: str, use_multi_query: bool, use_hyde: bool) -> list[str]:
        variants = [query.strip()]

        if use_multi_query:
            variants.extend(self._decompose(query))
            variants.extend(self._heuristic_rewrites(query))

        if use_hyde:
            variants.append(self.llm_client.generate_hypothetical_passage(query))

        return dedupe_preserve_order(variants)[:8]

    def _decompose(self, query: str) -> list[str]:
        if not self.settings.enable_query_decomposition:
            return []
        parts = re.split(r"\b(?:and|or|vs\.?|versus|,)\b", query, flags=re.IGNORECASE)
        cleaned = [part.strip(" ?.") for part in parts if part.strip(" ?.")]
        return cleaned if len(cleaned) > 1 else []

    def _heuristic_rewrites(self, query: str) -> list[str]:
        stripped = query.strip().rstrip("?")
        lowered = stripped.lower()

        rewrites = [
            f"policy requirements for {stripped}",
            f"controls and standards for {stripped}",
            f"who owns, approves, and monitors {stripped}",
        ]

        if stripped.lower().startswith("when "):
            rest = stripped[5:]
            rewrites.append(f"timing, triggers, and deadlines for {rest}")
        if stripped.lower().startswith("how "):
            rest = stripped[4:]
            rewrites.append(f"process steps for {rest}")
        if stripped.lower().startswith("what "):
            rest = stripped[5:]
            rewrites.append(f"definition, criteria, and requirements for {rest}")

        if "execute code" in lowered or "code execution" in lowered:
            rewrites.extend(
                [
                    "sandbox requirements for code execution",
                    "tool use and code execution controls",
                    "allow-listed tools, auditing, and sandbox controls",
                ]
            )

        if "incident" in lowered and ("containment" in lowered or "severity" in lowered):
            rewrites.extend(
                [
                    "incident response containment timeline",
                    "severity one incident response deadlines",
                ]
            )

        if "retained" in lowered or "retention" in lowered:
            rewrites.extend(
                [
                    "retention schedule and deletion timelines",
                    "log retention default period",
                ]
            )

        return rewrites
