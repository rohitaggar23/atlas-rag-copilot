from __future__ import annotations

from atlas_rag.domain.models import RetrievedChunk


SYSTEM_PROMPT = """
You are a grounded enterprise knowledge copilot.
Answer only from the supplied evidence.
If the evidence is insufficient, say so clearly.
Every factual sentence in the answer must include inline citation labels like [C1].
Return valid JSON with keys:
- answer: string
- limitations: list[string]
- citations: list[{"label": "C1", "chunk_id": "...", "document_id": "...", "title": "...", "quote": "..."}]
""".strip()


def format_context(results: list[RetrievedChunk]) -> str:
    rendered = []
    for idx, result in enumerate(results, start=1):
        chunk = result.chunk
        rendered.append(
            "\n".join(
                [
                    f"Source {idx}",
                    f"chunk_id: {chunk.chunk_id}",
                    f"document_id: {chunk.document_id}",
                    f"title: {chunk.title}",
                    f"section: {chunk.section or 'n/a'}",
                    "content:",
                    chunk.text,
                ]
            )
        )
    return "\n\n---\n\n".join(rendered)


def build_chat_messages(query: str, results: list[RetrievedChunk]) -> list[dict[str, str]]:
    context = format_context(results)
    user_prompt = f"""
    User query:
    {query}

    Evidence:
    {context}

    Produce a concise, evidence-grounded answer with inline citation labels.
    """.strip()
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
