from __future__ import annotations

import html
import re
from typing import Iterable

from atlas_rag.core.utils import dedupe_preserve_order


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_title(text: str, fallback: str = "Untitled document") -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()
        return stripped[:160]
    return fallback


def split_into_sections(text: str) -> list[tuple[str, str]]:
    normalized = normalize_text(text)
    sections: list[tuple[str, str]] = []
    current_heading = "Document"
    current_lines: list[str] = []

    for line in normalized.splitlines():
        heading_match = re.match(r"^(#{1,6})\s+(.*)", line.strip())
        if heading_match:
            if current_lines:
                sections.append((current_heading, "\n".join(current_lines).strip()))
                current_lines = []
            current_heading = heading_match.group(2).strip()
            continue
        current_lines.append(line)

    if current_lines:
        sections.append((current_heading, "\n".join(current_lines).strip()))

    cleaned = [(heading, content) for heading, content in sections if content.strip()]
    if not cleaned and normalized:
        return [("Document", normalized)]
    return cleaned


def markdown_table_to_text(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if "|" not in line:
            lines.append(line)
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells and set(cells[0]) == {"-"}:
            continue
        lines.append(" | ".join(cells))
    return "\n".join(lines)


def collect_headings(text: str) -> list[str]:
    headings = []
    for line in text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.*)", line.strip())
        if match:
            headings.append(match.group(2).strip())
    return dedupe_preserve_order(headings)
