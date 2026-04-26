from __future__ import annotations

import csv
import json
import logging
import re
from pathlib import Path

from atlas_rag.core.utils import sha256_text, slugify
from atlas_rag.domain.models import Document
from atlas_rag.ingest.parser import extract_title, normalize_text

logger = logging.getLogger(__name__)


class DocumentLoader:
    SUPPORTED_EXTENSIONS = {".md", ".txt", ".html", ".json", ".csv", ".pdf"}

    def load_paths(self, paths: list[str | Path]) -> list[Document]:
        documents: list[Document] = []
        for path_like in paths:
            path = Path(path_like)
            if not path.exists():
                raise FileNotFoundError(f"Path not found: {path}")
            if path.is_dir():
                for file_path in sorted(p for p in path.rglob("*") if p.is_file()):
                    if file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                        documents.append(self.load_file(file_path))
            else:
                documents.append(self.load_file(path))
        return documents

    def load_file(self, path: Path) -> Document:
        suffix = path.suffix.lower()
        if suffix == ".md" or suffix == ".txt":
            text = path.read_text(encoding="utf-8")
        elif suffix == ".html":
            text = self._load_html(path)
        elif suffix == ".json":
            text = self._load_json(path)
        elif suffix == ".csv":
            text = self._load_csv(path)
        elif suffix == ".pdf":
            text = self._load_pdf(path)
        else:
            raise ValueError(f"Unsupported extension: {suffix}")

        normalized = normalize_text(text)
        title = extract_title(normalized, fallback=path.stem.replace("_", " ").title())
        document_id = slugify(path.stem)
        return Document(
            document_id=document_id,
            source_uri=str(path),
            title=title,
            text=normalized,
            checksum=sha256_text(normalized),
            metadata={
                "extension": suffix,
                "path": str(path),
                "byte_size": path.stat().st_size,
            },
        )

    def _load_html(self, path: Path) -> str:
        raw = path.read_text(encoding="utf-8")
        raw = re.sub(r"<script.*?</script>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
        raw = re.sub(r"<style.*?</style>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
        raw = re.sub(r"<[^>]+>", " ", raw)
        raw = re.sub(r"\s+", " ", raw)
        return raw

    def _load_json(self, path: Path) -> str:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def _load_csv(self, path: Path) -> str:
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row_number, row in enumerate(reader, start=1):
                parts = [f"{key}: {value}" for key, value in row.items()]
                rows.append(f"Row {row_number}: " + " | ".join(parts))
        return "\n".join(rows)

    def _load_pdf(self, path: Path) -> str:
        try:
            from pypdf import PdfReader  # type: ignore
        except Exception:
            PdfReader = None  # type: ignore

        if PdfReader is not None:
            try:
                reader = PdfReader(str(path))
                return "\n".join(page.extract_text() or "" for page in reader.pages)
            except Exception as exc:
                logger.warning("pypdf failed for %s: %s", path, exc)

        try:
            import fitz  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "PDF support requires pypdf or pymupdf. Install with `pip install .[pdf]`."
            ) from exc

        with fitz.open(str(path)) as document:
            return "\n".join(page.get_text("text") for page in document)
