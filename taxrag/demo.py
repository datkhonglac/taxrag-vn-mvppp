"""Read-only synthetic data. Model access requires an explicit demo opt-in."""
from pathlib import Path

from .admin_ops import parse_catalog
from .chunking import chunk_document
from .config import TAX_CATEGORIES
from .ingest import extract_file
from .pipeline import KnowledgeBase


def load_sample() -> KnowledgeBase:
    root = Path(__file__).resolve().parents[1] / "eval" / "sample" / "corpus"
    rows, errors = parse_catalog((root / "catalog.csv").read_bytes())
    if errors:
        raise ValueError(errors)
    docs, chunks = [], []
    for row in rows:
        doc = row["meta"]
        doc["id"] = doc["document_number"]
        if doc["id"] == "LM-02/2024":
            doc["tax_categories"] = [TAX_CATEGORIES[0], TAX_CATEGORIES[2]]
        docs.append(doc)
        path = root / row["file"]
        pages = extract_file(path.name, path.read_bytes()).pages
        for chunk in chunk_document(pages, "hierarchical"):
            prefix = doc["id"] + "/"
            parent = chunk.parent_local_id
            chunks.append({**chunk.to_dict(), "id": prefix + str(chunk.local_id),
                           "document_id": doc["id"],
                           "parent_id": prefix + str(parent) if parent is not None else None})
    return KnowledgeBase(docs, chunks)
