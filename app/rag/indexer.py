"""
RAGIndexer — ingests text, images, and audio into ChromaDB.

Collection layout (single collection, modality tag per document):
  ┌─────────────────────────────────────────────────────────────┐
  │ collection: titans_knowledge_base                           │
  │ embedding:  512-dim CLIP vector (same space for all types)  │
  │ document:   raw text / image caption / audio transcript     │
  │ metadata:   { modality, source, chunk_id, mime_type, ... }  │
  └─────────────────────────────────────────────────────────────┘

Supports:
  - Text: chunked, embedded via CLIP text encoder
  - Images: embedded via CLIP image encoder, caption stored as document
  - Audio: transcribed (Whisper) then embedded via CLIP text encoder
  - PDF: extracted as text then chunked
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional

from app.rag.embedder import embed_text, embed_image, embed_audio, EMBED_DIM
from app.config import settings

COLLECTION_NAME = "titans_knowledge_base"
DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 64


def _get_client():
    import chromadb
    return chromadb.HttpClient(
        host=settings.chroma_host,
        port=settings.chroma_port,
    )


def _get_collection(client):
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # cosine similarity for CLIP embeddings
    )


def _doc_id(content: str, prefix: str = "") -> str:
    h = hashlib.sha256(content.encode()).hexdigest()[:16]
    return f"{prefix}{h}"


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks


class RAGIndexer:
    """
    Ingests documents of any modality into the shared ChromaDB collection.
    All operations are idempotent — re-indexing the same source is safe.
    """

    def __init__(self):
        self._client = _get_client()
        self._col = _get_collection(self._client)

    # ── Text ──────────────────────────────────────────────────────────────────

    def index_text(
        self,
        text: str,
        source: str = "unknown",
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> int:
        """Chunk and index a text string. Returns number of chunks added."""
        chunks = _chunk_text(text, chunk_size, overlap)
        ids, embeddings, documents, metadatas = [], [], [], []

        for i, chunk in enumerate(chunks):
            ids.append(_doc_id(chunk, prefix="txt_"))
            embeddings.append(embed_text(chunk).tolist())
            documents.append(chunk)
            metadatas.append({"modality": "text", "source": source, "chunk_index": i})

        if ids:
            self._col.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
        return len(ids)

    def index_file(self, path: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> int:
        """Auto-detect file type and index accordingly."""
        p = Path(path)
        suffix = p.suffix.lower()

        if suffix in {".txt", ".md", ".rst"}:
            return self.index_text(p.read_text(errors="ignore"), source=path, chunk_size=chunk_size)

        if suffix == ".pdf":
            return self._index_pdf(path, chunk_size)

        if suffix in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            return self.index_image(path)

        if suffix in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}:
            return self.index_audio(path)

        return 0

    def _index_pdf(self, path: str, chunk_size: int) -> int:
        try:
            import pypdf
            reader = pypdf.PdfReader(path)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            return self.index_text(text, source=path, chunk_size=chunk_size)
        except ImportError:
            raise ImportError("pip install pypdf  to index PDF files")

    # ── Images ────────────────────────────────────────────────────────────────

    def index_image(
        self,
        source: str | bytes,
        caption: str = "",
        source_name: str = "unknown",
    ) -> int:
        """
        Index an image by its CLIP embedding.
        The `caption` (or empty string) is stored as the document text
        so retrieval results include a human-readable description.
        """
        emb = embed_image(source).tolist()
        src_label = source if isinstance(source, str) else source_name
        doc_id = _doc_id(src_label, prefix="img_")

        self._col.upsert(
            ids=[doc_id],
            embeddings=[emb],
            documents=[caption or f"[image: {src_label}]"],
            metadatas=[{
                "modality": "image",
                "source": src_label,
                "has_caption": bool(caption),
            }],
        )
        return 1

    def index_image_dir(self, directory: str, extensions: tuple = (".png", ".jpg", ".jpeg")) -> int:
        """Index all images in a directory. Returns count added."""
        total = 0
        for entry in os.scandir(directory):
            if entry.is_file() and Path(entry.name).suffix.lower() in extensions:
                total += self.index_image(entry.path, source_name=entry.path)
        return total

    # ── Audio ─────────────────────────────────────────────────────────────────

    def index_audio(self, source: str | bytes, source_name: str = "unknown") -> int:
        """
        Transcribe audio → embed transcript → store.
        Returns 0 if Whisper is not installed (graceful degradation).
        """
        emb, transcript = embed_audio(source)
        if not transcript:
            return 0

        src_label = source if isinstance(source, str) else source_name
        doc_id = _doc_id(transcript[:128], prefix="aud_")

        self._col.upsert(
            ids=[doc_id],
            embeddings=[emb.tolist()],
            documents=[transcript],
            metadatas=[{"modality": "audio", "source": src_label}],
        )
        return 1
