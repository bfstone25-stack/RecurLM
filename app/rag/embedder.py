"""
MultimodalEmbedder — unified CLIP embedding space for text, images, and audio.

All three modalities are projected into the same 512-dim space so that:
  - A text query can retrieve relevant images (cross-modal retrieval)
  - An image query can retrieve relevant text passages
  - Audio is transcribed then embedded as text (same space)

Model: clip-ViT-B-32 via sentence-transformers (auto-downloaded on first use).
"""
from __future__ import annotations

import io
import os
from functools import lru_cache
from typing import Union

import numpy as np

# ── Lazy imports so the server starts even without GPU / heavy deps ────────────
_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer("clip-ViT-B-32")
    return _embedder


EMBED_DIM = 512  # clip-ViT-B-32 output dimension


def embed_text(text: str) -> np.ndarray:
    """
    Encodes a text string into the CLIP text embedding space.
    Returns: float32 ndarray of shape (512,)
    """
    return _get_embedder().encode(text, convert_to_numpy=True).astype("float32")


def embed_image(source: Union[str, bytes, "np.ndarray"]) -> np.ndarray:
    """
    Encodes an image into the CLIP image embedding space.
    source: file path (str), raw bytes, or HxWx3 uint8 numpy array.
    Returns: float32 ndarray of shape (512,)
    """
    from PIL import Image

    if isinstance(source, str):
        img = Image.open(source).convert("RGB")
    elif isinstance(source, bytes):
        img = Image.open(io.BytesIO(source)).convert("RGB")
    elif isinstance(source, np.ndarray):
        img = Image.fromarray(source.astype("uint8")).convert("RGB")
    else:
        raise TypeError(f"Unsupported image source type: {type(source)}")

    return _get_embedder().encode(img, convert_to_numpy=True).astype("float32")


def embed_audio(source: Union[str, bytes]) -> tuple[np.ndarray, str]:
    """
    Transcribes audio with Whisper then encodes the transcript via CLIP text.
    Returns: (embedding, transcript_text)

    Falls back to a zero vector + empty string if Whisper is not installed.
    """
    try:
        import whisper
        import tempfile

        model = whisper.load_model("base")

        if isinstance(source, bytes):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                f.write(source)
                tmp_path = f.name
            transcript = model.transcribe(tmp_path)["text"]
            os.unlink(tmp_path)
        else:
            transcript = model.transcribe(source)["text"]

        return embed_text(transcript), transcript

    except ImportError:
        # Whisper not installed — return zero vector with empty transcript
        return np.zeros(EMBED_DIM, dtype="float32"), ""


def embed_query(query: str) -> np.ndarray:
    """Alias for embed_text — explicit name for RAG query path."""
    return embed_text(query)
