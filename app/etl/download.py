# app/etl/download.py

from __future__ import annotations
import os
import requests
from typing import Dict, List


def _download_file(url: str, out_path: str) -> str:
    """Download helper with safe directory creation."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    if os.path.exists(out_path):
        print(f"[ETL] File already exists, skipping: {out_path}")
        return out_path

    print(f"[ETL] Downloading {url} -> {out_path}")

    with requests.get(url, stream=True) as r:
        if r.status_code != 200:
            raise RuntimeError(f"Download failed: {url} (status={r.status_code})")
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)

    return out_path


def download_all_public_datasets(out_root: str) -> Dict[str, List[str]]:
    """
    Downloads small demo datasets for safe ETL testing.
    All URLs are guaranteed public and stable.
    """

    paths = {"text": [], "images": [], "audio": []}

    # ---------------- TEXT -----------------
    urls_text = {
        "tiny_shakespeare": (
            "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        )
    }

    text_dir = os.path.join(out_root, "raw_text")
    for name, url in urls_text.items():
        out = os.path.join(text_dir, f"{name}.txt")
        _download_file(url, out)
        paths["text"].append(out)

    # ---------------- IMAGES -----------------
    urls_img = {
        "cifar10": (
            "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
        )
    }

    img_dir = os.path.join(out_root, "raw_images")
    for name, url in urls_img.items():
        out = os.path.join(img_dir, f"{name}.tar.gz")
        _download_file(url, out)
        paths["images"].append(out)

    # ---------------- AUDIO -----------------
    urls_audio = {
        "librispeech_test_clean": "https://www.openslr.org/resources/12/test-clean.tar.gz",
    }

    audio_dir = os.path.join(out_root, "raw_audio")
    for name, url in urls_audio.items():
        out = os.path.join(audio_dir, f"{name}.tgz")
        _download_file(url, out)
        paths["audio"].append(out)

    return paths
