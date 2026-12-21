# -*- coding: utf-8 -*-
"""Data download, checksum verification and loading."""
from __future__ import annotations

import hashlib
import ssl
import urllib.request
from pathlib import Path

import pandas as pd

from config import DATA_FILE, DATA_SHA256, DATA_URL, RANDOM_SEED


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_data(dest: Path | None = None, force: bool = False) -> Path:
    dest = Path(dest) if dest is not None else DATA_FILE
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        if sha256_file(dest) == DATA_SHA256:
            return dest
    req = urllib.request.Request(DATA_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120, context=ssl.create_default_context()) as resp:
        data = resp.read()
    dest.write_bytes(data)
    got = sha256_file(dest)
    if got != DATA_SHA256:
        raise ValueError(f"SHA256 mismatch: expected {DATA_SHA256}, got {got}")
    return dest


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [" ".join(str(c).split()) for c in df.columns]
    return df


def load_data(path: Path | None = None) -> pd.DataFrame:
    path = Path(path) if path is not None else DATA_FILE
    if not path.exists():
        download_data(path)
    return normalize_columns(pd.read_csv(path))


if __name__ == "__main__":
    p = download_data()
    print(p, sha256_file(p))
    df = load_data(p)
    print(df.shape)
    print(df.columns.tolist())
    print(df.head().to_string())
