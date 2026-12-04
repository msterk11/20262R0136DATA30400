"""Shared helpers: seeding, data loading, text cleaning, evaluation, submission writing."""
import json
import os
import random
import re
from pathlib import Path

import numpy as np

SEED = 42
DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "outputs"))
STUDENT_ID = "2022320026"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


_TAG = re.compile(r"\[\[VIDEOID:[^\]]*\]\]|<br\s*/?>", re.I)
_WS = re.compile(r"\s+")


def clean(text) -> str:
    text = _TAG.sub(" ", text or "")
    return _WS.sub(" ", text).strip()


def load_json(name: str):
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def load_all():
    catalog = load_json("catalog.json")
    train = load_json("train_gold.json")
    test = load_json("test_queries.json")
    return catalog, train, test


def doc_text(item: dict) -> str:
    parts = [item.get("title"), item.get("store"), item.get("features"), item.get("description")]
    return clean(" . ".join(p for p in parts if p))


def query_text(inst: dict) -> str:
    return clean(" ".join(clean(r["text"]) for r in inst["reviews"]))


def recall_at_k(topk_idx: np.ndarray, gold_idx: np.ndarray, k: int = 10) -> float:
    hit = (topk_idx[:, :k] == gold_idx[:, None]).any(axis=1)
    return float(hit.mean())


def write_submission(test, item_ids, topk_idx, path) -> None:
    """topk_idx: (n_test, 10) indices into the catalog order."""
    assert topk_idx.shape == (len(test), 10)
    with open(path, "w", encoding="utf-8") as f:
        f.write("query_id," + ",".join(f"item_id_{i}" for i in range(1, 11)) + "\n")
        for inst, row in zip(test, topk_idx):
            ids = [item_ids[j] for j in row]
            assert len(set(ids)) == 10
            f.write(inst["query_id"] + "," + ",".join(ids) + "\n")
