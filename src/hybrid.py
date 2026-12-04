"""Fuse BM25 and dense scores (z-scored per query), tune the weight on the validation split, write the CSV."""
import argparse

import numpy as np

from bm25 import BM25
from common import (OUT_DIR, SEED, STUDENT_ID, doc_text, load_all, query_text, recall_at_k,
                    set_seed, write_submission)


def z(s):
    return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-6)


def fused_top(bm, dense_q, dense_d, queries, alpha, k, chunk=500):
    qmat = bm.query_matrix(queries)
    out = []
    for s in range(0, len(queries), chunk):
        sb = z(bm.scores(qmat[s:s + chunk]))
        sd = z(dense_q[s:s + chunk] @ dense_d.T)
        sc = alpha * sd + (1 - alpha) * sb
        part = np.argpartition(-sc, k, axis=1)[:, :k]
        ps = np.take_along_axis(sc, part, axis=1)
        out.append(np.take_along_axis(part, np.argsort(-ps, axis=1, kind="stable"), axis=1))
    return np.vstack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True, help="dir with doc.npy, train_q.npy, test_q.npy")
    ap.add_argument("--val_idx", required=True, help="val_idx.npy written at training time")
    ap.add_argument("--name", default="hybrid")
    ap.add_argument("--alpha", type=float, default=None, help="skip tuning and use this weight")
    a = ap.parse_args()

    set_seed(SEED)
    OUT_DIR.mkdir(exist_ok=True)
    catalog, train, test = load_all()
    pos = {c["item_id"]: n for n, c in enumerate(catalog)}
    item_ids = list(pos)
    bm = BM25([doc_text(c) for c in catalog], k1=3.0, b=1.0)
    D = np.load(f"{a.emb}/doc.npy")
    Qtr, Qte = np.load(f"{a.emb}/train_q.npy"), np.load(f"{a.emb}/test_q.npy")
    val = np.load(a.val_idx)
    vq = [query_text(train[i]) for i in val]
    gold = np.array([pos[train[i]["item_id"]] for i in val])

    grid = [a.alpha] if a.alpha is not None else [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    res = {}
    for al in grid:
        res[al] = recall_at_k(fused_top(bm, Qtr[val], D, vq, al, 10), gold, 10)
        print(f"alpha={al:.1f} val R@10={res[al]:.4f}")
    best_alpha = max(res, key=res.get)
    print("best alpha", best_alpha, "val R@10", round(res[best_alpha], 4))

    top = fused_top(bm, Qte, D, [query_text(x) for x in test], best_alpha, 10)
    path = OUT_DIR / (a.name if a.name.endswith(".csv") else f"{a.name}_submission.csv")
    write_submission(test, item_ids, top, path)
    print("wrote", path)


if __name__ == "__main__":
    main()
