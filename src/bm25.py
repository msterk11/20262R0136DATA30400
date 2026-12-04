"""Sparse BM25: 5 reviews joined into one query, matched against catalog text."""
import argparse
import time

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from common import (OUT_DIR, SEED, doc_text, load_all, query_text, recall_at_k,
                    set_seed, write_submission)


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.vec = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-']*\b",
                                   lowercase=True, dtype=np.float32)
        tf = self.vec.fit_transform(docs).tocsr()
        n = tf.shape[0]
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avg = dl.mean()
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / avg)
        w = self.idf[tf.col] * tf.data * (k1 + 1) / denom
        self.D = sp.csr_matrix((w.astype(np.float32), (tf.row, tf.col)), shape=tf.shape).T.tocsr()

    def query_matrix(self, queries, qtf="log"):
        q = self.vec.transform(queries).tocsr().astype(np.float32)
        if qtf == "binary":
            q.data[:] = 1.0
        elif qtf == "log":
            q.data = 1.0 + np.log(q.data)
        return q

    def scores(self, qmat):
        return (qmat @ self.D).toarray()

    def search(self, queries, k=100, qtf="log", chunk=500, return_scores=False):
        qmat = self.query_matrix(queries, qtf)
        idx_all, sc_all = [], []
        for s in range(0, qmat.shape[0], chunk):
            sc = self.scores(qmat[s:s + chunk])
            part = np.argpartition(-sc, k, axis=1)[:, :k]
            ps = np.take_along_axis(sc, part, axis=1)
            order = np.argsort(-ps, axis=1, kind="stable")
            idx_all.append(np.take_along_axis(part, order, axis=1))
            sc_all.append(np.take_along_axis(ps, order, axis=1))
        idx, sc = np.vstack(idx_all), np.vstack(sc_all)
        return (idx, sc) if return_scores else idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k1", type=float, default=3.0)
    ap.add_argument("--b", type=float, default=1.0)
    ap.add_argument("--qtf", default="log", choices=["raw", "log", "binary"])
    ap.add_argument("--eval_n", type=int, default=20000)
    ap.add_argument("--write_test", action="store_true")
    a = ap.parse_args()

    set_seed(SEED)
    OUT_DIR.mkdir(exist_ok=True)
    catalog, train, test = load_all()
    item_ids = [c["item_id"] for c in catalog]
    pos = {i: n for n, i in enumerate(item_ids)}

    t = time.time()
    bm = BM25([doc_text(c) for c in catalog], a.k1, a.b)
    print(f"index built {time.time()-t:.1f}s, vocab={len(bm.vec.vocabulary_)}")

    sub = train[:a.eval_n]
    gold = np.array([pos[x["item_id"]] for x in sub])
    top = bm.search([query_text(x) for x in sub], k=100, qtf=a.qtf)
    print(f"k1={a.k1} b={a.b} qtf={a.qtf} n={len(sub)}  "
          f"R@1={recall_at_k(top,gold,1):.4f} R@10={recall_at_k(top,gold,10):.4f} R@100={recall_at_k(top,gold,100):.4f}")

    if a.write_test:
        top_t = bm.search([query_text(x) for x in test], k=10, qtf=a.qtf)
        path = OUT_DIR / f"{ 'bm25' }_submission.csv"
        write_submission(test, item_ids, top_t, path)
        print("wrote", path)


if __name__ == "__main__":
    main()
