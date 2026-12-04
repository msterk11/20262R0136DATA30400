"""Dense retrieval: zero-shot encoding and contrastive fine-tuning (learning to rank).

  python dense.py train  --model facebook/contriever-msmarco --ckpt ckpt/ft1
  python dense.py encode --model ckpt/ft1 --out emb/ft1
  python dense.py encode --model facebook/contriever-msmarco --out emb/zeroshot

Query = the 5 reviews joined into one text. Document = title + store + features + description.
Loss = InfoNCE over in-batch positives plus one BM25 hard negative per query.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from bm25 import BM25
from common import (OUT_DIR, SEED, clean, doc_text, load_all, query_text, recall_at_k,
                    set_seed)

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def q_text(inst, sep, per_review=450):
    """Concatenate the 5 reviews, cutting each so all five fit into the query window."""
    return f" {sep} ".join(clean(r["text"])[:per_review] for r in inst["reviews"])


def mean_pool(h, mask):
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1)


def embed(model, tok, texts, max_len, normalize=True):
    batch = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEV)
    e = mean_pool(model(**batch).last_hidden_state, batch["attention_mask"]).float()
    return F.normalize(e, dim=-1) if normalize else e


@torch.no_grad()
def encode(model, tok, texts, max_len, bs=128, normalize=True):
    model.eval()
    order = np.argsort([-len(t) for t in texts])  # long first: padding waste and OOM surface early
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    for s in range(0, len(texts), bs):
        idx = order[s:s + bs]
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
            e = embed(model, tok, [texts[i] for i in idx], max_len, normalize)
        out[idx] = e.cpu().numpy()
    return out


@torch.no_grad()
def topk(Q, D, k=100, chunk=1024):
    Dt = torch.from_numpy(D).to(DEV)
    idx, sc = [], []
    for s in range(0, len(Q), chunk):
        sim = torch.from_numpy(Q[s:s + chunk]).to(DEV) @ Dt.T
        v, i = sim.topk(k, dim=1)
        idx.append(i.cpu().numpy())
        sc.append(v.cpu().numpy())
    return np.vstack(idx), np.vstack(sc)


def load_model(name):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(DEV)
    return tok, model


def smoke_subset(catalog, train, n_train=96, n_extra=500):
    """Tiny problem for a quick end-to-end check of the code path."""
    train = train[:n_train]
    gold = {x["item_id"] for x in train}
    keep = [c for c in catalog if c["item_id"] in gold]
    keep += [c for c in catalog if c["item_id"] not in gold][:n_extra]
    return keep, train


def split_indices(n, val_n):
    perm = np.random.RandomState(SEED).permutation(n)
    return perm[val_n:], perm[:val_n]


def train_cmd(a):
    set_seed(SEED)
    catalog, train, _ = load_all()
    if a.smoke:
        catalog, train = smoke_subset(catalog, train)
        a.epochs, a.batch, a.val_n, a.max_q, a.max_d = 1, 8, 16, 128, 64
    pos = {c["item_id"]: n for n, c in enumerate(catalog)}
    gold = np.array([pos[x["item_id"]] for x in train])
    tr_idx, val_idx = split_indices(len(train), a.val_n)
    tok, model = load_model(a.model)
    Path(a.ckpt).mkdir(parents=True, exist_ok=True)
    np.save(Path(a.ckpt) / "val_idx.npy", val_idx)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()
    sep = tok.sep_token or "[SEP]"
    qs = [q_text(x, sep) for x in train]
    ds = [doc_text(c) for c in catalog]

    # BM25 hard negatives (computed once, from the same provided data)
    t = time.time()
    bm = BM25(ds, k1=3.0, b=1.0)
    hard = bm.search([query_text(x) for x in train], k=a.neg_pool + 1)
    hard = [[j for j in row if j != g][:a.neg_pool] for row, g in zip(hard, gold)]
    print(f"hard negatives ready {time.time()-t:.0f}s")

    steps = a.epochs * (len(tr_idx) // a.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    rng = np.random.RandomState(SEED)
    ckpt = Path(a.ckpt); ckpt.mkdir(parents=True, exist_ok=True)
    log, best = [], -1.0
    amp = torch.bfloat16 if (DEV == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    def validate():
        D = encode(model, tok, ds, a.max_d, bs=a.enc_bs)
        Q = encode(model, tok, [qs[i] for i in val_idx], a.max_q, bs=a.enc_bs)
        top, _ = topk(Q, D, 100)
        return recall_at_k(top, gold[val_idx], 10), recall_at_k(top, gold[val_idx], 100)

    if a.val_n and a.eval_zero_shot:
        r10, r100 = validate()
        print(f"epoch 0 (before training) val R@10={r10:.4f} R@100={r100:.4f}")
        log.append({"epoch": 0, "val_r10": r10, "val_r100": r100})

    step = 0
    for ep in range(1, a.epochs + 1):
        model.train()
        order = rng.permutation(tr_idx)
        run, t = 0.0, time.time()
        for s in range(0, len(order) - a.batch + 1, a.batch):
            b = order[s:s + a.batch]
            negs = [hard[i][rng.randint(len(hard[i]))] for i in b]
            with torch.autocast(DEV, dtype=amp, enabled=DEV == "cuda"):
                q = embed(model, tok, [qs[i] for i in b], a.max_q)
                d = embed(model, tok, [ds[j] for j in list(gold[b]) + negs], a.max_d)
                logits = (q @ d.T) / a.temp
            loss = F.cross_entropy(logits.float(), torch.arange(len(b), device=DEV))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            run += loss.item(); step += 1
            if step % 50 == 0:
                print(f"ep {ep} step {step}/{steps} loss {run/50:.4f} ({time.time()-t:.0f}s)", flush=True)
                run = 0.0
        entry = {"epoch": ep}
        if a.val_n:
            entry["val_r10"], entry["val_r100"] = validate()
            print(f"epoch {ep} val R@10={entry['val_r10']:.4f} R@100={entry['val_r100']:.4f}")
        log.append(entry)
        score = entry.get("val_r10", ep)
        if score > best:  # without validation (val_n=0) the last epoch wins
            best = score
            model.save_pretrained(ckpt); tok.save_pretrained(ckpt)
            print("saved", ckpt)
        json.dump(log, open(ckpt / "train_log.json", "w"), indent=1)


def encode_cmd(a):
    set_seed(SEED)
    catalog, train, test = load_all()
    tok, model = load_model(a.model)
    sep = tok.sep_token or "[SEP]"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    np.save(out / "val_idx.npy", split_indices(len(train), a.val_n)[1])  # same split as training
    t = time.time()
    np.save(out / "doc.npy", encode(model, tok, [doc_text(c) for c in catalog], a.max_d, a.enc_bs))
    np.save(out / "train_q.npy", encode(model, tok, [q_text(x, sep) for x in train], a.max_q, a.enc_bs))
    np.save(out / "test_q.npy", encode(model, tok, [q_text(x, sep) for x in test], a.max_q, a.enc_bs))
    print(f"encoded in {time.time()-t:.0f}s ->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "encode"])
    ap.add_argument("--model", default="facebook/contriever-msmarco")
    ap.add_argument("--ckpt", default="ckpt/ft1")
    ap.add_argument("--out", default="emb/ft1")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--neg_pool", type=int, default=30)
    ap.add_argument("--val_n", type=int, default=2000)
    ap.add_argument("--max_q", type=int, default=512)
    ap.add_argument("--max_d", type=int, default=256)
    ap.add_argument("--enc_bs", type=int, default=128)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--eval_zero_shot", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    train_cmd(a) if a.cmd == "train" else encode_cmd(a)
