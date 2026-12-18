#!/usr/bin/env bash
# Reproduces the final submission. Needs a CUDA GPU (developed on an NVIDIA L4, 24GB).
# Put catalog.json, train_gold.json, test_queries.json in ./data first.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export DATA_DIR="$ROOT/data" OUT_DIR="$ROOT/outputs"
mkdir -p outputs emb ckpt
cd src

# 1. BM25 baseline (CPU)
python bm25.py --write_test

# 2. Zero-shot dense retrieval + hybrid with BM25
python dense.py encode --model facebook/contriever-msmarco --out ../emb/zeroshot
python hybrid.py --emb ../emb/zeroshot --val_idx ../emb/zeroshot/val_idx.npy --name zeroshot

# 3. Fine-tune with contrastive learning to rank (BM25 hard negatives), then hybrid
python dense.py train --model facebook/contriever-msmarco --ckpt ../ckpt/ft1 --epochs 3 --eval_zero_shot
python dense.py encode --model ../ckpt/ft1 --out ../emb/ft1
python hybrid.py --emb ../emb/ft1 --val_idx ../emb/ft1/val_idx.npy --name 2022320026_final.csv
echo "Final file: outputs/2022320026_final.csv"
