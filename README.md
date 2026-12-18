# DATA304 Final Project: Review-to-Product Retrieval

Korea University, DATA304 (2026 Fall). Student ID 2022320026. Kaggle team: korea-dt-68.

Task: given 5 reviews of one unidentified product, return 10 ranked product IDs out of a
50,000-item catalog. Metric: Recall@10.

## Method
1. **BM25** (`src/bm25.py`): the 5 reviews are joined into one query; documents are title + store + features + description.
2. **Dense retrieval** (`src/dense.py encode`): pretrained `facebook/contriever-msmarco`, mean pooling, cosine similarity.
3. **Learning to rank** (`src/dense.py train`): the same encoder fine-tuned with an InfoNCE loss on the 20,000 labeled
   instances, using in-batch negatives plus one BM25 hard negative per query.
4. **Hybrid** (`src/hybrid.py`): per-query z-scored BM25 and dense scores, mixed with a weight tuned on a held-out
   2,000-instance validation split.

## Results
Validation numbers are Recall@10 on held-out training instances. Kaggle numbers are the leaderboard.

| Method | Val R@10 (2,000 held-out) | Kaggle R@10 |
|---|---|---|
| BM25 (k1=3.0, b=1.0) | 0.4800 | 0.50891 |
| Dense, zero-shot (Contriever) | 0.4100 | 0.42763 |
| Hybrid, zero-shot (alpha 0.6) | 0.5145 | 0.53812 |
| Dense, fine-tuned | 0.6370 | 0.65152 |
| Hybrid, fine-tuned + BM25 (alpha 0.8), final | 0.7065 | **0.71235** |

## Environment
- Python 3.10+, `pip install -r requirements.txt`
- GPU for steps 2 and 3: NVIDIA L4 24GB (AWS SageMaker ml.g6.2xlarge). BM25 runs on CPU.
- Seeds: `random`, `numpy` and `torch` (including CUDA) are set to 42 in `common.set_seed`.

## Data
Put `catalog.json`, `train_gold.json`, `test_queries.json` and `category_taxonomy.txt` in `data/`.
They are not in this repo. No data beyond the provided files is used.

## Reproduce
```
bash run_all.sh
```
This writes `outputs/2022320026_final.csv`. Intermediate files go to `emb/` and `ckpt/`.
Fine-tuning three epochs takes roughly one to two hours on an L4.

## Large files
Trained checkpoint: TBD (external link).

## Pretrained models and LLM usage
Only `facebook/contriever-msmarco` is used (pretrained on Wikipedia and CCNet, fine-tuned on MS MARCO).
The code makes no external LLM API calls.
