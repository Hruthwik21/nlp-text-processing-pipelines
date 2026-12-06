# NLP Text Processing Pipelines

> Two classical NLP pipelines: an n-gram language model for next-word prediction, and a from-scratch Skip-gram with Negative Sampling (SGNS) Word2Vec implementation in PyTorch.

---

## Overview & Key Features

- **N-gram language model** — trains 1–5-gram counts over Project Gutenberg texts and predicts the next word with longest-history backoff (`n-gram/asg.py`).
- **Skip-gram Word2Vec from scratch** — implements SGNS in PyTorch with dynamic context windows, frequency-based negative sampling, and frequency subsampling (`skip-gram/asg1.py`).
- **Evaluation suite** — cosine-similarity comparison against Gensim GloVe, word-analogy solving, and a gender-bias probe over occupation terms.

## System Architecture

```text
[Raw text: Gutenberg / text8 corpus]
              │
              ▼
   [Cleaning & Tokenization]
              │
     ┌────────┴────────┐
     ▼                 ▼
[n-gram counts]   [skip-gram + negative sampling]
     │                 │
     ▼                 ▼
[next-word       [100-dim word embeddings]
 prediction]           │
                       ├──▶ cosine similarity vs GloVe
                       ├──▶ word analogies
                       └──▶ bias detection
```

## Tech Stack

- **Languages:** Python 3
- **ML / NLP:** PyTorch, NumPy, scikit-learn, Gensim
- **Data access:** `requests` (Project Gutenberg), `text8` corpus

## Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/Hruthwik21/nlp-text-processing-pipelines.git
cd nlp-text-processing-pipelines

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the n-gram next-word predictor
python n-gram/asg.py

# 4. Train skip-gram embeddings (downloads text8 on first run)
python skip-gram/asg1.py
```

> The skip-gram run downloads `text8` (~30 MB) and optionally Gensim GloVe (~60 MB) on first execution. Training runs on GPU when available, otherwise CPU.

## Sample Output

```text
===== PREDICTIONS (Author Style: Arthur Conan Doyle) =====
Input: "The adventure of the"
Output: "The adventure of the adventure" (Used 5-gram)

--- 1. Cosine Similarity Comparison ---
Pair                | My SGNS Model    | Gensim (GloVe)
-------------------------------------------------------
man-woman           | 0.6231           | 0.8347
king-queen          | 0.5912           | 0.7856

--- 2. Word Analogy Task ---
man : king :: woman : queen
paris : france :: rome : italy

--- 3. Bias Detection (Projection onto 'he-she' axis) ---
engineer            | +0.0812
nurse               | -0.1104
```
