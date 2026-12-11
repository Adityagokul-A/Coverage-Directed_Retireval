# Coverage-Directed Query Updates for Reasoning-Intensive Retrieval

COMPSCI 646 — Information Retrieval | University of Massachusetts Amherst

## Overview

We investigate whether a small retrieval-conditioned Transformer can recover missing evidence aspects without additional LLM generation at retrieval time. A frozen Qwen3-Embedding-0.6B encoder retrieves the first 100 documents using a supplied GPT-4 reasoning rewrite. The student receives the query embedding and the top eight document embeddings, predicts three additional query vectors, and fuses their retrieval rankings with the first ranking using reciprocal rank fusion (RRF). The teacher uses Qwen3-4B to generate textual gap queries.

## Benchmarks

-   [BRIGHT](https://huggingface.co/datasets/xlangai/BRIGHT): original questions and GPT-4 reasoning rewrites; document-level evaluation.
-   [BRIGHT-Pro](https://huggingface.co/datasets/yale-nlp/Bright-Pro): aspect annotations, weights and supporting documents.
-   [Official BRIGHT-Pro evaluation code](https://github.com/yale-nlp/Bright-Pro).

  Domain         BRIGHT-Pro queries   Aspects   Documents
  ------------ -------------------- --------- -----------
  Biology                       103       406      59,513
  Economics                      99       367      52,240
  Psychology                    100       384      54,741
  Robotics                      101       375      63,920

## 1. Reproduce BRIGHT-Pro retrieval and baselines

### Requirements

Use Google Colab with a CUDA GPU (Runtime \> Change runtime type \> GPU). The notebook uses Google Drive for persistent storage. Allow several GB of free Drive space for embedding chunks and indexes; encoding the full corpus can take substantial time. No teacher LLM is required for this notebook.

Open `Bright_pro_Evaluation_Multi_Domain.ipynb` from this repository in Colab. The first cell installs:

``` python
%pip install -q datasets pandas numpy tqdm faiss-cpu rank-bm25
%pip install -q -U "sentence-transformers==5.7.0" "transformers==4.57.6"
```

PyTorch with CUDA, Git and the Colab Drive integration are supplied by Colab. Restart the runtime after installation if imports fail or Colab requests it. Then run the import cell and confirm CUDA is available. The notebook clones the official BRIGHT-Pro repository into `/content/Bright-Pro` automatically.

### Run one domain at a time

1.  In the configuration cell (cell 4, counting all notebook cells from 1), set `DOMAIN = "biology"`, `"economics"`, `"psychology"` or `"robotics"`.
2.  Mount Google Drive when prompted. In cell 5, adjust `BASE_ROOT` if desired; the default is `/content/drive/MyDrive/IR_Project/BRIGHT_Pro`. Use a fresh output directory if reproducing independently of existing team results.
3.  Run the remaining cells in order. Repeat for each domain, restarting the runtime between domains if needed to release memory. Always rerun configuration and data loading when changing domains.

  --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  Cells                               Operation
  ----------------------------------- --------------------------------------------------------------------------------------------------------------------------------------------
  1--5                                Install dependencies, import libraries, clone evaluator, configure domain and storage

  6--12                               Load and validate benchmark data; align original BRIGHT questions with BRIGHT-Pro questions by normalized text and retrieve GPT-4 rewrites

  13--20                              Load Qwen, prepare corpus IDs, encode documents in resumable chunks, build and load FAISS index

  21--27                              Run B4 and export first-round benchmark artifacts

  28--29                              Run B3

  30--34                              Run B1 and B2

  35--36                              Run B5 and validate saved rankings

  37--40                              Evaluate all baseline runs and save comparison CSV

  41                                  Verify required outputs
  --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

### Retrieval configuration

  Setting                         Value
  ------------------------------- --------------------------------------------------------------
  Encoder                         `Qwen/Qwen3-Embedding-0.6B`
  Encoder precision               FP16 on CUDA
  Stored vectors                  normalized float32, 1024 dimensions
  Maximum sequence length         1024 tokens
  Document / query encoding       `encode_document()` / `encode_query()`
  Document chunk size             512
  Document / query batch size     8 / 4
  FAISS index                     `IndexFlatIP` (exact inner-product search)
  Retrieval depth / covered set   100 / 8
  BM25                            `rank_bm25.BM25Okapi`, defaults k1=1.5, b=0.75, epsilon=0.25
  BM25 tokenization               lowercase whitespace splitting
  Rocchio beta                    0.25, 0.5, 1.0

  ----------------------------------------------------------------------------------------------------------------------------
  Baseline                            Method
  ----------------------------------- ----------------------------------------------------------------------------------------
  B1                                  BM25 on original questions

  B2                                  BM25 on GPT-4 reasoning rewrites

  B3                                  Dense retrieval on original questions

  B4                                  Dense retrieval on GPT-4 reasoning rewrites (First Search)

  B5                                  B4 with Rocchio feedback: normalize(query + beta × mean of top-eight document vectors)
  ----------------------------------------------------------------------------------------------------------------------------

The GPT-4 rewrite replaces the original query for B2/B4/B5. The notebook uses the published `gpt4_reason` query field, not short annotator rationales. The benchmark covered set is the raw top eight from B4; no folder cap is applied.

### Outputs

``` text
BRIGHT_Pro/
  <domain>/
    doc_chunks/chunk_*.npy
    doc_ids.json
    bright_pro_<domain>_qwen.index
    <domain>_queries.json
    <domain>_reasoning_queries.json
    results/
      B1_score.json
      B2_score.json
      B3_score.json
      B4_score.json
      B5_beta_0.25_score.json
      B5_beta_0.5_score.json
      B5_beta_1.0_score.json
      B1_B5_bright_pro_comparison.csv
  benchmark/<domain>/round1/
    e_r.npy
    F.npy
    top100_indices.npy
    top100_scores.npy
    query_ids.json
    round1_results.json
    metadata.json
```

For N benchmark queries, `e_r.npy` has shape (N, 1024), `F.npy` has shape (N, 8, 1024), and the top-100 indices and scores have shape (N, 100). The query ID list defines the row order. The document ID list maps FAISS positions to corpus IDs. Preserve these mappings with the index and arrays when handing off to the student pipeline.

### Resume interrupted runs

Reopen Colab, reinstall/import dependencies as needed, remount Drive, and rerun the notebook from the start for the same domain. The document encoding loop skips existing chunks that pass its validation checks. Reuse chunks only when the corpus order, model and encoding settings match; otherwise use a fresh directory. The notebook rebuilds the index from chunks and rewrites result files, so back up existing results if necessary.

### Evaluation

The notebook automatically evaluates weighted A-Recall@100 and alpha-nDCG@25 (alpha=0.5) using the official BRIGHT-Pro scripts. To evaluate an existing B4 run manually, execute the following in a Colab shell cell (or terminal with equivalent paths):

``` bash
DOMAIN=biology
RESULTS=/content/drive/MyDrive/IR_Project/BRIGHT_Pro/$DOMAIN/results
python /content/Bright-Pro/retrieval/evaluation/alpha-ndcg-evaluation.py --task "$DOMAIN" --score_file "$RESULTS/B4_score.json" --k 25 --alpha 0.5
python /content/Bright-Pro/retrieval/evaluation/weighted_aspect_recall.py --task "$DOMAIN" --score_file "$RESULTS/B4_score.json" --k 100
```

In Colab, prefix the shell cell with `%%bash`. Substitute another saved score filename to evaluate other baselines. The JSON runs map query IDs to document IDs and retrieval scores.

## 2. Synthetic training data generation (`synthetic_data/`)

| File | Purpose |
|---|---|
| `synthetic_data_generation.ipynb` | Builds the Student's training data: decontamination, split, Qwen3-4B rewrites, first search, Teacher gap queries, hint embeddings, positives |
| `requirements.txt` | Pinned package versions |
| `raw/candidates_<domain>.jsonl` | Raw ReasonEmbed candidate pools (1,000 rows per domain: `id`, `query`, `reasoning_query`, `pos_hashes`) |

Results (data cards with counts, settings and versions; `split.json`, `decontam.json`, `hint_stats.json`; the raw Teacher outputs `teacher_v4_raw.jsonl`) are in `results/synthetic_data/`.

**Input:** `raw/candidates_<domain>.jsonl`, copied to `IR_Project/synthetic/queries/` on Google Drive (the path the notebook reads). The BRIGHT and BRIGHT-Pro corpora and labels are loaded from Hugging Face. Corpus encodings come from §1 (Biology is copied from the baseline encoding; the other three domains are encoded in the notebook with the same settings).

**Run:** open the notebook in Colab with a T4 GPU, run the first cell (it pins the versions) and restart the runtime, then run the cells in order. Most cells loop over all four domains. The notebook is a log of one run, so the encoding cells are per domain, and the cells that compare our domain-tuned Teacher prompt against spec prompt v4 (the "gate") are optional. Every generation loop appends to a `.jsonl` file and skips finished ids, so after a disconnect rerun the same cell. The Teacher cells set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and use batch size 2; larger batches run out of memory on a T4.

**Settings:**
- Decontamination: drop candidates with cosine ≥ 0.85 to any of 1,147 benchmark questions (BRIGHT, four domains, plus all BRIGHT-Pro).
- Split: first 250 kept candidates per domain; 25 held out with `np.random.default_rng(0).choice(250, 25, replace=False)`, the rest train.
- Rewrite: Qwen3-4B, thinking off, greedy, prompt `rewrite_v1`, `max_new_tokens` 800, batch 16.
- First search: Qwen3-Embedding-0.6B (fp16, max length 1,024, normalized), FAISS `IndexFlatIP`, top 100, covered set = top 8.
- Teacher: Qwen3-4B, thinking off, greedy, spec prompt v4 verbatim, `max_new_tokens` 400, 300-word excerpts of the 8 covered documents, input = the rewrite. Parsing: split lines, drop blanks and `NONE`, keep the first 3.
- Positives: ReasonEmbed `pos` texts matched to corpus ids by MD5 of lowercased, whitespace-collapsed text; BRIGHT-Pro and BRIGHT gold ids (`gold_ids`, `gold_ids_long`) of the four domains are removed.

**Output:** `IR_Project/data/<domain>/` on Google Drive ([shared folder](https://drive.google.com/drive/folders/1us15bWj6VdEnVdR4Un7_RcRY9oCngF9o?usp=sharing)): `candidates.jsonl`, `decontam.json`, `split.json`, `corpus/`, `rewrites_raw.jsonl`, `round1.jsonl`, `e_r.npy`, `F.npy`, `teacher.jsonl`, `hints.npy`, `hint_mask.npy`, `hint_lists.jsonl`, `hint_stats.json`, `positives.jsonl`, `card.json`.

**Notes:**
- 86 of the 1,000 questions have no hints (`hint_mask` all False); the Student's loss must mask them.
- Training rewrites are Qwen3-4B's (about 400 words); at test time the benchmark's GPT-4 rewrites (about 499 words) are used.
- Synthetic and held-out numbers are for development only, never reported as results.

## 3. Student model training (`student/`)

| File | Purpose |
|---|---|
| `train_student_v1_2.ipynb` | Trains the Student and evaluates it on the held-out questions |
| `student_model.py` | Student model code; the notebook writes this file to `IR_Project/code/` |

**Input:** the training data in `IR_Project/data/<domain>/` on Google Drive (`split.json`, `round1.jsonl`, `e_r.npy`, `F.npy`, `hints.npy`, `hint_mask.npy`, `hint_lists.jsonl`, `positives.jsonl`, `corpus/`).

**Run:** open the notebook in Colab with a GPU, keep the default flags, and run all cells.

```python
SCOPE = "pooled"          # all four domains
BATCH = "single"
ARCH = "transformer"
HIDE_COVERED = False
TOWARD_COVERED = False
DIV_HINGE = True
```

If the project folder is not at `/content/drive/MyDrive/IR_Project`, set `IR_ROOT_OVERRIDE`.

**Settings:** 3 slots, width 256, 2 Transformer layers, 4 heads, InfoNCE (τ = 0.05), slot-cosine hinge (margin 0.98, weight 1.0), AdamW (learning rate 3e-4, weight decay 0.01), batch size 32, up to 200 epochs, early stopping with patience 20, seed 0. Training is resumable.

**Output:** `IR_Project/students/v1_2_pooled_single_transformer/`, containing `model.pt`, `config.json`, `train_log.jsonl` and `heldout_metrics.json`.

## 4. Diagnostics (`diagnostics/`)

| File | Purpose |
|---|---|
| `ceiling_brightpro.ipynb` | Checks whether the frozen encoder can reach the missing BRIGHT-Pro evidence, and how fusion weights affect recovery |
| `build_dataset_v2.ipynb` | Builds the v2 training set with aspect targets |
| `train_student_v2.ipynb` | Trains and evaluates the aspect-target Student (v2) |
| `student_model_v2.py` | v2 Student model code; the notebook writes this file to `IR_Project/code/` |

### 4.1 Encoder ceiling: `ceiling_brightpro.ipynb`

**Input:** an encoded BRIGHT-Pro corpus on Drive. Set `ENCODING` to the one you have:
- `"old_1024"`: `IR_Project/BRIGHT_Pro/<domain>/` (1,024-token encoding);
- `"eval_4096"`: `IR_Project/benchmark/encodings/<domain>/` (4,096-token encoding).

**Run:** open in Colab with a GPU, set `ENCODING`, and run all cells. `W1_LIST = [1.0, 3.0]` sets the fusion weights tested.

**Output:** `IR_Project/ceiling/<ENCODING>/aspects.csv`, `systems.csv` and `ceiling.json`.

### 4.2 Aspect-target Student: `build_dataset_v2.ipynb`, then `train_student_v2.ipynb`

**Input:** the aspect package uploaded to Drive as `IR_Project/training_v2/<domain>/` (`questions.jsonl`, `round1.jsonl`, `e_r.npy`, `F.npy`, `corpus/`).

**Run:**
1. Run `build_dataset_v2.ipynb` with `INCLUDE_EXTRAS = False` (the default). It writes `IR_Project/data_v2/<domain>/`: 250 questions per domain (225 train, 25 held-out), with aspect vectors `aspect_dvecs.npy`, `aspect_qvecs.npy`, `aspect_mask.npy` and `aspect_weight.npy`.
2. Run `train_student_v2.ipynb` with the default flags (`SCOPE = "pooled"`, `BATCH = "single"`, `ARCH = "transformer"`). It uses the same settings as v1.2, except for 4 slots and aspect passages as training targets.

If the project folder is not at `/content/drive/MyDrive/IR_Project`, set `IR_ROOT_OVERRIDE` in both notebooks.

**Output:** `IR_Project/students/v2_pooled_single_transformer/`, containing `model.pt`, `config.json`, `train_log.jsonl`, `heldout_metrics.json` and `heldout_table.txt`.

## 5. Final comparative evaluation

This experiment compares First Search (B4), Teacher, and Student across Biology, Economics, Psychology, and Robotics on BRIGHT and BRIGHT-Pro.

### Setup

Open `eval_benchmarks_student.ipynb` in Google Colab, select a T4 GPU, run the dependency installation cell, and mount Google Drive. Ensure the project directory contains the trained student checkpoint, `config.json`, and `code/student_model.py`. 

### Directory Structure

Organize the required files and artifacts in Google Drive as follows:

```text
IR_Project/
├── code/
│   └── student_model.py
├── students/
│   ├── w1_frozen.json
│   └── v1_2_pooled_single_transformer/
│       ├── config.json
│       └── model.pt
└── benchmark/
    ├── encodings/
    │   └── <domain>/
    │       ├── chunk_*.npy
    │       └── doc_ids.json
    ├── bright/
    │   └── <domain>/
    ├── brightpro/
    │   └── <domain>/
    └── results/
        ├── bright.json
        └── brightpro.json
```

Replace `<domain>` with `biology`, `economics`, `psychology`, or `robotics`.

Set `IR_ROOT_OVERRIDE` to the project directory in Google Drive. Corpus embeddings and benchmark retrieval artifacts can be generated using the notebook if they are not already available. The `results/` directory contains the generated evaluation outputs.


### Configuration

Set the following parameters in the notebook:

```python
STAGES = ["teacher", "systems", "metrics"]
DOMAINS = ["biology", "economics", "psychology", "robotics"]
BENCHMARKS = ["bright", "brightpro"]
STUDENT_RUNS = ["v1_2_pooled_single_transformer"]

IR_ROOT_OVERRIDE = "/content/drive/MyDrive/IR_Project"
MAX_SEQ, DIM = 1024, 1024
DEPTH, C_COVER, K0, K_HINTS = 100, 8, 60, 3

FUSED_SYSTEMS = ["teacher"] + list(STUDENT_RUNS)
ALL_SYSTEMS = ["first_search", "teacher"] + list(STUDENT_RUNS)
```

### Running the Evaluation

Run all notebook cells in order. The notebook generates teacher gap queries, performs teacher and student retrieval, fuses rankings using weighted RRF, and computes evaluation metrics.

If corpus embeddings and first-search artifacts are unavailable, use:

```python
STAGES = ["encode", "first_search", "teacher", "systems", "metrics"]
```

If embeddings exist but first-search artifacts are missing, omit `encode`. To recompute metrics from saved rankings without repeating inference, use `STAGES = ["metrics"]` (CPU supported).

### Metrics

- **BRIGHT:** nDCG@10 and Recall@25/50/100.
- **BRIGHT-Pro:** Weighted Aspect Recall@25/50/100, alpha-nDCG@25 (alpha = 0.5), and Missing-Aspect Recovery@25/50/100.
- **Comparative metrics:** Teacher gain retention and computational cost per query.

### Outputs

Individual rankings and costs are saved under `benchmark/<benchmark>/<domain>/`. Consolidated results are saved in:

```text
benchmark/results/
  bright.json
  brightpro.json
```

These files contain aggregate metrics, per-query scores, retention values, and computational costs. Back up existing results before evaluating individual domains, since the metrics stage overwrites the consolidated files.


## Retrieval reproducibility notes

-   Record the exact package versions, Hugging Face model/dataset revisions and BRIGHT-Pro evaluator commit used in the final runs. The baseline notebook pins sentence-transformers and transformers but does not pin all dependencies or repository revisions.
-   The baseline notebook labels Biology as development and other domains as test in its export metadata; confirm the final team's actual training/validation/test protocol separately.
-   Preserve document/query ordering and ranking tie handling. Small ranking differences may occur across environments or evaluator versions.
-   Do not commit private Drive paths containing credentials, access tokens, or large generated artifacts. Provide artifact access or regeneration instructions instead.
