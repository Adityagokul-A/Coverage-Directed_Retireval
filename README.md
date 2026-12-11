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

## 2. Synthetic training data generation

<!-- TODO: Responsible team member to add notebook path, dependencies, execution steps, configuration and output artifacts. -->

## 3. Student model training

<!-- TODO: Responsible team member to add notebook path, training commands, hyperparameters, splits and checkpoint location. -->

## 4. Teacher and student inference

<!-- TODO: Responsible team members to add notebook paths, input artifacts, fusion settings, execution steps and output rankings. -->

## 5. Final comparative evaluation

<!-- TODO: Responsible team member to add evaluation notebook path, dependencies, commands, metrics and output files for BRIGHT and BRIGHT-Pro. -->

## Retrieval reproducibility notes

-   Record the exact package versions, Hugging Face model/dataset revisions and BRIGHT-Pro evaluator commit used in the final runs. The baseline notebook pins sentence-transformers and transformers but does not pin all dependencies or repository revisions.
-   The baseline notebook labels Biology as development and other domains as test in its export metadata; confirm the final team's actual training/validation/test protocol separately.
-   Preserve document/query ordering and ranking tie handling. Small ranking differences may occur across environments or evaluator versions.
-   Do not commit private Drive paths containing credentials, access tokens, or large generated artifacts. Provide artifact access or regeneration instructions instead.
