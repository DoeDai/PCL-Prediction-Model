# NLP PCL Coursework (COMP70016)

**Patronising and Condescending Language (PCL) – binary classification**  
Labels: **0 = No PCL**, **1 = PCL**

---

## Quick Links
Notebook writes files in varies locations, including dev and test prediction, so I move them to the following location for clarity.
### Submission files (root)
- **Report (PDF):** [NLP_REPORT.pdf](./NLP_REPORT.pdf) — Coursework report (Exercises 1–5.2).
- **Best model notebook:** [BestModel/NLP.ipynb](./BestModel/NLP.ipynb) — Full pipeline: data loading → training → prediction → local evaluation.
- **Dev predictions (Stage 5.1):** [dev.txt](./dev.txt) — One label per line for the official dev split.
- **Test predictions (Stage 5.1):** [test.txt](./test.txt) — One label per line for the official test split.

### Saved model artifacts
- **Final trained model folder:** [BestModel/FinalModel/](./BestModel/FinalModel/) — Saved tokenizer + final model weights/checkpoint used to generate predictions.

---

## Quick code navigation

Notebook (rendered/readable): [BestModel/NLP.ipynb](./BestModel/NLP.ipynb)

> GitLab does not reliably support jumping to Markdown headings inside rendered `.ipynb` notebooks.
> The links below jump to exact sections in the notebook **source view** (line ranges).
> If you prefer readable view, open the notebook link above and use **Ctrl+F** with the search tokens.

- **Imports / setup** — [L20–L58](./BestModel/NLP.ipynb#L20-58) — Imports, device setup, and core libraries (PyTorch / Transformers / metrics).  
  Search: `import`, `transformers`, `torch`

- **Global config** — [L60–L114](./BestModel/NLP.ipynb#L60-114) — Central configuration: paths, model name, max length, seeds, training defaults, and output directories.  
  Search: `MODEL_NAME`, `OUT_DIR`, `MAX_LEN`, `SEED`

- **Load data / official split** — [L121–L192](./BestModel/NLP.ipynb#L121-192) — Load SemEval files, reconstruct the official train/dev split, and prepare dataframes for training/eval/prediction.  
  Search: `load_dpm_tsv`, `load_split_label`, `train_df`, `dev_df`

- **Tokenization + utilities** — [L200–L270](./BestModel/NLP.ipynb#L200-270) — Tokenisation, HuggingFace dataset construction, probability helpers, and threshold tuning utilities.  
  Search: `make_hf_dataset`, `sigmoid_probs`, `tune_threshold`

- **Imbalance-aware model + loss** — [L297–L323](./BestModel/NLP.ipynb#L297-323) — `pos_weight` computation and the custom `RobertaForBinaryPCL` model wrapper using BCEWithLogitsLoss.  
  Search: `compute_pos_weight`, `RobertaForBinaryPCL`, `BCEWithLogitsLoss`

- **Stratified K-fold CV search** — [L2294–L2409](./BestModel/NLP.ipynb#L2294-2409) — Cross-validation training per fold, out-of-fold scoring, and hyperparameter selection logic.  
  Search: `train_one_fold`, `cv_score_for_config`, `StratifiedKFold`

- **Seed sweep + final training** — [L4401–L4490](./BestModel/NLP.ipynb#L4401-4490) — Train one run per candidate seed, select best seed/threshold, then retrain from scratch on the full training split with best-checkpoint selection by dev F1.  
  Search: `SEED_CANDIDATES`, `set_seed`, `load_best_model_at_end`, `eval_f1_dev`

- **Write predictions** — [L4658–L4693](./BestModel/NLP.ipynb#L4658-4693) — Generate logits/probabilities and write final label outputs to repo-root `dev.txt` and `test.txt`.  
  Search: `dev.txt`, `test.txt`, `Wrote`

- **Local evaluation + error analysis** — [L5557–L5734](./BestModel/NLP.ipynb#L5557-5734) — Stage 5.2: PR curve/AP, confusion matrices at different thresholds, threshold sweep plots, and CSV exports for FP/FN analysis.  
  Search: `pr_curve`, `save_confmat`, `export_top_errors`, `metrics_by_length_bin`
---

## Final Submitted Model (BestModel)

### Model summary
My submitted approach is a **RoBERTa-large** binary classifier with:

- **imbalance-aware BCEWithLogitsLoss** (with capped `pos_weight`)
- **5-fold stratified cross-validation** for hyperparameter selection
- **threshold tuning** for positive-class F1 (OOF / validation-based tuning)
- **seed sweep** (train one run per candidate seed using an internal validation split; select the best seed/threshold)
- **final training run from scratch on the full official training split**, using the official dev split for epoch-wise evaluation and **best-checkpoint selection by dev F1**
- **local evaluation + error analysis** (Stage 5.2)

### Best configuration (final submission)
- **Backbone:** `roberta-large`
- **Learning rate:** `1e-5`
- **Max length:** `320`
- **Dropout:** `0.1`
- **pos_weight_cap:** `5.0`
- **Selected seed:** `42`
- **Final decision threshold:** `0.35`

### Dev-set result (official dev split)
Metrics printed by the notebook for the official dev split at `FINAL_THR = 0.35`:

- **Precision:** `0.6231`
- **Recall:** `0.6231`
- **F1 (PCL class):** `0.6231`
- **Average Precision (AP):** `0.6930`

---

## Saved model files (BestModel/FinalModel)

The folder [BestModel/FinalModel/](./BestModel/FinalModel/) contains the saved artifacts for the final trained submission model:

- `model_state.pt` — PyTorch state dict for the trained classifier
- `meta.json` — training metadata / configuration used when saving
- `tokenizer.json` — tokenizer vocabulary + merges
- `tokenizer_config.json` — tokenizer configuration
- `checkpoint-2096/` — training checkpoint directory (HuggingFace Trainer checkpoint)

---

## What I changed vs baseline

Compared with the provided RoBERTa baseline, my `BestModel` adds:

1. **RoBERTa-large** backbone (instead of base)
2. **Imbalance-aware BCE loss** with capped `pos_weight`
3. **5-fold Stratified CV** for more reliable hyperparameter selection
4. **OOF threshold tuning** for positive-class F1
5. **Seed sweep + internal validation thresholding**
6. **Final retrain on full training split + best checkpoint by dev F1**
7. **Structured local evaluation / error analysis** (Stage 5.2)

---

## Repository Structure

```text
.
├── BestModel/
│   ├── NLP.ipynb
│   └── FinalModel/
│       ├── checkpoint-2096/
│       ├── meta.json
│       ├── model_state.pt
│       ├── tokenizer.json
│       └── tokenizer_config.json
├── NLP_REPORT.pdf
├── dev.txt
├── test.txt
└── README.md