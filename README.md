# Assignment 2 – Emoji-fused sentiment analysis (paper implementation + MLflow)

MAI608 / AIC530 – Advanced Programming for Artificial Intelligence · COMSATS University Islamabad
Arslan Aziz (FA26-RAI-009) · Instructor: Dr. Muhammad Imran

**Paper implemented:** A. Khan, D. Majumdar, B. Mondal, *"Sentiment analysis of emoji fused reviews using machine
learning and Bert"*, Scientific Reports 15:7538 (2025), https://doi.org/10.1038/s41598-025-92286-0
(PDF in [`paper/`](paper/)).

The paper classifies tweets about US airlines as negative / neutral / positive and compares three ways of
handling emojis and emoticons — **I** remove them, **II** replace them with tag words from an in-built emoji
dictionary, **III** replace them with sentiment words from a custom dictionary (EMOJIXT) — with SVM, Logistic
Regression, Random Forest and Multinomial Naive Bayes (TF-IDF and Word2Vec features) and a fine-tuned BERT-base
model. Variants II and III also balance the classes with SMOTE.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/01_preprocessing_ml_mlflow.ipynb` | data analysis, emoji preprocessing of the 3 variants, 72 ML runs (variants + ablations) logged to MLflow, best ML model registered |
| `notebooks/02_bert_finetune_kaggle.ipynb` | BERT-base fine-tuning (paper hyper-parameters), run on a Kaggle T4 GPU |
| `notebooks/03_bert_mlflow_comparison.ipynb` | BERT runs logged to MLflow (per-epoch curves), best BERT registered, `champion` alias, registry model re-loaded and tested, comparison with the paper and discussion |
| `src/emoji_preprocess.py` | emoji/emoticon handling (3 variants), EMOJIXT-R dictionary, NLP cleaning pipeline |
| `src/features.py` | Word2Vec feature extractor as a scikit-learn transformer |
| `kaggle/` | Kaggle kernel and dataset metadata |
| `results/` | metrics of every run (CSV/JSON) |
| `report/` | report (DOCX/PDF), figures, MLflow screenshot |

## How to reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# data (Kaggle API token needed)
kaggle datasets download crowdflower/twitter-airline-sentiment -p data/airline --unzip
kaggle datasets download divyansh22/emoji-dictionary-1 -p data/emoji_dict --unzip
python3 tools/convert_emoji_dict.py data/emoji_dict/Emoji_Dict.p data/emoji_dict/emoji_dict.json
# 1) ML part + MLflow
cd notebooks && ../.venv/bin/jupyter nbconvert --execute --to notebook --inplace 01_preprocessing_ml_mlflow.ipynb
# 2) BERT on Kaggle GPU (input: data/processed/tweets_variants.csv uploaded as a Kaggle dataset)
kaggle kernels push -p kaggle/bert --accelerator NvidiaTeslaT4
kaggle kernels output quirkyarslan/a2-emoji-bert-finetune -p results/bert
# 3) BERT -> MLflow, registry, comparison
../.venv/bin/jupyter nbconvert --execute --to notebook --inplace 03_bert_mlflow_comparison.ipynb
# MLflow UI (local)
cd .. && .venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Notes on the implementation

* The authors' EMOJIXT dictionary is copyrighted and not published; `EMOJIXT_R` in `src/emoji_preprocess.py` is
  our re-creation of the same idea (emoji → sentiment words) and covers every emoji in the dataset.
* SMOTE is applied to the **training split only** in the main runs. Ablation runs apply it to the whole dataset
  before splitting to test whether that (data leakage) explains the paper's large gains.
* BERT cannot use SMOTE on raw text; minority classes are randomly oversampled instead.

Results and the discussion of differences from the paper are in notebook 03 and in `report/`.
