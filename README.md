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
cd .. && .venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

## Notes on the implementation

* The authors' EMOJIXT dictionary is copyrighted and not published; `EMOJIXT_R` in `src/emoji_preprocess.py` is
  our re-creation of the same idea (emoji → sentiment words) and covers every emoji in the dataset.
* SMOTE is applied to the **training split only** in the main runs. Ablation runs apply it to the whole dataset
  before splitting to test whether that (data leakage) explains the paper's large gains.
* BERT cannot use SMOTE on raw text; minority classes are randomly oversampled instead.

## Results compared with the paper

Test accuracy. **Ours (correct)** applies SMOTE / oversampling to the training split only. **Ours (leaky)**
applies it to the whole dataset before splitting, which puts copies of training tweets into the test set. ML results
use TF-IDF, which beat Word2Vec in every case.

| Model | Variant | Paper | Ours (correct) | Difference (pp) | Ours (leaky) |
|---|---|---|---|---|---|
| SVM | I | 72 % | **79.2 %** | +7.2 | 89.0 % |
| SVM | II | 74 % | **78.0 %** | +4.0 | 88.3 % |
| SVM | III | 74 % | **77.9 %** | +3.9 | 88.2 % |
| LR | I | 73 % | **79.9 %** | +6.9 | 89.7 % |
| LR | II | 75 % | **78.2 %** | +3.2 | 89.2 % |
| LR | III | 75 % | **78.1 %** | +3.1 | 89.3 % |
| RF | I | 73 % | **78.8 %** | +5.8 | 89.7 % |
| RF | II | 85 % | 78.7 % | −6.3 | 89.7 % |
| RF | III | 85 % | 77.9 % | −7.1 | 89.9 % |
| MNB | I | 67 % | **77.3 %** | +10.3 | 85.6 % |
| MNB | II | 81 % | 76.6 % | −4.4 | 85.9 % |
| MNB | III | 80 % | 76.2 % | −3.8 | 86.1 % |
| BERT | I | 85 % | 83.0 % | −2.0 | – |
| BERT | II | 91 % | 83.2 % | −7.8 | 95.1 % |
| BERT | III | 92 % | 82.9 % | −9.1 | 95.5 % |

Our best correctly evaluated model is BERT on Variant I with oversampling of the training split (BERT_V1_aug):
**84.2 %, macro-F1 0.791**.

Macro-F1, paper / ours (correct):

| Model | Variant I | Variant II | Variant III |
|---|---|---|---|
| SVM | 0.65 / **0.72** | 0.74 / 0.71 | 0.74 / 0.71 |
| LR | 0.63 / **0.73** | 0.73 / 0.71 | 0.73 / 0.71 |
| RF | 0.63 / **0.71** | 0.85 / 0.72 | 0.85 / 0.71 |
| MNB | 0.44 / **0.67** | 0.81 / 0.70 | 0.83 / 0.69 |
| BERT | 0.79 / 0.78 | 0.91 / 0.77 | 0.92 / 0.77 |

**Summary**

* On Variant I, the only setting tested the same way in the paper and here, we match BERT (83.0 % vs 85 %) and
  beat every ML model by 4–10 points.
* With a correct protocol, emoji handling changes accuracy by less than one point; only about 6 % of the tweets
  contain an emoji or emoticon.
* The paper's large Variant II/III gains are reproduced, and exceeded, only when balancing is done before the split.
  In the leaky BERT runs 1,750 of the 2,754 test tweets (64 %) also appear in the training data.
* Six of the 45 F1 values in the paper's Table 2 do not follow from its own precision and recall
  (`results/paper_table2_f1_check.csv`).

The full discussion is in notebook 03 and in `report/`.
