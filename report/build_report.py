"""Build the Assignment 2 report (DOCX) in the same template as Assignment 1.

Cover page, logo, styles and footer are taken unchanged from FA26_RAI_009_Assignment1.docx; only the cover
texts are changed and the body is replaced. All numbers are read from results/*.csv|json.
Run:  .venv/bin/python report/build_report.py   then
      soffice --headless --convert-to pdf --outdir report report/<name>.docx
"""
import json
import os
import re
import shutil
import sys
import zipfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from docx_helpers import (P, H1, H2, H3, BUL, EQ, FIGURE, TABLE, RULE, PAGEBREAK, runs, _figs, _tabno, _figno,
                          FIG, TEXT_W)

TEMPLATE = os.path.join(ROOT, "FA26_RAI_009_Assignment1.docx")
OUT = os.path.join(HERE, "Assignment2_Emoji_Sentiment_FA26_RAI_009.docx")
TITLE = "Sentiment Analysis of Emoji-Fused Airline Reviews: Paper Implementation with MLflow"
REPO = os.environ.get("A2_REPO", "https://github.com/quirkyarslan/emoji-sentiment-bert-mlflow")

ml = pd.read_csv(os.path.join(ROOT, "results", "ml_results.csv"))
bert = pd.read_csv(os.path.join(ROOT, "results", "bert_results.csv"))
cmp = pd.read_csv(os.path.join(ROOT, "results", "comparison_with_paper.csv"))
emo_sub = pd.read_csv(os.path.join(ROOT, "results", "ml_emoji_subset.csv"))
bert_json = {n: json.load(open(os.path.join(ROOT, "results", "bert", "results", f"{n}.json"))) for n in bert.run}


def pct(x, d=1):
    return f"{x * 100:.{d}f} %"


def acc(clf, feat, v, aug):
    r = ml[(ml.classifier == clf) & (ml.feature == feat) & (ml.variant == v) & (ml.augmentation == aug)]
    return float(r.accuracy.iloc[0])


def b(name, key="accuracy"):
    return float(bert.loc[bert.run == name, key].iloc[0])


B = []
add = B.append

# ----------------------------------------------------------------------------------------------- title block
add('<w:p><w:pPr><w:spacing w:after="60" w:line="360" w:lineRule="auto"/></w:pPr>' + runs(TITLE, sz=36, bold=True) + "</w:p>")
add('<w:p><w:pPr><w:spacing w:after="120" w:line="360" w:lineRule="auto"/></w:pPr>'
    + runs("MAI608 – Advanced Programming for Artificial Intelligence, Assignment 2. Implementation of A. Khan, "
           "D. Majumdar and B. Mondal, “Sentiment analysis of emoji fused reviews using machine learning and Bert”, "
           "Scientific Reports 15:7538 (2025). Repository: " + REPO, sz=24, italic=True) + "</w:p>")
add(RULE())

# ----------------------------------------------------------------------------------------------- 1 introduction
add(H1("1. Introduction"))
add(H2("1.1 The paper"))
add(P("Customers often add emojis (😂, 😡, 😢) and emoticons (:-), :( ) to the reviews and tweets they write about a "
      "product or service. Most sentiment-analysis pipelines delete these symbols as noise during cleaning. Khan, "
      "Majumdar and Mondal argue that emojis often express the writer’s feeling more clearly than the words, and "
      "test this on the **Twitter US Airline Sentiment** dataset (14,640 tweets labelled negative, neutral or "
      "positive). They compare three ways of handling emojis and emoticons:"))
add(BUL("**Variant I** – emojis and emoticons are removed; the class imbalance is not treated."))
add(BUL("**Variant II** – every emoji is replaced by its tag words from an **in-built emoji dictionary** (e.g. 😂 → "
        "“face with tears of joy”), and the classes are balanced with **SMOTE** (Synthetic Minority Oversampling)."))
add(BUL("**Variant III** – every emoji is replaced by **sentiment words** from the authors’ own dictionary "
        "**EMOJIXT** (e.g. 😂 → “funny, laugh, happy”), again with SMOTE."))
add(P("Each variant is classified with four machine-learning (ML) classifiers – Support Vector Machine (SVM), "
      "Logistic Regression (LR), Random Forest (RF) and Multinomial Naive Bayes (MNB) on TF-IDF and Word2Vec "
      "features – and with a fine-tuned **BERT-base** transformer. The paper reports that the emoji-aware variants "
      "are much better: RF rises from 73 % (Variant I) to 85 % (Variants II and III) and BERT from 85 % to 91 % "
      "(Variant II) and **92 %** (Variant III), which the authors describe as 9 % better than earlier work."))
add(H2("1.2 Objective of this assignment"))
add(P("The assignment asks for three things: (1) implement the paper’s methodology – preprocessing, training and "
      "evaluation with accuracy, precision, recall and F1-score; (2) track all experiments with **MLflow** – "
      "parameters, metrics and trained models – and register the best model in the **MLflow Model Registry**; and "
      "(3) compare the results with the paper and explain the differences in Jupyter notebook markdown."))
add(H2("1.3 Requirements and where they are implemented"))
add(TABLE(["#", "Requirement (marks)", "Implemented in", "Section"],
          [["1", "Paper implementation: preprocessing, training, evaluation with the paper’s metrics (4)",
            "src/emoji_preprocess.py, src/features.py, Notebooks 01 and 02", "2, 3, 5"],
           ["2", "Experiment tracking: parameters, metrics, models; ablations; Model Registry (3)",
            "Notebook 01 (ML runs), Notebook 03 (BERT runs, registry)", "4"],
           ["3", "Comparative analysis with the paper, discussion in notebook markdown (3)",
            "Notebook 03 (Sections 5 and 6), Notebook 01 (Section 7)", "6"],
           ["4", "GitHub repository with the paper, code and an MLflow screenshot",
            "README.md, paper/, notebooks/, report/figures/mlflow_*.png", "4.4, App. A"]],
          [500, 3900, 3426, 1200], "Assignment requirements mapped to the implementation.", center_cols=(0, 3)))

# ----------------------------------------------------------------------------------------------- 2 data
add(H1("2. Dataset and Preprocessing"))
add(H2("2.1 Twitter US Airline Sentiment dataset"))
n_emo = 842
add(P("The dataset (Kaggle, crowdflower/twitter-airline-sentiment) contains 14,640 tweets written in February 2015 "
      "about six US airlines. It is strongly imbalanced: 9,178 negative (62.7 %), 3,099 neutral (21.2 %) and 2,363 "
      f"positive (16.1 %) tweets. We found {n_emo} tweets (5.8 %) with at least one emoji or emoticon; the paper "
      "reports 794, the small difference coming from emoticons such as :) and :( that we also detect. Figure 1 "
      "shows that tweets with emojis are far more often positive than the rest, so emojis do carry sentiment, but "
      "they occur in only about one tweet in seventeen."))
add(FIGURE("fig_dataset.png", "(a) Class distribution, (b) tweets with and without emojis/emoticons, (c) sentiment "
           "mix of tweets with and without emojis.", 6.3))
add(H2("2.2 Handling of emojis and emoticons (the three variants)"))
add(P("All emoji handling is implemented in src/emoji_preprocess.py. Emojis are found with Unicode ranges (flags as "
      "pairs of regional-indicator symbols), emoticons with a list of 35 patterns that may not touch a letter or "
      "digit (so “do;” or “8)” inside words are not taken as emoticons). URLs are removed first so that “http:/” is "
      "not read as the emoticon “:/”. For Variant II we use the in-built dictionary cited by the paper (Kaggle "
      "emoji-dictionary-1, 2,387 emojis); its pickle file was read with a restricted unpickler and stored as JSON."))
add(P("The authors’ **EMOJIXT** dictionary is protected by copyright and has not been published. We therefore "
      "built **EMOJIXT-R**, our own dictionary following the same idea: each of about 190 emojis and 35 emoticons is "
      "mapped to words that describe the feeling it expresses. It covers every emoji in the dataset; an emoji "
      "missing from it falls back to its in-built tag. Table 2 shows real tweets after each variant."))
add(TABLE(["Original tweet (label)", "Variant II (in-built dictionary)", "Variant III (EMOJIXT-R)"],
          [["@united OMG THANK U😻😻😻 (positive)", "OMG THANK U smiling cat face with heart eyes ×3",
            "OMG THANK U love adore ×3"],
           ["@USAirways I'll sincerely regret Dividend miles! Good things coming to an end :( (negative)",
            "… coming to an end frowning face", "… coming to an end sad unhappy"],
           ["@united Do you mean \"fortunately\"? I don't want my flight to be affected! 😉 (neutral)",
            "… to be affected! winking face", "… to be affected! playful happy"]],
          [3426, 2900, 2700], "Example tweets after emoji handling (Variant I simply deletes the symbols). The "
          "last example shows a weakness of fixed sentiment words: a wink in a neutral tweet becomes “happy”."))
add(H2("2.3 Text processing pipeline"))
add(P("For the ML classifiers we apply the paper’s basic text processing in this order: HTML entities decoded, URLs "
      "and @mentions removed, hashtag symbol dropped (the word kept), emoji handling of the variant, lower-casing, "
      "n’t → not, removal of digits, punctuation and special symbols, NLTK tokenisation, stop-word removal, WordNet "
      "lemmatisation and Porter stemming. Negation words (not, no, don’t …) are kept in the token list because they "
      "reverse sentiment. For BERT only the first steps (cleaning and emoji handling) are applied: BERT has its own "
      "WordPiece tokenizer and was pre-trained on natural text, so stemming and stop-word removal would only take "
      "information away."))

# ----------------------------------------------------------------------------------------------- 3 models
add(H1("3. Models and Experimental Set-up"))
add(H2("3.1 Feature extraction"))
add(P("**TF-IDF.** The weight of a term t in tweet d is its term frequency multiplied by its inverse document "
      "frequency over the N training tweets (paper Eq. 5):"))
add(EQ("TF-IDF(t, d) = TF(t, d) × log( N / (DF(t) + 1) )"))
add(P("We use scikit-learn’s TfidfVectorizer with unigrams and bigrams, terms that occur in at least two tweets, and "
      "sub-linear TF. **Word2Vec**: a 300-dimensional skip-gram model (as in the paper, dimension 300) is trained on "
      "the training tweets only; a tweet is represented by the mean of its word vectors. Both extractors are fitted "
      "on the training split only, inside the model pipeline."))
add(H2("3.2 Machine-learning classifiers"))
add(TABLE(["Classifier", "scikit-learn implementation", "Main settings"],
          [["SVM", "LinearSVC (one-vs-rest)", "C = 1.0"],
           ["LR", "LogisticRegression (multinomial)", "C = 10, max_iter = 3000"],
           ["RF", "RandomForestClassifier", "300 trees, all features considered by the random-subspace rule"],
           ["MNB", "MultinomialNB", "alpha = 0.1; Word2Vec features min-max scaled to be non-negative"]],
          [1300, 3400, 4326], "ML classifiers. The paper does not give their hyper-parameters.", center_cols=(0,)))
add(H2("3.3 BERT-base fine-tuning"))
add(P("bert-base-uncased (12 encoder layers, 768 hidden units, 110 M parameters) is fine-tuned with a linear "
      "classification layer on the [CLS] token and cross-entropy loss, exactly as in the paper’s pseudo-code. "
      "Training ran on one NVIDIA Tesla T4 GPU on Kaggle (Notebook 02) with mixed precision."))
add(TABLE(["Hyper-parameter", "Paper", "This implementation"],
          [["Input token length", "80", "80 (padding / truncation)"], ["Batch size", "16", "16"],
           ["Epochs", "10", "10; the epoch with the best validation accuracy is kept"],
           ["Learning rate", "3e-5", "3e-5, constant"], ["Optimizer", "Adam", "Adam (no weight decay)"],
           ["Split", "80:10:10", "80:10:10 stratified, seed 42, identical for every run"],
           ["Class balancing", "SMOTE", "random oversampling of minority tweets (SMOTE cannot interpolate raw text)"]],
          [2600, 1800, 4626], "BERT hyper-parameters: paper and this implementation.", center_cols=(1,)))
add(H2("3.4 Data splits, class balancing and ablation experiments"))
add(P("ML runs use a stratified 80:20 split (11,712 training and 2,928 test tweets); the same tweets are in the test "
      "set of every run. The paper does not say whether SMOTE was applied before or after the split. In our **main "
      "runs** SMOTE is part of an imblearn pipeline and is applied to the **training data only**, which is the "
      "correct protocol. Because Variant II changes two things at once (emojis *and* SMOTE), we added ablation runs "
      "that change one factor at a time, and runs that apply SMOTE to the whole data set **before** splitting, to "
      "test whether this order explains the paper’s results (Table 5). In total 72 ML runs (9 configurations × 2 "
      "feature types × 4 classifiers) and 6 BERT runs were made."))
add(TABLE(["Configuration", "Emojis", "Balancing", "Purpose"],
          [["V1 · none", "removed", "none", "paper Variant I"],
           ["V2 · smote_train", "in-built dict.", "SMOTE on training split", "paper Variant II"],
           ["V3 · smote_train", "EMOJIXT-R", "SMOTE on training split", "paper Variant III"],
           ["V2 · none, V3 · none", "dictionary", "none", "effect of emojis alone"],
           ["V1 · smote_train", "removed", "SMOTE on training split", "effect of SMOTE alone"],
           ["V1/V2/V3 · smote_before_split", "all three", "SMOTE on all data, then split", "data-leakage test"],
           ["BERT_V1_aug", "removed", "oversampling, training split", "effect of balancing alone (BERT)"],
           ["BERT_V2_leak, BERT_V3_leak", "dictionary", "oversampling before split", "data-leakage test (BERT)"]],
          [2700, 1500, 2400, 2426], "Experiment configurations (paper variants and ablations)."))

# ----------------------------------------------------------------------------------------------- 4 mlflow
add(H1("4. Experiment Tracking with MLflow"))
add(H2("4.1 Set-up"))
add(P("MLflow 3.18 runs **locally**. A SQLite database (mlflow.db) is used as the backend store because the Model "
      "Registry needs a database, and artifacts are stored in mlartifacts/. The notebooks call "
      "mlflow.set_tracking_uri(\"sqlite:///mlflow.db\"); the web UI is started with "
      "mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001. Two experiments are used: "
      "A2-emoji-sentiment-ML and A2-emoji-sentiment-BERT. BERT was trained on Kaggle; Notebook 03 reads the JSON "
      "results and the saved model downloaded from Kaggle and logs them into the same local MLflow server."))
add(H2("4.2 What is logged"))
add(TABLE(["Item", "ML runs (Notebook 01)", "BERT runs (Notebook 03)"],
          [["Run structure", "1 parent run per configuration, 8 nested child runs (feature × classifier)",
            "1 run per BERT experiment"],
           ["Parameters", "variant, emoji mode, augmentation, feature, classifier, C / n_estimators / alpha, "
            "n_train, n_test", "model name, max_len, batch size, epochs, learning rate, optimizer, fp16, split, "
            "selected epoch"],
           ["Metrics", "accuracy, macro-F1, weighted-F1, precision / recall / F1 per class, fit time",
            "same test metrics + train/val loss and accuracy per epoch (metric history, step = epoch)"],
           ["Artifacts", "confusion matrix (PNG), classification report", "confusion matrix, full Kaggle result JSON"],
           ["Model", "complete text → label pipeline (features + SMOTE + classifier), for the main runs",
            "best BERT model as an MLflow transformers text-classification model"],
           ["Tags", "variant, augmentation, role (main / ablation), feature, classifier",
            "variant, augmentation, role, hardware"]],
          [1500, 3800, 3726], "Information logged to MLflow for every run."))
add(H2("4.3 Model Registry"))
add(P("All candidate models are registered under one name, **airline-sentiment-classifier**. Version 1 is the best "
      "honest ML model (alias best-ml) and version 2 the best BERT model, chosen on **validation** accuracy (alias "
      "best-bert). The alias **champion** points to the version with the highest test accuracy. Notebook 03 then "
      "acts as the testing environment: it loads the model only by its registry URI, "
      "models:/airline-sentiment-classifier@champion, and classifies new tweets. A deployment would load the model "
      "the same way, so promoting a better model only requires moving the alias."))
add(H2("4.4 MLflow screenshots"))
for fn, cap in [("mlflow_runs.png", "MLflow UI: the ML experiment with parent runs per configuration and nested "
                 "runs per classifier, with parameters and metrics as columns."),
                ("mlflow_bert_runs.png", "MLflow UI: the six BERT runs with test accuracy, best validation accuracy, "
                 "macro-F1, number of test tweets also present in the training data, selected epoch and tags; BERT_V2 "
                 "is linked to the registered model."),
                ("mlflow_bert_charts.png", "MLflow UI, chart view: test metrics of the six BERT runs side by side "
                 "(the per-epoch curves are stored as metric histories with step = epoch)."),
                ("mlflow_parallel_coords.png", "MLflow UI, Compare Runs – Parallel Coordinates Plot of the six BERT "
                 "runs (variant, augmentation → test tweets also seen in training, macro-F1, neutral F1, accuracy; "
                 "colour = accuracy). The two red lines are the runs that oversampled before the split: 1,750 test "
                 "tweets seen in training and about 95 % accuracy. The blue lines are the honest runs: 58–62 such "
                 "tweets (real duplicates in the dataset) and 83–84 % accuracy."),
                ("mlflow_registry.png", "MLflow Model Registry: versions of airline-sentiment-classifier with the "
                 "aliases champion, best-bert and best-ml.")]:
    if os.path.exists(os.path.join(FIG, fn)):
        add(FIGURE(fn, cap, 6.3))

# ----------------------------------------------------------------------------------------------- 5 results
add(H1("5. Results"))
add(H2("5.1 ML classifiers – the three variants"))
rows = []
for clf in ["SVM", "LR", "RF", "MNB"]:
    for feat in ["TF-IDF", "Word2Vec"]:
        rows.append([clf, feat] + [pct(acc(clf, feat, v, a)) for v, a in
                                   [("I", "none"), ("II", "smote_train"), ("III", "smote_train")]])
add(TABLE(["Classifier", "Features", "Variant I", "Variant II", "Variant III"], rows,
          [1500, 1600, 1975, 1975, 1976], "Test accuracy of the ML classifiers (80:20 split, SMOTE on training "
          "data only).", center_cols=(0, 1, 2, 3, 4)))
best_ml = ml[ml.role == "main"].sort_values("accuracy").iloc[-1]
add(P(f"TF-IDF is better than Word2Vec for every classifier (mean Word2Vec vectors lose word order and "
      f"negations), and the four classifiers are within about 3 points of each other. The best honest ML model is "
      f"**{best_ml.classifier} with {best_ml.feature}, Variant {best_ml.variant}: {pct(best_ml.accuracy, 2)}** "
      f"accuracy, macro-F1 {best_ml.macro_f1:.3f}. The three variants differ by less than one percentage point."))
add(H2("5.2 BERT-base"))
rows = []
for n in ["BERT_V1", "BERT_V2", "BERT_V3", "BERT_V1_aug"]:
    r = bert[bert.run == n].iloc[0]
    rows.append([n, str(int(r.best_epoch)), pct(r.val_acc), pct(r.accuracy), f"{r.macro_f1:.3f}",
                 f"{r.f1_negative:.2f} / {r.f1_neutral:.2f} / {r.f1_positive:.2f}"])
add(TABLE(["Run", "Best epoch", "Val. acc.", "Test acc.", "Macro-F1", "F1 neg / neu / pos"], rows,
          [1700, 1100, 1350, 1350, 1300, 2226], "BERT-base results on the test split (1,464 tweets).",
          center_cols=(1, 2, 3, 4, 5)))
add(P("BERT_DISCUSSION_1"))
add(FIGURE("fig_bert_curves.png", "BERT-base training and validation accuracy and loss per epoch for Variants I, "
           "II and III (corresponds to Figs. 7–10 of the paper).", 6.3))
add(P("BERT_DISCUSSION_2"))
add(H2("5.3 Ablation: what causes the large improvement?"))
abl = lambda clf, v, a: pct(acc(clf, "TF-IDF", v, a))
rows = [[f"V-{v} · {a.replace('_', ' ')}"] + [abl(c, v, a) for c in ["SVM", "LR", "RF", "MNB"]]
        for v, a in [("I", "none"), ("II", "none"), ("III", "none"), ("I", "smote_train"), ("II", "smote_train"),
                     ("III", "smote_train"), ("I", "smote_before_split"), ("II", "smote_before_split"),
                     ("III", "smote_before_split")]]
add(TABLE(["Configuration", "SVM", "LR", "RF", "MNB"], rows, [2826, 1550, 1550, 1550, 1550],
          "Test accuracy of the TF-IDF classifiers in all nine configurations.", center_cols=(1, 2, 3, 4)))
add(FIGURE("fig_ml_ablation.png", "Accuracy of all 72 ML runs. Left of the dashed line: honest protocols; right: "
           "SMOTE applied before the train/test split.", 6.4))
add(P(f"Table 9 and Figure 8 separate the two factors. **Emojis alone** (V2 · none, V3 · none against V1 · none) "
      f"change accuracy by at most ±0.8 points. **Honest SMOTE** lowers accuracy by 1–2 points (for example LR "
      f"{abl('LR', 'I', 'none')} → {abl('LR', 'I', 'smote_train')}) because the test set keeps the real 63/21/16 % "
      f"class mix, while it raises the recall of the minority classes. Only when **SMOTE is applied before the "
      f"split** does every classifier jump by about 10 points, to {abl('MNB', 'III', 'smote_before_split')} (MNB) – "
      f"{abl('RF', 'III', 'smote_before_split')} (RF) – and this happens in Variant I as well "
      f"(RF {abl('RF', 'I', 'smote_before_split')}), i.e. without any emoji information."))
add(P("On the 176 test tweets that contain an emoji or emoticon the variants also differ only slightly and not "
      "consistently (LR: " + " / ".join(pct(emo_sub[(emo_sub.classifier == 'LR') & (emo_sub.variant == v)]
                                           .acc_emoji_tweets.iloc[0]) for v in ["I", "II", "III"])
      + " for Variants I / II / III)."))

# ----------------------------------------------------------------------------------------------- 6 comparison
add(H1("6. Comparative Analysis with the Paper"))
add(H2("6.1 Side-by-side comparison"))
rows = []
for _, r in cmp.iterrows():
    rows.append([f"{r.model} V-{r.variant}", f"{r.paper_acc:.0f} %", f"{r.ours_acc:.1f} %",
                 f"{r.diff_acc:+.1f}", "–" if pd.isna(r.get("ours_leak_acc")) else f"{r.ours_leak_acc:.1f} %"])
add(TABLE(["Model / variant", "Paper (Table 2)", "Ours (honest)", "Difference (pp)", "Ours, augmentation "
           "before split"], rows, [1900, 1700, 1700, 1700, 2026], "Accuracy reported by the paper and obtained in "
          "this implementation (ML: better of TF-IDF / Word2Vec).", center_cols=(0, 1, 2, 3, 4)))
add(FIGURE("fig_comparison.png", "Paper accuracy (grey), our honest implementation (blue) and our implementation "
           "with augmentation before the split (orange).", 6.4))
add(H2("6.2 Discussion of the differences"))
for t in ["DISC_1", "DISC_2", "DISC_3", "DISC_4", "DISC_5", "DISC_6", "DISC_7"]:
    add(BUL(t))
chk = pd.read_csv(os.path.join(ROOT, "results", "paper_table2_f1_check.csv"))
add(TABLE(["Model / variant", "Class", "Precision", "Recall", "F1 reported", "F1 = 2PR/(P+R)", "Difference"],
          [[f"{r.model} V-{r.variant}", r.cls, f"{r.precision:.2f}", f"{r.recall:.2f}", f"{r.F1_reported:.2f}",
            f"{r.F1_from_P_R:.3f}", f"{r.difference:+.3f}"] for _, r in chk.iterrows()],
          [1800, 1100, 1150, 1000, 1250, 1426, 1300],
          "Cells of the paper's Table 2 whose F1 does not follow from the precision and recall in the same row "
          "(difference larger than 0.015, more than rounding to two decimals can explain).",
          center_cols=(1, 2, 3, 4, 5, 6)))

# ----------------------------------------------------------------------------------------------- 7 conclusion
add(H1("7. Conclusion"))
add(P("CONCLUSION_1"))
add(P("CONCLUSION_2"))

# ----------------------------------------------------------------------------------------------- references
add(H1("References"))
refs = [
    "A. Khan, D. Majumdar and B. Mondal, “Sentiment analysis of emoji fused reviews using machine learning and Bert,” "
    "Scientific Reports, vol. 15, 7538, 2025. doi:10.1038/s41598-025-92286-0.",
    "Twitter US Airline Sentiment (CrowdFlower), Kaggle, 2015. kaggle.com/crowdflower/twitter-airline-sentiment.",
    "Emoji dictionary (divyansh22/emoji-dictionary-1), Kaggle.",
    "N. Chawla, K. Bowyer, L. Hall and W. Kegelmeyer, “SMOTE: synthetic minority over-sampling technique,” JAIR, "
    "vol. 16, pp. 321–357, 2002.",
    "J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, “BERT: Pre-training of deep bidirectional transformers for "
    "language understanding,” in Proc. NAACL-HLT, 2019.",
    "T. Mikolov, K. Chen, G. Corrado and J. Dean, “Efficient estimation of word representations in vector space,” "
    "arXiv:1301.3781, 2013.",
    "S. Kapoor and A. Narayanan, “Leakage and the reproducibility crisis in machine-learning-based science,” "
    "Patterns, vol. 4, no. 9, 100804, 2023.",
    "MLflow documentation: Tracking and Model Registry, mlflow.org/docs/latest.",
]
for i, r in enumerate(refs):
    add('<w:p><w:pPr><w:spacing w:after="100" w:line="300" w:lineRule="auto"/><w:ind w:left="567" w:hanging="567"/>'
        f'<w:jc w:val="both"/></w:pPr>{runs(f"[{i + 1}]", sz=22)}<w:r><w:tab/></w:r>{runs(r, sz=22)}</w:p>')

# ----------------------------------------------------------------------------------------------- appendix
add(H1("Appendix A. Repository and How to Run"))
add(TABLE(["Path", "Contents"],
          [["paper/", "the implemented paper (PDF)"],
           ["notebooks/01_preprocessing_ml_mlflow.ipynb", "data, emoji preprocessing, 72 ML runs, registry (local)"],
           ["notebooks/02_bert_finetune_kaggle.ipynb", "BERT fine-tuning, 6 runs (Kaggle T4 GPU)"],
           ["notebooks/03_bert_mlflow_comparison.ipynb", "BERT → MLflow, registry, champion test, comparison"],
           ["src/emoji_preprocess.py", "emoji/emoticon handling, EMOJIXT-R, NLP pipeline"],
           ["src/features.py", "Word2Vec feature extractor (scikit-learn transformer)"],
           ["results/", "metrics of all runs (CSV / JSON)"],
           ["report/", "this report, figures and MLflow screenshots"]],
          [4200, 4826], "Repository structure.", mono_cols=()))
for c in ["python3 -m venv .venv && .venv/bin/pip install -r requirements.txt",
          "kaggle datasets download crowdflower/twitter-airline-sentiment -p data/airline --unzip",
          "jupyter nbconvert --execute --to notebook --inplace notebooks/01_preprocessing_ml_mlflow.ipynb",
          "kaggle kernels push -p kaggle/bert --accelerator NvidiaTeslaT4",
          "kaggle kernels output quirkyarslan/a2-emoji-bert-finetune -p results/bert",
          "jupyter nbconvert --execute --to notebook --inplace notebooks/03_bert_mlflow_comparison.ipynb",
          "mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001"]:
    add('<w:p><w:pPr><w:spacing w:after="40"/><w:ind w:left="284"/></w:pPr>'
        + runs(c, sz=19, font="Consolas") + "</w:p>")


# ----------------------------------------------------------------------------------------------- assemble
def build(texts):
    body = "".join(B)
    for k, v in texts.items():
        assert k in body, k
        body = body.replace(runs(k), runs(v))
    left = re.findall(r"(DISC_\d|BERT_DISCUSSION_\d|CONCLUSION_\d)", body)
    assert not left, left

    with zipfile.ZipFile(TEMPLATE) as z:
        files = {n: z.read(n) for n in z.namelist()}
    doc = files["word/document.xml"].decode("utf-8")
    old_title = "Traveling Salesperson Problem using a Genetic Algorithm"
    start = doc.rfind("<w:p ", 0, doc.find('w14:paraId="3DB2B743"'))
    end = doc.rfind("<w:sectPr")
    cover = doc[:start].replace("<w:t>Assignment 01</w:t>", "<w:t>Assignment 02</w:t>")
    cover = cover.replace("<w:t>October 17, 2026</w:t>", "<w:t>December 7, 2026</w:t>")
    assert old_title in cover
    cover = cover.replace(old_title, "Emoji-Fused Sentiment Analysis: Paper Implementation with MLflow")
    doc = cover + body + doc[end:]
    files["word/document.xml"] = doc.encode("utf-8")

    # drop Assignment 1 images that are no longer referenced (keep the cover logo)
    rels = files["word/_rels/document.xml.rels"].decode("utf-8")
    for rid, target in re.findall(r'Id="(rId\d+)"[^>]*Target="(media/[^"]+)"', rels):
        if f'r:embed="{rid}"' not in doc:
            rels = re.sub(rf'<Relationship Id="{rid}"[^>]*/>', "", rels)
            files.pop(f"word/{target}", None)
    extra = "".join(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                    f'relationships/image" Target="media/a2_{fn}"/>' for rid, fn in _figs)
    files["word/_rels/document.xml.rels"] = rels.replace("</Relationships>", extra + "</Relationships>").encode()
    for _, fn in _figs:
        files[f"word/media/a2_{fn}"] = open(os.path.join(FIG, fn), "rb").read()
    ct = files["[Content_Types].xml"].decode("utf-8")
    if 'Extension="png"' not in ct:
        ct = ct.replace('<Default Extension="rels"', '<Default Extension="png" ContentType="image/png"/><Default Extension="rels"')
    files["[Content_Types].xml"] = ct.encode()
    core = files["docProps/core.xml"].decode("utf-8")
    core = re.sub(r"<dc:title>.*?</dc:title>", f"<dc:title>Assignment 2: {TITLE}</dc:title>", core)
    files["docProps/core.xml"] = core.encode()

    tmp = OUT + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for n, data in files.items():
            z.writestr(n, data)
    shutil.move(tmp, OUT)
    print("wrote", OUT, f"({len(_figs)} figures, {_tabno[0]} tables)")


if __name__ == "__main__":
    from report_text import TEXTS
    build(TEXTS)
