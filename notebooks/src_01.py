# %% [markdown]
# # Notebook 01 – Data, emoji preprocessing and ML classifiers (tracked with MLflow)
#
# **Paper:** A. Khan, D. Majumdar and B. Mondal, *"Sentiment analysis of emoji fused reviews using machine learning
# and Bert"*, Scientific Reports 15:7538 (2025), doi:10.1038/s41598-025-92286-0.
#
# **Course:** MAI608 – Advanced Programming for Artificial Intelligence, Assignment 2 · Arslan Aziz (FA26-RAI-009)
#
# The paper classifies airline tweets as *negative*, *neutral* or *positive* and asks whether keeping emojis and
# emoticons (instead of deleting them as noise) improves the result. It compares three variants:
#
# | Variant | Emojis / emoticons | Class balancing |
# |---|---|---|
# | I | removed | none |
# | II | replaced by tag words from an **in-built emoji dictionary** | SMOTE |
# | III | replaced by sentiment words from a **customised dictionary (EMOJIXT)** | SMOTE |
#
# Each variant is evaluated with ML classifiers (SVM, LR, RF, MNB on TF-IDF and Word2Vec features, 80:20 split)
# and with a fine-tuned BERT-base model (80:10:10 split). This notebook covers the data, the preprocessing of the
# three variants and all ML experiments. BERT is fine-tuned on a Kaggle GPU (Notebook 02) and its results are
# logged to MLflow and compared with the paper in Notebook 03.
#
# Every experiment is logged to a **local MLflow server** (`mlflow.db` + `mlartifacts/` in the repository root):
# parameters, metrics, a confusion matrix, the classification report and, for the main runs, the trained model.

# %%
import os, sys, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from emoji_preprocess import (clean_for_ml, clean_for_bert, has_emoji, has_emoticon, VARIANT_MODE)
from features import Word2VecVectorizer

import mlflow
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score,
                             confusion_matrix, classification_report, ConfusionMatrixDisplay)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")
SEED = 42
LABELS = ["negative", "neutral", "positive"]
FIG = ROOT / "report" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results"; RES.mkdir(exist_ok=True)
print("project root:", ROOT)

# %% [markdown]
# ## 1. MLflow set-up (local)
# A SQLite backend is used because the **Model Registry** needs a database backend. Start the UI from the
# repository root with:
# ```
# mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
# ```

# %%
mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
EXP_ML = "A2-emoji-sentiment-ML"
if mlflow.get_experiment_by_name(EXP_ML) is None:
    mlflow.create_experiment(EXP_ML, tags={"mlflow.experimentKind": "custom_model_development"},
                             artifact_location=(ROOT / "mlartifacts" / "ml").as_uri())
mlflow.set_experiment(EXP_ML)
print(mlflow.get_tracking_uri())

# %% [markdown]
# ## 2. Dataset: Twitter US Airline Sentiment (Kaggle, CrowdFlower)
# Downloaded with `kaggle datasets download crowdflower/twitter-airline-sentiment` (see README).
# 14,640 tweets about six US airlines (February 2015), each labelled negative, neutral or positive.

# %%
df = pd.read_csv(ROOT / "data" / "airline" / "Tweets.csv")
df = df[["tweet_id", "airline_sentiment", "airline", "text"]].rename(columns={"airline_sentiment": "label"})
df["has_emoji"] = df["text"].apply(has_emoji)
df["has_emoticon"] = df["text"].apply(has_emoticon)
df["has_emo_any"] = df["has_emoji"] | df["has_emoticon"]
print(df.shape)
print(df["label"].value_counts())
print(f"tweets with emojis: {df.has_emoji.sum()}, with emoticons: {df.has_emoticon.sum()}, "
      f"with either: {df.has_emo_any.sum()} ({df.has_emo_any.mean():.1%})")

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
order = LABELS
counts = df["label"].value_counts().reindex(order)
ax[0].bar(order, counts.values, color=["#d9534f", "#9e9e9e", "#5cb85c"])
for i, v in enumerate(counts.values):
    ax[0].text(i, v + 100, f"{v}\n({v / len(df):.1%})", ha="center")
ax[0].set_title("(a) Class distribution"); ax[0].set_ylim(0, counts.max() * 1.2)
e = df["has_emo_any"].value_counts().reindex([False, True])
ax[1].bar(["without emoji/emoticon", "with emoji/emoticon"], e.values, color=["#90a4ae", "#ffb300"])
for i, v in enumerate(e.values):
    ax[1].text(i, v + 100, str(v), ha="center")
ax[1].set_title("(b) Tweets with / without emojis"); ax[1].set_ylim(0, e.max() * 1.15)
ct = pd.crosstab(df["has_emo_any"], df["label"], normalize="index").reindex(columns=order)
ct.index = ["without", "with"]
ct.plot(kind="bar", stacked=True, ax=ax[2], color=["#d9534f", "#9e9e9e", "#5cb85c"], rot=0)
ax[2].set_title("(c) Sentiment mix with / without emojis"); ax[2].set_ylabel("share")
plt.tight_layout(); plt.savefig(FIG / "fig_dataset.png", dpi=150); plt.show()
print(pd.crosstab(df["has_emo_any"], df["label"]))

# %% [markdown]
# **Observation.** The data are strongly imbalanced (62.7 % negative), which is why the paper balances the
# classes with SMOTE in Variants II and III. Only about 6 % of the tweets contain an emoji or emoticon (paper: 794
# tweets; we count 842 because we also detect emoticons such as `:)` and `:(`). Tweets *with* emojis are much more
# often positive than the rest, so emojis do carry sentiment, but they can only change the prediction for this
# small part of the data, which limits how much any emoji strategy can improve overall accuracy.

# %% [markdown]
# ## 3. Preprocessing of the three variants
# Implemented in `src/emoji_preprocess.py`:
# 1. HTML entities are decoded, URLs and `@mentions` removed, `#` dropped (the hashtag word is kept).
# 2. **Emoji/emoticon handling** – Variant I removes them; Variant II replaces each emoji by its tag words from
#    the in-built dictionary cited by the paper (Kaggle *emoji-dictionary-1*, 2,387 emojis), e.g. 😂 →
#    *face with tears of joy*; Variant III replaces it with **sentiment words** from our customised dictionary
#    **EMOJIXT-R**, e.g. 😂 → *funny laugh happy*, 😡 → *very angry furious*. The authors' EMOJIXT dictionary is
#    copyrighted and not published, so EMOJIXT-R is our re-creation (≈190 emojis and 35 emoticons, covering
#    every emoji in the dataset).
# 3. For the ML classifiers (paper's basic text processing): lower-casing, removal of digits, punctuation and
#    special symbols, NLTK tokenisation, stop-word removal (negations such as *not* are kept), WordNet
#    lemmatisation and Porter stemming.
# 4. For BERT only step 1 and 2 are applied: BERT has its own WordPiece tokenizer and was pre-trained on
#    natural text, so stemming and stop-word removal would only remove information.

# %%
t0 = time.time()
for v, mode in VARIANT_MODE.items():
    df[f"ml_{v}"] = df["text"].apply(lambda t: clean_for_ml(t, mode))
    df[f"bert_{v}"] = df["text"].apply(lambda t: clean_for_bert(t, mode))
print(f"preprocessing done in {time.time() - t0:.1f}s")

examples = df[df.has_emo_any].sample(6, random_state=7)
pd.set_option("display.max_colwidth", 120)
for _, r in examples.iterrows():
    print(f"[{r.label}] ORIGINAL : {r.text}")
    for v in VARIANT_MODE:
        print(f"   V{v:<3} BERT : {r[f'bert_{v}']}")
    print(f"   VIII ML   : {r['ml_III']}\n")

# %%
proc = ROOT / "data" / "processed"; proc.mkdir(parents=True, exist_ok=True)
cols = ["tweet_id", "label", "has_emo_any"] + [f"ml_{v}" for v in VARIANT_MODE] + [f"bert_{v}" for v in VARIANT_MODE]
df[cols].to_csv(proc / "tweets_variants.csv", index=False)
print("saved", proc / "tweets_variants.csv", "(uploaded to Kaggle as the input of Notebook 02)")

# %% [markdown]
# ## 4. Experiment design
# * **Split:** stratified 80:20 train/test, seed 42, the *same* tweets in every run.
# * **Features:** TF-IDF (unigrams + bigrams, `min_df=2`, sub-linear TF) and Word2Vec (300-d skip-gram trained on
#   the training tweets, tweet = mean of word vectors).
# * **Classifiers:** SVM (linear), multinomial Logistic Regression, Random Forest (300 trees) and Multinomial
#   Naive Bayes (Word2Vec features are min-max scaled for MNB, which needs non-negative inputs).
# * **Balancing (augmentation):** SMOTE. In the main runs it is applied **to the training split only**, inside an
#   `imblearn` pipeline, so no synthetic sample is derived from a test tweet.
#
# Besides the three variants of the paper, ablation runs separate the two changes that the paper makes at the same
# time between Variant I and II (emoji handling *and* SMOTE), and test the order of SMOTE and splitting:
#
# | Config | Emojis | Augmentation | Purpose |
# |---|---|---|---|
# | V1 · none | removed | none | paper Variant I |
# | V2 · smote_train | in-built dict | SMOTE on train | paper Variant II |
# | V3 · smote_train | EMOJIXT-R | SMOTE on train | paper Variant III |
# | V2 · none, V3 · none | dict | none | effect of emojis alone |
# | V1 · smote_train | removed | SMOTE on train | effect of SMOTE alone |
# | V1/V2/V3 · smote_before_split | – | SMOTE on the **whole** data, then split | checks whether oversampling before the split (data leakage) explains the paper's large jump |

# %%
def make_clf(name):
    return {"SVM": LinearSVC(C=1.0, random_state=SEED),
            "LR": LogisticRegression(max_iter=3000, C=10, random_state=SEED),
            "RF": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
            "MNB": MultinomialNB(alpha=0.1)}[name]


def make_features(name):
    if name == "TF-IDF":
        return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    return Word2VecVectorizer(vector_size=300, sg=1, epochs=20, seed=SEED)


def build_pipeline(feat, clf, smote):
    steps = [("features", make_features(feat))]
    if feat == "Word2Vec" and clf == "MNB":
        steps.append(("scale", MinMaxScaler()))
    if smote:
        steps.append(("smote", SMOTE(random_state=SEED)))
    steps.append(("clf", make_clf(clf)))
    return ImbPipeline(steps)


def compute_metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=LABELS, zero_division=0)
    m = {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
         "weighted_f1": f1_score(y, p, average="weighted")}
    for i, l in enumerate(LABELS):
        m[f"precision_{l}"], m[f"recall_{l}"], m[f"f1_{l}"] = pr[i], rc[i], f1[i]
    return m


def log_confusion(y, p, title, path):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ConfusionMatrixDisplay(confusion_matrix(y, p, labels=LABELS), display_labels=LABELS).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title, fontsize=9); plt.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
    mlflow.log_artifact(str(path), "plots")


train_idx, test_idx = train_test_split(df.index, test_size=0.2, stratify=df["label"], random_state=SEED)
print("train", len(train_idx), "test", len(test_idx))

# %%
CONFIGS = [  # (variant, augmentation, role)
    ("I", "none", "main"), ("II", "smote_train", "main"), ("III", "smote_train", "main"),
    ("II", "none", "ablation"), ("III", "none", "ablation"), ("I", "smote_train", "ablation"),
    ("I", "smote_before_split", "ablation"), ("II", "smote_before_split", "ablation"),
    ("III", "smote_before_split", "ablation"),
]
FEATURES = ["TF-IDF", "Word2Vec"]
CLASSIFIERS = ["SVM", "LR", "RF", "MNB"]
tmp = ROOT / "results" / "tmp"; tmp.mkdir(parents=True, exist_ok=True)
rows = []

for variant, aug, role in CONFIGS:
    col = f"ml_{variant}"
    with mlflow.start_run(run_name=f"V{variant} | {aug}") as parent:
        mlflow.set_tags({"variant": variant, "augmentation": aug, "role": role, "level": "config"})
        mlflow.log_params({"variant": variant, "emoji_mode": VARIANT_MODE[variant], "augmentation": aug,
                           "split": "80:20 stratified", "seed": SEED})
        for feat in FEATURES:
            for clf in CLASSIFIERS:
                t0 = time.time()
                with mlflow.start_run(run_name=f"{clf} · {feat} · V{variant} · {aug}", nested=True):
                    if aug == "smote_before_split":
                        # leakage protocol: features + SMOTE on ALL tweets, then 80:20 split of the resampled data
                        pipe = build_pipeline(feat, clf, smote=False)
                        prep = ImbPipeline(pipe.steps[:-1])
                        X_all = prep.fit_transform(df[col], df["label"])
                        X_res, y_res = SMOTE(random_state=SEED).fit_resample(X_all, df["label"])
                        Xtr, Xte, ytr, yte = train_test_split(X_res, y_res, test_size=0.2, stratify=y_res,
                                                              random_state=SEED)
                        model = make_clf(clf).fit(Xtr, ytr)
                        pred, n_train, n_test = model.predict(Xte), len(ytr), len(yte)
                    else:
                        pipe = build_pipeline(feat, clf, smote=(aug == "smote_train"))
                        Xtr, ytr = df.loc[train_idx, col], df.loc[train_idx, "label"]
                        Xte, yte = df.loc[test_idx, col], df.loc[test_idx, "label"]
                        pipe.fit(Xtr, ytr)
                        pred, n_train, n_test = pipe.predict(Xte), len(ytr), len(yte)
                    m = compute_metrics(yte, pred)
                    secs = time.time() - t0
                    mlflow.set_tags({"variant": variant, "augmentation": aug, "role": role,
                                     "feature": feat, "classifier": clf, "level": "model"})
                    clf_params = {f"clf_{k}": v for k, v in make_clf(clf).get_params().items()
                                  if k in ("C", "n_estimators", "alpha", "max_iter", "kernel")}
                    mlflow.log_params({"variant": variant, "emoji_mode": VARIANT_MODE[variant],
                                       "augmentation": aug, "feature": feat, "classifier": clf,
                                       "n_train": n_train, "n_test": n_test, **clf_params})
                    mlflow.log_metrics({**m, "fit_seconds": secs})
                    tag = f"{clf}_{feat}_V{variant}_{aug}".replace("-", "")
                    log_confusion(yte, pred, f"{clf} {feat} V{variant} {aug}", tmp / f"cm_{tag}.png")
                    mlflow.log_text(classification_report(yte, pred, digits=4), "classification_report.txt")
                    if role == "main":   # trained model (full text -> label pipeline) for the main runs
                        sample = Xte.iloc[:5]
                        mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle",
                                                 code_paths=[str(ROOT / "src" / "features.py")],
                                                 input_example=sample.tolist(),
                                                 signature=infer_signature(sample.tolist(), pipe.predict(sample)))
                    run_id = mlflow.active_run().info.run_id
                rows.append(dict(variant=variant, augmentation=aug, role=role, feature=feat, classifier=clf,
                                 run_id=run_id, seconds=round(secs, 1), **m))
                print(f"V{variant:<3} {aug:<18} {feat:<8} {clf:<4} acc={m['accuracy']:.4f} "
                      f"macroF1={m['macro_f1']:.4f} ({secs:.0f}s)")

ml = pd.DataFrame(rows)
ml.to_csv(RES / "ml_results.csv", index=False)

# %% [markdown]
# ## 5. Results
# ### 5.1 The three variants of the paper (main runs)

# %%
main = ml[ml.role == "main"]
pv = main.pivot_table(index=["classifier", "feature"], columns="variant", values="accuracy").reindex(
    columns=["I", "II", "III"])
(pv * 100).round(2)

# %%
paper_t2 = pd.DataFrame({
    "classifier": ["SVM", "SVM", "SVM", "LR", "LR", "LR", "RF", "RF", "RF", "MNB", "MNB", "MNB"],
    "variant": ["I", "II", "III"] * 4,
    "paper_accuracy": [72, 74, 74, 73, 75, 75, 73, 85, 85, 67, 81, 80]})
best_feat = main.loc[main.groupby(["classifier", "variant"])["accuracy"].idxmax()]
cmp = best_feat.merge(paper_t2, on=["classifier", "variant"])
cmp["ours_accuracy"] = (cmp["accuracy"] * 100).round(1)
cmp["difference"] = (cmp["ours_accuracy"] - cmp["paper_accuracy"]).round(1)
cmp[["classifier", "variant", "feature", "ours_accuracy", "paper_accuracy", "difference", "macro_f1"]]

# %% [markdown]
# ### 5.2 Ablations: what really changes the accuracy?

# %%
abl = ml[ml.feature == "TF-IDF"].pivot_table(index=["variant", "augmentation"], columns="classifier",
                                             values="accuracy")[CLASSIFIERS]
(abl * 100).round(2)

# %%
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
for a, feat in zip(ax, FEATURES):
    d = ml[ml.feature == feat].copy()
    d["config"] = "V-" + d["variant"] + "\n" + d["augmentation"].map({"none": "none", "smote_train": "SMOTE\ntrain", "smote_before_split": "SMOTE\nbefore split"})
    order_c = [f"V-{v}\n{a}" for a in ["none", "SMOTE\ntrain", "SMOTE\nbefore split"] for v in ["I", "II", "III"]]
    sns.barplot(data=d, x="config", y="accuracy", hue="classifier", order=order_c, ax=a,
                palette=["#4472C4", "#ED7D31", "#70AD47", "#A5A5A5"])
    a.set_title(f"{feat} features"); a.set_xlabel(""); a.set_ylim(0.5, 1.0)
    a.tick_params(axis="x", labelsize=7.5); a.axvline(5.5, ls="--", c="k", lw=0.8)
    a.text(7, 0.97, "leakage protocol", ha="center", fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "fig_ml_ablation.png", dpi=150); plt.show()

# %% [markdown]
# ### 5.3 Effect of emojis on the tweets that contain them
# Overall accuracy hides the effect of the emoji strategy because 94 % of the test tweets are identical in all
# variants. Below, the RF and LR (TF-IDF) runs of the main configurations are re-scored on the test tweets that
# contain an emoji or emoticon.

# %%
sub_rows = []
emo_test = df.loc[test_idx][df.loc[test_idx, "has_emo_any"]]
print("test tweets with emoji/emoticon:", len(emo_test))
for _, r in main[main.feature == "TF-IDF"].iterrows():
    model = mlflow.sklearn.load_model(f"runs:/{r.run_id}/model")
    p = model.predict(emo_test[f"ml_{r.variant}"])
    sub_rows.append(dict(classifier=r.classifier, variant=r.variant, acc_emoji_tweets=accuracy_score(emo_test.label, p),
                         macro_f1_emoji_tweets=f1_score(emo_test.label, p, average="macro")))
emo_sub = pd.DataFrame(sub_rows)
emo_sub.to_csv(RES / "ml_emoji_subset.csv", index=False)
(emo_sub.pivot(index="classifier", columns="variant", values="acc_emoji_tweets") * 100).round(1)

# %% [markdown]
# ## 6. Register the best ML model in the MLflow Model Registry
# The best main-protocol ML run (highest test accuracy) is registered as a version of the model
# `airline-sentiment-classifier`. Notebook 03 registers the best BERT model under the same name and moves the
# `champion` alias to whichever version is better.

# %%
best = main.sort_values("accuracy", ascending=False).iloc[0]
print("best ML run:", best[["classifier", "feature", "variant", "augmentation", "accuracy", "macro_f1"]].to_dict())
mv = mlflow.register_model(f"runs:/{best.run_id}/model", "airline-sentiment-classifier",
                           tags={"family": "ML", "classifier": best.classifier, "feature": best.feature,
                                 "variant": best.variant})
client = mlflow.MlflowClient()
client.update_model_version("airline-sentiment-classifier", mv.version,
                            description=f"Best ML model: {best.classifier} on {best.feature}, Variant {best.variant} "
                                        f"({best.augmentation}); test accuracy {best.accuracy:.4f}")
client.set_registered_model_alias("airline-sentiment-classifier", "best-ml", mv.version)
print("registered version", mv.version)

# %% [markdown]
# ## 7. Observations (ML part)
# *Numbers refer to the tables above.*
#
# 1. **Variant I is much stronger than in the paper.** With emojis removed and no balancing, our TF-IDF classifiers
#    reach 77.3 % (MNB) to 79.9 % (LR), against 67–73 % in the paper's Table 2. The paper's Variant I results look
#    under-tuned; for example, its MNB recall of 0.17 for the *positive* class means that model almost never predicted
#    *positive*.
# 2. **The emoji strategy changes accuracy by less than one percentage point.** Across classifiers, Variants I, II
#    and III stay within ±0.8 pp of each other. Only 6 % of the tweets contain an emoji or emoticon, so at most
#    about 170 of the 2,928 test tweets can be affected. Even on that subset (Section 5.3) the differences are small
#    and not consistent: LR scores 72.7 % / 68.8 % / 71.6 % on emoji tweets for V-I / V-II / V-III. The small
#    positive effect shows up only together with SMOTE: in the `smote_train` setting, V-II beats V-I by +0.2 to
#    +0.7 pp for every classifier.
# 3. **Correct SMOTE (training data only) does not raise accuracy.** It lowers accuracy by 1–2 pp, because the test
#    set keeps the real 63/21/16 % class mix. In exchange, recall of the minority classes rises (LR positive recall
#    0.615 → 0.638, neutral 0.576 → 0.592), and macro-F1 stays about the same (RF 0.709 → 0.720, LR 0.726 → 0.710).
# 4. **The paper's large jump is reproduced only when SMOTE is applied before the train/test split.** With
#    `smote_before_split`, every TF-IDF classifier jumps to 85.6–89.9 %, and RF on Word2Vec to 89.6 %. That is
#    +10 pp, the same size as the paper's RF 73 → 85 % and MNB 67 → 81 %. The jump appears equally in
#    **Variant I** (emojis removed: RF 89.65 %), so it comes from the balancing protocol, not from the emojis. SMOTE
#    builds synthetic tweets by interpolating between neighbouring tweets. If this is done before splitting, the
#    test set contains synthetic points that lie between training points (data leakage), and a balanced test set
#    also inflates the minority-class scores.
# 5. **RF gains the most from leakage.** On Word2Vec features the leak lifts RF from 77 % to 89.6 % but LR and SVM
#    only from 77 % to 77 %. A forest can almost memorise the training points that the synthetic test points were
#    built from, while linear models cannot. This matches the paper's finding that RF is "the best ML classifier"
#    only in Variants II and III.
# 6. The best honest ML model is **LR + TF-IDF, Variant I (79.85 %)**. It is registered in the MLflow Model Registry
#    as version 1 of `airline-sentiment-classifier`, alias `best-ml`.
