# %% [markdown]
# # Notebook 03 – BERT results in MLflow, Model Registry and comparison with the paper
#
# Notebook 02 fine-tuned BERT-base on a Kaggle T4 GPU (an M1 laptop would need many hours for 60 epochs of
# BERT-base). Its outputs were downloaded with
# `kaggle kernels output quirkyarslan/a2-emoji-bert-finetune -p results/bert`. This notebook:
#
# 1. logs every BERT run to the **local MLflow server** – hyper-parameters, the per-epoch training/validation
#    curves (as MLflow metric histories, step = epoch), test metrics and confusion matrices;
# 2. logs the best BERT model (chosen on validation accuracy) as an MLflow `transformers` model and registers it in
#    the **Model Registry**, then gives the overall best version the `champion` alias;
# 3. loads the `champion` model back from the registry, as a testing/deployment environment would, and scores it;
# 4. compares all results with Table 2 of the paper and discusses the differences.

# %%
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
from sklearn.metrics import ConfusionMatrixDisplay
import warnings; warnings.filterwarnings("ignore")

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
BERT_DIR = ROOT / "results" / "bert"
FIG = ROOT / "report" / "figures"
LABELS = ["negative", "neutral", "positive"]
mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
EXP_BERT = "A2-emoji-sentiment-BERT"
if mlflow.get_experiment_by_name(EXP_BERT) is None:
    mlflow.create_experiment(EXP_BERT, tags={"mlflow.experimentKind": "custom_model_development"},
                             artifact_location=(ROOT / "mlartifacts" / "bert").as_uri())
mlflow.set_experiment(EXP_BERT)

runs = {p.stem: json.load(open(p)) for p in sorted((BERT_DIR / "results").glob("BERT_*.json"))}
print(list(runs))

# %% [markdown]
# ## 1. Log the BERT runs to MLflow

# %%
DESC = {"BERT_V1": ("I", "none", "main"), "BERT_V2": ("II", "oversample_train", "main"),
        "BERT_V3": ("III", "oversample_train", "main"), "BERT_V1_aug": ("I", "oversample_train", "ablation"),
        "BERT_V2_leak": ("II", "oversample_before_split", "ablation"),
        "BERT_V3_leak": ("III", "oversample_before_split", "ablation")}
existing = mlflow.search_runs(experiment_names=[EXP_BERT])
done = set(existing["tags.mlflow.runName"]) if len(existing) else set()
run_ids = {}
for name, r in runs.items():
    if name in done:
        run_ids[name] = existing.loc[existing["tags.mlflow.runName"] == name, "run_id"].iloc[0]
        continue
    variant, aug, role = DESC[name]
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"variant": variant, "augmentation": aug, "role": role, "classifier": "BERT-base",
                         "trained_on": "Kaggle 1x Tesla T4"})
        c = r["config"]
        mlflow.log_params({"model_name": c["model_name"], "max_len": c["max_len"], "batch_size": c["batch_size"],
                           "epochs": c["epochs"], "learning_rate": c["lr"], "optimizer": c["optimizer"],
                           "fp16": c["fp16"], "seed": c["seed"], "split": c["split"], "variant": variant,
                           "augmentation": aug, "n_train": r["sizes"]["train"], "n_val": r["sizes"]["val"],
                           "n_test": r["sizes"]["test"], "selected_epoch": r["best_epoch"]})
        for h in r["history"]:
            mlflow.log_metrics({k: h[k] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}, step=h["epoch"])
        mlflow.log_metrics({**r["test"], "test_loss": r["test_loss"], "best_val_acc": r["best_val_acc"],
                            "test_rows_seen_in_train": r["test_rows_seen_in_train"],
                            "train_minutes": r["train_minutes"]})
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        ConfusionMatrixDisplay(np.array(r["confusion_matrix"]), display_labels=LABELS).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(name, fontsize=9); plt.tight_layout(); mlflow.log_figure(fig, f"plots/cm_{name}.png"); plt.close(fig)
        mlflow.log_dict(r, "kaggle_result.json")
        run_ids[name] = run.info.run_id
    print("logged", name)

bert = pd.DataFrame([dict(run=n, variant=DESC[n][0], augmentation=DESC[n][1], role=DESC[n][2],
                          best_epoch=r["best_epoch"], val_acc=r["best_val_acc"],
                          test_rows_seen_in_train=r["test_rows_seen_in_train"], **r["test"])
                     for n, r in runs.items()])
bert.to_csv(ROOT / "results" / "bert_results.csv", index=False)
bert[["run", "best_epoch", "val_acc", "accuracy", "macro_f1", "f1_negative", "f1_neutral", "f1_positive",
      "test_rows_seen_in_train"]].round(4)

# %% [markdown]
# ## 2. Training curves (paper Figs. 7–10)

# %%
fig, ax = plt.subplots(2, 2, figsize=(13, 8))
for name, sty in [("BERT_V1", "-"), ("BERT_V2", "--"), ("BERT_V3", "-.")]:
    h = pd.DataFrame(runs[name]["history"])
    ax[0, 0].plot(h.epoch, h.train_acc, sty, marker="o", ms=3, label=name)
    ax[0, 1].plot(h.epoch, h.val_acc, sty, marker="o", ms=3, label=name)
    ax[1, 0].plot(h.epoch, h.train_loss, sty, marker="o", ms=3, label=name)
    ax[1, 1].plot(h.epoch, h.val_loss, sty, marker="o", ms=3, label=name)
for a, t in zip(ax.flat, ["(a) Training accuracy", "(b) Validation accuracy", "(c) Training loss",
                          "(d) Validation loss"]):
    a.set_title(t); a.set_xlabel("epoch"); a.legend(); a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(FIG / "fig_bert_curves.png", dpi=150); plt.show()

# %% [markdown]
# ## 3. Log the best BERT model and register it (Model Registry)
# The model kept by Notebook 02 is the non-leaking run with the highest **validation** accuracy (the test set was
# not used for the choice). It is logged as an MLflow `transformers` text-classification model.

# %%
import torch, transformers
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline as hf_pipeline

best_dir = BERT_DIR / "best_model"
best_name = (best_dir / "run.txt").read_text().strip()
tok = AutoTokenizer.from_pretrained(best_dir)
mdl = AutoModelForSequenceClassification.from_pretrained(best_dir).float()
mdl.config.id2label = dict(enumerate(LABELS)); mdl.config.label2id = {l: i for i, l in enumerate(LABELS)}
clf = hf_pipeline("text-classification", model=mdl, tokenizer=tok, device=-1)
print(best_name, clf(["thanks for the great flight love you guys funny laugh happy",
                      "my bag is lost again very angry furious"]))

client = mlflow.MlflowClient()
versions = client.search_model_versions("name='airline-sentiment-classifier'")
if not any(v.tags.get("family") == "BERT" for v in versions):
    with mlflow.start_run(run_id=run_ids[best_name]):
        info = mlflow.transformers.log_model(clf, name="model", task="text-classification",
                                             input_example=["the flight was delayed for 3 hours"],
                                             pip_requirements=[f"transformers=={transformers.__version__}",
                                                               f"torch=={torch.__version__}"])
    mv = mlflow.register_model(info.model_uri, "airline-sentiment-classifier",
                               tags={"family": "BERT", "run": best_name})
    r = runs[best_name]
    client.update_model_version("airline-sentiment-classifier", mv.version,
                                description=f"Fine-tuned bert-base-uncased, {best_name}; selected epoch "
                                            f"{r['best_epoch']}; test accuracy {r['test']['accuracy']:.4f}")
    client.set_registered_model_alias("airline-sentiment-classifier", "best-bert", mv.version)

# champion = the registered version with the highest test accuracy
best_v, best_acc = None, -1
for v in client.search_model_versions("name='airline-sentiment-classifier'"):
    acc = client.get_run(v.run_id).data.metrics["accuracy"]
    print(f"version {v.version}: {v.tags.get('family')}  accuracy={acc:.4f}")
    if acc > best_acc:
        best_v, best_acc = v.version, acc
client.set_registered_model_alias("airline-sentiment-classifier", "champion", best_v)
print("champion -> version", best_v)

# %% [markdown]
# ## 4. Use the registered `champion` model as a test environment would
# The model is loaded only by its registry URI (`models:/airline-sentiment-classifier@champion`), not from a
# file path, and scored on the held-out test tweets of the same variant.

# %%
sys.path.insert(0, str(ROOT / "src"))
from emoji_preprocess import clean_for_bert, VARIANT_MODE
champ = mlflow.pyfunc.load_model("models:/airline-sentiment-classifier@champion")
samples = ["@united lost my bag AGAIN 😡😡 worst airline", "@SouthwestAir thank you so much for the upgrade 😍✈️",
           "@JetBlue what time does the boarding start for flight 123?", "@AmericanAir 3 hours on the tarmac :("]
mode = VARIANT_MODE[DESC[best_name][0]]
pred = champ.predict([clean_for_bert(s, mode) for s in samples])
pd.DataFrame({"tweet": samples, "model input": [clean_for_bert(s, mode) for s in samples],
              "prediction": list(pred["label"]), "score": list(pred["score"].round(3))})

# %% [markdown]
# ## 5. Comparison with the paper (Table 2)

# %%
paper = pd.DataFrame([
    # model, variant, acc, P(pos,neg,neu), R(pos,neg,neu), F1(pos,neg,neu)
    ("SVM", "I", 72, .78, .77, .66, .52, .95, .38, .62, .85, .48), ("SVM", "II", 74, .78, .74, .70, .81, .78, .63, .79, .76, .67),
    ("SVM", "III", 74, .77, .73, .73, .83, .78, .63, .80, .76, .67), ("LR", "I", 73, .76, .76, .64, .49, .94, .36, .60, .84, .46),
    ("LR", "II", 75, .77, .73, .68, .79, .75, .65, .78, .74, .67), ("LR", "III", 75, .75, .74, .68, .79, .76, .64, .77, .75, .67),
    ("RF", "I", 73, .69, .61, .53, .76, .91, .39, .60, .83, .47), ("RF", "II", 85, .88, .85, .82, .89, .81, .85, .88, .83, .83),
    ("RF", "III", 85, .90, .86, .81, .90, .80, .85, .90, .83, .83), ("MNB", "I", 67, .84, .66, .73, .17, .99, .14, .28, .79, .24),
    ("MNB", "II", 81, .86, .74, .84, .87, .87, .69, .87, .80, .76), ("MNB", "III", 80, .85, .72, .83, .86, .85, .68, .86, .85, .78),
    ("BERT", "I", 85, .74, .89, .76, .78, .93, .63, .76, .91, .69), ("BERT", "II", 91, .93, .89, .91, .94, .91, .87, .93, .90, .89),
    ("BERT", "III", 92, .95, .91, .94, .94, .94, .88, .95, .92, .89)],
    columns=["model", "variant", "paper_acc", "P_pos", "P_neg", "P_neu", "R_pos", "R_neg", "R_neu",
             "F1_pos", "F1_neg", "F1_neu"])
paper["paper_macro_f1"] = paper[["F1_pos", "F1_neg", "F1_neu"]].mean(axis=1)

ml = pd.read_csv(ROOT / "results" / "ml_results.csv")
ours = []
for (clf_, v), g in ml[ml.role == "main"].groupby(["classifier", "variant"]):
    b = g.sort_values("accuracy").iloc[-1]
    ours.append(dict(model=clf_, variant=v, feature=b.feature, ours_acc=b.accuracy * 100, ours_macro_f1=b.macro_f1))
    leak = ml[(ml.classifier == clf_) & (ml.variant == v) & (ml.augmentation == "smote_before_split")]
    if len(leak):
        ours[-1]["ours_leak_acc"] = leak.accuracy.max() * 100
for _, b in bert[bert.role == "main"].iterrows():
    leak = bert[(bert.variant == b.variant) & (bert.augmentation == "oversample_before_split")]
    ours.append(dict(model="BERT", variant=b.variant, feature="BERT", ours_acc=b.accuracy * 100,
                     ours_macro_f1=b.macro_f1, ours_leak_acc=leak.accuracy.max() * 100 if len(leak) else np.nan))
cmp = paper[["model", "variant", "paper_acc", "paper_macro_f1"]].merge(pd.DataFrame(ours), on=["model", "variant"])
cmp["diff_acc"] = cmp.ours_acc - cmp.paper_acc
cmp.to_csv(ROOT / "results" / "comparison_with_paper.csv", index=False)
cmp.round(2)

# %%
fig, ax = plt.subplots(figsize=(13, 4.5))
lab = cmp.model + " V-" + cmp.variant
x = np.arange(len(cmp)); w = 0.27
ax.bar(x - w, cmp.paper_acc, w, label="paper (Table 2)", color="#A5A5A5")
ax.bar(x, cmp.ours_acc, w, label="ours: augmentation on train split only", color="#4472C4")
ax.bar(x + w, cmp.ours_leak_acc, w, label="ours: augmentation before split (leakage)", color="#ED7D31")
ax.set_xticks(x); ax.set_xticklabels(lab, rotation=45, ha="right"); ax.set_ylim(50, 100)
ax.set_ylabel("test accuracy (%)"); ax.legend(loc="upper left"); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(FIG / "fig_comparison.png", dpi=150); plt.show()

# %% [markdown]
# ### 5.1 Internal consistency of the paper's Table 2
# The paper defines F1 = 2·P·R / (P + R) (its Eq. on p. 10), so every F1 in Table 2 should follow from the precision and
# recall next to it. We recompute it and list the cells that differ by more than 0.015, more than two-decimal
# rounding can explain.

# %%
chk = []
for _, r in paper.iterrows():
    for c, cname in [("pos", "positive"), ("neg", "negative"), ("neu", "neutral")]:
        P, R, F = r[f"P_{c}"], r[f"R_{c}"], r[f"F1_{c}"]
        f = 2 * P * R / (P + R)
        if abs(f - F) > 0.015:
            chk.append(dict(model=r.model, variant=r.variant, cls=cname, precision=P, recall=R,
                            F1_reported=F, F1_from_P_R=round(f, 3), difference=round(F - f, 3)))
chk = pd.DataFrame(chk)
chk.to_csv(ROOT / "results" / "paper_table2_f1_check.csv", index=False)
print(f"{len(chk)} of {len(paper) * 3} F1 values in Table 2 do not match their own precision and recall")
chk

# %% [markdown]
# ## 6. Discussion of differences
#
# **Summary.** Our honest implementation does **not** reproduce the paper's main claim. With a correct
# protocol, emojis and balancing change accuracy by about one percentage point, and BERT reaches about 83 % in all
# three variants (paper: 85 / 91 / 92 %). Only when the augmentation is applied **before** the train/test split do
# we get numbers as high as the paper's, or higher (ML 86–90 %, BERT 95 %).
#
# | | Paper | Ours (correct protocol) | Ours (augmentation before split) |
# |---|---|---|---|
# | Best ML, Variant II/III | RF 85 % | 77.9–78.7 % | RF 89.7–89.9 % |
# | BERT Variant I | 85 % | 83.0 % | – |
# | BERT Variant II | 91 % | 83.2 % | 95.1 % |
# | BERT Variant III | 92 % | 82.9 % | 95.5 % |
#
# **Differences and their likely causes**
#
# 1. **Emojis cannot explain gains of this size.** Only 5.8 % of the tweets contain an emoji or emoticon. The BERT
#    test split has 99 such tweets out of 1,464. The paper's BERT gain of 6–7 points from Variant I to II/III
#    would require 88–102 extra correct test tweets, so nearly every emoji tweet would have to be wrong in Variant I and
#    correct in Variant II/III. Our ML models already classify about 70 % of the emoji tweets correctly without any
#    emoji information. The RF gain of 12 points would require about 351 extra correct tweets out of
#    2,928, while only 176 test tweets contain an emoji. So most of the paper's improvement must come from something
#    other than the emoji dictionaries. In our runs the three variants differ by at most 0.3 points for BERT and
#    0.8 points for the ML models.
# 2. **Augmentation before the split explains the gains (data leakage).** When SMOTE or oversampling is applied to
#    the whole data set before splitting, copies or interpolations of training tweets end up in the test set. For
#    BERT, **1,750 of the 2,754 test tweets (64 %) also appear word for word in the training data**, against about 60
#    (real duplicate tweets in the dataset) with the correct protocol. The model is then partly tested on tweets it
#    has memorised, and accuracy jumps to 95 %. The same jump appears for Variant I, without any emoji information
#    (ML: RF 89.7 %). The paper does not say in which order it balanced and split the data, but its pattern of
#    results matches the leaking protocol, not the correct one.
# 3. **The paper's per-class numbers point to a balanced test set.** In Table 2 the neutral and positive classes
#    get F1 = 0.83–0.95 in Variants II/III, close to the negative class. On the real, imbalanced test set our BERT
#    models get F1 ≈ 0.67 (neutral) and ≈ 0.75 (positive), the ML models less (0.50–0.61 and 0.63–0.69). This is the typical result for this dataset, because
#    neutral tweets are hard to tell from mild complaints. Equal scores for all classes are what a test set that was
#    balanced by oversampling produces (our leaking runs: 0.94–0.97 for every class).
# 4. **The paper's Variant I baselines are weak.** Our Variant I ML models reach 77–80 %, against 67–73 % in the
#    paper. The paper's MNB has a positive-class recall of 0.17, so it hardly ever predicts *positive*. A weak
#    baseline makes the improvement of Variants II/III look larger than it is. For BERT, Variant I is close to the
#    paper (83.0 % vs 85 %).
# 5. **Correct balancing helps minority-class recall a little, not accuracy.** SMOTE on the training split lowers ML
#    accuracy by 1–2 points and raises minority recall. For BERT, oversampling without emojis (BERT_V1_aug) gives the
#    best honest result, **84.2 % / macro-F1 0.791**, which is higher than any emoji variant.
# 6. **Other, smaller sources of difference.** EMOJIXT is not public, so we used our own re-creation EMOJIXT-R. The
#    paper gives no ML hyper-parameters, TF-IDF or Word2Vec settings, or BERT model selection rule. We used SMOTE
#    for ML but random oversampling for BERT, because text cannot be interpolated. Each configuration was run with
#    one seed: BERT validation accuracy moves by about ±1 point between epochs (see the curves), so differences
#    below 1 point are within noise.
# 7. **BERT overfits after 1–3 epochs.** Training accuracy reaches 99 % while validation loss rises from the first
#    epoch. We therefore kept the epoch with the best validation accuracy (epoch 3–5 for most runs), not
#    the 10th; the paper does not say which epoch it reports.
# 8. **Table 2 is not internally consistent (Section 5.1).** Six of its 45 F1 values do not follow from the
#    precision and recall in the same row. Examples: RF Variant I, negative, has P = 0.61 and R = 0.91, which gives
#    F1 = 0.73, but the paper reports 0.83; MNB Variant III, negative, gives 0.78, reported 0.85. The text also
#    contradicts the table: it says MNB obtained "80% and 81% … in Variant II and Variant III respectively", while
#    Table 2 lists 81 % for Variant II and 80 % for Variant III. These are probably typing errors, but they mean the
#    reported numbers cannot be fully checked.
#
# **Conclusion of the comparison.** The emoji-handling idea is reasonable, and on emoji tweets the dictionaries
# give the model readable words. But on this dataset its effect is too small to measure. The paper's reported
# 91–92 % (and its "9 % better than the state of the art") can be reproduced only with a protocol that leaks test
# data into training. With a correct protocol, fine-tuned BERT reaches about 83–84 %, in line with earlier BERT
# results on this dataset (Patel et al., 83 %).
