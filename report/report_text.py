"""Discussion paragraphs of the report (numbers from results/*.csv, see notebooks 01 and 03)."""

TEXTS = {
    "BERT_DISCUSSION_1":
        "With the correct protocol the three variants are practically equal: **83.0 %** (Variant I), **83.2 %** "
        "(Variant II) and **82.9 %** (Variant III), with macro-F1 0.773–0.776. BERT is about 3 points better than the "
        "best ML model (LR, 79.85 %), mainly on the difficult neutral and positive classes. The best honest BERT "
        "model is BERT_V1_aug, oversampling **without** emojis: 84.2 %, macro-F1 0.791. The model kept in the "
        "registry is BERT_V2, chosen on validation accuracy (84.2 % on the validation split) before the test set was "
        "looked at.",
    "BERT_DISCUSSION_2":
        "All three models overfit very fast: training accuracy passes 96 % after two epochs (on the balanced "
        "Variant II/III training data) and reaches 99 %, while validation loss rises from the first epoch on. "
        "Validation accuracy stays between 80 % and 84 % and changes by about ±1 point from epoch to epoch, which is "
        "as large as the differences between the variants. Keeping the epoch with the best validation accuracy "
        "(epoch 5, 3 and 10 for Variants I, II and III) is therefore important; the paper does not say which epoch "
        "it reports.",
    "DISC_1":
        "**Overall.** Our correct implementation does not reproduce the paper’s main claim. Emoji handling and "
        "balancing change accuracy by about one point, and BERT reaches about 83 % in every variant instead of "
        "85 / 91 / 92 %. Numbers as high as the paper’s – or higher (ML 86–90 %, BERT 95 %) – appear only when the "
        "augmentation is applied before the train/test split.",
    "DISC_2":
        "**Emojis cannot explain gains of this size.** Only 5.8 % of the tweets contain an emoji or emoticon: 99 of "
        "the 1,464 BERT test tweets and 176 of the 2,928 ML test tweets. The paper’s BERT gain of 6–7 points "
        "needs 88–102 extra correct test tweets, i.e. nearly every emoji tweet would have to be wrong in Variant I "
        "and right in Variants II/III. The RF gain of 12 points needs about 351 extra correct tweets – twice the "
        "number of emoji tweets. Our ML models already classify about 70 % of the emoji tweets correctly without any "
        "emoji information.",
    "DISC_3":
        "**Augmentation before the split reproduces the paper’s numbers (data leakage).** Balancing the whole data "
        "set before splitting puts copies or interpolations of training tweets into the test set: for BERT, **1,750 "
        "of the 2,754 test tweets (64 %) also appear word for word in the training data**, against about 60 genuine "
        "duplicate tweets with the correct protocol. The model is then tested on tweets it has memorised. The jump "
        "is the same for Variant I, which uses no emoji information (RF 89.7 %), and it is largest for Random Forest, "
        "which can memorise training points – matching the paper’s finding that RF becomes the best ML classifier "
        "only in Variants II and III. The paper does not state the order of balancing and splitting, but its results "
        "match the leaking protocol.",
    "DISC_4":
        "**The per-class scores point to a balanced test set.** In the paper’s Table 2 the neutral and positive "
        "classes reach F1 0.83–0.95 in Variants II/III, close to the negative class. On the real, imbalanced test "
        "set our BERT models get F1 ≈ 0.67 for neutral and ≈ 0.75 for positive, and the ML models less (0.50–0.61 "
        "and 0.63–0.69), the usual result for this dataset. Equal per-class scores are what an oversampled (balanced) test set produces: our leaking runs give "
        "0.94–0.97 for every class.",
    "DISC_5":
        "**Weak Variant I baselines in the paper.** Our Variant I ML models reach 77–80 % against 67–73 % in the paper, "
        "whose MNB has a positive-class recall of only 0.17. A weak baseline makes the improvement look larger. "
        "For BERT, Variant I is close to the paper (83.0 % vs 85 %).",
    "DISC_6":
        "**Other sources of difference.** EMOJIXT is not public (we used EMOJIXT-R); the paper gives no ML "
        "hyper-parameters, TF-IDF / Word2Vec settings or model-selection rule; for BERT we balanced by random "
        "oversampling instead of SMOTE; and every configuration was run with one seed, so differences below about "
        "one point are within noise. None of these can explain a gap of 8–9 points for BERT.",
    "DISC_7":
        "**The paper's Table 2 is not internally consistent.** The paper defines F1 = 2PR/(P+R), yet 6 of the 45 "
        "F1 values in Table 2 do not follow from the precision and recall in the same row (Table 11). For example, "
        "RF Variant I, negative class, has P = 0.61 and R = 0.91, which gives F1 = 0.73, not the reported 0.83. The "
        "text also contradicts the table: it gives MNB \u201c80% and 81% \u2026 in Variant II and Variant III "
        "respectively\u201d, while Table 2 lists 81 % and 80 %. These are probably typing errors, but they mean the "
        "reported results cannot be fully checked.",
    "CONCLUSION_1":
        "We implemented the complete pipeline of Khan et al. – three emoji-handling variants (removal, in-built "
        "dictionary, sentiment dictionary), the paper’s text processing, TF-IDF and Word2Vec features with SVM, LR, "
        "RF and MNB, and BERT-base fine-tuned with the paper’s hyper-parameters – and evaluated it with accuracy, "
        "precision, recall and F1. All 78 runs (72 ML, 6 BERT) were tracked in a local MLflow server with their "
        "parameters, metrics, plots and models; the best ML and BERT models are versions of one registered model, "
        "and the champion alias lets a test environment load the best model without knowing where it was trained.",
    "CONCLUSION_2":
        "The best correctly evaluated model is fine-tuned BERT with about 83–84 % accuracy, 3–4 points above the best "
        "classical model. Replacing emojis with words is a sensible idea, but on this dataset – where only about one "
        "tweet in seventeen has an emoji – its effect is below one point and cannot be measured reliably. The "
        "paper’s 91–92 % could only be reproduced when class balancing was done before the train/test split, which "
        "leaks test tweets into training. The main lesson is methodological: any oversampling (SMOTE or duplication) "
        "must be applied to the training data only, and results should be reported on the original class "
        "distribution.",
}
