#!/bin/bash
# Rebuild the .ipynb notebooks from their "# %%" sources.
cd "$(dirname "$0")/.."
python3 tools/make_nb.py notebooks/src_01.py notebooks/01_preprocessing_ml_mlflow.ipynb
python3 tools/make_nb.py kaggle/bert/src.py kaggle/bert/02_bert_finetune_kaggle.ipynb
cp kaggle/bert/02_bert_finetune_kaggle.ipynb notebooks/02_bert_finetune_kaggle.ipynb
python3 tools/make_nb.py notebooks/src_03.py notebooks/03_bert_mlflow_comparison.ipynb
