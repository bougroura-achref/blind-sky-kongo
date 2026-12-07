#!/usr/bin/env bash
# Inference only: loads model/weights/ (model.safetensors = 3,376,125 parameters; knn_bank.safetensors = training-image
# feature bank; config.json) and labels each test image on its own.
#   bash inference/predict.sh [images_dir] [ids_csv] [out_csv]   (defaults: test/ test.csv submission/submission.csv)
set -e; cd "$(dirname "$0")/.."; mkdir -p submission
python inference/predict_final.py --images "${1:-test}" --csv "${2:-test.csv}" --out "${3:-submission/submission.csv}"
