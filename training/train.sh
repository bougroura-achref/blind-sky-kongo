#!/usr/bin/env bash
# Full training + calibration that produced model/weights/ (about 1.5 h on an RTX 4060 Laptop GPU).
# Needs train.csv, test.csv, train/ and test/ in the package root.   bash training/train.sh
set -e; cd "$(dirname "$0")/.."; export HF_HUB_DISABLE_SYMLINKS_WARNING=1
mkdir -p work/logs
python training/prepare.py                  # fixed 5-fold split (seed 42) + uint8 image caches in work/
python shared/mask_cache.py                 # galaxy-only versions of the training images (one of the 5 views)
# ConvNeXt-Atto fine-tuned with artifact augmentation: fold models 0,1,2 (threshold transfer) + all 10,000 images
for f in 0 1 2 -1; do
  python training/train_timm.py --fold $f --artifact 0.3 --name tmart > work/logs/tmart_f$f.log 2>&1
  echo "fold $f $(grep 'ep 15' work/logs/tmart_f$f.log)"
done
# multi-view calibration at 8% false-reject rate, export to model/weights/
python shared/multiview.py --run tmart --frr 0.08 --export
