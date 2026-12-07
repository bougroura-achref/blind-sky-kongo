# Blind Sky: galaxy classification with unknown-class detection

**Team KONGO, EXAI datathon 2026.** We classify galaxy images into 5 known morphology classes **and flag galaxies of
classes never seen in training** as `unknown`. The solution uses a model of under 5M parameters that processes each
test image on its own.

| | |
|---|---|
| **Public leaderboard** | U × K = **0.788** |
| **Model** | ConvNeXt-Atto, ImageNet-pretrained and fine-tuned: **3.38M parameters** |
| **Unknown detection** | Mahalanobis + density-aware kNN against a bank of training features, median over 5 test-time views |
| **Inference** | one image at a time, about 0.5 s per image on a laptop GPU |

![leaderboard history](docs/figures/05_leaderboard.png)

---

## The problem
- **Training data:** 10,000 galaxy images (256×256 RGB), 2,000 for each of 5 classes.
- **Test data:** 5,358 images, some of which belong to classes that are **not in training**.
- **Metric: U × K**, with U = F1 of the `unknown` label and K = macro-F1 over the 5 known classes.

**Constraints:**
- At most **5M parameters** in the networks used at inference (a feature bank of training images does not count).
- Public pretrained checkpoints allowed; training images only.
- **Each test image used for inference only, one at a time**: no test-time adaptation, clustering or score normalisation over the test set.

![classes](docs/figures/01_class_counts.png)

The galaxies are centred and the class means look almost identical, so the class lies in **fine shape details**
(elongated discs, compact cores, spirals, irregular structure), not in global brightness or colour.

![mean images](docs/figures/04_mean_images.png)

## Our approach

```
image ──► 5 views ──► ConvNeXt-Atto (×8 rotations/flips) ──► embedding ──┬─► class   (original view, argmax)
          original                                                       │
          galaxy-only                                                    └─► unknown score
          zoom in / out                                                       Mahalanobis to nearest class mean
          smoothed                                                          + density-aware kNN (k = 10)
                                                                            → percentile among TRAINING images
                                                                            → median over the 5 views
                                                                            → unknown if above threshold (8% FRR)
```

1. **Fine-tune a small pretrained CNN.** timm `convnext_atto.d2_in1k`, 15 epochs, AdamW, cross-entropy.
   - **Augmentation:** rotations, flips, mild scale/shift/brightness changes.
   - **Synthetic artifacts on 30% of the images:** satellite trails, glare, extra stars, faint versions, all with the label unchanged. This teaches the model that surrounding light does not define the class, and it was our biggest model gain on the leaderboard (+0.031).
2. **Score unknowns in feature space, not with the softmax.** The softmax is confidently wrong on look-alike unknowns: for one hidden class its AUROC was 0.19, worse than random. Instead we compute:
   - the **Mahalanobis** distance to the nearest class mean (shared covariance);
   - a **density-aware kNN** distance: the mean distance to the 10 nearest training embeddings, divided by those neighbours' own spread.

   Both are turned into percentiles among the training images' own scores, then averaged.
3. **Multi-view vote.** Each test image is scored in 5 views: original, galaxy-only (surrounding lights replaced by sky), zoom in, zoom out, smoothed. The **median** score is used.
4. **Calibrate the threshold on training data only.** Three fold models measure which quantile of training-image scores corresponds to an **8% false-reject rate** on held-out images. That quantile is applied to the model trained on all 10,000 images.

When a class is hidden during training, the model maps it onto its look-alikes, which is the core difficulty:

![where a hidden class goes](docs/figures/09_hidden_class_absorption.png)

## What worked and what did not

| Change | Effect on the public leaderboard |
|---|---|
| ImageNet-pretrained backbone (vs from scratch) | large gain |
| Mahalanobis + density score (vs softmax / plain kNN) | large gain |
| Synthetic artifacts (30%) | **+0.031** |
| 5-view median | +0.007 |
| False-reject rate 14% → **8%** | **+0.031** |
| 5% false-reject rate | −0.014 |
| Masking out everything except the galaxy | −0.040 |
| Stronger artifacts (incl. stars close to the galaxy) | −0.023 |
| Label smoothing + shorter training | −0.027 |
| Centre-crop zoom (galaxy seen bigger) | −0.047 |

**Also tested offline and rejected:**
- other backbones: ConvNeXt-Femto, MobileNet, frozen DINOv2;
- distillation from a fine-tuned ConvNeXt-Tiny;
- other losses: contrastive (SimCLR/SupCon), one-vs-rest, leave-out heads, MixOE;
- sub-class heads;
- other unknown scores: ViM, relative Mahalanobis, multi-layer features;
- averaging the weights of two seeds.

![all experiments](docs/figures/08_experiments.png)

**Lessons:**
1. **Seed noise is large.** The same recipe with another random seed moves the hidden-class score by 0.03–0.06. Always test several seeds.
2. **Leave-one-class-out validation** (hide a class, try to detect it) is the right offline test. Even so, it **did not predict leaderboard changes smaller than about ±0.02**, because the test images are "dirtier" than the training images.
3. **The decision threshold matters as much as the model.**
4. **Do not remove pixels around the galaxy.** Faint tidal features and merging companions are part of the shape.

## Repository structure
```
├── training/          train.sh, prepare.py (folds + image cache), train_timm.py (fine-tuning + augmentation)
├── inference/         predict.sh, predict_final.py (per-image inference)
├── shared/            common.py, mask_cache.py (galaxy-only view), multiview.py (unknown score + calibration)
├── model/weights/     model.safetensors (3,376,125 params), knn_bank.safetensors (training features), config.json
├── docs/figures/      figures used in this README
└── requirements.txt
```

## Usage
The competition data is **not included**. Put `train.csv`, `test.csv`, `train/` and `test/` in the repository root.

```bash
pip install -r requirements.txt               # Python 3.12, PyTorch 2.6 (CUDA 12.4), timm 1.0.31

bash inference/predict.sh                     # -> submission/submission.csv, using the provided weights
bash training/train.sh                        # full retraining + calibration (about 1.5 h on an RTX 4060 laptop GPU)
```
- `inference/predict.sh <images_dir> <ids_csv> <out_csv>` runs inference on other paths.
- Training downloads the public `convnext_atto.d2_in1k` checkpoint from the Hugging Face Hub.
- Inference from the provided weights reproduces our submission exactly.

## References
- Vaze et al., *Open-Set Recognition: a Good Closed-Set Classifier is All You Need*, ICLR 2022.
- Lee et al., *A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks* (Mahalanobis), NeurIPS 2018.
- Sun et al., *Out-of-Distribution Detection with Deep Nearest Neighbors*, ICML 2022.
- Liu et al., *A ConvNet for the 2020s* (ConvNeXt), CVPR 2022; [timm](https://github.com/huggingface/pytorch-image-models).
