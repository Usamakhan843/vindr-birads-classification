# Binary BI-RADS classification of mammograms with fine-tuned ConvNeXt and Swin Transformer V2

Code and results for the technical report *Binary BI-RADS classification of mammograms with fine-tuned ConvNeXt and Swin Transformer V2: a leakage-free evaluation on VinDr-Mammo*.

Each image of the VinDr-Mammo PNG release is classified as BI-RADS negative (1–2) or positive (3–5). The pipeline covers data audit, duplicate removal, patient-level splitting, preprocessing, training and evaluation. Two ImageNet-pretrained networks of the same size are compared: ConvNeXt Tiny, a convolutional network, and Swin Transformer V2 Tiny (Swin V2 Tiny), a vision transformer. Each is evaluated both as a frozen feature extractor (the baseline) and fine-tuned end to end. Their calibrated probabilities are averaged into an ensemble. Calibration and decision thresholds are fixed on validation and applied unchanged to the official test set, which is kept out of every choice. Grad-CAM maps are checked against the radiologists' boxes, which the models never saw.

## Results

Official test set: 4,000 images, 384 positive, 1,000 patients. Sensitivity and specificity are at the primary threshold, fixed on validation as the highest threshold that still finds at least 90 % of the validation positives. Intervals are 95 % bootstrap intervals drawn by patient.

| Model | ROC-AUC (95 % interval) | PR-AUC | Sensitivity | Specificity |
|---|---|---|---|---|
| ConvNeXt Tiny, baseline (frozen) | 0.727 (0.690–0.763) | 0.323 | 0.906 | 0.280 |
| Swin V2 Tiny, baseline (frozen) | 0.724 (0.686–0.762) | 0.336 | 0.852 | 0.332 |
| ConvNeXt Tiny, fine-tuned | 0.789 (0.752–0.826) | 0.493 | 0.909 | 0.330 |
| Swin V2 Tiny, fine-tuned | 0.804 (0.769–0.840) | 0.504 | 0.893 | 0.348 |
| Ensemble of the two fine-tuned models | **0.809** (0.774–0.844) | **0.521** | 0.911 | 0.345 |

Key findings:
- Fine-tuning improved ROC-AUC significantly over the frozen baselines, by 0.062 for ConvNeXt Tiny and by 0.081 for Swin V2 Tiny (both p < 0.001).
- The two fine-tuned architectures did not differ significantly (ROC-AUC 0.789 and 0.804, p = 0.146).
- The ensemble reached the highest ROC-AUC (0.809) and PR-AUC (0.521), but was significantly better than ConvNeXt Tiny only.
- With 9.6 % positive images, the 90 % sensitivity threshold held on the test set (sensitivity 0.911), but specificity was only 0.345 and precision 0.129.
- Platt scaling removed the probability shift caused by the weighted sampler and reduced the calibration error below 0.01.
- The Grad-CAM maps of ConvNeXt Tiny located the radiologists' findings more often than those of Swin V2 Tiny: the hottest point fell inside a box in 70.6 % against 43.2 % of positive test images with a box.

All tables are in [`outputs/eval/test/summary.md`](outputs/eval/test/summary.md); every number is in [`outputs/eval/test/metrics.json`](outputs/eval/test/metrics.json).

## Setup

```
conda env create -f environment.yml
conda activate vindr-cls
```

Python 3.11, PyTorch 2.11 and timm 1.0.31; `environment.yml` pins every package. Each `outputs/runs/<model>/run.json` records the versions, GPU and settings of that run.

## Data

The images and labels are not redistributed here.

- **Images:** the Kaggle dataset [`shantanughosh/vindr-mammogram-dataset-dicom-to-png`](https://www.kaggle.com/datasets/shantanughosh/vindr-mammogram-dataset-dicom-to-png): 20,000 PNG images from 5,000 four-view mammograms acquired at two hospitals in Hanoi, Vietnam; 912 × 1520 pixels, 8-bit. The scripts that read the images take the folder that contains `images_png/<patient_id>/<image_id>` (each image ID already ends in `.png`): `--data_root` for `train.py`, `predict.py`, `frozen_baseline.py` and `gradcam.py`, and `--root` for `audit_images.py`.
- **Labels:** `python scripts/download_labels.py` downloads the VinDr-Mammo metadata from the Mammo-FM repository on Hugging Face at a pinned revision, checks its SHA-256, and saves it to `data/labels/`. Each image takes the radiologist-assigned BI-RADS category of its breast; no image in the data is BI-RADS 0.

## Reproduce the results

Run from the repository root, in this order. `<data_root>` is the folder that contains `images_png/`; `<n>` is the number of images per step, any number that divides 16 and fits your GPU.

```
# 1. Labels, audit, cleaning and patient-level split
python scripts/download_labels.py
python scripts/audit_labels.py
python scripts/audit_images.py --root <data_root>
python scripts/make_splits.py --seed 42
python scripts/plot_audit.py                   # Figure 1 of the report

# 2. Fine-tuning (best epoch chosen on validation ROC-AUC)
python scripts/train.py --config configs/convnext_tiny.yaml --data_root <data_root> --batch_size <n> --overwrite
python scripts/train.py --config configs/swinv2_tiny.yaml   --data_root <data_root> --batch_size <n> --overwrite

# 3. Score validation and test with the best epoch of each model
python scripts/predict.py --run outputs/runs/convnext_tiny --data_root <data_root> --set val
python scripts/predict.py --run outputs/runs/convnext_tiny --data_root <data_root> --set test
python scripts/predict.py --run outputs/runs/swinv2_tiny   --data_root <data_root> --set val
python scripts/predict.py --run outputs/runs/swinv2_tiny   --data_root <data_root> --set test

# 4. Frozen baselines: ImageNet weights frozen, only a new last layer trained
python scripts/frozen_baseline.py --config configs/convnext_tiny.yaml --data_root <data_root> --score_test
python scripts/frozen_baseline.py --config configs/swinv2_tiny.yaml   --data_root <data_root> --score_test

# 5. Calibration, thresholds and ensemble fitted on validation, applied to the test set
python scripts/evaluate.py --runs outputs/runs/convnext_tiny outputs/runs/swinv2_tiny \
    --baselines outputs/runs/convnext_tiny_frozen outputs/runs/swinv2_tiny_frozen --eval_set test
python scripts/plot_confusion.py               # Figures 3 and 4 of the report
python scripts/calibration_bins.py             # images per probability bin (caption of Figure 5)

# 6. Grad-CAM maps and the pointing check against the radiologists' boxes
python scripts/gradcam.py --run outputs/runs/convnext_tiny --data_root <data_root> --eval_set test
python scripts/gradcam.py --run outputs/runs/swinv2_tiny   --data_root <data_root> --eval_set test
```

**Design and machine settings.** Design settings are in `configs/recipe.yaml` and are the same for both models: input 768 × 1280 (width × height), 16 images behind each weight update, AdamW with a peak learning rate of 5 × 10⁻⁵, up to 12 epochs, 25 % positive images in training batches, augmentation and seed 42. The two model files only name the network. Machine settings are command-line options (`--batch_size`, `--workers`, `--data_root`) and do not change the experiment: `train.py` accumulates steps so that every update uses 16 images, so any batch size `<n>` that divides 16 and fits the GPU can be used. Results can differ slightly with the GPU and library versions.

**Trained weights** are not included. Steps 2 to 6 retrain and rescore both models. `--overwrite` is needed in step 2 because `outputs/runs/<model>/` already holds the `run.json` and `log.csv` of the reported runs; `train.py` refuses to start over them without it, and the new run replaces them.

## Repository layout

```
configs/                   recipe.yaml (design settings) and one file per network
src/vindr_cls/             labels, cleaning, splits, data loading, models, metrics, Grad-CAM
scripts/                   one script per step above
outputs/
  audit/                   label and image audit reports; counts before and after cleaning (data_record.md)
  runs/<model>/            run.json (settings, versions, timings) and log.csv (one row per epoch)
  runs/<model>_frozen/     run.json of each frozen baseline
  eval/test/               summary.md, metrics.json, thresholds.json, calibration_bins.md
  gradcam/test/<model>/    pointing.json (does the hottest point of the map fall inside a radiologist's box?)
docs/
  figures/                 the figures of the report
```

`docs/figures/` holds the report's figures. `plot_audit.py` and `plot_confusion.py` write theirs there directly. `roc_test.png`, `pr_test.png` and `calibration_test.png` are the `roc.png`, `pr.png` and `calibration.png` written by `evaluate.py`. `gradcam_*_true_positive.png` are the `examples_true_positive.png` panels written by `gradcam.py`.

**Not in the repository:** the images, the label file, the split file, per-image predictions and scores, feature caches, weights, other heat-map panels, and the two audit files that list IDs (`image_stats.csv`, `linked_ids.csv`). They list image or patient IDs with labels, show mammograms, or are large. The commands above recreate them.

## Limitations

Section 5 of the report discusses these in full:
- All images come from a single source with no external test set, so the thresholds and the calibration may not transfer to other populations or scanners.
- The labels are radiologists' BI-RADS readings rather than diagnoses confirmed by biopsy or follow-up.
- Each model was trained once and from different pretrained weights, with no ablation study, so the architecture comparison is indicative rather than conclusive.
- The models score each 8-bit image on its own and do not learn from the two views of a breast together.
- The test set was scored twice after an error in the orientation step was corrected; no model was retrained, and the results changed negligibly.

## Licence

- **Code:** MIT licence ([`LICENSE`](LICENSE)).
- **Figures showing mammograms:** `docs/figures/gradcam_*.png` show images from VinDr-Mammo, Kaggle PNG release `shantanughosh/vindr-mammogram-dataset-dicom-to-png`, licensed CC BY-NC-SA 4.0. These figures are shared under the same licence: credit the source, non-commercial use only, and share adaptations under the same terms. No other image from the dataset is in the repository.

## Data sources

- Nguyen, H. T. et al. VinDr-Mammo: A large-scale benchmark dataset for computer-aided diagnosis in full-field digital mammography. *Scientific Data* 10, 277 (2023).
- Ghosh, S. et al. Mammo-CLIP: A vision language foundation model to enhance data efficiency and robustness in mammography. *MICCAI 2024*, 632–642 (the PNG release).
- Ghosh, S. et al. Mammo-FM: Breast-specific foundational model for integrated mammographic diagnosis, prognosis, and reporting. arXiv:2512.00198 (2025) (the label file used with the PNG release).
