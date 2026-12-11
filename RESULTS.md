# DentX — Comparative Experimental Results

**Snapshot:** 11 December 2026 · FYDP-2 research prototype  
**Scope:** Panoramic X-ray caries detection, tooth localization, experimental ensemble fusion and instance segmentation.  
**Status:** Validation results only. Five segmentation configurations evaluated; classification and independent test evaluation pending.

See [README.md](README.md) for the development workflow, setup, training commands and current roadmap.

## 1. Executive summary

- **Best balanced detector:** tiled YOLO11n, with AP50 41.48%, recall 44.12% and F1 49.18% at confidence 0.25.
- **Highest AP / recall among the compared methods:** tiled YOLO11n + YOLOv8n ensemble, with AP50 43.95%, AP50–95 21.37% and recall 49.02% at confidence 0.25. The extra detections introduce substantially more false positives.
- **Tooth localization:** YOLO26n achieves 99.0% validation mAP50 and 87.8% mAP50–95 against 457 tooth annotations.
- **Two-stage caries detection:** predicted tooth ROIs fully cover all 102 validation lesions, but the second-stage detector only matches 32 at the chosen operating point. This branch is retained for research comparison.
- **Segmentation:** tiled YOLO26n-seg leads mask AP50 (40.83%) and mean IoU (55.05%); full-image YOLO11n-seg leads mean Dice (68.04%), and full-image YOLO26n-seg leads micro Dice (71.72%).
- **Current decision:** retain tiled YOLO11n for detection and tiled YOLO26n-seg for segmentation, with alternatives preserved. Move to classification dataset selection. These are validation-based choices, not final test results.

## 2. Dataset and evaluation scope

| Item | Count |
|---|---:|
| Original panoramic images | 100 |
| Original caries TXT boxes | 648 |
| Corrected mask-derived caries boxes | 650 |
| Tooth annotations | 3,024 |
| Train / validation / reserved test images | 70 / 15 / 15 |
| Train / validation / reserved test caries regions | 449 / 102 / 99 |
| Train / validation / reserved test teeth | 2,113 / 457 / 454 |

The original image-level split is preserved across derived datasets. The test set was not used in the reported model selection. Patient-level independence is not established.

### Metric definitions

| Metric | Interpretation |
|---|---|
| Precision | TP / (TP + FP): fraction of predictions that match annotations |
| Recall | TP / (TP + FN): fraction of annotated objects matched |
| F1 | 2 × precision × recall / (precision + recall) |
| IoU | Intersection area divided by union area of two regions |
| AP50 | Area under the interpolated precision–recall curve at IoU 0.50 |
| AP50–95 | Mean AP across IoU 0.50, 0.55, ..., 0.95 |
| mAP | Mean AP across classes (only one class in each current detection task) |

For detection, there are **two evaluation protocols** in this report:

1. **Native Ultralytics validation:** scores reported in the best-checkpoint validation logs. Precision and recall follow the framework's own operating-point selection.
2. **Common full-image evaluator:** the custom `evaluate_dentx.py` / `evaluate_hybrid.py` procedure. Precision, recall, F1 and TP/FP/FN use fixed confidence 0.25 and matching IoU 0.50. AP uses stored predictions at confidence ≥ 0.001, confidence-ranked one-to-one matching per image and a 101-point interpolated precision envelope. AP50–95 averages ten IoU thresholds. This is a custom evaluator, not a claim of exact equivalence to official COCO evaluation.

The same checkpoint may therefore have different native and custom scores. Crop-level metrics and tooth-localization metrics measure different targets and cannot be ranked together with full-image caries metrics.

## 3. Native caries detection training results

All rows below refer to validation on 15 full panoramic images and 102 corrected lesion annotations. Figures are taken from the final validation of `best.pt`, not a cherry-picked epoch. Training times are approximate; speed values are reported inference time, not total end-to-end latency.

| ID | Model / method | Image size | Epochs completed | Precision | Recall | mAP50 | mAP50–95 | Training time | Inference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E01 | YOLO26n smoke test | 640 | 5 | 0.0454% | 1.96% | 0.000945% | 0.000496% | 0.66 min | 8.2 ms |
| E02 | YOLO26n full | 1280 | 100 | 70.4% | 30.3% | 33.5% | 13.8% | 12.36 min | 18.9 ms |
| E03 | YOLOv8n full | 1280 | 100 | 65.5% | 33.5% | 35.5% | 16.5% | 10.50 min | 7.0 ms |
| E04 | YOLOv5nu full | 1280 | 100 | 65.4% | 29.4% | 31.6% | 13.2% | 10.56 min | 7.2 ms |
| E05 | YOLO26n + CLAHE | 1280 | 100 | 71.0% | 26.5% | 30.7% | 14.3% | 12.18 min | 17.8 ms |
| E06 | YOLOv8n + CLAHE | 1280 | 100 | 58.5% | 30.4% | 32.7% | 13.3% | 10.50 min | 6.6 ms |
| E07 | YOLOv8n tiled | 1280 | 67 | 44.8% | 43.1% | 39.2% | 19.6% | 55.14 min | 75.0 ms |
| E08 | YOLO11n tiled | 1280 | 71 | 53.5% | 43.9% | 40.9% | 19.4% | 58.20 min | 64.6 ms |

The experiment IDs are documentation labels, not existing directory names. YOLOv5nu is the Ultralytics YOLOv5u model variant, not original YOLOv5.

### Findings from the preprocessing experiments

**CLAHE:** compared with its original baseline, YOLO26n changed by −2.8 percentage points in mAP50 and +0.5 in mAP50–95; YOLOv8n changed by −2.8 and −3.2 points, respectively. Recall fell for both. The tested CLAHE settings (`clipLimit=2.0`, `tileGridSize=(8,8)`) were not selected.

**Tiling:** compared with full-image YOLOv8n, tiled YOLOv8n increased recall by 9.6 points, mAP50 by 3.7 points and mAP50–95 by 3.1 points, while precision decreased by 20.7 points. Reported inference time increased from 7.0 to 75.0 ms. Tiling used 1024-pixel windows with 25% overlap and 1280 model input size. The experiment changes the number of samples and optimization steps, so it does not isolate performance at equal compute.

**Resolution:** the five-epoch smoke test and 100-epoch baseline use different training settings. They are not a controlled resolution ablation. Verified results for the planned 640/960/1280 study, full-image YOLO11n and YOLO26n tiling were not available in the supplied logs.

## 4. Tooth localization and ROI experiments

### Tooth detector — YOLO26n

| Metric | Native validation |
|---|---:|
| Precision | 99.9% |
| Recall | 98.7% |
| mAP50 | 99.0% |
| mAP50–95 | 87.8% |
| Validation images | 15 |
| Annotated teeth | 457 |
| Reported inference time | 14.6 ms/image |
| Fused parameters | 2,389,735 |

Checkpoint: `runs/detection/yolo26n_teeth_1280_e100-2/weights/best.pt`.

This model locates teeth, not disease. High tooth-detection performance does not imply high caries detection performance.

### ROI dataset preparation

| Property | Original train | Original val | Clean train | Clean val |
|---|---:|---:|---:|---:|
| Original X-rays | 70 | 15 | 70 | 15 |
| Retained crops | 2,113 | 457 | 1,869 | 382 |
| Positive crops | 740 | 197 | 496 | 122 |
| Negative crops | 1,373 | 260 | 1,373 | 260 |
| Rejected crops | 0 | 0 | 244 | 75 |
| Original lesions | 449 | 102 | 449 | 102 |
| Fully covered lesions | 447 | 102 | 410 | 93 |
| Full lesion coverage | 99.55% | 100.00% | 91.31% | 91.18% |

The clean training count of 410 fully covered lesions is inferred from the reported 91.31% coverage of 449 lesions. The cleaning script rejected a crop if any intersecting lesion was less than 50% visible by bounding-box area. Padding was 25% per side. Cleaning removed 319 crops, all from the positive category, and reduced full lesion coverage. The negative crops are unlabeled for caries, not clinically confirmed healthy teeth.

### Second-stage caries detector — YOLO26n on clean ROIs

| Metric | Native crop-level validation |
|---|---:|
| Precision | 42.9% |
| Recall | 29.7% |
| mAP50 | 26.4% |
| mAP50–95 | 11.5% |
| Validation crops / annotated instances | 382 / 192 |
| Training duration / epochs | 60.72 min / 100 |
| Reported GPU memory | 1.73 GB |
| Reported inference time | 1.5 ms/crop |
| Saved checkpoint size | 5.4 MB |

Training used 640 input resolution and batch 8. The training box loss decreased from 2.568 to 0.9686 and classification loss from 22.53 to 0.4946, but validation AP largely plateaued. This suggests possible overfitting. The 192 instances include duplicated annotations across overlapping crops; the original validation set contains 102 unique lesion regions.

## 5. Common full-image comparison

All seven configurations below use the same 15 panoramic validation images, the same 102 corrected full-image lesion boxes and the same custom evaluation implementation. Precision, recall, F1, TP, FP and FN use confidence 0.25 and matching IoU 0.50.

| Model / method | Precision | Recall | F1 | AP50 | AP50–95 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26n full-image | 70.73% | 28.43% | 40.56% | 29.57% | 12.39% | 29 | 12 | 73 |
| YOLOv8n tiled | 51.19% | 42.16% | 46.24% | 39.83% | 19.49% | 43 | 41 | 59 |
| YOLO11n tiled | 55.56% | 44.12% | 49.18% | 41.48% | 19.12% | 45 | 36 | 57 |
| YOLO26n tooth + ROI caries | 43.84% | 31.37% | 36.57% | 27.58% | 11.42% | 32 | 41 | 70 |
| YOLO11n tiled + ROI | 40.54% | 44.12% | 42.25% | 38.48% | 17.98% | 45 | 66 | 57 |
| YOLO11n + YOLOv8n tiled | 42.37% | 49.02% | 45.45% | 43.95% | 21.37% | 50 | 68 | 52 |
| Both tiled models + ROI | 34.97% | 49.02% | 40.82% | 42.00% | 20.85% | 50 | 93 | 52 |

### Two-stage interpretation

The tooth detector produced 456 padded predicted ROIs across 15 validation images. All 102 annotated lesion boxes were fully contained in at least one predicted crop. Nevertheless, only 32 lesions were matched at the selected caries confidence threshold and IoU. The current performance bottleneck is therefore second-stage lesion recognition/localization, rather than missing ROI coverage on this split. Overlapping duplicate predictions and false positives also remain issues.

### Ensemble interpretation

The two-model tiled ensemble improves AP50 from 41.48% to 43.95% relative to YOLO11n tiled alone (+2.47 percentage points, approximately +5.96% relative), and AP50–95 from 19.12% to 21.37% (+2.25 points, approximately +11.74% relative). It matches five additional annotated lesions, but introduces 32 additional false positives at confidence 0.25. Adding the ROI branch to the ensemble does not increase TP and adds 25 FP. The model confidence scores were pooled without calibration.

This experiment uses confidence-ranked NMS at IoU 0.50. The fusion is a simple baseline, not a novel architecture or calibrated multi-model decision system.

## 6. Confidence threshold sweep

The following values were recomputed from the uploaded hybrid prediction CSV and original validation masks, using the same one-to-one matching at IoU 0.50. Predictions were filtered by thresholds from 0.05 through 0.95; no retraining took place.

| Confidence | YOLO11n precision | Recall | F1 | Tiled ensemble precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 32.67% | 48.04% | 38.89% | 20.53% | 52.94% | 29.59% |
| 0.10 | 42.48% | 47.06% | 44.65% | 29.19% | 52.94% | 37.63% |
| 0.15 | 48.45% | 46.08% | 47.24% | 36.24% | 52.94% | 43.03% |
| 0.20 | 52.87% | 45.10% | 48.68% | 40.15% | 51.96% | 45.30% |
| 0.25 | 55.56% | 44.12% | 49.18% | 42.37% | 49.02% | 45.45% |
| 0.30 | 56.58% | 42.16% | 48.31% | 42.99% | 45.10% | 44.02% |
| 0.35 | 60.94% | 38.24% | 46.99% | 47.37% | 44.12% | 45.69% |
| 0.40 | 60.34% | 34.31% | 43.75% | 48.31% | 42.16% | 45.03% |
| 0.45 | 61.11% | 32.35% | 42.31% | 48.75% | 38.24% | 42.86% |
| 0.50 | 61.54% | 31.37% | 41.56% | 52.05% | 37.25% | 43.43% |
| 0.55 | 64.58% | 30.39% | 41.33% | 58.46% | 37.25% | 45.51% |
| 0.60 | 66.67% | 29.41% | 40.82% | 59.38% | 37.25% | 45.78% |
| 0.65 | 70.73% | 28.43% | 40.56% | 65.52% | 37.25% | 47.50% |
| 0.70 | 80.00% | 27.45% | 40.88% | 71.43% | 34.31% | 46.36% |
| 0.75 | 86.67% | 25.49% | 39.39% | 85.00% | 33.33% | 47.89% |
| 0.80 | 92.31% | 23.53% | 37.50% | 93.75% | 29.41% | 44.78% |
| 0.85 | 100.00% | 19.61% | 32.79% | 100.00% | 23.53% | 38.10% |
| 0.90 | 100.00% | 12.75% | 22.61% | 100.00% | 14.71% | 25.64% |
| 0.95 | 100.00% | 0.98% | 1.94% | 100.00% | 0.98% | 1.94% |

The best F1 on this tested grid for YOLO11n tiled is 49.18% at 0.25. The best ensemble F1 is 47.89% at 0.75 (85.00% precision, 33.33% recall). Higher thresholds can improve precision while reducing recall. These thresholds are selected on a small validation set and must not be interpreted as clinical decision thresholds.

## 7. Segmentation experiments

### 7.1 Dataset conversion and training

The locally executed `prepare_segmentation.py` produced 70 training images with 449 polygons and 15 validation images with 102 polygons. Eight training regions and one validation region required rectangular fallbacks; two training mask holes could not be encoded in simple polygons. Original masks remain available for evaluation. No test images were processed.

Five segmentation configurations were trained and evaluated. The requested common settings were 1280 model input, 100 maximum epochs, batch 4, AdamW with initial learning rate 0.001, seed 42, deterministic mode, patience 30, mosaic 0, scale 0.1, translate 0.05, HSV settings (0, 0, 0.1), mask ratio 2 and separate masks (`overlap_mask=False`). Tiled models use 1024-pixel windows and 25% overlap. Full run arguments should be archived from each `args.yaml` before publication; training settings for every checkpoint were not independently checked.

| ID | Model / method | Recorded epochs | Best epoch | Training duration | Checkpoint directory under `runs/segmentation/` |
|---|---|---:|---:|---:|---|
| S01 | YOLO26n-seg full | 99 | 69 | 18.24 min | `yolo26n_seg_1280_e100` |
| S02 | YOLO11n-seg full | — | — | — | `yolo11n_seg_1280_e100` |
| S03 | YOLOv8n-seg full | — | — | — | `yolov8n_seg_1280_e100` |
| S04 | YOLO26n-seg tiled | 45 | 15 | 59.10 min | `yolo26n_seg_tiled_1280_e100` |
| S05 | YOLO11n-seg tiled | 48 (last supplied CSV epoch) | — | 56.19 min (last recorded elapsed time) | `yolo11n_seg_tiled_1280_e100` |

Each run directory contains `weights/best.pt`. Missing training metadata is not inferred from checkpoint existence. The YOLO26n tiled experiment reports 560 train tiles and 120 validation tiles; the final native validation reports 15 original images and 102 lesion instances. The number of optimizer steps and workload differ between full-image and tiled experiments.

### 7.2 Evaluation protocols

1. **Native instance evaluation:** Ultralytics box and mask precision, recall and mAP on the converted polygon annotations, using the framework's own validation operating point. Mask AP50 measures instance matching at mask IoU 0.50, while mask AP50–95 averages across ten overlap thresholds. Native validation is not necessarily at confidence 0.25.
2. **Original-resolution binary evaluation:** `evaluate_segmentation.py` predicts at confidence 0.25 with `retina_masks=True`, merges the predicted caries masks by logical union and compares against original binary masks at the original X-ray resolution. Tiling is explicitly enabled for tiled configurations. The evaluator checks merged result count and mask dimensions.

Pixel counts are defined as TP (overlap), FP (predicted foreground outside annotation), FN (annotated foreground not predicted). Background true negatives are not used for these scores.

- Dice = 2TP / (2TP + FP + FN).
- IoU = TP / (TP + FP + FN).
- Pixel precision = TP / (TP + FP); pixel recall = TP / (TP + FN).
- **Mean/macro**: calculate each metric per original image, then average equally across the 15 images.
- **Micro**: pool TP, FP and FN pixels over all 15 images, then calculate the metric.
- Empty-union Dice and IoU are set to 1; undefined pixel precision and recall are set to 0, matching the supplied evaluator.

A strong pooled Dice score can be driven by larger lesions; it does not establish that most individual lesions were found. Macro Dice and macro IoU need not rank configurations identically because the nonlinear transformation is applied before averaging.

### 7.3 Full-image segmentation: complete available native results

The following values are from the common three-model evaluation log dated 10 December 2026, not the final training epoch.

| Metric | YOLO26n-seg | YOLO11n-seg | YOLOv8n-seg |
|---|---:|---:|---:|
| Box precision | 66.46% | 64.59% | 66.22% |
| Box recall | 29.14% | 30.41% | 31.37% |
| Box mAP50 | 31.19% | 33.48% | 34.09% |
| Box mAP50–95 | 14.75% | 13.74% | 13.46% |
| Mask precision | 68.69% | 64.59% | 65.73% |
| Mask recall | 30.12% | 30.41% | 26.32% |
| Mask mAP50 | 30.54% | 32.47% | 29.63% |
| Mask mAP50–95 | 12.75% | 14.16% | 11.33% |
| Mean pixel precision | 73.57% | 76.71% | 68.38% |
| Mean pixel recall | 65.42% | 66.86% | 65.89% |
| Micro pixel precision | 77.47% | 77.36% | 69.46% |
| Micro pixel recall | 66.76% | 63.45% | 64.98% |
| TP pixels | 55,678 | 52,917 | 54,192 |
| FP pixels | 16,189 | 15,483 | 23,830 |
| FN pixels | 27,724 | 30,485 | 29,210 |
| Preprocess (ms/image) | 1.0 | 1.9 | 2.1 |
| Inference (ms/image) | 19.6 | 16.8 | 21.8 |
| Postprocess (ms/image) | 2.9 | 2.5 | 4.8 |

### 7.4 Final five-model common comparison

The latest PowerShell export on 11 December 2026 reports all five models in `metrics.csv`. It provides exact mean Dice, mean IoU and mask AP50; micro Dice is visible in the preceding output (full-image YOLO11n micro Dice is retained from the 10 December common evaluation). The aggregate results are:

| Configuration | Mask AP50 | Mean Dice | Mean IoU | Micro Dice |
|---|---:|---:|---:|---:|
| YOLO26n-seg | 30.54% | 67.34% | 54.06% | **71.72%** |
| YOLO11n-seg | 32.47% | **68.04%** | 54.46% | 69.72% |
| YOLOv8n-seg | 29.63% | 65.37% | 50.93% | 67.14% |
| YOLO26n-seg tiled | **40.83%** | 66.97% | **55.05%** | 67.74% |
| YOLO11n-seg tiled | 39.01% | 61.36% | 47.65% | 62.42% |

Machine-readable aggregate values are available in [segmentation_summary.csv](segmentation_summary.csv). The actual latest complete CSV was not supplied, so the tiled mask AP50–95, tiled precision/recall, complete native timings and other unshown fields remain unverified. No missing value is filled with a training-epoch result.

### 7.5 Tiled YOLO26n: separate training-validation snapshot

The final best-checkpoint validation from the tiled YOLO26n training log reports:

| Metric | Value |
|---|---:|
| Box precision / recall | 81.0% / 32.4% |
| Box mAP50 / mAP50–95 | 39.8% / 18.4% |
| Mask precision / recall | 68.2% / 35.3% |
| Mask mAP50 / mAP50–95 | 42.2% / 18.0% |
| Preprocess / inference / postprocess | 4.4 / 68.2 / 126.8 ms/image |
| Checkpoint size | 6.8 MB |

This is a **separate training-validation snapshot**, not the latest common evaluator row (40.83% mask AP50). The metrics must not be mixed as if they were obtained from the same evaluation pass. The YOLO11n tiled checkpoint exists and has a common evaluation row; the supplied last five training CSV rows are not the final best-checkpoint validation.

### 7.6 Effect of overlapping tiling

Changes below are in percentage points (tiled minus full-image, computed from the common comparison; full-image YOLO11n micro Dice is available to four decimal places only).

| Architecture | Mask AP50 | Mean Dice | Mean IoU | Micro Dice |
|---|---:|---:|---:|---:|
| YOLO26n | +10.28 | −0.37 | +1.00 | −3.97 |
| YOLO11n | +6.55 | −6.67 | −6.82 | −7.30 |

Tiling helps instance mask AP50 in both families, but does not improve all pixel-level metrics. Tiled YOLO26n offers the strongest observed mask AP50 and mean IoU; tiled YOLO11n loses substantial mean Dice and IoU. Full-image alternatives are retained. These changes are descriptive validation findings, not statistically established improvements. Tiling increases sample count, optimization steps and inference workload.

## 8. Provisional selection and remaining work

| Role | Decision |
|---|---|
| Primary caries detector | YOLO11n tiled, confidence 0.25 for current research operating point |
| Alternative AP-focused detector | YOLO11n + YOLOv8n tiled ensemble |
| Tooth localization | YOLO26n tooth detector |
| ROI research branch | Preserve current YOLO26n ROI model and document its negative result |
| Primary caries segmenter | YOLO26n-seg tiled, selected for mask AP50 and mean IoU |
| Alternative segmenters | YOLO11n-seg full (mean Dice); YOLO26n-seg full (micro Dice) |
| Next phase | Inspect classification data; EfficientNet-B0 vs ResNet50 planned |

The initial detection and segmentation comparisons are complete. Joint inference across detection, segmentation, tooth localization and classification is not yet validated. Additional future work: archive the complete latest segmentation metrics and run arguments, obtain larger and appropriately annotated data, check patient-level separation, perform multi-seed experiments and lesion-size analysis, validate classification labels, calibrate confidence, implement explainability and dentist review, then evaluate the frozen configuration on the reserved test split.

Classification training is not confirmed in this FYDP-2 workflow. The current dataset is caries-only and does not establish broader disease categories or severity grades.

## 9. Evidence and reproducibility

The numbers in this report were assembled from the project's supplied artifacts:

- Original dataset ZIP: raw annotation counts, split reconstruction and original masks.
- Training console logs (`Pasted text(2).txt`, `(3)`, `(4)`, `(6)`, `(7)`, `(8)`): native Ultralytics best-checkpoint metrics, runtime and ROI preparation counts.
- `runs/dentx_two_stage_validation/metrics.csv`, `per_image.csv`, `predictions.csv`: full-image results and coverage.
- `runs/dentx_hybrid_validation/metrics.csv`, `predictions.csv`: ensemble results and confidence sweep.
- `evaluate_dentx.py`, `evaluate_hybrid.py`, `prepare_roi_clean.py`, `prepare_segmentation.py`: implemented experimental logic.
- Training console log (`Pasted text(9).txt`): local segmentation preparation and full-image YOLO26n training.
- Evaluation/training console log (`Pasted text(10).txt`): three-model full-image segmentation evaluation and tiled YOLO26n training validation.
- Latest user-supplied PowerShell output (11 December 2026): five-model segmentation summary, tiled YOLO11n checkpoint verification and final supplied training CSV rows.
- `evaluate_segmentation.py`: supplied evaluator and revised five-model code in the project conversation.

All seven common-evaluator metric rows were independently reproduced during documentation preparation by reconstructing validation boxes from the original masks with the same deterministic split, loading the saved predictions and executing the evaluator's matching and AP functions. This describes the earlier detection documentation verification. The new segmentation results are transcribed from the supplied evaluation logs and terminal output, not independently rerun from weights or predicted masks. Neither check establishes GPU training reproducibility or clinical validity.

The original radiographs, image-level prediction files, logs and trained weights are local research artifacts; do not publish them without reviewing rights and privacy. Approved aggregate metrics may be shared in the repository. No final test-set score or clinically validated diagnosis is claimed.
