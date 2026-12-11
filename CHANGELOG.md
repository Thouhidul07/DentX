# DentX — Development Changelog

Milestone snapshots, not software release tags. Dates describe documentation updates.

## 2026-12-11 — Initial segmentation benchmark completed

### Added
- Verified local mask-to-polygon conversion (449 train and 102 validation instances); retained original binary masks.
- Trained and evaluated YOLO26n-seg, YOLO11n-seg and YOLOv8n-seg full-image models.
- Trained and evaluated YOLO26n-seg and YOLO11n-seg with 1024-pixel overlapping tiles (25% overlap).
- Common original-resolution pixel evaluation with Dice, IoU, pixel precision and pixel recall; separate native box/mask AP.
- Aggregate five-model comparison in `segmentation_summary.csv`.

### Findings and decisions
- Tiled YOLO26n-seg: 40.83% mask AP50 and 55.05% mean IoU, the highest among the five configurations.
- Full-image YOLO11n-seg: 68.04% mean Dice; full-image YOLO26n-seg: 71.72% micro Dice.
- Tiling improves mask AP50 but reduces mean and micro Dice for both compared architectures.
- Provisional main detector remains tiled YOLO11n; provisional main segmenter is tiled YOLO26n-seg.
- Preserve all trained models locally. No additional YOLO training required for the initial comparison.

### Next
- Archive complete latest segmentation CSV and run configurations; unshown tiled metrics remain unverified.
- Inspect classification candidates, define labeling granularity and patient-level splits, then compare EfficientNet-B0 and ResNet50.
- Explainability, calibrated confidence, doctor review, integrated application and independent test evaluation remain pending.

## 2026-12-09 — Detection benchmark and GitHub documentation

- Established GPU environment, corrected misaligned caries annotations and preserved original image-level split.
- Compared full-image YOLO, CLAHE and tiled detection; trained tooth detector and ROI-based caries detector.
- Evaluated two-stage model on full X-rays and tested hybrid NMS ensembles.
- Selected tiled YOLO11n provisionally for balanced detection (49.18% F1 at confidence 0.25).
- Documented the higher-AP tiled ensemble (43.95% AP50), its false-positive trade-off and the ROI branch's limitations.
- Prepared README, results documentation, Git exclusions and segmentation converter.

All results are validation-stage research findings. Clinical deployment and independent test evaluation are not completed.
