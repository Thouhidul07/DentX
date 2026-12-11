# DentX — Explainable Deep Learning for Dental X-rays

> Final Year Design Project (FYDP-2) | Computer Science and Engineering | United International University  
> **Development status:** Research prototype — initial detection and segmentation comparisons completed for the current dataset; classification dataset selection is next.  
> **Documentation snapshot:** 11 December 2026

DentX investigates computer-assisted analysis of dental radiographs. The intended system highlights suspicious findings, reports model confidence, and provides visual evidence for a dentist to review. It is designed as a second-opinion research tool, not an autonomous diagnostic system.

The present implementation focuses on **dental caries detection and instance segmentation in panoramic (OPG) X-rays**, plus individual tooth localization. Five segmentation configurations have been evaluated on the common validation split. Broader disease classification, explanation generation, cross-branch integration, and the doctor-in-the-loop interface remain planned. Periapical (IOPA) support is a future goal.

For numerical comparisons and evaluation protocols, see **[RESULTS.md](RESULTS.md)**. See [CHANGELOG.md](CHANGELOG.md) for the current milestone update.

## Contents

- [Current status](#current-status)
- [System architecture](#system-architecture)
- [Dataset and annotation preparation](#dataset-and-annotation-preparation)
- [Environment and installation](#environment-and-installation)
- [Repository layout](#repository-layout)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Segmentation experiments](#segmentation-experiments)
- [Next phase: classification](#next-phase-classification)
- [Remaining roadmap](#remaining-roadmap)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [GitHub and data management](#github-and-data-management)

## Current status

| Component | Status | Current outcome |
|---|---|---|
| CUDA / Ultralytics setup | Complete | RTX 3060 GPU training verified |
| Dataset conversion and annotation repair | Complete | 100 OPG images; 650 mask-derived caries boxes |
| Full-image caries baselines | Partially benchmarked | YOLO26n, YOLOv8n and YOLOv5nu verified; YOLO11n full-image results not available in the supplied logs |
| CLAHE contrast enhancement | Complete | No consistent improvement |
| Tiled detection | Complete for YOLOv8n and YOLO11n | Better recall and AP than the verified full-image baselines |
| Individual tooth detection | Complete | YOLO26n: 99.0% validation mAP50 |
| Tooth ROI dataset / clean ROI training | Complete | 2,570 original crops; 2,251 retained crops |
| Two-stage detector integration | Complete | 100% validation lesion coverage by predicted ROIs; 27.58% end-to-end AP50 |
| Hybrid detection | Complete | YOLO11n + YOLOv8n tiled ensemble: 43.95% AP50 |
| Confidence threshold study | Complete | Tiled YOLO11n at 0.25: 49.18% F1 |
| Segmentation dataset conversion | Complete | 70 train / 15 validation X-rays; 551 polygons; original masks retained |
| Full-image segmentation | Complete | YOLO26n-seg, YOLO11n-seg, YOLOv8n-seg |
| Tiled segmentation | Complete | YOLO26n-seg and YOLO11n-seg; 1024-pixel tiles, 25% overlap |
| Common five-model segmentation evaluation | Complete (reported) | YOLO26n tiled: 40.83% mask AP50, 55.05% mean IoU; YOLO11n full: 68.04% mean Dice |
| Classification dataset selection | Next | Verify disease labels, label granularity and patient separation before training |
| Classification / explainability / interface | Planned | Not implemented in the current workflow |
| Independent test evaluation | Pending | Test split reserved for final assessment |

### Provisional model selection

| Role | Model | Reason |
|---|---|---|
| Main caries detector | YOLO11n with overlapping tiles | Best F1 (49.18%) among the compared configurations at confidence 0.25; best F1 across the tested threshold grid for this model and the two-model ensemble |
| Higher-recall experimental detector | YOLO11n + YOLOv8n tiled ensemble | Highest AP50 (43.95%) and AP50–95 (21.37%); more false positives |
| Tooth localization | YOLO26n | Strong validation tooth-localization performance |
| Tooth-focused caries detector | YOLO26n on clean ROIs | Retained as an experimental comparison |
| Main caries segmenter | YOLO26n-seg tiled | Highest mask AP50 (40.83%) and mean IoU (55.05%) among five compared configurations |
| Alternative segmenters | YOLO11n-seg full / YOLO26n-seg full | Highest mean Dice (68.04%) / highest micro Dice (71.72%), respectively |
| Disease classification | EfficientNet-B0 vs ResNet50 (planned) | Dataset and task definition pending |

Selection is provisional and based on validation data, not independent clinical performance.

## System architecture

### Implemented research workflow

```mermaid
flowchart TD
    A["Original panoramic X-ray"] --> B["Full-image YOLO baselines"]
    A --> C["Overlapping tiles"]
    C --> D["YOLO11n / YOLOv8n caries detection"]
    A --> S["Full-image and tiled instance segmentation"]
    S --> M["Mask AP and original-resolution pixel evaluation"]
    A --> E["YOLO26n tooth detector"]
    E --> F["Padded tooth ROI extraction"]
    F --> G["YOLO26n ROI caries detector"]
    G --> H["Map boxes to original X-ray"]
    H --> I["Remove duplicate boxes using NMS"]
    D --> J["Optional ensemble fusion"]
    I --> J
    B --> K["Full-image evaluation"]
    D --> K
    I --> K
    J --> K
```

These are experimental branches evaluated separately and in combinations; they are not all required to run sequentially. The main selected detector is the tiled YOLO11n branch. The tooth detector is a separate localization component.

### Intended final system (planned)

```mermaid
flowchart TD
    A["Dental radiograph"] --> B["Caries detection / tooth localization"]
    B --> C["Lesion segmentation"]
    B --> D["Disease classification"]
    C --> E["Visual evidence and confidence assessment"]
    D --> E
    E --> F["Flag uncertain or conflicting findings"]
    F --> G["Dentist review and verification"]
```

Detection, segmentation and tooth localization have been evaluated as separate research components. Their final joint integration and the classification design are not finalized. A model confidence score is not a calibrated probability of disease, and segmentation masks show localization rather than providing a complete explanation of a model's reasoning.

## Dataset and annotation preparation

### Source dataset

The current experiments use the first selected dataset archive, supplied as `1. Dental Disease Panoramic Dataset YOLO and COCO segmentation formats, best first choice..zip`. This is a local archive name, not a verified bibliographic title.

It contains 100 files in each of the following six directories:

```text
annotations/
    bboxes_caries/       # Original pixel-coordinate caries annotations
    bboxes_teeth/        # Original pixel-coordinate tooth annotations
images/                  # Full panoramic radiographs (PNG)
images_cut/              # Provided alternate cropped images
labels/                  # Original binary lesion masks (PNG)
labels_cut/              # Provided alternate cropped masks
```

There is no verified source citation or redistribution license in this archive. Obtain the original dataset citation, provenance and license from the provider before publishing data. The cropped source images were not mixed with full images in the current training workflow.

### Image-level split

All experiments preserve the same split. The images were sorted by filename before shuffling with Python's random seed `42`.

| Split | Original X-rays | Corrected caries regions | Tooth annotations |
|---|---:|---:|---:|
| Train | 70 | 449 | 2,113 |
| Validation | 15 | 102 | 457 |
| Test (reserved) | 15 | 99 | 454 |
| Total | 100 | 650 | 3,024 |

The test counts describe the prepared dataset only; no independent test performance is reported. Derived crops and contrast-enhanced images inherit the original image's split. Patient identifiers and near-duplicate checks have not yet been verified; image-level separation alone does not establish patient-level independence.

### Why the annotation conversion was corrected

Initially, `prepare_dataset.py` converted the 648 supplied caries TXT boxes into YOLO format. Visual inspection with `verify_dataset.py` showed misplaced green boxes, despite numerically valid coordinates. `debug_annotations.py` compared original boxes with lesion-mask overlays and showed that the mask-derived regions aligned better with the radiographs.

`fix_dataset.py` therefore regenerates boxes from connected foreground regions of the binary masks, creating `yolo_dataset_fixed`. The corrected count is 650 rather than 648; the source boxes and connected components do not necessarily have a one-to-one correspondence. The exact original caries coordinate mismatch has not been established.

YOLO detection labels use:

```text
class_id x_center y_center width height
```

The four coordinate values are normalized to the image dimensions. For an absolute pixel box `(xmin, ymin, xmax, ymax)` in an image of width `W` and height `H`:

```text
x_center = (xmin + xmax) / (2 * W)
y_center = (ymin + ymax) / (2 * H)
width    = (xmax - xmin) / W
height   = (ymax - ymin) / H
```

Both the caries and tooth datasets are single-class datasets, but their class `0` has a different meaning (`caries` and `tooth`, respectively). Their labels and checkpoints must not be interchanged.

## Environment and installation

The original experiments used the following recorded configuration:

| Component | Version / specification |
|---|---|
| OS | Windows 10 |
| Editor | VS Code with PowerShell |
| Python | 3.11.9 |
| GPU | NVIDIA GeForce RTX 3060, 12 GB |
| PyTorch | 2.8.0+cu128 |
| torchvision | 0.23.0+cu128 |
| Ultralytics | 8.4.223 |
| OpenCV | 5.1.0.95 |
| PyYAML | 6.0.4 |

### Create and activate the environment

Open the repository folder in VS Code, then run in PowerShell:

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install ultralytics==8.4.223 opencv-python==5.1.0.95 PyYAML==6.0.4
```

This is the recorded environment, not a fully frozen dependency lockfile. A compatible NVIDIA driver is required for CUDA. Do not upgrade Ultralytics midway through the comparison: tiling behavior and metric implementations may change across releases.

Check the installation:

```powershell
python -c "import torch, ultralytics, cv2; print(torch.__version__, ultralytics.__version__, cv2.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
yolo predict model=yolo26n.pt source="https://ultralytics.com/images/bus.jpg" device=0
```

The second command was the initial GPU smoke test (not a dental experiment). Pretrained weights may download when first requested. If the exact package build is unavailable, record any substitutions and rerun the affected experiments instead of treating results as identical.

## Repository layout

The following is the existing local workflow plus documentation. Dataset directories, checkpoints and experiment outputs are generated locally and should not be committed by default.

```text
DentX/
├── README.md
├── RESULTS.md
├── .gitignore
├── prepare_dataset.py
├── verify_dataset.py
├── debug_annotations.py
├── fix_dataset.py
├── prepare_clahe.py
├── inspect_teeth.py
├── prepare_teeth.py
├── prepare_roi.py
├── prepare_roi_clean.py
├── evaluate_dentx.py
├── evaluate_hybrid.py
├── prepare_segmentation.py
├── evaluate_segmentation.py
├── CHANGELOG.md
├── segmentation_summary.csv
├── annotations/                # Local original annotations
├── images/                     # Local original radiographs
├── labels/                     # Local original masks
├── images_cut/                 # Local source crops (unused here)
├── labels_cut/                 # Local source cropped masks
├── yolo_dataset/               # Initial conversion; not suitable for training
├── yolo_dataset_fixed/         # Corrected caries detection data
├── yolo_dataset_clahe/         # CLAHE ablation data
├── yolo_dataset_teeth/         # Tooth localization data
├── yolo_dataset_roi/           # Original tooth ROI data
├── yolo_dataset_roi_clean/     # Filtered tooth ROI data
├── yolo_dataset_seg/           # Segmentation data (generated locally)
├── runs/                       # Training/evaluation outputs
└── *_preview/                  # Local visual quality checks
```

### Script reference

| Script | Purpose |
|---|---|
| `prepare_dataset.py` | Initial TXT-to-YOLO conversion; creates the reference split |
| `verify_dataset.py` | Draw normalized detection labels for visual inspection |
| `debug_annotations.py` | Compare original caries boxes with mask overlays |
| `fix_dataset.py` | Generate corrected boxes from lesion masks |
| `prepare_clahe.py` | Enhance grayscale contrast while preserving labels and split |
| `inspect_teeth.py` | Inspect tooth annotation format and scale |
| `prepare_teeth.py` | Generate tooth detection data with verified scale 1.0 |
| `prepare_roi.py` | Extract padded tooth crops and transform caries labels |
| `prepare_roi_clean.py` | Reject crops containing very small clipped lesion fragments |
| `evaluate_dentx.py` | Run two-stage inference and common full-image evaluation |
| `evaluate_hybrid.py` | Fuse existing predictions and evaluate three ensembles |
| `prepare_segmentation.py` | Convert original lesion masks to YOLO segmentation polygons |
| `evaluate_segmentation.py` | Evaluate three full-image and two tiled segmentation checkpoints; export native metrics and original-resolution pixel overlap |

These scripts should be committed alongside the documentation from the existing local project. No claim is made that every historical script is included in this documentation package.

## Reproducing the experiments

Run commands from the project root with the environment activated. The original working directory was `F:\FYDP 2\1`; the commands below use absolute paths derived from the current root where necessary. Generated `data.yaml` files contain local absolute dataset paths: regenerate them or update those paths after moving the project. Many preparation scripts intentionally refuse to overwrite existing output folders. Do not rerun completed stages blindly; preserve previous runs.

### 1. Build and verify the corrected detection dataset

Extract the source archive into the project root, so the original `images`, `labels` and `annotations` directories are directly accessible.

```powershell
python prepare_dataset.py
python verify_dataset.py
python debug_annotations.py
python fix_dataset.py
```

Inspect the generated `fixed_preview` images. The corrected `data.yaml` must point to `yolo_dataset_fixed`, not the initial misaligned dataset.

### 2. Train the full-image detection baselines

The initial five-epoch YOLO26n run at 640 resolution was only a smoke test. For the main comparison, use the following common settings.

| Setting | Value |
|---|---|
| Maximum epochs / early stopping | 100 / 30 |
| Image size / batch | 1280 / 4 |
| Optimizer / initial learning rate | AdamW / 0.001 |
| Device / workers / seed | 0 / 0 / 42 |
| Deterministic / pretrained | True / True |
| Mosaic / scale / translate | 0 / 0.1 / 0.05 |
| HSV hue / saturation / value | 0 / 0 / 0.1 |

```powershell
$detectProject = Join-Path (Get-Location).Path "runs/detection"
$common = @("epochs=100", "imgsz=1280", "batch=4", "device=0", "workers=0", "seed=42", "deterministic=True", "optimizer=AdamW", "lr0=0.001", "patience=30", "mosaic=0", "scale=0.1", "translate=0.05", "hsv_h=0", "hsv_s=0", "hsv_v=0.1", "project=$detectProject")
yolo detect train model=yolo26n.pt data="yolo_dataset_fixed/data.yaml" @common name=yolo26n_1280_e100
yolo detect train model=yolov8n.pt data="yolo_dataset_fixed/data.yaml" @common name=yolov8n_1280_e100
yolo detect train model=yolov5nu.pt data="yolo_dataset_fixed/data.yaml" @common name=yolov5nu_1280_e100
```

YOLOv5nu is the Ultralytics YOLOv5u variant, not original YOLOv5. A full-image YOLO11n benchmark and controlled 640/960/1280 resolution study were planned; verified results are still missing from the supplied records.

### 3. Contrast enhancement (CLAHE)

Contrast Limited Adaptive Histogram Equalization improves local contrast while limiting amplification. The experiment uses `clipLimit=2.0` and `tileGridSize=(8,8)`. Image dimensions and normalized labels remain unchanged.

```powershell
python prepare_clahe.py
yolo detect train model=yolo26n.pt data="yolo_dataset_clahe/data.yaml" @common name=yolo26n_clahe_1280_e100
yolo detect train model=yolov8n.pt data="yolo_dataset_clahe/data.yaml" @common name=yolov8n_clahe_1280_e100
```

CLAHE was not selected for the main detector because it reduced mAP50 and recall for both tested architectures.

### 4. Overlapping image tiling

Panoramic radiographs are large relative to the lesions. Resizing an entire X-ray may erase small-object details. Tiling processes overlapping windows to preserve more local information, then maps detections back to the full image.

The recorded configuration uses tile size 1024 and overlap 25%, with model input size 1280. Native tiling was available in the recorded Ultralytics build.

```powershell
yolo detect train model=yolov8n.pt data="yolo_dataset_fixed/data.yaml" @common tile=1024 tile_overlap=0.25 name=yolov8n_tiled_1280_e100
yolo detect train model=yolo11n.pt data="yolo_dataset_fixed/data.yaml" @common tile=1024 tile_overlap=0.25 name=yolo11n_tiled_1280_e100
```

YOLOv8n and YOLO11n stopped after 67 and 71 epochs, respectively. Tiling increases the number of samples/optimization steps and inference workload. It is not an equal-compute comparison. YOLO26n tiling results were not supplied for verification.

### 5. Individual tooth localization

The original tooth annotations were inspected separately. Unlike the caries TXT boxes, tooth boxes appeared correctly aligned at the original scale (`SCALE = 1.0` in `prepare_teeth.py`).

```powershell
python inspect_teeth.py
# Inspect teeth_preview; confirm scale 1.0 in prepare_teeth.py.
python prepare_teeth.py
yolo detect train model=yolo26n.pt data="yolo_dataset_teeth/data.yaml" @common name=yolo26n_teeth_1280_e100
```

The actual successful checkpoint was saved to `runs/detection/yolo26n_teeth_1280_e100-2/weights/best.pt` because the original attempt failed before dataset creation. If reproducing from scratch, update the path in `evaluate_dentx.py` to match your successful run.

```powershell
yolo detect val model="runs/detection/yolo26n_teeth_1280_e100-2/weights/best.pt" data="yolo_dataset_teeth/data.yaml" imgsz=1280 batch=4 device=0 workers=0 split=val
```

### 6. Tooth ROI extraction and cleaning

`prepare_roi.py` uses **ground-truth tooth boxes** for training and crop-level validation. Each tooth box is padded by 25% of its width and height on each side, clipped to the full image, and cropped. Intersecting caries annotations are clipped and translated into crop-local coordinates. Empty label files represent crops without annotated lesions, not guaranteed healthy teeth.

```powershell
python prepare_roi.py
python prepare_roi_clean.py
```

The original ROI data contains 2,570 crops. Some labels were tiny fragments along crop edges. The cleaner rejects an entire crop whenever any intersecting lesion has less than 50% of its bounding-box area visible. This avoids leaving a known fragment unlabeled, but loses some useful training examples and lowers full-lesion coverage.

The clean dataset contains 1,869 training and 382 validation crops. Both versions preserve original image membership and omit the test split. `crop_metadata.csv` records source image and crop coordinates.

### 7. Train the ROI caries detector

```powershell
yolo detect train model=yolo26n.pt data="yolo_dataset_roi_clean/data.yaml" epochs=100 imgsz=640 batch=8 device=0 workers=0 seed=42 deterministic=True optimizer=AdamW lr0=0.001 patience=30 mosaic=0 scale=0.1 translate=0.05 hsv_h=0 hsv_s=0 hsv_v=0.1 "project=$detectProject" name=yolo26n_roi_clean_640_e100
```

The 640 input size and batch size 8 are deliberate changes for individual tooth crops. The resulting checkpoint is `runs/detection/yolo26n_roi_clean_640_e100/weights/best.pt`.

### 8. Integrate and evaluate the two-stage model

```powershell
python evaluate_dentx.py
```

The evaluation script:

1. Loads the tooth and ROI caries checkpoints.
2. Predicts tooth boxes from each full validation image at tooth confidence 0.25.
3. Extracts 25%-padded predicted regions, without using ground truth for inference.
4. Runs the ROI caries model at 640 input resolution with minimum confidence 0.001.
5. Adds each crop's original `(x, y)` offset to its predicted box coordinates.
6. Applies class-agnostic NMS (single caries class) at IoU 0.50 to suppress duplicates.
7. Evaluates full-image predictions against the 102 original validation lesions; also evaluates available full and tiled baseline checkpoints with the same custom AP implementation.

Outputs: `runs/dentx_two_stage_validation/{metrics.csv,per_image.csv,predictions.csv,previews/}`. Green boxes show dataset annotations, red boxes show predictions.

### 9. Evaluate hybrid/ensemble predictions

```powershell
python evaluate_hybrid.py
```

This script reuses the saved full-image predictions and imports evaluation functions from `evaluate_dentx.py`. It pools boxes from selected detectors and applies NMS at IoU 0.50, retaining original confidence scores. It does not retrain models or run GPU inference.

The tested combinations are YOLO11n tiled + ROI, YOLO11n tiled + YOLOv8n tiled, and all three combined. Outputs are under `runs/dentx_hybrid_validation/`.

### 10. Run the provisional main detector

The selected detector can generate predictions on the validation images (or appropriately authorized new OPG images) independently of the ROI branch.

```powershell
$predictionProject = Join-Path (Get-Location).Path "runs/predictions"
yolo detect predict model="runs/detection/yolo11n_tiled_1280_e100/weights/best.pt" source="yolo_dataset_fixed/images/val" imgsz=1280 tile=1024 tile_overlap=0.25 conf=0.25 device=0 save=True "project=$predictionProject" name=dentx_main_validation
```

This is a research inference example, not a clinical workflow. The displayed confidence score is not a diagnosis.

## Segmentation experiments

**Completed:** local dataset conversion, three full-image models, two tiled models and a common five-model validation comparison. Do not regenerate the dataset or overwrite existing checkpoints when continuing from this snapshot.

Object detection predicts rectangular boxes; instance segmentation predicts masks for individual lesion regions. The original binary masks provide the supervision for the current single-class caries segmentation task.

### 11. Prepare and verify segmentation labels

Run only if the generated dataset does not already exist:

```powershell
python prepare_segmentation.py
explorer ".\\yolo_dataset_seg\\previews"
```

The converter uses connected foreground regions, external contours and normalized polygon vertices:

```text
class_id x1 y1 x2 y2 x3 y3 ...
```

It preserves the 70 training and 15 validation images and does not process the reserved test images. Local preparation was confirmed: 449 training polygons, 102 validation polygons, eight training and one validation rectangular fallback for degenerate contours, and two training mask holes not encoded. `conversion_report.csv` records these approximations. The original masks are retained under `masks/train` and `masks/val` for pixel-level evaluation.

The generated directory contains `images/{train,val}`, `labels/{train,val}`, `masks/{train,val}`, `previews`, `data.yaml` and `conversion_report.csv`. An existing output directory raises `FileExistsError` deliberately to prevent accidental overwrites.

### 12. Train the full-image and tiled segmentation models

The five experiments used the following requested common settings (the full training logs for YOLO11n and YOLOv8n full-image models are not available in this documentation snapshot). `mask_ratio=2` preserves more mask detail than a larger downsampling ratio; `overlap_mask=False` keeps separate instance targets.

```powershell
$segProject = Join-Path (Get-Location).Path "runs/segmentation"
$segCommon = @("epochs=100", "imgsz=1280", "batch=4", "device=0", "workers=0", "seed=42", "deterministic=True", "optimizer=AdamW", "lr0=0.001", "patience=30", "mosaic=0", "scale=0.1", "translate=0.05", "hsv_h=0", "hsv_s=0", "hsv_v=0.1", "mask_ratio=2", "overlap_mask=False", "project=$segProject")
yolo segment train model=yolo26n-seg.pt data="yolo_dataset_seg/data.yaml" @segCommon name=yolo26n_seg_1280_e100
yolo segment train model=yolo11n-seg.pt data="yolo_dataset_seg/data.yaml" @segCommon name=yolo11n_seg_1280_e100
yolo segment train model=yolov8n-seg.pt data="yolo_dataset_seg/data.yaml" @segCommon name=yolov8n_seg_1280_e100
yolo segment train model=yolo26n-seg.pt data="yolo_dataset_seg/data.yaml" @segCommon tile=1024 tile_overlap=0.25 name=yolo26n_seg_tiled_1280_e100
yolo segment train model=yolo11n-seg.pt data="yolo_dataset_seg/data.yaml" @segCommon tile=1024 tile_overlap=0.25 name=yolo11n_seg_tiled_1280_e100
```

These commands are for reproduction, not the next action on the already-trained project. The installed Ultralytics 8.4.223 build accepted native segmentation tiling. The YOLO26n tiled training log reports 560 training tiles and 120 validation tiles from 70/15 original X-rays, with final validation reported over 15 original images and 102 lesion instances. Tiled training has more optimization steps per epoch, so this is not an equal-compute comparison.

### 13. Common segmentation evaluation

The updated `evaluate_segmentation.py` evaluates the five `best.pt` checkpoints under `runs/segmentation/`:

| Configuration | Run directory |
|---|---|
| YOLO26n-seg | `yolo26n_seg_1280_e100` |
| YOLO11n-seg | `yolo11n_seg_1280_e100` |
| YOLOv8n-seg | `yolov8n_seg_1280_e100` |
| YOLO26n-seg tiled | `yolo26n_seg_tiled_1280_e100` |
| YOLO11n-seg tiled | `yolo11n_seg_tiled_1280_e100` |

```powershell
python evaluate_segmentation.py
$latest = Get-ChildItem ".\\runs" -Directory -Filter "segmentation_evaluation_*" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Import-Csv "$($latest.FullName)\\metrics.csv" | Format-List
```

The evaluator uses native box/mask validation on the converted polygons, explicitly enables tiling for the two tiled models, and disables it for the three full-image models. For original-resolution binary pixel evaluation, it predicts at confidence 0.25 with `retina_masks=True`, unions the instance masks, verifies their dimensions and compares the union with the original binary mask. It computes per-image means (macro), pooled counts (micro), Dice, IoU, pixel precision and pixel recall. Empty union Dice/IoU is defined as 1; undefined pixel precision/recall is set to 0. Native AP and pixel metrics are different evaluation protocols.

Outputs under `runs/segmentation_evaluation_<timestamp>/` include `metrics.csv`, `per_image.csv`, `ranked_models.csv`, native validation plots and per-model masks/previews. Green pixels are overlap, red pixels are false positives and yellow pixels are missed annotations. The updated evaluator checks that tiled inference returns one merged result at the original mask resolution; a size mismatch is an error, not a reason to silently resize.

### Results and provisional decision

| Model | Mask AP50 | Mean Dice | Mean IoU | Micro Dice |
|---|---:|---:|---:|---:|
| YOLO26n-seg | 30.54% | 67.34% | 54.06% | 71.72% |
| YOLO11n-seg | 32.47% | 68.04% | 54.46% | 69.72% |
| YOLOv8n-seg | 29.63% | 65.37% | 50.93% | 67.14% |
| YOLO26n-seg tiled | **40.83%** | 66.97% | **55.05%** | 67.74% |
| YOLO11n-seg tiled | 39.01% | 61.36% | 47.65% | 62.42% |

Tiling increases mask AP50 for both architectures but reduces mean Dice and pooled Dice. YOLO26n tiled is the provisional main segmenter because instance localization and mean IoU are priorities; YOLO11n full and YOLO26n full remain useful alternatives. The selected tiled segmenter is not the winner on every metric. See [RESULTS.md](RESULTS.md) for the complete available breakdown and [segmentation_summary.csv](segmentation_summary.csv) for aggregate values in fraction units. The latest terminal output did not expose all tiled native metrics (including mask AP50–95); archive the actual full CSV privately and fill these gaps before final reporting.

## Next phase: classification

**Current stopping point:** the five segmentation configurations have been evaluated and a provisional model selected. Begin classification dataset selection rather than another YOLO training run.

The current 100-image dataset has one annotated disease class (caries); it cannot establish a multi-disease or severity classifier by itself. OPG V4, the Children's dental X-ray dataset and DENTEX are prior candidates to inspect, not confirmed choices. Before selecting any dataset:

1. Verify provenance, rights, annotation completeness, class definitions and label quality.
2. Identify the prediction unit (whole image, tooth or lesion) and whether labels are mutually exclusive or multi-label. For tooth-level integration, use appropriately labeled tooth crops, not arbitrary image-level diagnoses assigned to every crop.
3. Split by patient where identifiers permit, check duplicates and cross-dataset overlap, and keep an independent test set separate. Establish class counts and imbalance.
4. Train a transfer-learning baseline with EfficientNet-B0 and compare ResNet50 on the same data and appropriate settings. ImageNet initialization and 224-pixel input are proposed starting points, not recorded results.
5. Evaluate class-wise precision/recall/F1, macro-F1, confusion matrices and suitable AUC metrics. Choose the loss and threshold policy according to the actual task and validation data. Do not infer severity from lesion size alone.
6. Validate how classification is associated with detected teeth and lesions, including missed detections, disagreements and unsupported classes, before claiming an integrated system.

No classification training or results are confirmed in the current FYDP-2 workflow.

## Remaining roadmap

- [x] Environment setup and GPU smoke test
- [x] Detection data preparation and annotation correction
- [x] Verified full-image baselines, CLAHE and tiled comparisons
- [x] Individual tooth localization
- [x] ROI extraction, cleaning and second-stage training
- [x] Full-image two-stage integration and validation
- [x] Hybrid fusion and confidence threshold analysis
- [x] Prepare and verify local segmentation dataset
- [x] Train three full-image and two tiled segmentation configurations
- [x] Evaluate all five against converted polygons and original masks
- [x] Provisional segmentation model selection
- [ ] Archive complete latest native metrics and verify run configurations
- [ ] Inspect candidate classification datasets and choose task definition
- [ ] Expand data and verify patient-level splits and annotations
- [ ] Prepare appropriate disease/severity labels for classification
- [ ] Train EfficientNet and compare ResNet50 (DenseNet121 + CBAM is an earlier project candidate)
- [ ] Investigate explanation methods and confidence calibration
- [ ] Implement uncertainty/disagreement flags and dentist review
- [ ] Freeze the selected configuration; run independent test evaluation
- [ ] Integrate the final DentX research application

The current dataset has a single caries class; it does not establish a multiclass or severity classification dataset. Additional appropriately annotated data are required before those capabilities can be claimed.

## Limitations and responsible use

- Only 100 panoramic X-rays are available in the current experiment; 70 are used for training.
- Validation covers 15 images and 102 lesion regions. Repeated selection on this small split risks overfitting model-development decisions.
- Patient-level independence, near-duplicate removal, external validity, original annotation quality and source dataset licensing remain to be verified.
- The main detector misses 57 of 102 annotated validation lesions at the selected operating point; the higher-recall ensemble also produces substantially more false positives.
- Caries bounding boxes are mask-derived and may differ from the original supplied lesion annotations.
- ROI crops overlap and are not independent examples. Crop-level metrics cannot be compared directly with full-image lesion metrics.
- Segmentation conversion approximates nine tiny regions and omits two holes; pooled Dice is influenced by larger lesions, and AP and Dice need not rank models identically.
- Native tiled training increases computation; the full-image and tiled experiment timings are not standardized end-to-end deployment benchmarks.
- Model scores are uncalibrated; neither confidence nor mAP constitutes clinical diagnostic accuracy.
- The use of tiling, CLAHE, ROIs, segmentation or ensemble NMS is not in itself a claim of research novelty. Establish the contribution with literature review, controlled ablations and independent validation.

**Research use only.** DentX is not clinically validated and must not replace professional dental examination or diagnosis.

## GitHub and data management

Commit the source scripts, documentation, and approved aggregate results. The accompanying `.gitignore` excludes original radiographs, annotations, derived datasets, previews, environments, archives, model weights and local training outputs. It is a preventive aid, not a guarantee that no sensitive data are tracked.

Before publishing:

1. Verify dataset provenance, licensing, consent and permitted redistribution. Do not publish radiographs or annotations by default.
2. Review the applicable Ultralytics and pretrained-weight licensing terms before choosing a repository license or distributing checkpoints. No new license is asserted by this README.
3. Remove personal identifiers, credentials, local absolute paths in committed configs, and image-level clinical information from public outputs.
4. Check `git status` and `git diff --cached --name-only`; `.gitignore` does not untrack files already committed. If sensitive data were previously committed, resolve repository history and access before public release.
5. Preserve source code, experiment settings, permitted aggregate metrics and checkpoint identifiers for reproducibility. A full `pip freeze` and the actual experiment `args.yaml` files should be archived privately after reviewing their contents.

### Framework documentation

- [Ultralytics documentation](https://docs.ultralytics.com/)
- [PyTorch](https://pytorch.org/)
- [OpenCV](https://docs.opencv.org/)

Original dataset bibliographic citation, licensing details, research-paper references and final authorship/affiliation information should be verified by the project team before publication.
