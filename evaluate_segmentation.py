
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
import cv2
import numpy as np
import csv
import torch

# ==========================================
# Configuration
# ==========================================

ROOT = Path(__file__).resolve().parent

DATASET = ROOT / "yolo_dataset_seg"
IMAGES = DATASET / "images" / "val"
MASKS = DATASET / "masks" / "val"

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT = (
    ROOT / "runs" /
    f"segmentation_evaluation_{STAMP}"
)

IMG_SIZE = 1280
CONFIDENCE = 0.25
DEVICE = 0

TILE_SIZE = 1024
TILE_OVERLAP = 0.25

# ==========================================
# Model checkpoints
# ==========================================

MODELS = {
    "YOLO26n-seg": (
        ROOT / "runs/segmentation/"
        "yolo26n_seg_1280_e100/weights/best.pt"
    ),

    "YOLO11n-seg": (
        ROOT / "runs/segmentation/"
        "yolo11n_seg_1280_e100/weights/best.pt"
    ),

    "YOLOv8n-seg": (
        ROOT / "runs/segmentation/"
        "yolov8n_seg_1280_e100/weights/best.pt"
    ),

    "YOLO26n-seg-tiled": (
        ROOT / "runs/segmentation/"
        "yolo26n_seg_tiled_1280_e100/weights/best.pt"
    ),

    "YOLO11n-seg-tiled": (
        ROOT / "runs/segmentation/"
        "yolo11n_seg_tiled_1280_e100/weights/best.pt"
    )
}


# ==========================================
# Metric calculation
# ==========================================

def calculate_metrics(tp, fp, fn):

    dice_den = 2 * tp + fp + fn
    iou_den = tp + fp + fn

    return {
        "dice": (
            2 * tp / dice_den
            if dice_den else 1.0
        ),

        "iou": (
            tp / iou_den
            if iou_den else 1.0
        ),

        "pixel_precision": (
            tp / (tp + fp)
            if tp + fp else 0.0
        ),

        "pixel_recall": (
            tp / (tp + fn)
            if tp + fn else 0.0
        )
    }


# ==========================================
# CSV export function
# ==========================================

def write_csv(path, rows):

    if not rows:
        return

    fields = list(dict.fromkeys(
        key for row in rows for key in row
    ))

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


# ==========================================
# Validate dataset and environment
# ==========================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU not available.")

if not (DATASET / "data.yaml").exists():
    raise FileNotFoundError(
        "Segmentation data.yaml not found."
    )

images = sorted(IMAGES.glob("*.png"))

if len(images) != 15:
    raise ValueError(
        f"Expected 15 validation images, "
        f"found {len(images)}"
    )

for image_path in images:

    mask_path = MASKS / image_path.name

    if not mask_path.exists():
        raise FileNotFoundError(mask_path)


OUTPUT.mkdir(
    parents=True,
    exist_ok=False
)

summary = []
all_image_results = []
skipped_models = []

print("\n" + "=" * 70)
print("DentX SEGMENTATION EVALUATION")
print("=" * 70)

print("Validation images:", len(images))
print("Input resolution:", IMG_SIZE)
print("Pixel evaluation confidence:", CONFIDENCE)
print("GPU:", torch.cuda.get_device_name(0))
print("Output folder:", OUTPUT)


# ==========================================
# Evaluate each segmentation model
# ==========================================

for model_name, weights in MODELS.items():

    print("\n" + "=" * 70)
    print("Evaluating:", model_name)
    print("=" * 70)

    # Check checkpoint availability

    if not weights.exists():

        print("SKIPPED: Checkpoint not found.")
        print(weights)

        skipped_models.append(model_name)

        continue

    # ======================================
    # Load model and configure tiling
    # ======================================

    model = YOLO(str(weights))

    is_tiled = model_name.endswith("-tiled")

    tile_size = (
        TILE_SIZE if is_tiled else False
    )

    print("Checkpoint:", weights)

    print(
        "Method:",
        "Tiled segmentation"
        if is_tiled
        else "Full-image segmentation"
    )

    print("Tile size:", tile_size)

    if is_tiled:
        print("Tile overlap:", TILE_OVERLAP)

    # ======================================
    # Native Ultralytics validation
    # ======================================

    validation = model.val(
        data=str(DATASET / "data.yaml"),
        imgsz=IMG_SIZE,
        batch=4,
        device=DEVICE,
        workers=0,
        split="val",
        mask_ratio=2,
        overlap_mask=False,
        tile=tile_size,
        tile_overlap=TILE_OVERLAP,
        plots=True,
        project=str(
            OUTPUT / "native_validation"
        ),
        name=model_name
    )

    native_metrics = {
        key: float(value)
        for key, value
        in validation.results_dict.items()
    }

    # Record native validation speed

    speed = getattr(
        validation,
        "speed",
        {}
    ) or {}

    preprocess_ms = float(
        speed.get("preprocess", 0.0) or 0.0
    )

    inference_ms = float(
        speed.get("inference", 0.0) or 0.0
    )

    postprocess_ms = float(
        speed.get("postprocess", 0.0) or 0.0
    )

    total_speed_ms = (
        preprocess_ms
        + inference_ms
        + postprocess_ms
    ) if all(
        speed.get(k) is not None
        for k in ("preprocess", "inference", "postprocess")
    ) else None

    # ======================================
    # Create output directories
    # ======================================

    model_output = OUTPUT / model_name

    preview_dir = (
        model_output / "previews"
    )

    predicted_dir = (
        model_output / "predicted_masks"
    )

    preview_dir.mkdir(parents=True)
    predicted_dir.mkdir(parents=True)

    model_rows = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    # ======================================
    # Evaluate original-resolution masks
    # ======================================

    for image_path in images:

        image = cv2.imread(
            str(image_path)
        )

        gt = cv2.imread(
            str(MASKS / image_path.name),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None or gt is None:

            raise ValueError(
                f"Cannot read {image_path.name}"
            )

        h, w = image.shape[:2]

        if gt.shape != (h, w):

            raise ValueError(
                f"Ground-truth mask size mismatch: "
                f"{image_path.name}"
            )

        # Convert ground truth to binary mask

        gt = gt > 0

        # ==================================
        # Run segmentation prediction
        # ==================================

        results = model.predict(
            source=image,
            imgsz=IMG_SIZE,
            conf=CONFIDENCE,
            device=DEVICE,
            retina_masks=True,
            tile=tile_size,
            tile_overlap=TILE_OVERLAP,
            verbose=False
        )

        # Tiled inference must return one
        # merged result for the original image.

        if len(results) != 1:

            raise RuntimeError(
                f"{model_name}: expected one "
                f"merged result for "
                f"{image_path.name}, "
                f"received {len(results)}"
            )

        result = results[0]

        prediction = np.zeros(
            (h, w),
            dtype=bool
        )

        detected_instances = (
            len(result.boxes)
            if result.boxes is not None
            else 0
        )

        # ==================================
        # Combine individual lesion masks
        # ==================================

        if result.masks is not None:

            mask_data = result.masks.data

            if len(mask_data) > 0:

                # Verify original resolution

                if tuple(
                    mask_data.shape[-2:]
                ) != (h, w):

                    raise ValueError(
                        f"Predicted mask size "
                        f"mismatch for {model_name}: "
                        f"{image_path.name}. "
                        f"Expected {(h, w)}, "
                        f"received "
                        f"{tuple(mask_data.shape[-2:])}"
                    )

                prediction = (
                    (mask_data > 0.5)
                    .any(dim=0)
                    .cpu()
                    .numpy()
                )

            del mask_data

        # ==================================
        # Calculate pixel-level counts
        # ==================================

        tp = int(np.count_nonzero(
            prediction & gt
        ))

        fp = int(np.count_nonzero(
            prediction & ~gt
        ))

        fn = int(np.count_nonzero(
            ~prediction & gt
        ))

        total_tp += tp
        total_fp += fp
        total_fn += fn

        scores = calculate_metrics(
            tp,
            fp,
            fn
        )

        # ==================================
        # Save per-image metrics
        # ==================================

        row = {
            "model": model_name,

            "method": (
                "tiled"
                if is_tiled
                else "full_image"
            ),

            "image": image_path.name,

            "detected_instances": (
                detected_instances
            ),

            "tp_pixels": tp,

            "fp_pixels": fp,

            "fn_pixels": fn,

            "predicted_pixels": int(
                prediction.sum()
            ),

            "ground_truth_pixels": int(
                gt.sum()
            ),

            **scores
        }

        model_rows.append(row)
        all_image_results.append(row)

        # ==================================
        # Save binary predicted mask
        # ==================================

        saved = cv2.imwrite(
            str(
                predicted_dir /
                image_path.name
            ),
            prediction.astype(np.uint8) * 255
        )

        if not saved:
            raise IOError(
                f"Failed to save mask: "
                f"{image_path.name}"
            )

        # ==================================
        # Generate comparison visualization
        # ==================================
        #
        # Green  = correct lesion pixels
        # Red    = false-positive pixels
        # Yellow = missed lesion pixels
        #
        # ==================================

        overlay = image.copy()

        overlay[
            prediction & gt
        ] = (0, 255, 0)

        overlay[
            prediction & ~gt
        ] = (0, 0, 255)

        overlay[
            ~prediction & gt
        ] = (0, 255, 255)

        preview = cv2.addWeighted(
            image,
            0.55,
            overlay,
            0.45,
            0
        )

        saved = cv2.imwrite(
            str(
                preview_dir /
                image_path.name
            ),
            preview
        )

        if not saved:
            raise IOError(
                f"Failed to save preview: "
                f"{image_path.name}"
            )

        # Print individual image results

        print(
            f"{image_path.name} | "
            f"Instances={detected_instances} | "
            f"Dice={scores['dice']:.4f} | "
            f"IoU={scores['iou']:.4f}"
        )

        del result
        del results

    # ======================================
    # Micro metrics
    # ======================================
    #
    # Calculate metrics using pooled pixels
    # across all validation images.
    #
    # ======================================

    micro = calculate_metrics(
        total_tp,
        total_fp,
        total_fn
    )

    # ======================================
    # Macro metrics
    # ======================================
    #
    # Calculate the average of the individual
    # metrics from all validation images.
    #
    # ======================================

    macro = {

        f"mean_{key}": float(np.mean([
            row[key]
            for row in model_rows
        ]))

        for key in [
            "dice",
            "iou",
            "pixel_precision",
            "pixel_recall"
        ]
    }

    # ======================================
    # Final model summary
    # ======================================

    model_summary = {

        "model": model_name,

        "method": (
            "tiled"
            if is_tiled
            else "full_image"
        ),

        "checkpoint": str(
            weights.relative_to(ROOT)
        ),

        "validation_images": len(images),

        "confidence": CONFIDENCE,

        "input_size": IMG_SIZE,

        "tile_size": (
            TILE_SIZE if is_tiled else 0
        ),

        "tile_overlap": (
            TILE_OVERLAP if is_tiled else 0
        ),

        **native_metrics,

        **macro,

        **{
            f"micro_{key}": value
            for key, value
            in micro.items()
        },

        "tp_pixels": total_tp,

        "fp_pixels": total_fp,

        "fn_pixels": total_fn,

        "preprocess_ms": (
            preprocess_ms
            if speed.get("preprocess") is not None
            else None
        ),

        "inference_ms": (
            inference_ms
            if speed.get("inference") is not None
            else None
        ),

        "postprocess_ms": (
            postprocess_ms
            if speed.get("postprocess") is not None
            else None
        ),

        "total_speed_ms": total_speed_ms
    }

    summary.append(model_summary)

    # ======================================
    # Export model-specific results
    # ======================================

    write_csv(
        model_output / "per_image.csv",
        model_rows
    )

    # ======================================
    # Save combined results incrementally
    # ======================================

    write_csv(
        OUTPUT / "metrics.csv",
        summary
    )

    write_csv(
        OUTPUT / "per_image.csv",
        all_image_results
    )

    # ======================================
    # Print complete model results
    # ======================================

    print("\n" + "-" * 70)
    print("FINAL RESULTS:", model_name)
    print("-" * 70)

    for key, value in model_summary.items():

        if isinstance(value, float):

            print(
                f"{key}: {value:.4f}"
            )

        else:

            print(
                f"{key}: {value}"
            )

    # Release GPU memory

    del validation
    del model

    torch.cuda.empty_cache()


# ==========================================
# Final comparison
# ==========================================

if not summary:

    raise RuntimeError(
        "No trained segmentation models found."
    )

print("\n" + "=" * 100)
print("DentX FINAL SEGMENTATION COMPARISON")
print("=" * 100)

ranked_models = sorted(
    summary,
    key=lambda x: x["mean_dice"],
    reverse=True
)

for rank, row in enumerate(
    ranked_models,
    start=1
):

    print(
        f"{rank}. "
        f"{row['model']:20s} | "
        f"Mask AP50: "
        f"{row.get('metrics/mAP50(M)', 0):.4f} | "
        f"Mask AP50-95: "
        f"{row.get('metrics/mAP50-95(M)', 0):.4f} | "
        f"Mean Dice: "
        f"{row['mean_dice']:.4f} | "
        f"Mean IoU: "
        f"{row['mean_iou']:.4f} | "
        f"Micro Dice: "
        f"{row['micro_dice']:.4f}"
    )


# ==========================================
# Identify leading models by metric
# ==========================================

print("\n" + "=" * 70)
print("BEST PERFORMING MODELS BY METRIC")
print("=" * 70)

comparison_metrics = {

    "Best Box mAP50": (
        "metrics/mAP50(B)"
    ),

    "Best Box mAP50-95": (
        "metrics/mAP50-95(B)"
    ),

    "Best Mask mAP50": (
        "metrics/mAP50(M)"
    ),

    "Best Mask mAP50-95": (
        "metrics/mAP50-95(M)"
    ),

    "Best Mean Dice": (
        "mean_dice"
    ),

    "Best Mean IoU": (
        "mean_iou"
    ),

    "Best Micro Dice": (
        "micro_dice"
    ),

    "Best Pixel Precision": (
        "mean_pixel_precision"
    ),

    "Best Pixel Recall": (
        "mean_pixel_recall"
    )
}

for metric_name, metric_key in (
    comparison_metrics.items()
):

    candidates = [
        row for row in summary
        if metric_key in row
    ]

    if not candidates:
        continue

    best = max(
        candidates,
        key=lambda x: x[metric_key]
    )

    print(
        f"{metric_name}: "
        f"{best['model']} "
        f"({best[metric_key]:.4f})"
    )

# Find fastest inference model

speed_candidates = [
    row for row in summary
    if row["inference_ms"] is not None
    and row["inference_ms"] > 0
]

if speed_candidates:

    fastest = min(
        speed_candidates,
        key=lambda x: x["inference_ms"]
    )

    print(
        "Fastest Inference: "
        f"{fastest['model']} "
        f"({fastest['inference_ms']:.2f} ms)"
    )

# Save ranked comparison

write_csv(
    OUTPUT / "ranked_models.csv",
    ranked_models
)

# ==========================================
# Final status
# ==========================================

print("\n" + "=" * 70)
print("EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 70)

print(
    "Models evaluated:",
    len(summary),
    "/",
    len(MODELS)
)

if skipped_models:

    print("\nMissing checkpoints:")

    for name in skipped_models:
        print("-", name)

print("\nResults folder:")
print(OUTPUT)

print("\nGenerated files:")
print("metrics.csv")
print("per_image.csv")
print("ranked_models.csv")

print("\nIndependent test dataset was not used.")
