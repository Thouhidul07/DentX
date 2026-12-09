
from pathlib import Path
import shutil
import cv2
import numpy as np
import yaml

# Project configuration

ROOT = Path(__file__).resolve().parent

MASK_DIR = ROOT / "labels"
OLD_DATASET = ROOT / "yolo_dataset"
NEW_DATASET = ROOT / "yolo_dataset_fixed"

PREVIEW_DIR = ROOT / "fixed_preview"

if NEW_DATASET.exists():
    raise FileExistsError(
        "yolo_dataset_fixed already exists. "
        "Rename it before running again."
    )

records = []
total_boxes = 0

# Preserve the existing train/val/test split

for split in ["train", "val", "test"]:

    images = sorted(
        (OLD_DATASET / "images" / split).glob("*.png")
    )

    if not images:
        raise ValueError(f"No images in {split}")

    for image_path in images:

        image = cv2.imread(str(image_path))

        mask_path = MASK_DIR / image_path.name

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_UNCHANGED
        )

        if image is None or mask is None:
            raise ValueError(
                f"Cannot read image or mask: {image_path.name}"
            )

        h, w = image.shape[:2]

        # Verify that the mask is grayscale

        if mask.ndim == 3:

            if not (
                np.array_equal(mask[:, :, 0], mask[:, :, 1])
                and np.array_equal(mask[:, :, 0], mask[:, :, 2])
            ):
                raise ValueError(
                    f"Unexpected color mask: {mask_path.name}"
                )

            mask = mask[:, :, 0]

        # Verify binary mask values

        values = set(np.unique(mask).tolist())

        if not (
            values.issubset({0, 1})
            or values.issubset({0, 255})
        ):
            raise ValueError(
                f"Unexpected mask values in {mask_path.name}: "
                f"{values}"
            )

        binary_mask = (mask > 0).astype(np.uint8)

        if binary_mask.mean() > 0.5:
            raise ValueError(
                f"Check mask background: {mask_path.name}"
            )

        mh, mw = binary_mask.shape

        # Validate spatial dimensions

        if (mh, mw) != (h, w):

            ratio_error = abs(
                (mw / mh) / (w / h) - 1
            )

            if ratio_error > 0.01:
                raise ValueError(
                    f"Image/mask aspect ratio mismatch: "
                    f"{image_path.name}"
                )

            print(
                f"Warning: {image_path.name} "
                f"image={w}x{h}, mask={mw}x{mh}"
            )

        # Extract connected lesion regions

        n, components, stats, centers = (
            cv2.connectedComponentsWithStats(
                binary_mask,
                connectivity=8
            )
        )

        yolo_labels = []
        boxes = []

        # Component 0 is background

        for i in range(1, n):

            x, y, bw, bh, area = stats[i]

            # Normalize using mask dimensions

            xc = (x + bw / 2) / mw
            yc = (y + bh / 2) / mh

            box_width = bw / mw
            box_height = bh / mh

            yolo_labels.append(
                f"0 {xc:.8f} {yc:.8f} "
                f"{box_width:.8f} {box_height:.8f}"
            )

            boxes.append((
                round(x * w / mw),
                round(y * h / mh),
                round((x + bw) * w / mw),
                round((y + bh) * h / mh)
            ))

            total_boxes += 1

        records.append((
            split,
            image_path,
            yolo_labels,
            boxes
        ))

# Create the corrected dataset

PREVIEW_DIR.mkdir(exist_ok=True)

for split in ["train", "val", "test"]:

    image_output = NEW_DATASET / "images" / split
    label_output = NEW_DATASET / "labels" / split

    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)

    split_records = [
        record for record in records
        if record[0] == split
    ]

    split_boxes = 0

    for index, record in enumerate(split_records):

        _, image_path, labels, boxes = record

        shutil.copy2(
            image_path,
            image_output / image_path.name
        )

        label_path = (
            label_output / f"{image_path.stem}.txt"
        )

        label_path.write_text(
            "\n".join(labels),
            encoding="utf-8"
        )

        split_boxes += len(labels)

        # Generate training previews

        if split == "train" and index < 10:

            preview = cv2.imread(str(image_path))

            for x1, y1, x2, y2 in boxes:

                cv2.rectangle(
                    preview,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

            cv2.imwrite(
                str(PREVIEW_DIR / image_path.name),
                preview
            )

    print(
        f"{split}: {len(split_records)} images, "
        f"{split_boxes} bounding boxes"
    )

# Create YOLO configuration

config = {
    "path": NEW_DATASET.resolve().as_posix(),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "nc": 1,
    "names": {0: "caries"}
}

with open(NEW_DATASET / "data.yaml", "w") as file:
    yaml.safe_dump(config, file, sort_keys=False)

print("\nTotal images:", len(records))
print("Total bounding boxes:", total_boxes)

print("\nCorrected dataset preparation completed!")
print("Dataset:", NEW_DATASET)
print("Previews:", PREVIEW_DIR)
