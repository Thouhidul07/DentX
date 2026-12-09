
from pathlib import Path
import shutil
import random
import cv2
import yaml

# 1. Project configuration

ROOT = Path(__file__).resolve().parent

IMAGE_DIR = ROOT / "images"
ANNOTATION_DIR = ROOT / "annotations" / "bboxes_caries"
OUTPUT_DIR = ROOT / "yolo_dataset"

SEED = 42
random.seed(SEED)

# 2. Collect and match files

images = sorted(IMAGE_DIR.glob("*.png"))

image_ids = {p.stem for p in images}
annotation_ids = {
    p.stem for p in ANNOTATION_DIR.glob("*.txt")
}

missing = image_ids - annotation_ids
unmatched = annotation_ids - image_ids

print("Total images:", len(images))
print("Total annotation files:", len(annotation_ids))

if not images:
    raise ValueError("No images found.")

if missing or unmatched:
    raise ValueError(
        f"Missing annotations: {missing}\n"
        f"Unmatched annotations: {unmatched}"
    )

# Prevent accidental overwriting

if OUTPUT_DIR.exists():
    raise FileExistsError(
        "yolo_dataset already exists. "
        "Rename it before running again."
    )

# 3. Convert bounding boxes to YOLO format

records = []
total_boxes = 0

for image_path in images:

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read {image_path}")

    height, width = image.shape[:2]

    annotation_path = (
        ANNOTATION_DIR / f"{image_path.stem}.txt"
    )

    yolo_labels = []

    with open(annotation_path, "r") as file:

        for line in file:

            if not line.strip():
                continue

            xmin, ymin, xmax, ymax = map(
                float, line.split()
            )

            # Validate coordinates

            if not (
                0 <= xmin < xmax <= width
                and 0 <= ymin < ymax <= height
            ):
                raise ValueError(
                    f"Invalid box in {annotation_path}: "
                    f"{line.strip()}"
                )

            # Convert to normalized YOLO coordinates

            x_center = (xmin + xmax) / (2 * width)
            y_center = (ymin + ymax) / (2 * height)

            box_width = (xmax - xmin) / width
            box_height = (ymax - ymin) / height

            class_id = 0

            yolo_labels.append(
                f"{class_id} "
                f"{x_center:.8f} "
                f"{y_center:.8f} "
                f"{box_width:.8f} "
                f"{box_height:.8f}"
            )

            total_boxes += 1

    records.append((image_path, yolo_labels))

# 4. Split the dataset

random.shuffle(records)

total = len(records)

train_end = int(total * 0.70)
val_end = train_end + int(total * 0.15)

splits = {
    "train": records[:train_end],
    "val": records[train_end:val_end],
    "test": records[val_end:]
}

# 5. Create YOLO dataset folders

for split, items in splits.items():

    image_output = OUTPUT_DIR / "images" / split
    label_output = OUTPUT_DIR / "labels" / split

    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)

    for image_path, yolo_labels in items:

        shutil.copy2(
            image_path,
            image_output / image_path.name
        )

        output_label = (
            label_output / f"{image_path.stem}.txt"
        )

        output_label.write_text(
            "\n".join(yolo_labels),
            encoding="utf-8"
        )

    print(f"{split}: {len(items)} images")

# 6. Generate data.yaml

config = {
    "path": OUTPUT_DIR.resolve().as_posix(),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "nc": 1,
    "names": {0: "caries"}
}

with open(OUTPUT_DIR / "data.yaml", "w") as file:
    yaml.safe_dump(config, file, sort_keys=False)

print("\nTotal bounding boxes:", total_boxes)
print("Dataset preparation completed!")
print("Dataset location:", OUTPUT_DIR)
