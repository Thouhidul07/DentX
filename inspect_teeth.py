
from pathlib import Path
import cv2
import math
from collections import Counter

ROOT = Path(__file__).resolve().parent

ANNOTATIONS = ROOT / "annotations" / "bboxes_teeth"
DATASET = ROOT / "yolo_dataset_fixed"
PREVIEW = ROOT / "teeth_preview"

PREVIEW.mkdir(exist_ok=True)

files = sorted(ANNOTATIONS.glob("*.txt"))

if not files:
    raise ValueError("No tooth annotation files found.")

print("Total tooth annotation files:", len(files))

# Inspect annotation format

formats = Counter()
total_rows = 0

for file in files:

    for line in file.read_text().splitlines():

        if line.strip():
            formats[len(line.split())] += 1
            total_rows += 1

print("Total annotation rows:", total_rows)
print("Annotation column counts:", dict(formats))

# Use training images for visual inspection

images = sorted(
    (DATASET / "images" / "train").glob("*.png")
)

if not images:
    raise ValueError("No training images found.")

for image_path in images[:5]:

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read {image_path}")

    h, w = image.shape[:2]

    label_path = (
        ANNOTATIONS / f"{image_path.stem}.txt"
    )

    if not label_path.exists():
        print("Missing annotation:", label_path.name)
        continue

    lines = [
        line for line in label_path.read_text().splitlines()
        if line.strip()
    ]

    print("\nImage:", image_path.name)
    print("Resolution:", w, "x", h)
    print("Annotation rows:", len(lines))
    print("First 3 annotations:")

    for line in lines[:3]:
        print(line)

    boxes = []

    for line in lines:

        parts = line.split()

        if len(parts) != 4:
            print("Unsupported annotation:", line)
            continue

        try:
            box = list(map(float, parts))
        except ValueError:
            continue

        if all(math.isfinite(v) for v in box):
            boxes.append(box)

    if not boxes:
        continue

    # Test two possible coordinate scales.
    # These are diagnostic previews only.

    for scale in [1, 2]:

        preview = image.copy()
        valid = 0
        invalid = 0

        for box in boxes:

            x1, y1, x2, y2 = [
                round(v * scale) for v in box
            ]

            if not (
                0 <= x1 < x2 <= w
                and 0 <= y1 < y2 <= h
            ):
                invalid += 1
                continue

            cv2.rectangle(
                preview,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            valid += 1

        output_path = (
            PREVIEW /
            f"{image_path.stem}_scale{scale}.png"
        )

        cv2.imwrite(str(output_path), preview)

        print(
            f"Scale {scale}: "
            f"{valid} valid, {invalid} invalid boxes"
        )

print("\nTooth annotation inspection completed!")
print("Previews:", PREVIEW)
