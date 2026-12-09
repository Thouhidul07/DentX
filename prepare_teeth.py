
from pathlib import Path
import shutil
import cv2
import yaml
import math

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "yolo_dataset_fixed"
ANNOTATIONS = ROOT / "annotations" / "bboxes_teeth"
OUTPUT = ROOT / "yolo_dataset_teeth"
PREVIEW = ROOT / "teeth_verified_preview"

# Set this ONLY after checking the previous previews.
SCALE = 1.0  # Change to 1.0 or 2.0

if SCALE not in (1.0, 2.0):
    raise ValueError("Verify and set the coordinate scale first.")

if OUTPUT.exists():
    raise FileExistsError("Tooth dataset already exists.")

records = []
total_boxes = 0

# Read annotations and validate coordinates

for split in ["train", "val", "test"]:

    images = sorted(
        (SOURCE / "images" / split).glob("*.png")
    )

    if not images:
        raise ValueError(f"No images found in {split}")

    for image_path in images:

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Cannot read {image_path}")

        h, w = image.shape[:2]

        annotation = (
            ANNOTATIONS / f"{image_path.stem}.txt"
        )

        if not annotation.exists():
            raise FileNotFoundError(annotation)

        labels = []
        boxes = []

        for line in annotation.read_text().splitlines():

            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 4:
                raise ValueError(
                    f"Invalid annotation: {annotation}"
                )

            x1, y1, x2, y2 = [
                float(v) * SCALE for v in parts
            ]

            if not all(math.isfinite(v) for v in
                       [x1, y1, x2, y2]):
                raise ValueError("Non-finite coordinates")

            if not (
                0 <= x1 < x2 <= w
                and 0 <= y1 < y2 <= h
            ):
                raise ValueError(
                    f"Invalid box in {annotation.name}: {line}"
                )

            xc = ((x1 + x2) / 2) / w
            yc = ((y1 + y2) / 2) / h

            bw = (x2 - x1) / w
            bh = (y2 - y1) / h

            labels.append(
                f"0 {xc:.8f} {yc:.8f} "
                f"{bw:.8f} {bh:.8f}"
            )

            boxes.append((x1, y1, x2, y2))

        if not labels:
            raise ValueError(
                f"No tooth annotations: {image_path.name}"
            )

        records.append(
            (split, image_path, labels, boxes)
        )

        total_boxes += len(labels)

# Create dataset

PREVIEW.mkdir(exist_ok=True)

for split in ["train", "val", "test"]:

    image_output = OUTPUT / "images" / split
    label_output = OUTPUT / "labels" / split

    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)

    items = [r for r in records if r[0] == split]

    split_boxes = 0

    for index, record in enumerate(items):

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

        # Generate training and validation previews

        if split != "test" and index < 10:

            preview = cv2.imread(str(image_path))

            for x1, y1, x2, y2 in boxes:

                cv2.rectangle(
                    preview,
                    (round(x1), round(y1)),
                    (round(x2), round(y2)),
                    (0, 255, 0),
                    2
                )

            cv2.imwrite(
                str(PREVIEW /
                    f"{split}_{image_path.name}"),
                preview
            )

    print(
        f"{split}: {len(items)} images, "
        f"{split_boxes} teeth"
    )

# YOLO configuration

config = {
    "path": OUTPUT.resolve().as_posix(),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "nc": 1,
    "names": {0: "tooth"}
}

with open(OUTPUT / "data.yaml", "w") as file:
    yaml.safe_dump(config, file, sort_keys=False)

print("\nTotal images:", len(records))
print("Total tooth bounding boxes:", total_boxes)
print("Tooth dataset preparation completed!")
print("Dataset:", OUTPUT)
print("Previews:", PREVIEW)
