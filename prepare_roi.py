
from pathlib import Path
import cv2
import math
import yaml
import csv

# Project configuration

ROOT = Path(__file__).resolve().parent

TEETH = ROOT / "yolo_dataset_teeth"
CARIES = ROOT / "yolo_dataset_fixed"

OUTPUT = ROOT / "yolo_dataset_roi"
PREVIEW = ROOT / "roi_preview"

PADDING = 0.25

if not (TEETH / "data.yaml").exists():
    raise FileNotFoundError("Tooth dataset not found.")

if not (CARIES / "data.yaml").exists():
    raise FileNotFoundError("Caries dataset not found.")

if OUTPUT.exists():
    raise FileExistsError("ROI dataset already exists.")

PREVIEW.mkdir(exist_ok=True)


# Convert YOLO labels to pixel coordinates

def read_boxes(label_path, w, h):

    boxes = []

    for line in label_path.read_text().splitlines():

        if not line.strip():
            continue

        cls, xc, yc, bw, bh = map(float, line.split())

        x1 = max(0, (xc - bw / 2) * w)
        y1 = max(0, (yc - bh / 2) * h)
        x2 = min(w, (xc + bw / 2) * w)
        y2 = min(h, (yc + bh / 2) * h)

        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid box: {label_path}")

        boxes.append((x1, y1, x2, y2))

    return boxes


total_crops = 0
total_positive = 0
total_negative = 0

metadata = []


# Process training and validation datasets

for split in ["train", "val"]:

    image_dir = CARIES / "images" / split

    output_images = OUTPUT / "images" / split
    output_labels = OUTPUT / "labels" / split

    output_images.mkdir(parents=True)
    output_labels.mkdir(parents=True)

    images = sorted(image_dir.glob("*.png"))

    if not images:
        raise ValueError(f"No images found in {split}")

    crop_count = 0
    positive_count = 0
    negative_count = 0

    original_lesions = 0
    covered_lesions = 0
    full_coverage = 0

    for image_path in images:

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Cannot read {image_path}")

        h, w = image.shape[:2]

        tooth_path = (
            TEETH / "labels" / split /
            f"{image_path.stem}.txt"
        )

        caries_path = (
            CARIES / "labels" / split /
            f"{image_path.stem}.txt"
        )

        tooth_boxes = read_boxes(tooth_path, w, h)
        caries_boxes = read_boxes(caries_path, w, h)

        original_lesions += len(caries_boxes)

        covered = set()
        fully_covered = set()

        for index, tooth in enumerate(tooth_boxes):

            tx1, ty1, tx2, ty2 = tooth

            pad_x = (tx2 - tx1) * PADDING
            pad_y = (ty2 - ty1) * PADDING

            # Crop tooth with surrounding context

            x1 = max(0, math.floor(tx1 - pad_x))
            y1 = max(0, math.floor(ty1 - pad_y))

            x2 = min(w, math.ceil(tx2 + pad_x))
            y2 = min(h, math.ceil(ty2 + pad_y))

            crop = image[y1:y2, x1:x2].copy()

            if crop.size == 0:
                continue

            ch, cw = crop.shape[:2]

            labels = []
            preview_boxes = []

            # Find caries inside the tooth crop

            for lesion_id, lesion in enumerate(caries_boxes):

                lx1, ly1, lx2, ly2 = lesion

                ix1 = max(x1, lx1)
                iy1 = max(y1, ly1)
                ix2 = min(x2, lx2)
                iy2 = min(y2, ly2)

                if ix2 <= ix1 or iy2 <= iy1:
                    continue

                covered.add(lesion_id)

                if (
                    x1 <= lx1 and y1 <= ly1
                    and x2 >= lx2 and y2 >= ly2
                ):
                    fully_covered.add(lesion_id)

                # Convert to crop coordinates

                cx1 = ix1 - x1
                cy1 = iy1 - y1
                cx2 = ix2 - x1
                cy2 = iy2 - y1

                # Normalize for YOLO

                xc = (cx1 + cx2) / (2 * cw)
                yc = (cy1 + cy2) / (2 * ch)

                bw = (cx2 - cx1) / cw
                bh = (cy2 - cy1) / ch

                labels.append(
                    f"0 {xc:.8f} {yc:.8f} "
                    f"{bw:.8f} {bh:.8f}"
                )

                preview_boxes.append(
                    (cx1, cy1, cx2, cy2)
                )

            filename = (
                f"{image_path.stem}_tooth_{index:02d}"
            )

            # Save cropped image

            if not cv2.imwrite(
                str(output_images / f"{filename}.png"),
                crop
            ):
                raise IOError(f"Cannot save {filename}")

            # Save YOLO labels

            label_path = output_labels / f"{filename}.txt"

            label_path.write_text(
                "\n".join(labels),
                encoding="utf-8"
            )

            crop_count += 1

            if labels:
                positive_count += 1
            else:
                negative_count += 1

            # Store original crop coordinates

            metadata.append([
                split,
                filename,
                image_path.name,
                x1, y1, x2, y2,
                len(labels)
            ])

            # Generate preview images

            save_preview = (
                split == "train"
                and (
                    (labels and positive_count <= 20)
                    or
                    (not labels and negative_count <= 10)
                )
            )

            if save_preview:

                preview = crop.copy()

                for box in preview_boxes:

                    a, b, c, d = map(round, box)

                    cv2.rectangle(
                        preview,
                        (a, b),
                        (c, d),
                        (0, 255, 0),
                        2
                    )

                status = (
                    "positive" if labels else "negative"
                )

                cv2.imwrite(
                    str(
                        PREVIEW /
                        f"{status}_{filename}.png"
                    ),
                    preview
                )

        covered_lesions += len(covered)
        full_coverage += len(fully_covered)

    total_crops += crop_count
    total_positive += positive_count
    total_negative += negative_count

    print(f"\n{split.upper()}")
    print("Original X-rays:", len(images))
    print("Tooth crops:", crop_count)
    print("Positive crops:", positive_count)
    print("Negative crops:", negative_count)
    print("Original lesions:", original_lesions)
    print("Lesions intersecting crops:", covered_lesions)
    print("Fully covered lesions:", full_coverage)

    if original_lesions:

        coverage = (
            full_coverage / original_lesions * 100
        )

        print(
            "Full lesion coverage:",
            round(coverage, 2),
            "%"
        )


# Create YOLO data.yaml

config = {
    "path": OUTPUT.resolve().as_posix(),
    "train": "images/train",
    "val": "images/val",
    "nc": 1,
    "names": {0: "caries"}
}

with open(OUTPUT / "data.yaml", "w") as file:

    yaml.safe_dump(
        config,
        file,
        sort_keys=False
    )


# Save crop metadata

with open(
    OUTPUT / "crop_metadata.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "split",
        "crop_name",
        "original_image",
        "x1", "y1", "x2", "y2",
        "caries_count"
    ])

    writer.writerows(metadata)


# Final results

print("\nROI dataset preparation completed!")
print("Total crops:", total_crops)
print("Positive crops:", total_positive)
print("Negative crops:", total_negative)
print("Dataset:", OUTPUT)
print("Previews:", PREVIEW)
