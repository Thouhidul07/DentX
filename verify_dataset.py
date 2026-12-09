
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "yolo_dataset"

PREVIEW_DIR = ROOT / "annotation_preview"
PREVIEW_DIR.mkdir(exist_ok=True)

images = sorted(
    (DATASET / "images" / "train").glob("*.png")
)

for image_path in images[:10]:

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read {image_path}")

    height, width = image.shape[:2]

    label_path = (
        DATASET / "labels" / "train"
        / f"{image_path.stem}.txt"
    )

    count = 0

    for line in label_path.read_text().splitlines():

        if not line.strip():
            continue

        cls, xc, yc, bw, bh = map(
            float, line.split()
        )

        # Convert normalized coordinates to pixels

        xmin = round((xc - bw / 2) * width)
        ymin = round((yc - bh / 2) * height)

        xmax = round((xc + bw / 2) * width)
        ymax = round((yc + bh / 2) * height)

        # Draw green bounding box

        cv2.rectangle(
            image,
            (xmin, ymin),
            (xmax, ymax),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            "Caries",
            (xmin, max(15, ymin - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

        count += 1

    output_path = PREVIEW_DIR / image_path.name

    cv2.imwrite(str(output_path), image)

    print(f"{image_path.name}: {count} bounding boxes")

print("\nAnnotation verification completed!")
print("Preview images saved to:", PREVIEW_DIR)
