
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent

OUTPUT = ROOT / "debug_preview"
OUTPUT.mkdir(exist_ok=True)

for image_id in ["1016", "1009", "1033"]:

    image = cv2.imread(
        str(ROOT / "images" / f"{image_id}.png")
    )

    mask = cv2.imread(
        str(ROOT / "labels" / f"{image_id}.png"),
        cv2.IMREAD_GRAYSCALE
    )

    annotation = (
        ROOT / "annotations" / "bboxes_caries"
        / f"{image_id}.txt"
    )

    if image is None or mask is None:
        print(f"Cannot read files for {image_id}")
        continue

    h, w = image.shape[:2]
    mh, mw = mask.shape

    print(f"\nImage: {image_id}")
    print(f"Image resolution: {w} x {h}")
    print(f"Mask resolution: {mw} x {mh}")

    values, counts = np.unique(
        mask, return_counts=True
    )

    print("Mask pixel values:", values)

    # Draw original bounding boxes
    bbox_preview = image.copy()

    for line in annotation.read_text().splitlines():

        if not line.strip():
            continue

        x1, y1, x2, y2 = map(
            int, line.split()
        )

        cv2.rectangle(
            bbox_preview,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

    cv2.imwrite(
        str(OUTPUT / f"{image_id}_boxes.png"),
        bbox_preview
    )

    # Compare against segmentation mask
    if len(values) != 2:
        print("Mask is not binary. Check manually.")
        continue

    background = values[np.argmax(counts)]

    foreground = (
        (mask != background).astype(np.uint8)
    )

    # Resize mask for diagnostic comparison
    foreground = cv2.resize(
        foreground,
        (w, h),
        interpolation=cv2.INTER_NEAREST
    )

    overlay = image.copy()
    overlay[foreground > 0] = (0, 0, 255)

    mask_preview = cv2.addWeighted(
        image, 0.6, overlay, 0.4, 0
    )

    contours, _ = cv2.findContours(
        foreground,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    print("Mask regions:", len(contours))

    for contour in contours:

        x, y, bw, bh = cv2.boundingRect(contour)

        cv2.rectangle(
            mask_preview,
            (x, y),
            (x + bw, y + bh),
            (0, 255, 255),
            2
        )

    cv2.imwrite(
        str(OUTPUT / f"{image_id}_mask.png"),
        mask_preview
    )

print("\nDebug previews saved to:", OUTPUT)
