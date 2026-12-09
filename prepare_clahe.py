
from pathlib import Path
import cv2
import shutil
import yaml

# Project configuration

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "yolo_dataset_fixed"
OUTPUT = ROOT / "yolo_dataset_clahe"
PREVIEW = ROOT / "clahe_preview"

if OUTPUT.exists():
    raise FileExistsError(
        "CLAHE dataset already exists."
    )

PREVIEW.mkdir(exist_ok=True)

# Initialize CLAHE

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

total_images = 0

# Preserve existing dataset splits

for split in ["train", "val", "test"]:

    source_images = SOURCE / "images" / split
    source_labels = SOURCE / "labels" / split

    output_images = OUTPUT / "images" / split
    output_labels = OUTPUT / "labels" / split

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    images = sorted(source_images.glob("*.png"))

    for index, image_path in enumerate(images):

        # Read grayscale X-ray

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise ValueError(
                f"Cannot read {image_path}"
            )

        # Apply CLAHE enhancement

        enhanced = clahe.apply(image)

        output_path = output_images / image_path.name

        if not cv2.imwrite(str(output_path), enhanced):
            raise IOError(f"Cannot save {output_path}")

        # Copy original YOLO labels

        label_name = f"{image_path.stem}.txt"

        shutil.copy2(
            source_labels / label_name,
            output_labels / label_name
        )

        # Generate side-by-side training previews

        if split == "train" and index < 5:

            comparison = cv2.hconcat(
                [image, enhanced]
            )

            cv2.imwrite(
                str(PREVIEW / image_path.name),
                comparison
            )

        total_images += 1

    print(f"{split}: {len(images)} images processed")

# Generate YOLO configuration

config = {
    "path": OUTPUT.resolve().as_posix(),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "nc": 1,
    "names": {0: "caries"}
}

with open(OUTPUT / "data.yaml", "w") as file:
    yaml.safe_dump(config, file, sort_keys=False)

print("\nTotal processed images:", total_images)
print("CLAHE dataset preparation completed!")
print("Dataset:", OUTPUT)
print("Previews:", PREVIEW)
