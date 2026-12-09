"""Prepare DentX YOLO instance-segmentation data from the original binary masks.

Run in the project folder: python prepare_segmentation.py
Preserves the existing train/val image split; does not read test images.
"""
from pathlib import Path
import shutil
import csv
import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "yolo_dataset_fixed"
MASKS = ROOT / "labels"
OUT = ROOT / "yolo_dataset_seg"
EXPECTED = {"train": (70, 449), "val": (15, 102)}

def polygons(mask):
    """External contours, with explicit rectangular fallback for degenerate contours."""
    if mask.ndim != 2 or not set(np.unique(mask).tolist()).issubset({0, 255}):
        raise ValueError("Expected a single-channel binary 0/255 mask")
    h, w = mask.shape
    binary = (mask > 0).astype(np.uint8)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    labels, points, fallback, holes = [], [], 0, 0
    if hierarchy is None:
        return labels, points, fallback, holes
    for i, contour in enumerate(contours):
        if hierarchy[0, i, 3] >= 0:
            holes += 1
            continue
        pts = contour.reshape(-1, 2).astype(float)
        if len(pts) < 3 or cv2.contourArea(contour) == 0:
            x, y, bw, bh = cv2.boundingRect(contour)
            pts = np.array([[x,y],[x+bw,y],[x+bw,y+bh],[x,y+bh]], dtype=float)
            fallback += 1
        normalized = np.clip(pts / [w, h], 0, 1)
        labels.append("0 " + " ".join(f"{v:.8f}" for v in normalized.ravel()))
        points.append(pts)
    return labels, points, fallback, holes

def main():
    if OUT.exists():
        raise FileExistsError(f"{OUT} already exists. Preserve it or rename it before rerunning.")
    if not (SOURCE / "data.yaml").is_file():
        raise FileNotFoundError("Missing corrected detection dataset.")
    paths = {split: sorted((SOURCE / "images" / split).glob("*.png"))
             for split in EXPECTED}
    if set(p.stem for p in paths["train"]) & set(p.stem for p in paths["val"]):
        raise ValueError("Train/val image overlap detected.")
    records = []
    for split, files in paths.items():
        n_images, n_regions = EXPECTED[split]
        if len(files) != n_images:
            raise ValueError(f"{split}: expected {n_images} images, found {len(files)}")
        total = 0
        for path in files:
            image = cv2.imread(str(path))
            mask_path = MASKS / path.name
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if image is None or mask is None:
                raise IOError(f"Cannot read image/mask: {path.name}")
            if mask.ndim == 3:
                if mask.shape[2] != 3 or not (np.array_equal(mask[:,:,0], mask[:,:,1]) and np.array_equal(mask[:,:,0], mask[:,:,2])):
                    raise ValueError(f"Unexpected color mask: {mask_path}")
                mask = mask[:,:,0]
            if mask.shape != image.shape[:2]:
                raise ValueError(f"Image/mask size mismatch: {path.name}")
            labels, points, fallback, holes = polygons(mask)
            # Verify region counts against corrected detection labels.
            old = SOURCE / "labels" / split / (path.stem + ".txt")
            count = len([s for s in old.read_text().splitlines() if s.strip()])
            if count != len(labels):
                raise ValueError(f"{path.name}: mask regions {len(labels)} != corrected boxes {count}")
            records.append((split, path, mask_path, labels, points, fallback, holes))
            total += len(labels)
        if total != n_regions:
            raise ValueError(f"{split}: expected {n_regions} regions, found {total}")
    # Only write after validating all input records.
    for split in EXPECTED:
        for folder in ("images", "labels", "masks"):
            (OUT / folder / split).mkdir(parents=True)
    (OUT / "previews").mkdir()
    report = []
    for split, path, mask_path, labels, points, fallback, holes in records:
        shutil.copy2(path, OUT / "images" / split / path.name)
        shutil.copy2(mask_path, OUT / "masks" / split / path.name)
        (OUT / "labels" / split / (path.stem + ".txt")).write_text("\n".join(labels), encoding="utf-8")
        report.append([split,path.name,len(labels),fallback,holes])
        if split == "train" and len(list((OUT / "previews").glob("*.png"))) < 10:
            image = cv2.imread(str(path))
            overlay = image.copy()
            for pts in points:
                cv2.fillPoly(overlay, [np.rint(pts).astype(np.int32)], (0,255,0))
            view = cv2.addWeighted(image,0.65,overlay,0.35,0)
            for pts in points:
                cv2.polylines(view,[np.rint(pts).astype(np.int32)],True,(0,255,0),2)
            if not cv2.imwrite(str(OUT / "previews" / path.name), view):
                raise IOError(f"Failed to write preview: {path.name}")
    config = {"path": OUT.resolve().as_posix(), "train": "images/train",
              "val": "images/val", "nc": 1, "names": {0:"caries"}}
    (OUT / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with (OUT / "conversion_report.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split","image","polygons","rectangle_fallbacks","holes_not_encoded"])
        writer.writerows(report)
    for split in EXPECTED:
        subset = [r for r in report if r[0] == split]
        print(f"{split}: {len(subset)} images, {sum(r[2] for r in subset)} polygons, "
              f"{sum(r[3] for r in subset)} rectangle fallbacks, {sum(r[4] for r in subset)} holes not encoded")
    print("Segmentation dataset preparation completed!")
    print("Dataset:", OUT)
    print("Previews:", OUT / "previews")
    print("Original masks retained in masks/train and masks/val for pixel-level evaluation.")
    print("No test images processed.")

if __name__ == "__main__":
    main()
