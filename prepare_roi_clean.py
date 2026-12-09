from pathlib import Path
import math
import csv
import cv2
import yaml

ROOT = Path(__file__).resolve().parent
TEETH = ROOT / "yolo_dataset_teeth"
CARIES = ROOT / "yolo_dataset_fixed"
OUTPUT = ROOT / "yolo_dataset_roi_clean"
PREVIEW = ROOT / "roi_clean_preview"
PADDING = 0.25
MIN_VISIBILITY = 0.50

def read_boxes(path, w, h):
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cls, xc, yc, bw, bh = map(float, line.split())
        if cls != 0 or not all(math.isfinite(v) for v in (xc, yc, bw, bh)):
            raise ValueError(f"Invalid label: {path}: {line}")
        x1, y1 = max(0, (xc-bw/2)*w), max(0, (yc-bh/2)*h)
        x2, y2 = min(w, (xc+bw/2)*w), min(h, (yc+bh/2)*h)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid box: {path}: {line}")
        boxes.append((x1,y1,x2,y2))
    return boxes

def main():
    for source in (TEETH, CARIES):
        if not (source / "data.yaml").is_file():
            raise FileNotFoundError(source / "data.yaml")
    if OUTPUT.exists() or PREVIEW.exists():
        raise FileExistsError("Clean output already exists. Rename it before rerunning.")
    records = []
    total = pos_total = neg_total = skipped_total = 0
    for split, expected in (("train",70), ("val",15)):
        images = sorted((CARIES / "images" / split).glob("*.png"))
        if len(images) != expected:
            raise ValueError(f"{split}: expected {expected} images, got {len(images)}")
        if {p.stem for p in images} != {p.stem for p in (TEETH / "images" / split).glob("*.png")}:
            raise ValueError(f"Image split mismatch: {split}")

    PREVIEW.mkdir()
    for split in ("train", "val"):
        image_dir = OUTPUT / "images" / split
        label_dir = OUTPUT / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        images = sorted((CARIES / "images" / split).glob("*.png"))
        kept = positive = negative = skipped = nlesions = ncov = nfull = 0
        for path in images:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Cannot read {path}")
            h,w = image.shape[:2]
            teeth = read_boxes(TEETH / "labels" / split / f"{path.stem}.txt", w,h)
            lesions = read_boxes(CARIES / "labels" / split / f"{path.stem}.txt", w,h)
            nlesions += len(lesions)
            covered, full = set(), set()
            for idx,(tx1,ty1,tx2,ty2) in enumerate(teeth):
                px,py = (tx2-tx1)*PADDING,(ty2-ty1)*PADDING
                x1,y1 = max(0,math.floor(tx1-px)),max(0,math.floor(ty1-py))
                x2,y2 = min(w,math.ceil(tx2+px)),min(h,math.ceil(ty2+py))
                cw,ch = x2-x1,y2-y1
                if cw <= 0 or ch <= 0:
                    raise ValueError(f"Empty tooth crop: {path.name}, {idx}")
                local = []
                bad = False
                for lid,(a,b,c,d) in enumerate(lesions):
                    ix1,iy1,ix2,iy2 = max(x1,a),max(y1,b),min(x2,c),min(y2,d)
                    if ix2 <= ix1 or iy2 <= iy1:
                        continue
                    visibility = (ix2-ix1)*(iy2-iy1)/((c-a)*(d-b))
                    if visibility < MIN_VISIBILITY:
                        bad = True
                        break
                    local.append((lid,ix1-x1,iy1-y1,ix2-x1,iy2-y1,
                                  x1<=a and y1<=b and x2>=c and y2>=d))
                if bad:
                    # Drop entire crop; do not leave a known lesion unlabeled.
                    skipped += 1
                    continue
                crop = image[y1:y2,x1:x2].copy()
                labels = []
                for lid,a,b,c,d,is_full in local:
                    labels.append(f"0 {(a+c)/(2*cw):.8f} {(b+d)/(2*ch):.8f} {(c-a)/cw:.8f} {(d-b)/ch:.8f}")
                    covered.add(lid)
                    if is_full:
                        full.add(lid)
                name = f"{path.stem}_tooth_{idx:02d}"
                if not cv2.imwrite(str(image_dir / f"{name}.png"), crop):
                    raise IOError(f"Cannot save {name}")
                (label_dir / f"{name}.txt").write_text("\n".join(labels), encoding="utf-8")
                kept += 1
                positive += bool(labels)
                negative += not bool(labels)
                records.append([split,name,path.name,x1,y1,x2,y2,len(labels)])
                if (labels and positive <= 20) or (not labels and negative <= 10):
                    preview = crop.copy()
                    for _,a,b,c,d,_ in local:
                        cv2.rectangle(preview,(max(0,round(a)),max(0,round(b))),
                                      (min(cw-1,round(c)),min(ch-1,round(d))),(0,255,0),2)
                    kind = "positive" if labels else "negative"
                    if not cv2.imwrite(str(PREVIEW / f"{split}_{kind}_{name}.png"),preview):
                        raise IOError("Cannot write preview")
            ncov += len(covered)
            nfull += len(full)
        if not positive or not kept:
            raise ValueError(f"No usable positive crops in {split}")
        print(f"\n{split.upper()}")
        print("Original X-rays:",len(images))
        print("Retained crops:",kept)
        print("Positive crops:",positive)
        print("Negative crops:",negative)
        print("Rejected boundary crops:",skipped)
        print("Original lesions:",nlesions)
        print("Lesions intersecting retained crops:",ncov)
        print("Fully covered lesions:",nfull)
        print(f"Full lesion coverage: {100*nfull/nlesions:.2f}%" if nlesions else "No annotated lesions")
        total += kept
        pos_total += positive
        neg_total += negative
        skipped_total += skipped
    config = {"path":OUTPUT.resolve().as_posix(),"train":"images/train","val":"images/val","nc":1,"names":{0:"caries"}}
    (OUTPUT / "data.yaml").write_text(yaml.safe_dump(config,sort_keys=False),encoding="utf-8")
    with (OUTPUT / "crop_metadata.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["split","crop_name","original_image","x1","y1","x2","y2","caries_count"])
        writer.writerows(records)
    print("\nClean ROI dataset preparation completed!")
    print("Total retained crops:",total)
    print("Positive crops:",pos_total)
    print("Negative crops:",neg_total)
    print("Total rejected crops:",skipped_total)
    print("Dataset:",OUTPUT)
    print("Previews:",PREVIEW)

if __name__ == "__main__":
    main()
