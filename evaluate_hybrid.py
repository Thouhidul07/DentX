"""DentX hybrid validation from saved full-X-ray predictions (no retraining).

Place next to evaluate_dentx.py in F:/FYDP 2/1, then run:
    python evaluate_hybrid.py
"""
from pathlib import Path
import csv
import numpy as np
import cv2
from evaluate_dentx import read_gt, nms, metrics, preview

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "yolo_dataset_fixed"
SOURCE = ROOT / "runs" / "dentx_two_stage_validation" / "predictions.csv"
OUT = ROOT / "runs" / "dentx_hybrid_validation"
MODELS = ("two_stage_yolo26n", "yolo26n_full", "yolo11n_tiled", "yolov8n_tiled")
COMBINATIONS = {
    "hybrid_11_roi": ("yolo11n_tiled", "two_stage_yolo26n"),
    "ensemble_11_v8": ("yolo11n_tiled", "yolov8n_tiled"),
    "hybrid_11_v8_roi": ("yolo11n_tiled", "yolov8n_tiled", "two_stage_yolo26n"),
}
NMS_IOU = 0.50

def load_predictions(path, keys):
    result = {m: {k: [] for k in keys} for m in MODELS}
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            model, key = r["model"], r["image"]
            if model not in result:
                continue
            if key not in result[model]:
                raise ValueError(f"Unexpected image ID: {key}")
            row = [float(r[c]) for c in ("xmin","ymin","xmax","ymax","confidence")]
            a,b,c,d,s = row
            if not np.isfinite(row).all() or c<=a or d<=b or not 0<=s<=1:
                raise ValueError(f"Invalid prediction: {r}")
            result[model][key].append(row)
            seen.add(model)
    missing = set(MODELS) - seen
    if missing:
        raise ValueError(f"No saved predictions for models: {missing}")
    return {m:{k:np.asarray(rows,dtype=float).reshape(-1,5)
               for k,rows in pred.items()} for m,pred in result.items()}

def combine(pred, members, keys):
    # Keep original scores; suppress overlapping boxes after pooling.
    return {k:nms(np.concatenate([pred[m][k] for m in members], axis=0),
                  threshold=NMS_IOU) for k in keys}

def main():
    paths = sorted((DATA/"images"/"val").glob("*.png"))
    if len(paths)!=15:
        raise ValueError(f"Expected 15 validation PNGs, found {len(paths)}")
    keys = [p.stem for p in paths]
    gt = {}
    for p in paths:
        image = cv2.imread(str(p))
        if image is None:
            raise IOError(p)
        h,w = image.shape[:2]
        gt[p.stem] = read_gt(DATA/"labels"/"val"/f"{p.stem}.txt",w,h)
    total = sum(map(len,gt.values()))
    if total != 102:
        raise ValueError(f"Expected 102 validation lesions, found {total}")
    pred = load_predictions(SOURCE,keys)
    all_pred = dict(pred)
    for name,members in COMBINATIONS.items():
        all_pred[name] = combine(pred,members,keys)
    summary = [{"model":m,**metrics(rows,gt)} for m,rows in all_pred.items()]
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"metrics.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with (OUT/"predictions.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["model","image","xmin","ymin","xmax","ymax","confidence"])
        for m,rows in all_pred.items():
            for k,arr in rows.items():
                writer.writerows([[m,k,*r.tolist()] for r in arr])
    # Preserve previews for all three experimental candidates.
    for m in COMBINATIONS:
        folder=OUT/"previews"/m
        folder.mkdir(parents=True,exist_ok=True)
        for p in paths:
            preview(cv2.imread(str(p)),all_pred[m][p.stem],gt[p.stem],folder/p.name)
    print(f"Validation: {len(paths)} X-rays, {total} lesions")
    print(f"Fusion: confidence-ranked NMS at IoU={NMS_IOU}")
    print("Fixed operating point: confidence=0.25, matching IoU=0.50")
    for r in summary:
        print(f"{r['model']:24} P={r['precision_at_025']:.4f} "
              f"R={r['recall_at_025']:.4f} F1={r['f1_at_025']:.4f} "
              f"AP50={r['AP50']:.4f} AP50-95={r['AP50_95']:.4f} "
              f"TP={r['TP']} FP={r['FP']} FN={r['FN']}")
    print("Saved:",OUT)
    print("Validation only; no test images were used.")

if __name__=="__main__":
    main()
