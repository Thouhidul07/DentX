"""DentX: full-image validation of the two-stage detector and baselines."""
from pathlib import Path
import csv
import math
import time
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "yolo_dataset_fixed"
RUNS = ROOT / "runs" / "detection"
OUT = ROOT / "runs" / "dentx_two_stage_validation"
TOOTH = RUNS / "yolo26n_teeth_1280_e100-2" / "weights" / "best.pt"
ROI = RUNS / "yolo26n_roi_clean_640_e100" / "weights" / "best.pt"

TOOTH_CONF = 0.25
PADDING = 0.25
MIN_CONF = 0.001
DISPLAY_CONF = 0.25
MERGE_IOU = 0.50
DEVICE = 0

# Optional comparison on exactly the same evaluation code.
BASELINES = [
    ("yolo26n_full", "yolo26n_1280_e100", False),
    ("yolo11n_tiled", "yolo11n_tiled_1280_e100", 1024),
    ("yolov8n_tiled", "yolov8n_tiled_1280_e100", 1024),
]

def iou(box, boxes):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    box = np.asarray(box, dtype=float)
    inter = np.maximum(0, np.minimum(box[2:], boxes[:, 2:]) -
                       np.maximum(box[:2], boxes[:, :2])).prod(axis=1)
    a = np.maximum(0, box[2:] - box[:2]).prod()
    b = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    return inter / np.maximum(a + b - inter, 1e-12)

def nms(rows, threshold=MERGE_IOU):
    rows = np.asarray(rows, dtype=float).reshape(-1, 5)
    order = np.argsort(-rows[:, 4], kind="stable")
    keep = []
    while len(order):
        j = order[0]
        keep.append(j)
        order = order[1:]
        order = order[iou(rows[j, :4], rows[order, :4]) <= threshold]
    return rows[keep]

def padded(box, w, h):
    a, b, c, d = box
    px, py = (c-a)*PADDING, (d-b)*PADDING
    return (max(0, math.floor(a-px)), max(0, math.floor(b-py)),
            min(w, math.ceil(c+px)), min(h, math.ceil(d+py)))

def read_gt(path, w, h):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cls, x, y, bw, bh = map(float, line.split())
        if cls != 0:
            raise ValueError(f"Unexpected class: {path}")
        rows.append([max(0,(x-bw/2)*w), max(0,(y-bh/2)*h),
                     min(w,(x+bw/2)*w), min(h,(y+bh/2)*h)])
    return np.asarray(rows, dtype=float).reshape(-1,4)

def result_rows(result):
    b = result.boxes
    if b is None or len(b) == 0:
        return np.empty((0,5), dtype=float)
    return np.column_stack((b.xyxy.cpu().numpy(), b.conf.cpu().numpy()))

def predict(model, source, size, conf, tile=False):
    return model.predict(source=source, imgsz=size, conf=conf,
                         device=DEVICE, tile=tile, tile_overlap=0.25,
                         verbose=False, save=False, max_det=300)

def two_stage(image, tooth, roi):
    h, w = image.shape[:2]
    teeth = result_rows(predict(tooth, image, 1280, TOOTH_CONF)[0])
    windows, crops = [], []
    for row in teeth:
        x1,y1,x2,y2 = padded(row[:4],w,h)
        if x2>x1 and y2>y1:
            windows.append((x1,y1,x2,y2))
            crops.append(image[y1:y2,x1:x2].copy())
    all_rows = []
    for start in range(0,len(crops),8):
        chunk = crops[start:start+8]
        results = predict(roi, chunk, 640, MIN_CONF)
        if len(results)!=len(chunk):
            raise RuntimeError("Crop/result count mismatch.")
        for r, (x1,y1,x2,y2) in zip(results, windows[start:start+8]):
            for a,b,c,d,score in result_rows(r):
                # Ultralytics returns coordinates in the original crop.
                a,c = np.clip([a+x1,c+x1],x1,x2)
                b,d = np.clip([b+y1,d+y1],y1,y2)
                if c>a and d>b:
                    all_rows.append([a,b,c,d,score])
    return nms(all_rows), windows

def covered(gt, windows):
    return sum(any(a<=x1 and b<=y1 and c>=x2 and d>=y2
                   for a,b,c,d in windows) for x1,y1,x2,y2 in gt)

def match(predictions, gt, threshold, min_conf=MIN_CONF):
    # Global confidence order; each lesion can match at most once.
    ranked = sorted(((float(r[4]), key, r[:4]) for key, rows in predictions.items()
                     for r in rows if r[4]>=min_conf), key=lambda t:-t[0])
    used = {key: np.zeros(len(rows), dtype=bool) for key,rows in gt.items()}
    hits = []
    for _,key,box in ranked:
        overlaps = iou(box,gt[key])
        overlaps[used[key]] = -1
        j = int(np.argmax(overlaps)) if len(overlaps) else -1
        hit = j>=0 and overlaps[j]>=threshold
        if hit:
            used[key][j] = True
        hits.append(int(hit))
    return np.array(hits,dtype=float)

def ap101(hits, total):
    if not len(hits) or total==0:
        return 0.0
    tp = np.cumsum(hits)
    recall = tp / total
    precision = tp / np.arange(1,len(hits)+1)
    return float(np.mean([precision[recall>=r].max()
                          if np.any(recall>=r) else 0.0
                          for r in np.linspace(0,1,101)]))

def metrics(predictions, gt):
    total = sum(map(len,gt.values()))
    if total==0:
        raise ValueError("No ground truth lesions.")
    aps = [ap101(match(predictions,gt,i/100),total)
           for i in range(50,96,5)]
    hits = match(predictions,gt,0.5,DISPLAY_CONF)
    tp = int(hits.sum())
    fp = len(hits)-tp
    fn = total-tp
    p = tp/max(1,tp+fp)
    r = tp/total
    return dict(precision_at_025=p, recall_at_025=r,
                f1_at_025=2*p*r/max(1e-12,p+r), TP=tp, FP=fp, FN=fn,
                AP50=aps[0], AP50_95=float(np.mean(aps)))

def preview(image, rows, gt, path):
    view = image.copy()
    for a,b,c,d in gt:
        cv2.rectangle(view,(round(a),round(b)),(round(c),round(d)),(0,255,0),2)
    for a,b,c,d,s in rows:
        if s<DISPLAY_CONF:
            continue
        cv2.rectangle(view,(round(a),round(b)),(round(c),round(d)),(0,0,255),2)
        cv2.putText(view,f"{s:.2f}",(round(a),max(14,round(b)-4)),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,255),1,cv2.LINE_AA)
    if not cv2.imwrite(str(path),view):
        raise IOError(path)

def main():
    from ultralytics import YOLO
    for path in (TOOTH,ROI):
        if not path.is_file():
            raise FileNotFoundError(path)
    images = sorted((DATA/"images"/"val").glob("*.png"))
    if not images:
        raise FileNotFoundError("No validation PNGs found.")
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"previews").mkdir(exist_ok=True)
    gt, predictions, per_image = {}, {}, []
    tooth, roi = YOLO(str(TOOTH)), YOLO(str(ROI))
    total_covered = 0
    start_time = time.perf_counter()
    for path in images:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")
        h,w = image.shape[:2]
        key = path.stem
        # Inference never uses ground-truth coordinates.
        rows, windows = two_stage(image,tooth,roi)
        truth = read_gt(DATA/"labels"/"val"/f"{key}.txt",w,h)
        gt[key],predictions[key] = truth,rows
        n = covered(truth,windows)
        total_covered += n
        count = int(np.sum(rows[:,4]>=DISPLAY_CONF))
        per_image.append([key,len(windows),len(truth),n,count])
        preview(image,rows,truth,OUT/"previews"/path.name)
        print(f"{path.name}: {len(windows)} crops, {n}/{len(truth)} "
              f"lesions fully covered, {count} predictions at conf=0.25")
    elapsed = time.perf_counter()-start_time
    total = sum(map(len,gt.values()))
    print(f"\nValidation X-rays: {len(images)}; unique lesions: {total}")
    print(f"Predicted ROI full lesion coverage: {total_covered}/{total} "
          f"({100*total_covered/max(1,total):.2f}%)")
    print(f"Two-stage loop wall time: {elapsed:.2f} s (includes I/O and previews)")
    summary = [{"model":"two_stage_yolo26n",**metrics(predictions,gt)}]
    all_predictions = {"two_stage_yolo26n":predictions}
    # Baselines use the same full-image ground truth and AP implementation.
    for name, folder, tile in BASELINES:
        weight = RUNS/folder/"weights"/"best.pt"
        if not weight.exists():
            print(f"Skipping missing baseline: {weight}")
            continue
        model = YOLO(str(weight))
        pred = {}
        for path in images:
            image = cv2.imread(str(path))
            pred[path.stem] = result_rows(predict(model,image,1280,MIN_CONF,tile)[0])
        summary.append({"model":name,**metrics(pred,gt)})
        all_predictions[name] = pred
    with (OUT/"metrics.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with (OUT/"per_image.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image","predicted_rois","gt_lesions","fully_covered","predictions_at_025"])
        writer.writerows(per_image)
    with (OUT/"predictions.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model","image","xmin","ymin","xmax","ymax","confidence"])
        for name,pred in all_predictions.items():
            for key,rows in pred.items():
                for row in rows:
                    writer.writerow([name,key,*row.tolist()])
    print("\nFull-X-ray validation (custom 101-point AP; single caries class)")
    for row in summary:
        print(row["model"]," | ".join(f"{k}={v:.4f}" if isinstance(v,float)
                                        else f"{k}={v}" for k,v in row.items() if k!="model"))
    print("Results:",OUT)

if __name__=="__main__":
    main()
