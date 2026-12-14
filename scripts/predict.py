"""
Run the trained detector on an image, a folder, a video file or a webcam.

Usage
-----
    python scripts/predict.py --source path/to/image.jpg
    python scripts/predict.py --source path/to/folder/
    python scripts/predict.py --source path/to/video.mp4
    python scripts/predict.py --source 0            # webcam (real-time, press q to quit)

Annotated outputs are saved to runs/predict/.
For live sources a "SAFETY ALERT" banner is shown whenever a bare head is detected.
The default confidence threshold comes from configs/inference.yaml (see scripts/choose_threshold.py),
and the trained weights are downloaded from the GitHub Release on first use.
"""

import argparse

import cv2
from ultralytics import YOLO

from common import ROOT, alert_conf, get_weights, resolve

NO_HELMET = "no_helmet"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="weights/best.pt")
    p.add_argument("--source", default="0", help="image / folder / video path, or webcam index")
    p.add_argument("--conf", type=float, default=None,
                   help="confidence threshold (default: the one in configs/inference.yaml)")
    p.add_argument("--imgsz", type=int, default=640)
    return p.parse_args()


def run_live(model, source, conf, imgsz):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source {source}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
        annotated = r.plot()
        labels = [model.names[int(c)] for c in r.boxes.cls]
        n_ok, n_bad = labels.count("helmet"), labels.count(NO_HELMET)
        banner = (0, 0, 200) if n_bad else (0, 150, 0)
        text = f"SAFETY ALERT: {n_bad} without helmet" if n_bad else f"OK: {n_ok} with helmet"
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 32), banner, -1)
        cv2.putText(annotated, text, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Hard hat detection (q to quit)", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def main():
    args = parse_args()
    conf = alert_conf() if args.conf is None else args.conf
    model = YOLO(str(get_weights(args.weights)))
    if args.source.isdigit():
        run_live(model, args.source, conf, args.imgsz)
    else:
        out = ROOT / "runs" / "predict"  # absolute, so Ultralytics doesn't nest it
        model.predict(str(resolve(args.source)), conf=conf, imgsz=args.imgsz, save=True,
                      project=str(out), name="out", exist_ok=True, verbose=False)
        print(f"Saved annotated results to {out / 'out'}")


if __name__ == "__main__":
    main()
