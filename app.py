"""
Gradio web demo: upload an image (or use the webcam) and get hard-hat detections.

    python app.py            # then open http://127.0.0.1:7860
"""

from pathlib import Path

import gradio as gr
from ultralytics import YOLO

WEIGHTS = Path("weights/best.pt")
model = YOLO(str(WEIGHTS))


def detect(image, conf):
    if image is None:
        return None, "No image provided."
    r = model.predict(image, conf=conf, verbose=False)[0]
    labels = [model.names[int(c)] for c in r.boxes.cls]
    n_ok, n_bad = labels.count("helmet"), labels.count("no_helmet")
    if n_bad:
        status = f"⚠️ SAFETY ALERT: {n_bad} worker(s) without a hard hat, {n_ok} with a hard hat."
    elif n_ok:
        status = f"✅ All clear: {n_ok} worker(s) wearing a hard hat."
    else:
        status = "No heads detected."
    return r.plot()[:, :, ::-1], status  # BGR -> RGB


examples = [[str(p), 0.4] for p in sorted(Path("assets/examples").glob("*.*"))]

demo = gr.Interface(
    fn=detect,
    inputs=[
        gr.Image(type="numpy", sources=["upload", "webcam", "clipboard"], label="Input image"),
        gr.Slider(0.1, 0.9, value=0.4, step=0.05, label="Confidence threshold"),
    ],
    outputs=[gr.Image(type="numpy", label="Detections"), gr.Textbox(label="Safety status")],
    title="Hard Hat Detection",
    description="YOLO model fine-tuned to detect heads **with** (`helmet`) and **without** (`no_helmet`) hard hats.",
    examples=examples or None,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
