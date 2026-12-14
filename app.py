"""
Gradio web demo: upload an image (or use the webcam) and get hard-hat detections.

    python app.py            # then open http://127.0.0.1:7860
"""

import gradio as gr
from ultralytics import YOLO

from scripts.common import ASSETS, alert_conf, get_weights

model = YOLO(str(get_weights()))
CONF = alert_conf()  # operating threshold chosen by scripts/choose_threshold.py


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


examples = [[str(p), CONF] for p in sorted((ASSETS / "examples").glob("*.*"))]

demo = gr.Interface(
    fn=detect,
    inputs=[
        gr.Image(type="numpy", sources=["upload", "webcam", "clipboard"], label="Input image"),
        gr.Slider(0.05, 0.9, value=CONF, step=0.01, label="Confidence threshold"),
    ],
    outputs=[gr.Image(type="numpy", label="Detections"), gr.Textbox(label="Safety status")],
    title="Hard Hat Detection",
    description="YOLO model fine-tuned to detect heads **with** (`helmet`) and **without** (`no_helmet`) hard hats.",
    examples=examples or None,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
