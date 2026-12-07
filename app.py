"""Draw a digit and let the CNN guess it.  Run:  python app.py"""
import os
from pathlib import Path

import gradio as gr
import numpy as np
import torch

from model import ConvolutionalNetwork
from preprocess import to_mnist, to_tensor

WEIGHTS = Path(__file__).parent / "mnist_cnn.pt"

model = ConvolutionalNetwork()
model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
model.eval()


def predict(drawing):
    image = drawing["composite"] if isinstance(drawing, dict) else drawing
    canvas = to_mnist(image) if image is not None else None
    if canvas is None:
        gr.Warning("Please draw a digit first.")
        return None, None

    with torch.no_grad():
        probs = model(to_tensor(canvas)).exp().squeeze()

    # Enlarge the 28x28 preview so it is easy to see
    preview = np.kron((canvas * 255).astype(np.uint8), np.ones((8, 8), dtype=np.uint8))
    return {str(d): float(p) for d, p in enumerate(probs)}, preview


with gr.Blocks(title="Handwritten digit classifier") as demo:
    gr.Markdown(
        "# Handwritten digit classifier\n"
        "Draw a digit from 0 to 9 and press **Predict**. "
        "A small CNN trained on MNIST (98.3% test accuracy) makes the guess."
    )
    with gr.Row():
        sketch = gr.Sketchpad(
            label="Draw here",
            type="numpy",
            image_mode="RGB",
            canvas_size=(400, 400),
            brush=gr.Brush(default_size=28, colors=["#000000"], color_mode="fixed"),
            layers=False,
        )
        with gr.Column():
            label = gr.Label(num_top_classes=3, label="Prediction")
            preview = gr.Image(label="What the model sees (28x28)", height=224, width=224)
    with gr.Row():
        predict_btn = gr.Button("Predict", variant="primary")
        clear_btn = gr.ClearButton([sketch, label, preview], value="Clear")

    predict_btn.click(predict, inputs=sketch, outputs=[label, preview])

if __name__ == "__main__":
    # On Render the host sets PORT and the app must listen on all addresses.
    # Locally PORT is not set, so the app stays on http://127.0.0.1:7860.
    port = os.environ.get("PORT")
    demo.launch(
        server_name="0.0.0.0" if port else None,
        server_port=int(port) if port else None,
    )
