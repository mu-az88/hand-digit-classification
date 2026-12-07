"""Turn a drawing from the Gradio Sketchpad into an MNIST-style 28x28 tensor.

MNIST digits are white strokes on black, scaled so the longest side fits a
20x20 box, and placed in a 28x28 image so that their centre of mass is in the
middle. A raw canvas drawing is none of those, so we rebuild that format here.
"""
import numpy as np
import torch
from PIL import Image


def to_mnist(image: np.ndarray) -> np.ndarray | None:
    """Return a 28x28 float array in [0, 1], or None if nothing is drawn."""
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 3:                       # RGB(A) -> grayscale
        img = img[..., :3].mean(axis=2)

    # MNIST is light ink on a dark background: invert a light canvas
    if img.mean() > 127:
        img = 255 - img

    # Crop to the bounding box of the strokes (ignore faint noise)
    ys, xs = np.nonzero(img > 30)
    if len(ys) == 0:
        return None
    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # Scale so the longest side is 20 px, keeping the aspect ratio
    h, w = img.shape
    scale = 20 / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = Image.fromarray(img.astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)
    small = np.asarray(small, dtype=np.float32)

    # Paste onto a 28x28 black canvas, centred by centre of mass
    total = small.sum()
    cy = (small.sum(axis=1) * np.arange(new_h)).sum() / total
    cx = (small.sum(axis=0) * np.arange(new_w)).sum() / total
    top = int(round(14 - cy))
    left = int(round(14 - cx))
    # keep the whole digit inside the canvas
    top = min(max(top, 0), 28 - new_h)
    left = min(max(left, 0), 28 - new_w)

    canvas = np.zeros((28, 28), dtype=np.float32)
    canvas[top:top + new_h, left:left + new_w] = small
    return canvas / 255.0


def to_tensor(canvas: np.ndarray) -> torch.Tensor:
    """Shape a 28x28 array as a batch of one image: (1, 1, 28, 28)."""
    return torch.from_numpy(canvas).float().view(1, 1, 28, 28)
