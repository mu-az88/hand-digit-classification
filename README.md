# Handwritten digit classification with a CNN

A small convolutional neural network, written in PyTorch and trained on MNIST, that recognises handwritten digits with **98.31% test accuracy**. It comes with a web app where you draw a digit and see the model's guess.

**Try it live:** https://digit-classifier-ej29.onrender.com/
(hosted on Render's free plan: if nobody has used it for a while, the first load can take up to a minute)

![Demo: drawing digits in the app](images/demo.gif)

## Results

| Metric | Value |
|---|---|
| Test accuracy (10,000 images, scored once at the end) | **98.31%** (169 mistakes) |
| Validation accuracy (5,000 images, after the last epoch) | 98.04% |
| Epochs | 5 |
| Training time | about 1.2 minutes on a laptop CPU |
| Parameters | 60,074 |

## Model

| Layer | Output shape |
|---|---|
| Input: grayscale image | 1 × 28 × 28 |
| Conv 3×3, 1 → 6 channels, ReLU | 6 × 26 × 26 |
| Max pool 2×2 | 6 × 13 × 13 |
| Conv 3×3, 6 → 16 channels, ReLU | 16 × 11 × 11 |
| Max pool 2×2 | 16 × 5 × 5 |
| Flatten | 400 |
| Fully connected 400 → 120, ReLU | 120 |
| Fully connected 120 → 84, ReLU | 84 |
| Fully connected 84 → 10, log-softmax | 10 |

**Training setup:**
- Optimizer: Adam, learning rate 0.001.
- Batch size: 64.
- Loss: negative log-likelihood (`NLLLoss`), which matches the log-softmax output.
- Data split: the 60,000 MNIST training images are split into 55,000 for training and 5,000 for validation, with a fixed seed. The 10,000 test images are used only once, for the final score.

## Training curves

<p>
  <img src="images/loss_curve.png" alt="Training and validation loss per epoch" width="49%">
  <img src="images/accuracy_curve.png" alt="Training and validation accuracy per epoch" width="49%">
</p>

The validation loss rises slightly at epochs 3–4, then reaches its lowest value at epoch 5, so 5 epochs show no clear sign of overfitting. In the first epoch, training accuracy (88.7%) is lower than validation accuracy (95.4%). That's because training accuracy is averaged over the whole epoch, including the early batches when the model was still poor, while validation accuracy is measured after the epoch has finished.

## Error analysis

![Confusion matrix on the test set](images/confusion_matrix.png)

The 169 mistakes are concentrated in a few digit pairs:

| True digit → predicted | Count |
|---|---|
| 9 → 5 | 13 |
| 7 → 3 | 12 |
| 7 → 2 | 11 |
| 8 → 3 | 8 |
| 2 → 3 | 8 |

9 and 7 are the hardest digits (about 96.6% and 96.8% correct), while 1 is almost never wrong (1,132 of 1,135 correct).

![The 25 most confident mistakes](images/misclassified.png)

These are the 25 mistakes the model was most confident about:
- Several of the 7s read as 2 or 3 are written with a bar through the middle.
- Some of the mistakes are genuinely ambiguous. The most confident one is labelled 3 but looks like a 5, and some 6s are drawn as a single stroke that is hard to tell from a 1.

So part of the remaining error comes from the handwriting and the labels, not only from the model.

## Drawing app

`app.py` is a [Gradio](https://www.gradio.app/) app: you draw on a canvas and it shows the top 3 guesses. A drawing on a canvas doesn't look like an MNIST image, so `preprocess.py` turns it into one first:
1. Convert to grayscale, and invert so the ink is white on black.
2. Crop to the strokes.
3. Scale the longest side to 20 px.
4. Centre the digit by its centre of mass in a 28×28 image.

The app also shows this 28×28 image, so you can see exactly what the model receives.

## How to run

You need Python 3.12 and git.

```bash
git clone https://github.com/mu-az88/hand-digit-classification.git
cd hand-digit-classification
python -m venv .venv
```

Activate the environment:
- **Windows:** `.venv\Scripts\activate`
- **macOS / Linux:** `source .venv/bin/activate`

Then install the packages:

```bash
pip install -r requirements.txt
```

On Linux, `pip` installs the large GPU build of PyTorch by default. To get the much smaller CPU build, run `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` first.

**Run the drawing app** (it uses the trained weights in `mnist_cnn.pt`, so no training is needed):

```bash
python app.py
```

Then open http://127.0.0.1:7860 in your browser.

**Retrain the model and reproduce every figure:**

```bash
python -m notebook Number_classification_CNN.ipynb
```

Then choose Run → Run All Cells. MNIST is downloaded into `data/` the first time you run it.

## Project structure

```
hand-digit-classification/
├── Number_classification_CNN.ipynb   # data, training, evaluation and error analysis
├── model.py                          # the CNN, shared by the notebook and the app
├── preprocess.py                     # turns a drawing into a 28×28 MNIST-style image
├── app.py                            # Gradio drawing app
├── mnist_cnn.pt                      # trained weights (239 KB)
├── requirements.txt                  # packages for the notebook and the app
├── requirements-render.txt           # trimmed, pinned packages for the Render deployment
├── render.yaml                       # Render deployment settings
├── UPGRADE_PLAN.md                   # the plan this version of the project followed
└── images/                           # figures used in this README
```

## What I learned

- **The loss must match the model's output.** The model ends with log-softmax, so the right loss is `NLLLoss`. `CrossEntropyLoss` applies softmax again on top of it, and training still runs without any error, so the mistake is easy to miss.
- **Training curves must average over the whole epoch.** `loss.item()` is the mean of one batch only. To get a correct epoch average, multiply each batch's loss by the batch size, add them up and divide by the number of images.
- **The test set is for one final score only.** I first used it to check the model during training, so it was no longer an independent measure. Taking 5,000 training images as a validation set fixed that.
- **Batch size is a trade-off.** Going from batch size 10 to 64 made training much faster, but test accuracy went from 98.59% to 98.31%. With bigger batches the model gets about 860 weight updates per epoch instead of 6,000.
- **Accuracy alone hides where a model fails.** The confusion matrix showed that most of the 169 mistakes come from a few pairs (9 → 5, 7 → 3, 7 → 2), and looking at the images showed that some "mistakes" are genuinely ambiguous handwriting.
- **A model only works on data that looks like its training data.** A raw drawing from a canvas isn't an MNIST image. The app only became reliable once the drawing was converted to MNIST format: white ink on black, scaled to 20 px and centred by centre of mass.
- **Deploying is its own set of problems.** For the free Render plan, I had to make the app use the port the server gives it, install the CPU-only build of PyTorch to keep the build small, and check that the app fits in the available memory.
