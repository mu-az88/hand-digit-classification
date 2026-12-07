# Upgrade Plan — Handwritten Digit Classification (MNIST CNN)

This plan turns the current notebook (`Number_classification_CNN.ipynb`, 98.59% test accuracy) into a complete portfolio project. There are four upgrades, plus a short setup task. Each task below has its own section with:

- **Estimate:** total time from start to finish.
- **Your hands-on time:** the part of that time you need to be at the keyboard. The rest is Claude editing, or training runs you can leave alone.
- **Steps:** each step is marked **[Claude]** (I do it) or **[You]** (you have to do it: running things, judging results, writing in your own voice, or using accounts).
- **Definition of done:** a checklist. The task is finished only when every box is ticked.

---

## Overview

| Order | Task | From the original list | Estimate | Your hands-on time |
|---|---|---|---|---|
| 0 | Set up the local environment | (needed for everything) | 20–40 min | ~10 min |
| 1 | Fix the training loop and add a validation split | "Fix the loss pairing…" | ~1 h | ~30 min |
| 2 | Confusion matrix and misclassified digits | "Add a confusion matrix…" | ~45 min | ~20 min |
| 3 | Save the model and add a Gradio drawing demo | "Save the model… Gradio app" | 2–3 h (+1 h optional deploy) | 1–1.5 h |
| 4 | README with results and plots | "Add a README…" | 1–1.5 h | 45 min |
| | **Total** | | **5–7 h** | **~3–3.5 h** |

**Why this order:** Task 1 changes the training, so every number and plot changes after it. The confusion matrix (Task 2) and the demo (Task 3) need the retrained model. The README (Task 4) has to come last so it reports the final results.

**Git workflow (proposed):**
1. **[You]** Approve a branch called `upgrades`.
2. **[Claude]** Make one commit per task, only after you have reviewed that task and said OK.
3. **[You]** Merge into `master` when everything is done.

---

## Task 0 — Set up the local environment · ⏱ 20–40 min (your hands-on: ~10 min)

**Goal:** the notebook and the demo run on your machine (Windows, RTX 3050 Ti), not only on Colab.

**Current state (checked on 2026-12-07):**
- **Installed:** `torch`, `matplotlib`, `Pillow` and `jupyter`.
- **Missing:** `torchvision`, `scikit-learn` and `gradio`.
- **GPU:** an NVIDIA GPU is present. It's not yet known whether the installed `torch` is a CUDA build.

### Steps
1. **[You]** Pick where to run things:
   - **Locally (recommended):** needed for the Gradio demo anyway.
   - **Colab:** fine for training, but the demo still has to run locally.
2. **[Claude]** Create a virtual environment in the repo and add it to `.gitignore`:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. **[Claude]** Write `requirements.txt`:
   ```
   torch
   torchvision
   scikit-learn
   matplotlib
   numpy
   pillow
   gradio
   jupyter
   ```
4. **[You]** Approve the install (`pip install -r requirements.txt`). It's a large download because of torch, so expect 5–20 min depending on your connection.
5. **[Claude]** Check the GPU with `python -c "import torch; print(torch.cuda.is_available())"`.
   - If it prints `False`:
     - **Option A:** stay on CPU. MNIST with batch size 64 trains in a few minutes on CPU, so this is fine.
     - **Option B:** install the CUDA build of torch from pytorch.org (about 2.5 GB).
   - **[You]** choose A or B.
6. **[Claude]** Create `.gitignore` with these entries:
   - `.venv/`
   - `data/`
   - `__pycache__/`
   - `.ipynb_checkpoints/`
   - `flagged/` (Gradio creates this folder)

### Definition of done
- [ ] `python -c "import torch, torchvision, sklearn, gradio"` runs without errors inside `.venv`.
- [ ] `requirements.txt` and `.gitignore` exist in the repo.
- [ ] You know whether training will use the CPU or the GPU.

---

## Task 1 — Fix the training loop and add a validation split · ⏱ ~1 h (your hands-on: ~30 min)

**Goal:** loss and accuracy curves that are correct, are averaged over each epoch, and come from a separate validation set. The test set is used exactly once, at the end.

**Bugs being fixed (references are notebook cell numbers, starting at 0):**

| Cell | Problem | Fix |
|---|---|---|
| 18 | `train_losses.append(loss)` stores only the **last batch's** loss | Average the loss over every batch in the epoch |
| 18 | The test loss is computed **after** the loop, on the **last test batch only** | Average over the whole validation set |
| 4, 18 | The test set is used as validation during training | Split 55,000 training / 5,000 validation; keep the test set untouched |
| 15, 17 | `forward()` returns `log_softmax`, then `CrossEntropyLoss` applies softmax again (double softmax) | Use `nn.NLLLoss()` |
| 22 | Accuracy is divided by the hard-coded numbers `/600` and `/100` | Divide by `len(dataset)` |
| 2, 3, 19 | Colab-only code: the `root='/cnn_data'` path and `drive.mount` | Use `root='./data'`; delete the mount cell |
| 21, 33 | Empty cells | Delete them |

### Steps
1. **[Claude]** Change cells 2 and 3 to load MNIST into `./data`, and delete the Colab `drive.mount` cell.
2. **[Claude]** Replace cell 4 with a seeded train/validation split and new loaders:
   ```python
   from torch.utils.data import random_split
   train_set, val_set = random_split(train_data, [55000, 5000],
                                     generator=torch.Generator().manual_seed(41))
   train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
   val_loader   = DataLoader(val_set,   batch_size=256)
   test_loader  = DataLoader(test_data, batch_size=256)
   ```
   Changing the batch size from 10 to 64 makes training much faster. The results will be slightly different from before, which is expected.
3. **[Claude]** Add a `device` setting (`cuda` if available, otherwise `cpu`) and move the model and each batch to it.
4. **[Claude]** Change cell 17 to `criterion = nn.NLLLoss()`.
5. **[Claude]** Rewrite the training loop (cell 18):
   - Call `model.train()` before training and `model.eval()` plus `torch.no_grad()` before validation.
   - Add up `loss.item() * X.size(0)` and the number of correct predictions over each epoch, then divide by the dataset size.
   - Record four lists: `train_losses`, `val_losses`, `train_acc` and `val_acc` (plain Python floats).
   - Print one summary line per epoch, replacing the current printout every 600 batches.
6. **[Claude]** Fix the plotting cells (20 and 22):
   - Label the axes "Epoch" and "Loss" / "Accuracy".
   - The data already uses the correct denominators, so no more manual `/600`.
7. **[Claude]** Change the final evaluation (cells 23–25) to run once on the test set, using `test_loader`.
8. **[You]** Restart the kernel and run all cells. Training takes about 1–4 min on CPU and less on the GPU.
9. **[You]** Check the results:
   - Validation loss should fall and then flatten. If it rises while the training loss keeps falling, the model is overfitting.
   - Test accuracy should land around 98–99%.
   - Tell me if anything looks off.
10. **[You]** Review the notebook changes and approve the commit.

### Definition of done
- [ ] The notebook runs top to bottom with **Restart & Run All** and no errors, with no Colab-specific code left.
- [ ] Train and validation loss are **per-epoch averages over the whole dataset** (one value per epoch in each list).
- [ ] The validation set is a seeded 5,000-image split of the training data, and the test set is used only in the final evaluation cell.
- [ ] The model and the loss function agree (`log_softmax` + `NLLLoss`).
- [ ] The loss and accuracy plots show train vs. validation, with labelled axes.
- [ ] The final test accuracy is written down for the README.

---

## Task 2 — Confusion matrix and misclassified digits · ⏱ ~45 min (your hands-on: ~20 min)

**Goal:** show *where* the model fails, not just how often.

### Steps
1. **[Claude]** Add a markdown header cell called "Error analysis".
2. **[Claude]** Collect predictions on the whole test set in one pass and keep `preds`, `labels` and the predicted probabilities.
3. **[Claude]** Plot the confusion matrix with `ConfusionMatrixDisplay` (labels 0–9, blue colormap) and save it as `images/confusion_matrix.png`.
4. **[Claude]** Print the 5 most frequent mistakes (true → predicted, with counts) from the off-diagonal cells.
5. **[Claude]** Plot a 5×5 grid of misclassified test images:
   - Each image is titled `true: X / pred: Y (p=0.87)`.
   - Sort by the model's confidence in its wrong answer, so the most surprising mistakes come first.
   - Save it as `images/misclassified.png`.
6. **[Claude]** Add a per-class accuracy table (or bar chart) showing which digit is hardest.
7. **[You]** Run the new cells and look at the misclassified grid.
8. **[You]** Write 2–4 sentences in a markdown cell interpreting what you see, for example "most errors are 4↔9 and 3↔5; several 'errors' are digits a human would also misread". This must be in **your words**, because the README and interviews will quote it.

### Definition of done
- [ ] The confusion matrix is shown in the notebook and saved to `images/confusion_matrix.png`.
- [ ] The misclassified grid (≥ 16 examples, titled true/pred/confidence) is shown and saved to `images/misclassified.png`.
- [ ] The top confused digit pairs are listed with counts.
- [ ] A markdown cell holds your own interpretation of the errors.
- [ ] The notebook still runs with Restart & Run All.

---

## Task 3 — Save the model and add a Gradio drawing demo · ⏱ 2–3 h (your hands-on: 1–1.5 h) · optional deploy +1 h

**Goal:** anyone can run `python app.py`, draw a digit with the mouse and see the model's top-3 guesses.

**Main risk:** MNIST digits are white strokes on black, centred by centre of mass and scaled into a 20×20 box inside 28×28. A raw canvas drawing is none of those. Without matching preprocessing, the demo will guess badly even though test accuracy is 98%. Most of your hands-on time here goes into testing this.

### Steps
1. **[Claude]** Move `ConvolutionalNetwork` from cell 15 into a new file, `model.py`, and change the notebook to `from model import ConvolutionalNetwork`. Then the notebook and the app share one definition.
2. **[Claude]** Add a cell at the end of the notebook that saves the weights:
   ```python
   torch.save(model.state_dict(), "mnist_cnn.pt")
   ```
   The file is about 200 KB, small enough to commit.
3. **[You]** Re-run the notebook so that `mnist_cnn.pt` is created.
4. **[Claude]** Add a cell that reloads the weights into a fresh model and checks that the test accuracy matches. This proves the saved file is correct.
5. **[Claude]** Write `preprocess.py` (or a function in `app.py`) that turns a drawing into MNIST format:
   1. Take the Sketchpad output. In Gradio 4+ this is a dict, and the image is under `"composite"`.
   2. Convert it to grayscale and invert it if the background is light.
   3. Crop to the bounding box of the strokes. If the canvas is empty, return "please draw a digit".
   4. Resize so the longest side is 20 px, keeping the aspect ratio.
   5. Paste it onto a 28×28 black canvas, centred by centre of mass.
   6. Scale to 0–1 and reshape to `(1, 1, 28, 28)`.
6. **[Claude]** Write `app.py`:
   - It loads `mnist_cnn.pt` with `map_location="cpu"` and calls `model.eval()`.
   - The input is `gr.Sketchpad` with a thick brush, and the output is `gr.Label(num_top_classes=3)`.
   - Also show the preprocessed 28×28 image next to the prediction, which makes debugging easy.
   - Add a title, a one-line description and a Clear button.
7. **[You]** Run `python app.py`, open the local URL and **draw each digit 0–9 at least twice**, in different sizes and positions.
8. **[You]** Report which digits fail. **[Claude]** adjusts the preprocessing (stroke thickness, padding, centring). Expect 1–2 rounds of this.
9. **[You] (optional)** Deploy to Hugging Face Spaces for a public link:
   - Create a free Hugging Face account and a new Gradio Space.
   - Either give me the Space's git URL or upload the files yourself.
   - **[Claude]** prepares a Space-ready folder: `app.py`, `model.py`, `mnist_cnn.pt`, a trimmed `requirements.txt` and the Space `README.md` header.
   - Logging in, creating tokens and pushing to your account are yours to do.

### Definition of done
- [ ] `mnist_cnn.pt` is in the repo, and the reload check in the notebook reproduces the test accuracy.
- [ ] `model.py` is the only definition of the architecture (the notebook imports it).
- [ ] `python app.py` starts with no errors from a fresh `.venv` that has `requirements.txt` installed.
- [ ] Clicking predict with an empty canvas shows a message, not a crash.
- [ ] In your manual test, **at least 9 of 10 digits** are recognised when drawn normally (record the result).
- [ ] The preprocessed 28×28 preview is visible in the app.
- [ ] *(Optional)* The Hugging Face Space is live and its link works in a private browser window.

---

## Task 4 — README with results and plots · ⏱ 1–1.5 h (your hands-on: ~45 min)

**Goal:** someone opening the GitHub repo understands the project, sees the results and can run it in under a minute of reading.

### Steps
1. **[Claude]** Make sure every key figure is saved to `images/`:
   - `loss_curve.png` and `accuracy_curve.png` (add `plt.savefig` to the Task 1 plots)
   - `confusion_matrix.png` and `misclassified.png` (from Task 2)
2. **[You]** Record a short GIF (5–10 s) or take a screenshot of the Gradio app predicting a digit you draw, and save it as `images/demo.gif` (or `.png`). On Windows, ScreenToGif or ShareX are free tools for this.
3. **[Claude]** Draft `README.md` with these sections:
   1. **Title + one-line summary + demo GIF** (and the Hugging Face link if deployed).
   2. **Results:** a table with test accuracy, validation accuracy, epochs, training time and parameter count.
   3. **Model:** the architecture as a short table (conv 1→6 → pool → conv 6→16 → pool → FC 400→120→84→10) and the training setup (Adam, lr 0.001, batch 64, NLLLoss, 55k/5k/10k split).
   4. **Training curves:** the loss and accuracy plots.
   5. **Error analysis:** the confusion matrix, the misclassified grid and your interpretation from Task 2.
   6. **How to run:** clone → create the venv → `pip install -r requirements.txt` → open the notebook / `python app.py`.
   7. **Project structure:** a file tree with one line per file.
   8. **What I learned / next steps:** left as headings with prompts for you to fill in.
4. **[You]** Write the "What I learned / next steps" section in your own words. Ideas for next steps: data augmentation, dropout or batch norm, comparing against an MLP baseline.
5. **[You]** Proofread the README and check that every number matches the notebook output.
6. **[Claude]** Check that every image path in the README exists and every command in "How to run" works from a clean clone.
7. **[You]** Push and look at the README on GitHub to confirm the images and GIF render.

### Definition of done
- [ ] `README.md` has all eight sections, with no placeholder text left.
- [ ] Every number in the README matches the final notebook run.
- [ ] All images render on GitHub (checked on the actual repo page, not just locally).
- [ ] The "How to run" steps work from a fresh clone.
- [ ] The "What I learned" section is written by you.

---

## Project definition of done (all tasks)

- [ ] All task checklists above are ticked.
- [ ] Final repo layout:
  ```
  hand-digit-classification/
  ├── Number_classification_CNN.ipynb
  ├── model.py
  ├── app.py
  ├── mnist_cnn.pt
  ├── requirements.txt
  ├── README.md
  ├── .gitignore
  └── images/
      ├── loss_curve.png
      ├── accuracy_curve.png
      ├── confusion_matrix.png
      ├── misclassified.png
      └── demo.gif
  ```
- [ ] The `upgrades` branch is merged into `master` and pushed.

## Summary: what only you can do

| When | What |
|---|---|
| Task 0 | Approve the package installs; choose CPU or a CUDA install |
| Task 1 | Run the notebook end to end; judge whether the curves look healthy |
| Task 2 | Write your interpretation of the errors |
| Task 3 | Draw-test the demo and report failures; *(optional)* Hugging Face account and deploy |
| Task 4 | Record the demo GIF; write "What I learned"; proofread; check the page on GitHub |
| Every task | Review the changes and approve each commit; push to GitHub |
