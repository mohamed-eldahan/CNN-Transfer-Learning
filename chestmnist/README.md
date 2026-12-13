# ChestMNIST chest X-ray findings

A single-file Streamlit app. Upload a frontal chest radiograph and it scores 14 findings
independently, each with its own probability, and shows them against a threshold you set.

The whole thing is one Python file and one process: the model loads in the app, there is no
API, no second server, nothing to run in parallel. That is what Streamlit Community Cloud
can host.

**It is not a diagnosis and not medical advice.** Details under [Limits](#limits).

## Notebook

The notebook belongs at `notebooks/chestmnist-densenet121.ipynb`. It is the run that trains
DenseNet121 on ChestMNIST with `BCEWithLogitsLoss`, keeps the checkpoint with the best mean
validation AUC, and exports it to `models/`. The 0.7771 mean AUC quoted below is that run's,
from 64px images upscaled to 224.

## What the model is

- `torchvision.models.densenet121`, ImageNet weights loaded at train time, `classifier`
  replaced with `Linear(1024, 14)`. The checkpoint in `models/` is a plain state_dict: 727
  tensors, `classifier.weight` is `[14, 1024]`, about 28 MB.
- The notebook's recipe, in two stages, both with `BCEWithLogitsLoss` and mixed precision:
  1. Every parameter frozen, head only, 4 epochs, Adam, lr 1e-3. BatchNorm inside the frozen
     blocks stays in eval mode so its running statistics do not drift.
  2. `denseblock4` and `norm5` unfrozen at lr 1e-4, head at lr 1e-4, 5 epochs.
  The checkpoint kept is the one with the best mean validation AUC, and the test split is
  scored once at the end.
- Inference pipeline: `Grayscale(3)`, `Resize(224)`, `ToTensor`, ImageNet normalisation, then
  sigmoid over the 14 logits. That is the notebook's eval transform; the app reproduces it
  step for step, which is why a colour photo is converted to grayscale first.

## What it was trained on, and how well it does

- Dataset: **ChestMNIST** from MedMNIST+, the MedMNIST version of NIH ChestX-ray14. 112,120
  frontal radiographs with 14 text-mined findings. The official split is 78,468 train /
  11,219 validation / 22,433 test.
- **Notebook's saved outputs** (the run whose report is in the `.ipynb`): test mean AUC
  **0.7771** over the 14 labels. Per label, from its table: cardiomegaly, effusion and edema
  score about 0.84 to 0.87; infiltration about 0.675 and nodule about 0.665 are the weakest.
- **Read the caveat the notebook states.** That run trained on 64 pixel images upscaled to
  224. The cleaned notebook now reads 224 pixel images directly, which changes the numbers,
  so a fresh Run All replaces them. Nothing in this zip has been re-measured.
- **Where that sits.** MedMNIST v2 Table 3 reports ResNet-18 and ResNet-50 at 224 at 0.773
  mean AUC on this test split, and Google AutoML Vision at 0.778. 0.7771 is level with those
  ResNets, not a win: one run, no error bars, differences under about 0.01 AUC are noise.
  The paper publishes no DenseNet-121 row for ChestMNIST.

## Run it locally

```bash
cd chestmnist-streamlit
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

It opens on http://localhost:8501. The first run takes a minute: torch is a large download,
and the checkpoint is about 28 MB.

## Put the weights in `models/`

The app looks for `*.pth` (or `*.pt`) inside `models/` next to `app.py`, and uses the most
recently modified one. Drop the file in and reload the page. This zip ships with `models/`
empty, so the page shows the "No checkpoint is loaded" message and stops there until you add
your file. It stops on purpose: random weights would return 14 medical probabilities, and
that output should never be shown as a prediction.

Three shapes are accepted, detected automatically:

1. A plain `state_dict`, which is what `torch.save(model.state_dict(), path)` writes. This is
   what the notebook saves, and what ships here.
2. A small wrapper dict such as `{"model_state_dict": ...}`, and keys carrying a leading
   `module.` from `nn.DataParallel`. Both are unwrapped.
3. A whole pickled model, from `torch.save(model, path)`. The app uses it directly; it needs
   the same torchvision version family to unpickle.

Anything else, a corrupt file, an unzipped checkpoint, a different number of labels or a
different backbone, produces a plain message in the app instead of a traceback.

**Never unzip a `.pth`.** It looks like a zip, because it is one, but torch needs the layout
intact. If you already unzipped one, you get a folder holding `data.pkl` and a `data/`
directory. Put that folder back together with:

```bash
python fix_unzipped_checkpoint.py models/<the unzipped folder>
```

That writes `models/<folder name>.pth`, a file torch can load again. The app also spots an
unzipped folder in `models/` and says so on the page.

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repo. Commit `models/densenet121_chestmnist_best.pth` too: at
   about 28 MB it is under GitHub's 100 MiB per-file block, so no Git LFS is needed. Do not
   deploy before the weights are in the repo: the app would start and show the "No
   checkpoint is loaded" message.
2. Go to https://share.streamlit.io, click **New app**, pick the repo and branch, and set
   **Main file path** to `app.py` (or `chestmnist/app.py` if you are deploying from the
   combined repo).
3. Deploy. No secrets, no API keys, no environment variables.
4. The first build takes a few minutes (installing CPU torch is the slow part). After that it
   starts in seconds.

`requirements.txt` points pip at the CPU-only torch wheel index, so the build does not pull
in the ~2 GB of CUDA libraries the default PyPI wheel brings. Inference runs on the CPU: one
image takes well under a second, so the free tier is enough.

## Files and where they go

| File | Path in the repo | What it is |
| --- | --- | --- |
| `app.py` | `app.py` (repo root) | The whole app: model build, checkpoint loading, UI. |
| `requirements.txt` | `requirements.txt` | Pinned packages for Community Cloud. |
| `README.md` | `README.md` | This file. |
| `densenet121_chestmnist_best.pth` | `models/densenet121_chestmnist_best.pth` | The trained weights, about 28 MB. Not in this zip; put your own file here. |
| `export_weights_cell.py` | not needed at runtime | Paste-in cell that saves the checkpoint from the notebook. |
| `fix_unzipped_checkpoint.py` | `fix_unzipped_checkpoint.py` | Not used at runtime. Rebuilds a `.pth` from an unzipped checkpoint folder. |
| `.gitignore` | `.gitignore` | Python and venv noise. |
| `models/.gitkeep` | `models/.gitkeep` | Keeps the empty `models/` folder in git until the weights land. |

The app resolves `models/` relative to `app.py`, so the two must stay next to each other.

## Limits

- **Not a diagnosis, not a screening tool, not medical advice.** It is a research model over
  a public research dataset. MedMNIST says the collection is not intended for clinical use,
  and this app is not either.
- **The threshold is not validated.** The reported metric is AUC, which is threshold-free, so
  no operating point was chosen during training. The slider decides which probabilities are
  shown as positive. It does not make the model more or less right.
- **Radiographs only.** Training images were frontal chest X-rays. A phone photo of a screen,
  a lateral view, or a CT slice will produce confident nonsense.
- **The labels are noisy.** They were mined from radiology reports rather than drawn by hand,
  and label quality differs per finding. That sets a ceiling no backbone fixes.
- **The rare labels are the least trustworthy.** Hernia appears in about 0.2% of images, so
  its score moves by several points if a single image changes.
- **The class order in `app.py` must match the dataset's.** `atelectasis ... hernia` is
  MedMNIST's label order. Reordering the list silently mislabels every score.

## Data and licence

- **ChestMNIST** comes from MedMNIST v2 (Yang et al., *Scientific Data* 2023,
  https://doi.org/10.1038/s41597-022-01721-8) and MedMNIST+ v3.0 (2024,
  https://doi.org/10.5281/zenodo.10519652). Licensed CC BY 4.0; the MedMNIST code is MIT.
- **NIH ChestX-ray14**, the source collection, is public domain (CC0 1.0) per the MedMNIST
  paper's dataset table: Wang, X. et al., CVPR 2017.
- The starting weights are torchvision's DenseNet-121, BSD-3-Clause.

## If something goes wrong

- **"No checkpoint is loaded"**: `models/` is empty, or the file is not a `.pth`/`.pt`. Drop
  the file in and reload.
- **"is an unzipped checkpoint"**: you unzipped the `.pth`. Run
  `python fix_unzipped_checkpoint.py models/<folder>`.
- **"This checkpoint outputs N labels"**: the head is not the 14-output head. Re-export from
  the notebook that trained it.
- **"does not fit the DenseNet-121 architecture"**: usually a state_dict from a different
  backbone, or one saved mid-training with a wrapper. The message names the first mismatched
  key.
- **First page load is slow**: the container is installing torch on a cold start.
