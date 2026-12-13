# Five CNN transfer-learning projects, one repo

Five image classifiers, each trained by fine-tuning an ImageNet backbone, each shipped as a
single-file Streamlit app. Every folder is self-contained: one `app.py`, one `models/`
folder, one `notebooks/` folder for the training notebook, one README. They live in one repo
so the work is in one place, and each one deploys as its own Streamlit app.

| Project | Model | Dataset | Headline result | Notebook | App |
| --- | --- | --- | --- | --- | --- |
| `trashnet` | MobileNetV3-Large | TrashNet, 2,527 photos, 6 classes | 92.49% test accuracy on a 253-photo split | `trashnet/notebooks/trashnet-mobilenetv3.ipynb` | `trashnet/app.py` |
| `derma` | ResNet50 | DermaMNIST at 64px, 10,015 images, 7 classes | 78.40% accuracy, 68.47% balanced accuracy | `derma/notebooks/dermamnist-resnet50.ipynb` | `derma/app.py` |
| `food101` | GoogLeNet | Food-101, 101,000 photos, 101 classes | 70.11% top-1, 90.46% top-5 | `food101/notebooks/food101-googlenet.ipynb` | `food101/app.py` |
| `pets` | VGG16 | Oxford-IIIT Pet, 7,349 photos, 37 breeds | 89.04% test accuracy, test-selected | `pets/notebooks/oxford-pets-vgg16.ipynb` | `pets/app.py` |
| `chestmnist` | DenseNet121 | ChestMNIST, 112,120 radiographs, 14 labels | 0.7771 mean AUC over the 14 labels | `chestmnist/notebooks/chestmnist-densenet121.ipynb` | `chestmnist/app.py` |

What each number is worth, before you quote it anywhere:

- **TrashNet, 92.49%**: the notebook's figure, not a measurement of the checkpoint in
  `models/`. One test photo is 0.4 points of accuracy, and only 13 test photos are `trash`.
- **DermaMNIST, 78.40% / 68.47%**: the balanced number is the honest one, because `nv` is two
  thirds of the data.
- **Food-101, 70.11% top-1**: scored once on the 25,250-photo test split, never used to pick
  an epoch.
- **Oxford Pets, 89.04%**: the original Colab run chose the best of five epochs on the test
  set, so this is the best of five scores rather than an estimate for unseen images. The
  cleaned notebook adds a validation split and has not been run yet.
- **ChestMNIST, 0.7771 mean AUC**: from the run that trained on 64px images. The cleaned
  notebook reads 224px and needs one Run All before its numbers replace these.

Every number above comes from the notebook that produced the weights, not from a fresh
measurement of the checkpoint. Each project README says what its number is worth, and each
app repeats the caveat in its About panel.

## How to add your notebooks

Each project folder has a `notebooks/` folder waiting for its notebook. To add one:

1. In Kaggle, open the finished notebook and download it (**File > Download**, or the
   download icon in the editor toolbar).
2. Rename the file to the notebook path in the table above.
3. Drop it into that project's `notebooks/` folder.
4. Commit it, for example `git add trashnet/notebooks/trashnet-mobilenetv3.ipynb` then
   `git commit -m "Add TrashNet notebook"`.

Each `notebooks/` folder carries a `.gitkeep` so git keeps the folder until the notebook
lands. Leave it in place; it costs nothing once the notebook is there.

## Layout

```
.
├── README.md                 this file
├── requirements.txt          what Streamlit installs for every app in this repo
├── .gitignore
├── trashnet/
│   ├── app.py                the whole app
│   ├── requirements.txt      identical copy, so the folder also works on its own
│   ├── README.md
│   ├── export_weights_cell.py
│   ├── notebooks/            trashnet-mobilenetv3.ipynb goes here
│   └── models/               put mobilenet_trashnet_best.pth here
├── derma/                    app.py, README.md, fix_unzipped_checkpoint.py, notebooks/, models/
├── food101/                  app.py, README.md, export_weights_cell.py, notebooks/, models/
├── pets/                     app.py, README.md, export_weights_cell.py, notebooks/, models/
└── chestmnist/               app.py, README.md, export_weights_cell.py, notebooks/, models/
```

`fix_unzipped_checkpoint.py` ships with `derma`, `food101`, `pets` and `chestmnist`. Those
four apps also detect an unzipped checkpoint sitting in `models/` and say so on the page.
`trashnet`'s app has no such check, so it does not carry the script.

## Weights: file, folder and size

The repo ships with every `models/` folder empty. Each app shows a plain "No checkpoint is
loaded" message and stops until its weights are in place; none of them predicts from random
weights.

| Folder | Weight file | Size (float32) | GitHub |
| --- | --- | --- | --- |
| `trashnet/models/` | `mobilenet_trashnet_best.pth` | 16.8 MB | commits directly |
| `derma/models/` | `resnet50_dermamnist_best.pth` | 94.1 MB | commits directly, with a warning above 50 MiB |
| `food101/models/` | `googlenet_food101_best.pth` | 48.3 MB | commits directly |
| `pets/models/` | `vgg16_pets_best.pth` | 537.6 MB | needs Git LFS (float16 is 268.8 MB and also needs LFS) |
| `chestmnist/models/` | `densenet121_chestmnist_best.pth` | 27.9 MB | commits directly |

Those sizes are the parameter counts of each model with its replaced head, times four bytes.
GitHub blocks any file over 100 MiB and warns above 50 MiB, so only `pets` needs anything
special.

Each folder's `export_weights_cell.py` is the cell to paste at the end of the matching
notebook. It saves a plain state_dict and prints the shapes to check against.

### Git LFS, only if you commit the VGG16 weights

```bash
git lfs install
git lfs track "*.pth"
git add .gitattributes
```

Commit `.gitattributes` before the weights, then add the file as usual. Streamlit's own FAQ
recommends LFS for model files this large. If you would rather not carry 538 MB in git
history, keep the VGG16 weights out of the repo and note in the app's README where they live
instead; the pets app will simply show its no-checkpoint message.

## Deploy the five apps

All five deploy from this one repo, one Streamlit app each. Streamlit Community Cloud
initializes every app from the root of the repository, even when the entry point is in a
subdirectory, so the root `requirements.txt` is what gets installed for all five, and the
`.streamlit/config.toml` (if you ever add one) belongs at the root too.

For each app: https://share.streamlit.io, **New app**, same repo and branch, and this main
file path:

| App | Main file path |
| --- | --- |
| TrashNet waste sorting | `trashnet/app.py` |
| DermaMNIST skin lesions | `derma/app.py` |
| Food-101 food classifier | `food101/app.py` |
| Oxford Pets breeds | `pets/app.py` |
| ChestMNIST findings | `chestmnist/app.py` |

No secrets, no API keys, no environment variables in any of the five.

Two things worth knowing before you deploy:

- **Each app finds its own `models/` folder.** Every `app.py` resolves `models/` relative to
  its own file, so a subdirectory layout works without any path configuration.
- **`pets` is the heavy one.** VGG16 is 538 MB of weights in memory. Community Cloud gives an
  app between 690 MB and 2.7 GB; the pets app sits above the bottom of that range. If it
  shows the resource-limit page, use the float16 checkpoint (the app upcasts it on load).

`requirements.txt` points pip at the CPU-only torch wheel index, so a build installs about
200 MB instead of pulling in 2 GB of CUDA libraries. Inference runs on the CPU for all five:
one image takes roughly a second with VGG16 and well under a second with the others.

## Run locally

One virtual environment at the root covers all five apps:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run trashnet/app.py
streamlit run pets/app.py        # or any of the other three
```

Drop each project's weights into its own `models/` folder first, or the page will say no
checkpoint is loaded.

## Rules that keep the apps correct

- **Never unzip a `.pth`.** torch saves it as a zip, and unzipping breaks the layout. If it
  already happened, run `python fix_unzipped_checkpoint.py models/<folder>` from that
  project's directory.
- **Do not reorder a class list.** Each `app.py` carries the dataset's label order in a
  module-level list, and reordering it silently mislabels every prediction. The order is
  documented in each file: TrashNet's six classes, MedMNIST's DermaMNIST and ChestMNIST label
  orders, Food-101's alphabetical classes, and the Oxford Pets class ids 1 to 37.
- **The transforms match the notebooks.** Resize 256 then centre crop 224 for TrashNet,
  Food-101 and Pets; 224 with ImageNet normalisation for Derma and Chest; grayscale repeated
  to three channels for ChestMNIST.

## Data and licences

- **TrashNet**: Gary Thung and Mindy Yang, Stanford CS229 project, 2016.
- **DermaMNIST**: MedMNIST v2, derived from HAM10000, which is CC BY-NC 4.0 (non-commercial).
- **Food-101**: Bossard, Guillaumin and Van Gool, ECCV 2014.
- **Oxford-IIIT Pet**: Parkhi, Vedaldi, Zisserman and Jawahar, CVPR 2012, CC BY-SA 4.0.
- **ChestMNIST**: MedMNIST v2 and MedMNIST+ v3.0, derived from NIH ChestX-ray14 (public
  domain), CC BY 4.0. Not for clinical use.
- The ImageNet starting weights come from torchvision, BSD-3-Clause.

The derma and chestmnist apps are research demos. Neither is a diagnosis or medical advice,
and the derma data's non-commercial licence travels with any weights trained on it.
