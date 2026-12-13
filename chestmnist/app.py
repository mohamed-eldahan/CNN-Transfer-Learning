"""ChestMNIST multi-label chest X-ray classifier: a single-file Streamlit app.

Rebuilds the DenseNet-121 model from the ChestMNIST notebook, loads a checkpoint from
models/, and scores an uploaded chest radiograph against 14 findings. Everything runs in
this one process: no API, no second server.

This is not a diagnostic tool. See the About panel in the app and the README.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms

# The 14 findings in MedMNIST's label order (0..13), from medmnist.INFO["chestmnist"].
# This order is load-bearing: reordering the list silently mislabels every score.
CLASS_NAMES = [
    "atelectasis",    # 0
    "cardiomegaly",   # 1
    "effusion",       # 2
    "infiltration",   # 3
    "mass",           # 4
    "nodule",         # 5
    "pneumonia",      # 6
    "pneumothorax",   # 7
    "consolidation",  # 8
    "edema",          # 9
    "emphysema",      # 10
    "fibrosis",       # 11
    "pleural",        # 12
    "hernia",         # 13
]

NUM_LABELS = len(CLASS_NAMES)

MODELS_DIR = Path(__file__).resolve().parent / "models"

# The notebook's evaluation pipeline: the npz images are single-channel, the ImageNet
# backbone expects three, so the image is repeated across channels, resized to 224, then
# normalised with ImageNet statistics. The notebook trained and scored through exactly
# these steps.
EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

CHECKPOINT_HINT = (
    "Put the trained checkpoint (`densenet121_chestmnist_best.pth`) in the `models/` "
    "folder next to `app.py`, then reload this page. Do not unzip it: a `.pth` is a zip "
    "on the inside, and unzipping breaks it."
)


class CheckpointError(Exception):
    """A problem with the checkpoint file. The message is shown to the user as it is."""


# --------------------------------------------------------------------------- #
# Checkpoint loading
# --------------------------------------------------------------------------- #


def _state_dict_from_dict(obj: dict):
    """Return the flat tensor dict inside a state_dict, or inside a small wrapper dict."""
    if not obj:
        return None
    if all(torch.is_tensor(value) for value in obj.values()):
        return obj
    for key in ("state_dict", "model_state_dict", "model_state", "model", "net", "weights"):
        inner = obj.get(key)
        if isinstance(inner, dict) and inner and all(torch.is_tensor(v) for v in inner.values()):
            return inner
    return None


def _strip_module_prefix(state_dict: dict) -> dict:
    if any(key.startswith("module.") for key in state_dict):
        return {
            key[len("module.") :] if key.startswith("module.") else key: value
            for key, value in state_dict.items()
        }
    return state_dict


def _first_line(text: str) -> str:
    for line in str(text).splitlines():
        if line.strip():
            return line.strip()
    return str(text)


def _build_densenet121() -> nn.Module:
    """DenseNet-121 with a 14-output head, matching the notebook's model exactly.

    The notebook replaced the 1,000-way classifier with `nn.Linear(1024, 14)` and kept
    `BCEWithLogitsLoss`, so the head is a plain linear layer and the app applies sigmoid
    itself.
    """
    model = models.densenet121(weights=None)
    model.classifier = nn.Linear(1024, NUM_LABELS)
    return model


def _module_out_features(module: nn.Module) -> int:
    head = getattr(module, "classifier", None)
    if not isinstance(head, nn.Linear):
        raise CheckpointError(
            "The saved model has no `classifier` linear layer, so it is not the "
            "DenseNet-121 classifier from the notebook."
        )
    return int(head.out_features)


def _model_from_state_dict(state_dict: dict):
    head_weight = state_dict.get("classifier.weight")
    head_bias = state_dict.get("classifier.bias")
    if head_weight is None or head_bias is None:
        raise CheckpointError(
            "This file holds tensors but not a DenseNet-121 classifier: the keys "
            "`classifier.weight` and `classifier.bias` are missing."
        )

    num_labels = int(head_weight.shape[0])
    if num_labels != NUM_LABELS:
        raise CheckpointError(
            f"This checkpoint outputs {num_labels} labels, but this app expects "
            f"{NUM_LABELS} ChestMNIST findings. If it says 1000, the notebook saved the "
            "model before the head was replaced."
        )

    features = int(head_weight.shape[1])
    if features != 1024:
        raise CheckpointError(
            f"The head takes {features} features per image, but DenseNet-121's pooled "
            "output is 1024. This looks like a different backbone, so it is not the model "
            "from the notebook."
        )

    if "features.conv0.weight" not in state_dict:
        raise CheckpointError(
            "The keys are not a DenseNet-121 state_dict (no `features.conv0.weight`). "
            "Re-export it from the notebook that trained it."
        )

    # Build on the meta device and hand the real tensors over, so the process never holds
    # a random copy and the checkpoint at once.
    try:
        with torch.device("meta"):
            model = _build_densenet121()
        model.load_state_dict(state_dict, strict=True, assign=True)
    except (TypeError, RuntimeError):
        # No `assign` on this torch, or the checkpoint does not fit: build for real and
        # let the ordinary path produce the readable error.
        model = _build_densenet121()
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc2:
            raise CheckpointError(
                "The checkpoint does not fit the DenseNet-121 architecture this app builds: "
                + _first_line(exc2)
            ) from exc2
    return model, f"plain state_dict ({len(state_dict)} tensors)"


def load_checkpoint(path: Path):
    """Load a plain state_dict or a whole pickled nn.Module. Returns (model, description)."""
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # corrupt file, unzipped checkpoint, wrong torch version
        raise CheckpointError(
            f"`models/{path.name}` could not be read by torch ({type(exc).__name__}). "
            "If you unzipped it, that is the problem: torch saves a `.pth` as a zip and "
            "needs its layout intact. Re-export the weights from the notebook, or run "
            "`python fix_unzipped_checkpoint.py <unzipped folder>` to rebuild the file."
        ) from exc

    if isinstance(obj, nn.Module):
        num_labels = _module_out_features(obj)
        if num_labels != NUM_LABELS:
            raise CheckpointError(
                f"The saved model outputs {num_labels} labels, but this app expects "
                f"{NUM_LABELS} ChestMNIST findings."
            )
        obj.eval()
        return obj, f"full saved model ({type(obj).__name__})"

    state_dict = _state_dict_from_dict(obj) if isinstance(obj, dict) else None
    if state_dict is None:
        raise CheckpointError(
            "This file is neither a state_dict nor a saved model. Save the weights with "
            "`torch.save(model.state_dict(), path)` or `torch.save(model, path)`."
        )

    state_dict = _strip_module_prefix(state_dict)
    model, label = _model_from_state_dict(state_dict)
    model.eval()
    return model, label


def find_checkpoint(models_dir: Path = MODELS_DIR):
    """Return the checkpoint to use: the newest .pth/.pt in models/, or None."""
    if not models_dir.is_dir():
        return None
    candidates = [
        p for p in models_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".pth", ".pt"}
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def unzipped_checkpoint_dir(models_dir: Path = MODELS_DIR):
    """Return a directory in models/ (or one level below it) that is an unzipped checkpoint."""
    if not models_dir.is_dir():
        return None

    def looks_unzipped(path: Path) -> bool:
        return path.is_dir() and (path / "data.pkl").is_file() and (path / "data").is_dir()

    for entry in sorted(models_dir.iterdir()):
        if looks_unzipped(entry):
            return entry
        if entry.is_dir():
            for nested in sorted(entry.iterdir()):
                if looks_unzipped(nested):
                    return nested
    return None


@st.cache_resource(show_spinner="Loading the model")
def cached_model(path_str: str, modified: float):
    return load_checkpoint(Path(path_str))


def prepare_image(image: Image.Image) -> Image.Image:
    """EXIF-correct and RGB. The eval transform handles grayscale and sizing."""
    return ImageOps.exif_transpose(image).convert("RGB")


def predict(model: nn.Module, image: Image.Image) -> torch.Tensor:
    """Return 14 independent probabilities, one per finding."""
    tensor = EVAL_TRANSFORM(prepare_image(image)).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
    return torch.sigmoid(logits.squeeze(0))


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #


def about(loaded: str | None = None) -> None:
    st.markdown(
        """
**What this is.** A DenseNet-121 network fine-tuned on ChestMNIST, the MedMNIST version
of NIH ChestX-ray14: 112,120 frontal chest radiographs, each labelled with up to 14
thoracic findings. It is a multi-label model, so every finding gets its own independent
probability rather than competing in a single softmax.

**How it was trained.** ImageNet weights, the whole backbone frozen and the 1,000-way
head replaced with a 14-way linear layer for 4 epochs, then the last dense block
(`denseblock4` and `norm5`) unfrozen for 5 more. The loss is binary cross-entropy over
the 14 labels, and the epoch kept is the one with the best mean validation AUC.

**How well it does.** Mean AUC 0.7771 over the 14 findings on the 22,433-image test
split. Read that with the caveat the notebook states: the run behind it trained on 64
pixel images upscaled to 224, while the cleaned notebook now reads 224 pixel images
directly. The per-label spread is wide. Cardiomegaly, effusion and edema score around
0.84 to 0.87, while nodule and infiltration sit near 0.67, and those are the findings
that depend on fine detail. This app does not re-measure the checkpoint.

**What the threshold means.** AUC is threshold-free, so the model never picked an
operating point. The slider here is a display choice: it decides which probabilities are
shown as positive. Nothing in the training run says 0.5 is the right cut, and a different
cut changes how many findings appear without changing the model.

**What it is not.** Not a diagnosis, not a screening tool, not medical advice. MedMNIST
says plainly that the collection is not intended for clinical use. The labels were mined
from radiology reports rather than drawn by hand, so they carry label noise that no
model can remove. It also expects frontal chest radiographs: a phone photo of a screen,
a lateral view, or any other kind of image will produce confident nonsense.
"""
    )
    if loaded:
        st.caption(f"Loaded checkpoint: `models/{loaded}`.")


def main() -> None:
    st.set_page_config(
        page_title="ChestMNIST chest X-ray findings", page_icon="🫁", layout="wide"
    )

    st.title("ChestMNIST chest X-ray findings")
    st.markdown(
        "Upload a frontal chest radiograph. The model scores 14 findings independently "
        "and shows each probability. Nothing here is a diagnosis."
    )
    st.caption(
        "DenseNet-121 fine-tuned on ChestMNIST. Research demo over a public dataset, not "
        "a clinical tool."
    )

    checkpoint = find_checkpoint()
    if checkpoint is None:
        st.warning(
            "No checkpoint is loaded, so the model is not ready to predict. "
            f"{CHECKPOINT_HINT}"
        )
        unzipped = unzipped_checkpoint_dir()
        if unzipped is not None:
            st.error(
                f"`models/{unzipped.name}/` is an unzipped checkpoint: it has `data.pkl` "
                "and a `data/` folder. torch cannot load it in that state. Run "
                f"`python fix_unzipped_checkpoint.py models/{unzipped.name}` to rebuild a "
                "valid `.pth`."
            )
        st.info(
            "The app stops here on purpose. Without the trained weights, DenseNet-121 "
            "would return random probabilities for 14 medical findings, which is exactly "
            "the kind of output nobody should read."
        )
        with st.expander("About this model"):
            about()
        st.stop()

    try:
        model, description = cached_model(str(checkpoint), checkpoint.stat().st_mtime)
    except CheckpointError as exc:
        st.error(str(exc))
        st.caption(f"File: `models/{checkpoint.name}`")
        with st.expander("About this model"):
            about()
        st.stop()

    left, right = st.columns([1, 1.2], gap="large")

    image = None
    with left:
        upload = st.file_uploader(
            "Frontal chest X-ray",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )
        if upload is not None:
            try:
                image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
            except (UnidentifiedImageError, OSError):
                st.error("That file could not be opened as an image. Try a JPEG or PNG.")
                image = None
        if image is not None:
            st.image(image, caption=f"Your image ({image.width}x{image.height})", width=420)
        st.caption(
            "Training images were 1-channel radiographs. A colour photo is converted to "
            "grayscale, which is what the notebook's eval transform did too."
        )

    with right:
        if image is None:
            st.info("Add a chest X-ray to see the scores.")
        else:
            threshold = st.slider(
                "Probability threshold", min_value=0.05, max_value=0.95, value=0.50,
                step=0.05,
                help=(
                    "Only a display cut. The model's reported metric is AUC, which is "
                    "threshold-free, so no value here was validated."
                ),
            )

            probs = predict(model, image)
            values = probs.tolist()
            ranked = sorted(range(NUM_LABELS), key=lambda i: values[i], reverse=True)
            above = [i for i in ranked if values[i] >= threshold]

            c1, c2 = st.columns(2)
            c1.metric("Findings above threshold", f"{len(above)} of {NUM_LABELS}")
            c2.metric(
                "Highest scoring finding",
                f"{CLASS_NAMES[ranked[0]].capitalize()} ({values[ranked[0]]:.0%})",
            )

            if above:
                st.markdown(
                    "**Above the threshold:** "
                    + ", ".join(CLASS_NAMES[i] for i in above)
                )
            else:
                st.markdown("**Above the threshold:** none")

            st.markdown("**All 14 findings**")
            for index in ranked:
                p = values[index]
                bar, pct = st.columns([4, 1])
                label = CLASS_NAMES[index].capitalize()
                if p >= threshold:
                    label = f"**{label}**"
                bar.progress(p, text=label)
                pct.markdown(f"{p:.0%}")

            st.caption(
                "Independent scores, not competing classes: they do not add up to 100%. "
                "A high score is not a finding and a low score is not a clearance."
            )

    with st.expander("About this model"):
        about(f"{checkpoint.name} ({description})")

    st.divider()
    st.caption(
        "Data: ChestMNIST from MedMNIST+ (Yang et al., 2024), derived from NIH "
        "ChestX-ray14 (Wang et al., 2017). Model: torchvision DenseNet-121, fine-tuned. "
        "Not for clinical use."
    )


if __name__ == "__main__":
    main()
