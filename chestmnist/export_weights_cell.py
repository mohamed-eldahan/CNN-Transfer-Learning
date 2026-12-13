# Paste this as the LAST cell of the ChestMNIST DenseNet-121 notebook and run it.
# It writes a plain state_dict that app.py loads without any conversion.

import os
import torch

model.eval()
OUT = "/kaggle/working/densenet121_chestmnist_best.pth"
torch.save(model.state_dict(), OUT)

state = model.state_dict()
print(f"saved {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")
print(f"tensors: {len(state)}")
print(f"head: {model.classifier}")
print(f"classifier.weight shape: {tuple(state['classifier.weight'].shape)}   (expect (14, 1024))")

back = torch.load(OUT, map_location="cpu", weights_only=True)
print(f"reloads: {tuple(back['classifier.weight'].shape)}")
print("Download it from the notebook's Output tab and put it in models/ as-is.")
print("Do not zip it, and never unzip a .pth.")
