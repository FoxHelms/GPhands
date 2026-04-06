import torch
import torchvision
import numpy as np
import random
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image
from tqdm import tqdm
from pathlib import Path

import yaml


class HandBBoxDataset(Dataset):
    """Loads images and YOLO-format bounding box labels (cx, cy, w, h)."""

    def __init__(self, image_dir, label_dir, transform=None, max_samples=None, mosaic_prob=0.0):
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)
        self.transform = transform
        self.mosaic_prob = mosaic_prob

        self.samples = []
        for img_path in sorted(self.image_dir.glob("*.jpg")):
            label_path = self.label_dir / (img_path.stem + ".txt")
            if label_path.exists():
                self.samples.append((img_path, label_path))

        if max_samples is not None:
            self.samples = self.samples[:max_samples]

    def __len__(self):
        return len(self.samples)

    def _load_image_and_bbox(self, idx):
        img_path, label_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        with open(label_path, "r") as f:
            parts = f.readline().strip().split()
        bbox = [float(x) for x in parts[1:5]]
        return image, bbox

    def _load_mosaic(self, idx):
        indices = [idx] + random.choices(range(len(self.samples)), k=3)
        imgs, bboxes = [], []
        for i in indices:
            img, bbox = self._load_image_and_bbox(i)
            imgs.append(img.resize((112, 112)))
            bboxes.append(bbox)

        mosaic = Image.new("RGB", (224, 224))
        offsets = [(0, 0), (112, 0), (0, 112), (112, 112)]
        for img, (ox, oy) in zip(imgs, offsets):
            mosaic.paste(img, (ox, oy))

        # Use the primary image's bbox, scaled into its top-left quadrant
        cx, cy, w, h = bboxes[0]
        bbox = torch.tensor([cx * 0.5, cy * 0.5, w * 0.5, h * 0.5])

        if self.transform:
            mosaic = self.transform(mosaic)
        return mosaic, bbox

    def __getitem__(self, idx):
        if self.mosaic_prob > 0 and random.random() < self.mosaic_prob and len(self.samples) >= 4:
            return self._load_mosaic(idx)

        image, bbox = self._load_image_and_bbox(idx)
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(bbox)

import math

def calculate_lr(epoch, n_epoch, lr0, lrf):
    "use cosine anneal to calculate a learning rate"
    return lrf + 0.5 * (lr0 - lrf) * (1 + math.cos(math.pi * epoch / n_epoch))

# --- Config ---

with open("./datasets/hand-keypoints-5k-cleaned/data.yaml", "r") as f:
    config = yaml.safe_load(f)

dataset_root = Path("./datasets/hand-keypoints-5k-cleaned")
val_root = Path("./datasets/hands_val_roboflow")
train_img_dir = dataset_root / "train" / "images"
train_lbl_dir = dataset_root / "train" / "labels"
val_img_dir = val_root / "val" / "images"
val_lbl_dir = val_root / "val" / "labels"

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.3),
    transforms.ColorJitter(brightness=0.3, contrast=0.2),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

training_data = HandBBoxDataset(train_img_dir, train_lbl_dir, transform=train_transform, max_samples=5000, mosaic_prob=0.3)
val_data = HandBBoxDataset(val_img_dir, val_lbl_dir, transform=val_transform, max_samples=1000)

val_subset_size = min(200, len(val_data))
val_subset = Subset(val_data, range(val_subset_size))

print(f"Training samples: {len(training_data)}")
print(f"Validation subset: {val_subset_size}")


model_name = "mobilenet_v3_small_head"
model = torchvision.models.mobilenet_v3_small(weights='DEFAULT')

# Replace classifier tail with bbox regression head (4 outputs: cx, cy, w, h)
in_features = model.classifier[-1].in_features
model.classifier[-1] = nn.Linear(in_features, 4)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Training {trainable:,} / {total:,} parameters ({100*trainable/total:.1f}%)")


# --- Metrics ---

def compute_iou(pred, target):
    """Per-sample IoU between (cx, cy, w, h) boxes. Returns a tensor of shape (N,)."""
    pred_x1 = pred[:, 0] - pred[:, 2] / 2
    pred_y1 = pred[:, 1] - pred[:, 3] / 2
    pred_x2 = pred[:, 0] + pred[:, 2] / 2
    pred_y2 = pred[:, 1] + pred[:, 3] / 2

    tgt_x1 = target[:, 0] - target[:, 2] / 2
    tgt_y1 = target[:, 1] - target[:, 3] / 2
    tgt_x2 = target[:, 0] + target[:, 2] / 2
    tgt_y2 = target[:, 1] + target[:, 3] / 2

    inter_x1 = torch.max(pred_x1, tgt_x1)
    inter_y1 = torch.max(pred_y1, tgt_y1)
    inter_x2 = torch.min(pred_x2, tgt_x2)
    inter_y2 = torch.min(pred_y2, tgt_y2)

    inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    pred_area = (pred_x2 - pred_x1) * (pred_y2 - pred_y1)
    tgt_area = (tgt_x2 - tgt_x1) * (tgt_y2 - tgt_y1)
    union_area = pred_area + tgt_area - inter_area

    return inter_area / union_area.clamp(min=1e-6)


MAP_THRESHOLDS = np.arange(0.5, 1.0, 0.05)

def compute_map(ious, thresholds=MAP_THRESHOLDS):
    """mAP across IoU thresholds. For a single-class single-box regressor,
    AP at a threshold is the fraction of predictions with IoU >= threshold."""
    aps = [(ious >= t).float().mean().item() for t in thresholds]
    return float(np.mean(aps))


def eval_val(model, val_loader):
    """Run val set and return (val_loss, mAP@0.5, mAP@[.50:.95])."""
    model.eval()
    all_preds, all_targets = [], []
    running_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for images, bboxes in val_loader:
            preds = model(images)
            running_loss += criterion(preds, bboxes).item()
            n_batches += 1
            all_preds.append(preds)
            all_targets.append(bboxes)

    val_loss = running_loss / max(n_batches, 1)
    ious = compute_iou(torch.cat(all_preds), torch.cat(all_targets))
    map_50 = (ious >= 0.5).float().mean().item()
    map_5095 = compute_map(ious)
    return val_loss, map_50, map_5095


# --- Training ---

train_loader = DataLoader(training_data, batch_size=64, shuffle=True)
val_loader = DataLoader(val_subset, batch_size=64, shuffle=False)

# SmoothL1 is more robust to outliers than MSE for bbox regression
criterion = nn.SmoothL1Loss()
lr0 = 1e-3
lrf = 1e-5
optimizer = optim.Adam(model.parameters(), lr=lr0)
n_epochs = 50

training_losses = []
val_losses = []
map_50_history = []
map_5095_history = []

model.train()
for epoch in range(n_epochs):
    lr = calculate_lr(epoch, n_epochs, lr0=lr0, lrf=lrf)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    running_loss = 0.0
    n_batches = 0

    for images, bboxes in tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs}", leave=False):
        optimizer.zero_grad()
        preds = model(images)
        loss = criterion(preds, bboxes)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        n_batches += 1

    epoch_train_loss = running_loss / n_batches
    training_losses.append(epoch_train_loss)

    epoch_val_loss, epoch_map50, epoch_map5095 = eval_val(model, val_loader)
    val_losses.append(epoch_val_loss)
    map_50_history.append(epoch_map50)
    map_5095_history.append(epoch_map5095)
    model.train()

    if epoch <= 5:
        print(f"Epoch {epoch+1}: train_loss={epoch_train_loss:.6f}, "
              f"val_loss={epoch_val_loss:.6f}, "
              f"mAP@.50={epoch_map50:.4f}, mAP@[.50:.95]={epoch_map5095:.4f}")

    if epoch % 5 == 0:
        print(f"Epoch {epoch+1}: train_loss={epoch_train_loss:.6f}, "
              f"val_loss={epoch_val_loss:.6f}, "
              f"mAP@.50={epoch_map50:.4f}, mAP@[.50:.95]={epoch_map5095:.4f}")

print(f"\nFinal  mAP@0.50:      {map_50_history[-1]:.4f}")
print(f"Final  mAP@[.50:.95]: {map_5095_history[-1]:.4f}")


# --- Save model ---

PATH = f"./models/{model_name}_model_weights_{n_epochs}_epochs.pt"
torch.save(model.state_dict(), PATH)
print(f"Model saved to {PATH}")


# --- Plot results ---

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("MobileNet V3 Small — Bounding Box Training")

epochs = range(1, n_epochs + 1)
ax1.plot(epochs, training_losses, label="Train Loss")
ax1.plot(epochs, val_losses, label="Val Loss", linestyle="--")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss (SmoothL1)")
ax1.set_title(f"Loss over {n_epochs} epochs")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(epochs, map_50_history, label="mAP@0.50", marker="o", markersize=4)
ax2.plot(epochs, map_5095_history, label="mAP@[.50:.95]", marker="s", markersize=4)
ax2.set_xlabel("Epoch")
ax2.set_ylabel("mAP")
ax2.set_title("Mean Average Precision")
ax2.set_ylim(0, 1.05)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"./models/{model_name}_training_{n_epochs}_epochs.png", dpi=150)
plt.show()
