"""
PyTorch training script for organoid segmentation model.
This script trains a U-Net model using the exported dataset.
"""

import os
import json
import argparse
import logging
import time
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Logging settings - let's see what happens during training
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("training.log"),
    ]
)
logger = logging.getLogger("organoid_train")


class OrganoidDataset(Dataset):
    """
    Organoid segmentation dataset.
    Reads image and mask paths from metadata.json and returns
    tensors compatible with PyTorch DataLoader.
    """

    def __init__(self, root_dir, split="train", img_size=256):
        """
        Load and prepare the dataset.
        metadata.json must be inside root_dir, we read the paths from there.
        """
        super().__init__()
        self.root_dir = Path(root_dir)
        self.split = split
        self.img_size = img_size

        # Read metadata.json
        metadata_path = self.root_dir.parent / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, "r") as f:
                self.metadata = json.load(f)
        else:
            logger.warning(f"metadata.json not found: {metadata_path}")
            self.metadata = {}

        # Collect image-mask pairs
        self.samples = self._collect_samples()
        logger.info(f"{split} set: {len(self.samples)} samples loaded")

    def _collect_samples(self):
        """Match image and mask files."""
        samples = []
        images_dir = self.root_dir / "images" / self.split
        masks_dir = self.root_dir / "masks" / self.split

        if not images_dir.exists():
            return samples

        for img_path in sorted(images_dir.glob("*.*")):
            if img_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
                # Search for mask file with the same name
                mask_candidates = list(masks_dir.glob(f"*{img_path.stem}*"))
                if mask_candidates:
                    samples.append({
                        "image": str(img_path),
                        "mask": str(mask_candidates[0]),
                    })
                else:
                    # Add image even without mask, create empty mask
                    samples.append({
                        "image": str(img_path),
                        "mask": None,
                    })

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Return a single sample. Load and resize image and mask,
        convert to tensor. Augmentation can be done here, but for now
        we keep it simple; we can add it later if needed.
        """
        sample = self.samples[idx]

        # Load and resize image
        image = cv2.imread(sample["image"])
        if image is None:
            image = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        image = cv2.resize(image, (self.img_size, self.img_size))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load and resize mask
        if sample["mask"] and os.path.exists(sample["mask"]):
            mask = cv2.imread(sample["mask"], cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, (self.img_size, self.img_size),
                            interpolation=cv2.INTER_NEAREST)
        else:
            mask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)

        # Convert to binary mask (0 or 1)
        mask = (mask > 127).astype(np.float32)

        # NumPy -> Tensor conversion
        # Image: (H, W, C) -> (C, H, W) and normalize to [0, 1]
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()

        return image_tensor, mask_tensor


class UNetBlock(nn.Module):
    """
    Double convolution block: Conv -> BN -> ReLU -> Conv -> BN -> ReLU.
    The basic building block of U-Net, used at every level.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """
    Classic U-Net architecture - the standard for biomedical segmentation.
    Encoder (contracting path) + Bottleneck + Decoder (expanding path) + Skip connections.
    4 levels: 64 -> 128 -> 256 -> 512 -> 1024 channels.
    """

    def __init__(self, in_channels=3, num_classes=2):
        super().__init__()

        # Encoder blocks - channel count doubles at each level
        self.enc1 = UNetBlock(in_channels, 64)
        self.enc2 = UNetBlock(64, 128)
        self.enc3 = UNetBlock(128, 256)
        self.enc4 = UNetBlock(256, 512)

        # Pooling layer - halves the spatial dimensions
        self.pool = nn.MaxPool2d(2)

        # Bottleneck - deepest point
        self.bottleneck = UNetBlock(512, 1024)

        # Decoder blocks - ConvTranspose doubles the spatial dimensions
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = UNetBlock(1024, 512)

        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = UNetBlock(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = UNetBlock(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = UNetBlock(128, 64)

        # Final layer: per-pixel class prediction
        self.final = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        # Encoder path - save each step for skip connections
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Decoder path - concatenate skip connections
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.final(d1)


class DiceLoss(nn.Module):
    """
    Dice loss function - specifically designed for segmentation.
    Robust against imbalanced class distributions, widely used in
    biomedical segmentation.
    """

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.softmax(pred, dim=1)[:, 1]  # Foreground probability
        target = target.squeeze(1)

        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice


class CombinedLoss(nn.Module):
    """
    Cross-Entropy + Dice Loss combined loss function.
    CE learns well at pixel level while Dice improves overall shape alignment.
    Combining them gives the best results.
    """

    def __init__(self, ce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.dice = DiceLoss()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, pred, target):
        target_long = target.squeeze(1).long()
        ce_loss = self.ce(pred, target_long)
        dice_loss = self.dice(pred, target)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    """
    One epoch of training loop.
    For each batch: forward pass -> loss -> backward pass -> update.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch_idx, (images, masks) in enumerate(loader):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        predictions = model(images)
        loss = criterion(predictions, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        if (batch_idx + 1) % 10 == 0:
            logger.info(
                f"Epoch {epoch} | Batch {batch_idx+1}/{len(loader)} | "
                f"Loss: {loss.item():.4f}"
            )

    avg_loss = total_loss / max(num_batches, 1)
    return avg_loss


def validate(model, loader, criterion, device):
    """
    Validation loop - performance measurement without gradient computation.
    Computes loss, Dice score, and IoU.
    """
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    num_batches = 0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)

            predictions = model(images)
            loss = criterion(predictions, masks)

            # Compute Dice score
            pred_binary = (torch.softmax(predictions, dim=1)[:, 1] > 0.5).float()
            target_binary = masks.squeeze(1)
            dice = compute_dice_score(pred_binary, target_binary)

            total_loss += loss.item()
            total_dice += dice
            num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    avg_dice = total_dice / max(num_batches, 1)

    return avg_loss, avg_dice


def compute_dice_score(pred, target, smooth=1.0):
    """Dice coefficient: 2|A∩B| / (|A| + |B|). 1 = perfect match."""
    intersection = (pred * target).sum()
    return float((2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth))


def compute_iou(pred, target, num_classes=2):
    """Intersection over Union (IoU) - Jaccard index."""
    ious = []
    for cls in range(num_classes):
        pred_cls = (pred == cls).float()
        target_cls = (target == cls).float()
        intersection = (pred_cls * target_cls).sum()
        union = pred_cls.sum() + target_cls.sum() - intersection
        if union > 0:
            ious.append(float(intersection / union))
    return np.mean(ious) if ious else 0.0


def main():
    """
    Main training function.
    Manages command line arguments, model creation, training loop,
    checkpoint saving, and early stopping.
    """
    parser = argparse.ArgumentParser(description="Organoid Segmentation Training")
    parser.add_argument("--data-dir", default="Project_Output/dataset",
                       help="Dataset directory")
    parser.add_argument("--epochs", type=int, default=100,
                       help="Total number of epochs")
    parser.add_argument("--batch-size", type=int, default=4,
                       help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4,
                       help="Learning rate")
    parser.add_argument("--num-classes", type=int, default=2,
                       help="Number of classes (background + foreground)")
    parser.add_argument("--img-size", type=int, default=256,
                       help="Image size")
    parser.add_argument("--checkpoint-dir", default="checkpoints",
                       help="Checkpoint save directory")
    parser.add_argument("--resume", default=None,
                       help="Checkpoint file to resume from")
    parser.add_argument("--device", default=None,
                       help="Compute device (auto/cuda/cpu)")
    args = parser.parse_args()

    # Device selection - automatic detection
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Create checkpoint directory
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # Create datasets
    train_dataset = OrganoidDataset(args.data_dir, split="train", img_size=args.img_size)
    val_dataset = OrganoidDataset(args.data_dir, split="val", img_size=args.img_size)

    # DataLoaders
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=2, pin_memory=True if device.type == "cuda" else False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=2, pin_memory=True if device.type == "cuda" else False
    )

    # Model, optimizer, and loss function
    model = UNet(in_channels=3, num_classes=args.num_classes).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = CombinedLoss()

    # Resume from checkpoint
    start_epoch = 0
    best_dice = 0.0
    if args.resume and os.path.exists(args.resume):
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        best_dice = checkpoint.get("best_dice", 0.0)
        logger.info(f"Checkpoint loaded, resuming from epoch {start_epoch}")

    # Early stopping counter
    patience = 15
    patience_counter = 0

    logger.info(f"Training started: {args.epochs} epochs, batch_size={args.batch_size}")
    start_time = time.time()

    for epoch in range(start_epoch, args.epochs):
        # Training
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)

        # Validation
        val_loss, val_dice = validate(model, val_loader, criterion, device)

        # Update learning rate
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        logger.info(
            f"Epoch {epoch}/{args.epochs-1} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Dice: {val_dice:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        # Save best model
        if val_dice > best_dice:
            best_dice = val_dice
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_dice": best_dice,
            }, os.path.join(args.checkpoint_dir, "best_model.pth"))
            logger.info(f"New best model saved! Dice: {best_dice:.4f}")
        else:
            patience_counter += 1

        # Always save the latest checkpoint
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_dice": best_dice,
        }, os.path.join(args.checkpoint_dir, "latest_model.pth"))

        # Early stopping check
        if patience_counter >= patience:
            logger.info(f"Early stopping: no improvement for {patience} epochs")
            break

    elapsed = time.time() - start_time
    logger.info(f"Training complete! Time: {elapsed/60:.1f} minutes, Best Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
