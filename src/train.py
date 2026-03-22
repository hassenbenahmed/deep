"""
Training loop for Brain Metastasis Classification.
Handles training, validation, checkpointing, and learning-curve logging.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 20,
    lr: float = 1e-4,
    save_dir: str = "models",
) -> dict:
    """
    Full training loop with validation and best-model checkpointing.

    Returns:
        history: dict with train_loss, val_loss, train_acc, val_acc per epoch.
    """
    os.makedirs(save_dir, exist_ok=True)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.to(device)

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [],
    }

    best_val_loss = float("inf")
    best_epoch = -1

    print(f"\n{'='*60}")
    print(f"  Training: {num_epochs} epochs | LR: {lr} | Device: {device}")
    print(f"{'='*60}\n")

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        # ── Train ──
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs} [Train]", leave=False):
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        # ── Validate ──
        val_loss, val_acc = _evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:02d}/{num_epochs} │ "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f} │ "
            f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f} │ "
            f"{elapsed:.1f}s",
            end="",
        )

        # ── Checkpoint ──
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            ckpt_path = os.path.join(save_dir, "best_model.pth")
            torch.save(model.state_dict(), ckpt_path)
            print("  ★ saved", end="")
        print()

    print(f"\n[INFO] Best model at epoch {best_epoch} (val_loss={best_val_loss:.4f})")
    print(f"[INFO] Checkpoint saved to: {os.path.join(save_dir, 'best_model.pth')}")

    # Save last model too
    torch.save(model.state_dict(), os.path.join(save_dir, "last_model.pth"))

    return history


def _evaluate(model, loader, criterion, device):
    """Run one evaluation pass."""
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)

            logits = model(images)
            loss = criterion(logits, labels)

            running_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total
