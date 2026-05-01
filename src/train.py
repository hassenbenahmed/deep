"""
Training loop for Brain Metastasis Classification.
Handles Focal Loss for class imbalance and AUC-ROC Checkpointing.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


class BinaryFocalLoss(nn.Module):
    """
    Focal Loss pour contourner le Class Imbalance massif en pénalisant
    uniquement les erreurs difficiles (SCLC) et en ignorant les prédictions
    évidentes de la classe majoritaire.
    """
    def __init__(self, alpha=1.0, gamma=2.0):
        super(BinaryFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss) # prevents nans when probability 0
        F_loss = self.alpha * (1-pt)**self.gamma * BCE_loss
        return torch.mean(F_loss)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 25,
    lr: float = 5e-4,
    save_dir: str = "models",
) -> dict:

    os.makedirs(save_dir, exist_ok=True)

    criterion = BinaryFocalLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.01)

    model.to(device)

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [],
        "val_auc": []
    }

    best_val_auc = -1.0
    best_epoch = -1

    print(f"\n{'='*60}")
    print(f"  Training: {num_epochs} epochs | LR: {lr} | Device: {device}")
    print(f"{'='*60}\n")

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        # ── Train ──
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs} [Train]", leave=False):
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
        val_loss, val_acc, val_auc = _evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_auc"].append(val_auc)

        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:02d}/{num_epochs} │ "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f} │ "
            f"Val Loss: {val_loss:.4f}  AUC: {val_auc:.4f} │ "
            f"{elapsed:.1f}s",
            end="",
        )

        # ── Checkpoint Intelligent (ROC-AUC) ──
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            ckpt_path = os.path.join(save_dir, "best_model.pth")
            torch.save(model.state_dict(), ckpt_path)
            print("  ★ saved", end="")
        print()

    print(f"\n[INFO] Best model at epoch {best_epoch} (val_auc={best_val_auc:.4f})")
    print(f"[INFO] Checkpoint saved to: {os.path.join(save_dir, 'best_model.pth')}")

    torch.save(model.state_dict(), os.path.join(save_dir, "last_model.pth"))

    return history


def _evaluate(model, loader, criterion, device):
    """Run one evaluation pass, with AUC calculation."""
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    
    from collections import defaultdict
    pat_probs = defaultdict(list)
    pat_labels = {}

    with torch.no_grad():
        for images, labels, pids in loader:
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)

            logits = model(images)
            loss = criterion(logits, labels)

            probs = torch.sigmoid(logits)

            running_loss += loss.item() * images.size(0)
            preds = (probs >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            for i, pid in enumerate(pids):
                pat_probs[pid].append(probs[i].item())
                pat_labels[pid] = labels[i].item()

    # Aggregate by patient
    y_true = []
    y_prob = []
    for pid in pat_probs:
        y_true.append(pat_labels[pid])
        y_prob.append(np.mean(pat_probs[pid]))

    try:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = 0.5

    return running_loss / total, correct / total, auc
