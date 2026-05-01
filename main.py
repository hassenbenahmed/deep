"""
╔══════════════════════════════════════════════════════════════════╗
║   Brain Metastasis Classification: SCLC vs NSCLC                 ║
║   Using Pretrained ResNet18 on T1CE MRI + Tumor Segmentation     ║
║                                                                  ║
║   Dataset: Brain-Mets-Lung-MRI-Path-Segs (BraTS 2023)            ║
║   Run:     python main.py                                        ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os
import sys
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import v2

# ── Project imports ──
from src.utils import set_seed, get_device, ensure_dirs, count_parameters
from src.dataset import (
    load_clinical_data,
    build_dataset,
    split_patients,
    BrainMetDataset,
)
from src.model import build_model
from src.train import train_model
from src.evaluate import evaluate_model, plot_learning_curves
from src.gradcam import generate_gradcam_visualizations


def parse_args():
    parser = argparse.ArgumentParser(description="Brain Metastasis SCLC vs NSCLC Classification")
    parser.add_argument("--data_dir", type=str, default="data", help="Path to patient folders (default: data/)")
    parser.add_argument("--clinical_file", type=str, default=None, help="Path to clinical Excel file.")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Directory for results and plots")
    parser.add_argument("--model_dir", type=str, default="models", help="Directory for model checkpoints")
    parser.add_argument("--img_size", type=int, default=224, help="Image size (default: 224)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs (default: 20)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default: 1e-4)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--gradcam_samples", type=int, default=8, help="Number of Grad-CAM visualizations")
    return parser.parse_args()


def find_clinical_file(data_dir: str) -> str:
    search_dirs = [data_dir, ".", os.path.dirname(data_dir)]
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if f.endswith((".xlsx", ".xls")) and ("clinical" in f.lower() or "brain-mets" in f.lower()):
                return os.path.join(d, f)
    raise FileNotFoundError("Could not auto-detect clinical Excel file.")


def main():
    args = parse_args()
    print(__doc__)

    set_seed(args.seed)
    device = get_device()
    ensure_dirs(args.output_dir, args.model_dir)

    clinical_path = args.clinical_file or find_clinical_file(args.data_dir)
    print(f"\n[STEP 1] Loading clinical data from: {clinical_path}")
    clinical_df = load_clinical_data(clinical_path)

    print(f"\n[STEP 2] Pre-scanning MRI data from: {args.data_dir}")
    all_metadata = build_dataset(args.data_dir, clinical_df, img_size=args.img_size)

    if len(all_metadata) == 0:
        print("[ERROR] No patients matched between clinical data and MRI folders.")
        sys.exit(1)

    print(f"\n[STEP 3] Splitting dataset by patient (70/15/15)")
    train_data, val_data, test_data = split_patients(all_metadata, seed=args.seed)

    print(f"\n[STEP 4] Creating DataLoaders (batch_size={args.batch_size})")

    train_transform = v2.Compose([
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomVerticalFlip(p=0.5),
        v2.RandomRotation(degrees=15),
        v2.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    ])

    train_dataset = BrainMetDataset(train_data, img_size=args.img_size, transform=train_transform)
    val_dataset = BrainMetDataset(val_data, img_size=args.img_size)
    test_dataset = BrainMetDataset(test_data, img_size=args.img_size)

    from torch.utils.data import WeightedRandomSampler
    
    train_labels = np.array([m["label"] for m in train_data])
    num_pos = (train_labels == 1).sum()
    num_neg = (train_labels == 0).sum()
    
    class_counts = [num_neg, num_pos]
    class_weights = [1.0 / c if c > 0 else 0 for c in class_counts]
    sample_weights = np.array([class_weights[int(t["label"])] for t in train_data])
    sample_weights = torch.from_numpy(sample_weights).double()

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    print(f"[INFO] Using WeightedRandomSampler (SCLC: {num_neg}, NSCLC: {num_pos})")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    print(f"\n[STEP 5] Building model (ResNet18, pretrained, features FROZEN)")
    model = build_model(pretrained=True, freeze_features=True)
    print(f"  Trainable parameters: {count_parameters(model):,}")

    print(f"\n[STEP 6] Training for {args.epochs} epochs")
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_epochs=args.epochs,
        lr=args.lr,
        save_dir=args.model_dir,
    )

    plot_learning_curves(history, output_dir=args.output_dir)

    print(f"\n[STEP 7] Evaluating best model on test set")
    best_path = os.path.join(args.model_dir, "best_model.pth")
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.to(device)

    metrics = evaluate_model(model, test_loader, device, output_dir=args.output_dir)

    print(f"\n[STEP 8] Generating Grad-CAM explanations")
    generate_gradcam_visualizations(
        model=model,
        dataloader=test_loader,
        device=device,
        output_dir=args.output_dir,
        num_samples=args.gradcam_samples,
    )

    print(f"\n{'='*60}")
    print("  PIPELINE COMPLETE")
    print(f"{'='*60}")
    print(f"  Model checkpoint : {best_path}")
    print(f"  Outputs          : {args.output_dir}/")
    print(f"  Grad-CAM images  : {args.output_dir}/gradcam/")
    print(f"  Final Test Acc   : {metrics['accuracy']:.4f}")
    print(f"  Final ROC-AUC    : {metrics['roc_auc']:.4f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
