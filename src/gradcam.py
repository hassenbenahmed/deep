"""
Grad-CAM Explainability for Brain Metastasis Classification.
Generates heatmap overlays on MRI slices and saves them.
"""

import os
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM).
    Targets the last convolutional layer of a ResNet model.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        self._register_hooks()

    def _register_hooks(self):
        """Attach forward/backward hooks to the target layer."""
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor: torch.Tensor) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for the given input.

        Args:
            input_tensor: (1, 3, H, W) tensor.

        Returns:
            cam: (H, W) numpy array, normalised to [0, 1].
        """
        self.model.eval()
        input_tensor.requires_grad_(True)

        # Forward pass
        output = self.model(input_tensor)

        # For binary classification (single logit), we use the output directly
        self.model.zero_grad()
        output.backward()

        # Pool gradients across spatial dimensions
        pooled_grads = self.gradients.mean(dim=[0, 2, 3])  # (C,)

        # Weight activation maps by pooled gradients
        activations = self.activations.squeeze(0)  # (C, h, w)
        for i in range(activations.shape[0]):
            activations[i] *= pooled_grads[i]

        # Generate heatmap
        cam = activations.sum(dim=0).cpu().numpy()  # (h, w)
        cam = np.maximum(cam, 0)  # ReLU

        # Resize to input spatial dimensions
        h, w = input_tensor.shape[2], input_tensor.shape[3]
        cam = cv2.resize(cam, (w, h))

        # Normalise to [0, 1]
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam


def generate_gradcam_visualizations(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    output_dir: str = "outputs",
    num_samples: int = 8,
) -> None:
    """
    Generate and save Grad-CAM overlays for a set of test samples.

    Args:
        model: Trained model.
        dataloader: DataLoader (test set).
        device: torch device.
        output_dir: Directory to save visualisations.
        num_samples: Number of samples to visualise.
    """
    gradcam_dir = os.path.join(output_dir, "gradcam")
    os.makedirs(gradcam_dir, exist_ok=True)

    model.to(device)
    model.eval()

    # Target: last convolutional layer of ResNet18 → layer4[-1].conv2
    target_layer = model.layer4[-1].conv2
    grad_cam = GradCAM(model, target_layer)

    count = 0

    for images, labels, _ in dataloader:
        for i in range(images.size(0)):
            if count >= num_samples:
                break

            img_tensor = images[i].unsqueeze(0).to(device)
            label = int(labels[i].item())

            # Generate heatmap
            cam = grad_cam.generate(img_tensor)

            # Get prediction
            with torch.no_grad():
                logit = model(img_tensor).item()
                pred = 1 if torch.sigmoid(torch.tensor(logit)).item() >= 0.5 else 0

            # Prepare original image for overlay
            orig = images[i].permute(1, 2, 0).numpy()  # (H, W, 3)
            # Denormalise for display
            orig = (orig - orig.min()) / (orig.max() - orig.min() + 1e-8)

            # Create overlay
            _save_gradcam_overlay(
                orig, cam, label, pred,
                os.path.join(gradcam_dir, f"gradcam_{count:03d}.png"),
            )
            count += 1

        if count >= num_samples:
            break

    print(f"[INFO] Saved {count} Grad-CAM visualizations to: {gradcam_dir}")


def _save_gradcam_overlay(image: np.ndarray, cam: np.ndarray,
                          true_label: int, pred_label: int, path: str) -> None:
    """Create and save a Grad-CAM overlay figure."""
    # Create coloured heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # Overlay
    overlay = 0.5 * image + 0.5 * heatmap
    overlay = np.clip(overlay, 0, 1)

    label_map = {0: "SCLC", 1: "NSCLC"}
    correct = "✓" if true_label == pred_label else "✗"

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image[:, :, 0], cmap="gray")
    axes[0].set_title("Original MRI Slice")
    axes[0].axis("off")

    axes[1].imshow(cam, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title(
        f"Overlay | True: {label_map[true_label]} | "
        f"Pred: {label_map[pred_label]} {correct}"
    )
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
