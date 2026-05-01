"""
Grad-CAM inference service for Brain Metastasis Classification API.
Generates heatmap overlays on MRI slices and returns them as base64 strings.

Adapted for NIfTI-based 2.5D inference pipeline.
"""

import base64
import io
import numpy as np
import cv2
import torch
import torch.nn as nn
from PIL import Image

try:
    from backend.utils import setup_logger
except ModuleNotFoundError:
    from utils import setup_logger

logger = setup_logger("gradcam")


class GradCAMInference:
    """Grad-CAM for a ResNet model targeting the last conv layer."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.target_layer = model.layer4[-1].conv2
        self.gradients = None
        self.activations = None
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def fwd(module, inp, out):
            self.activations = out.detach()

        def bwd(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self._hooks.append(self.target_layer.register_forward_hook(fwd))
        self._hooks.append(self.target_layer.register_full_backward_hook(bwd))

    def generate(self, input_tensor: torch.Tensor, pred_label: int) -> np.ndarray:
        """
        Generate a Grad-CAM heatmap (H, W) in [0, 1].

        For binary single-logit output:
          - label 1 (NSCLC): backward on output  (high logit = NSCLC)
          - label 0 (SCLC):  backward on -output (low logit = SCLC)
        """
        self.model.eval()

        inp = input_tensor.detach().clone().requires_grad_(True)
        output = self.model(inp)

        self.model.zero_grad()
        target = output if pred_label == 1 else -output
        target.backward()

        if self.gradients is None or self.activations is None:
            logger.warning("Grad-CAM hooks returned None - returning blank heatmap")
            h, w = input_tensor.shape[2], input_tensor.shape[3]
            return np.zeros((h, w), dtype=np.float32)

        pooled_grads = self.gradients.mean(dim=[0, 2, 3]).cpu()
        acts = self.activations.squeeze(0).cpu().clone()

        for i in range(acts.shape[0]):
            acts[i] *= pooled_grads[i]

        cam = acts.sum(dim=0).numpy()
        cam = np.maximum(cam, 0)

        h, w = input_tensor.shape[2], input_tensor.shape[3]
        cam = cv2.resize(cam, (w, h))

        cam_max = cam.max()
        if cam_max > 1e-8:
            cam = cam / cam_max
        else:
            logger.warning("Grad-CAM heatmap is near-zero - possible dead activations")

        return cam


def generate_gradcam_base64(
    grad_cam: GradCAMInference,
    input_tensor: torch.Tensor,
    display_image: np.ndarray,
    pred_label: int,
) -> str:
    """
    Generate Grad-CAM overlay and return as a data-URI base64 PNG string.

    Args:
        grad_cam: GradCAMInference instance
        input_tensor: preprocessed [1, 3, 224, 224] tensor on device
        display_image: numpy RGB uint8 image for overlay (from NIfTI slice)
        pred_label: predicted label (0=SCLC, 1=NSCLC)
    """
    cam = grad_cam.generate(input_tensor, pred_label)

    # Resize display image to 224x224 for overlay
    orig_np = cv2.resize(display_image, (224, 224)).astype(np.float32) / 255.0

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    overlay = np.clip(0.5 * orig_np + 0.5 * heatmap, 0, 1)

    pil_img = Image.fromarray(np.uint8(255 * overlay))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)

    encoded = base64.b64encode(buf.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def generate_original_base64(display_image: np.ndarray) -> str:
    """Convert a display image (numpy RGB uint8) to a base64 data URI."""
    resized = cv2.resize(display_image, (224, 224))
    pil_img = Image.fromarray(resized)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


# --------------- singleton ---------------
_service = None


def get_gradcam_service(model: nn.Module) -> GradCAMInference:
    global _service
    if _service is None:
        _service = GradCAMInference(model)
    return _service
