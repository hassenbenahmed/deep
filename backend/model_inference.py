"""
Model inference service for Brain Metastasis Classification.
Loads the trained ResNet18 and exposes patient-level prediction from NIfTI volumes.
"""

import os
import sys
import torch
import numpy as np

# Ensure project root is importable for src.model
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import build_model

try:
    from backend.utils import setup_logger
except ModuleNotFoundError:
    from utils import setup_logger

logger = setup_logger("inference")


class InferenceModel:
    """Loads the trained model and runs inference on 2.5D slice tensors."""

    def __init__(self, model_path: str = "models/best_model.pth", device: str = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        logger.info("Device: %s", self.device)

        self.model = build_model(pretrained=False, freeze_features=False)

        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        full_path = os.path.join(project_root, model_path)
        if os.path.exists(full_path):
            self.model.load_state_dict(
                torch.load(full_path, map_location=self.device, weights_only=True)
            )
            logger.info("Loaded weights from %s", full_path)
        else:
            logger.warning("Weights NOT found at %s - using random weights", full_path)

        self.model.to(self.device)
        self.model.eval()

    def predict_slices(self, slice_tensors: list):
        """
        Run inference on a list of 2.5D slice tensors.
        Each tensor is [1, 3, 224, 224] already preprocessed.

        Returns:
            label: 0 = SCLC, 1 = NSCLC (patient-level, averaged)
            probability: confidence for the predicted class (always >= 0.5)
            slice_probs: list of per-slice NSCLC probabilities
            best_slice_idx: index of the slice with highest confidence
        """
        all_probs = []

        with torch.no_grad():
            for tensor in slice_tensors:
                tensor = tensor.to(self.device)
                logit = self.model(tensor).item()
                prob_nsclc = torch.sigmoid(torch.tensor(logit)).item()
                all_probs.append(prob_nsclc)

        # Patient-level: average probability across all slices (same as evaluation)
        avg_prob = float(np.mean(all_probs))
        label = 1 if avg_prob >= 0.5 else 0
        confidence = avg_prob if label == 1 else 1.0 - avg_prob

        # Find the most confident slice (closest to the average prediction)
        best_idx = int(np.argmin([abs(p - avg_prob) for p in all_probs]))

        logger.info(
            "Patient-level: %s (%.4f), %d slices, best_slice=%d",
            "NSCLC" if label == 1 else "SCLC", confidence, len(all_probs), best_idx,
        )

        return label, confidence, all_probs, best_idx


# --------------- singleton ---------------
_service = None


def get_inference_service():
    global _service
    if _service is None:
        _service = InferenceModel()
    return _service
