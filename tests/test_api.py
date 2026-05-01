"""
Tests for the Brain Metastasis Classification API.
Run with: pytest tests/ -v
"""

import os
import sys

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    """Create a test client for the FastAPI app."""
    from backend.main import app
    return TestClient(app)


class TestHealthEndpoint:
    """Tests for the /health endpoint."""

    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_returns_ok_status(self, client):
        response = client.get("/health")
        data = response.json()
        assert data["status"] == "ok"


class TestPredictEndpoint:
    """Tests for the /predict endpoint."""

    def test_predict_rejects_non_zip(self, client):
        """Should reject non-ZIP file uploads."""
        response = client.post(
            "/predict",
            files={"file": ("test.txt", b"hello world", "text/plain")}
        )
        assert response.status_code == 400
        assert "ZIP" in response.json()["detail"]

    def test_predict_rejects_empty_request(self, client):
        """Should reject request without file."""
        response = client.post("/predict")
        assert response.status_code == 422


class TestModelInference:
    """Tests for the inference service."""

    def test_model_loads(self):
        """Model should load without errors."""
        from backend.model_inference import get_inference_service
        svc = get_inference_service()
        assert svc is not None
        assert svc.model is not None

    def test_model_device(self):
        """Model should be on the expected device."""
        from backend.model_inference import get_inference_service
        svc = get_inference_service()
        assert svc.device is not None


class TestGradCAM:
    """Tests for the Grad-CAM service."""

    def test_gradcam_loads(self):
        """Grad-CAM service should initialize."""
        import torch
        from backend.model_inference import get_inference_service
        from backend.gradcam_inference import get_gradcam_service

        svc = get_inference_service()
        gcam = get_gradcam_service(svc.model)
        assert gcam is not None
        assert gcam.target_layer is not None

    def test_gradcam_generates_heatmap(self):
        """Grad-CAM should produce a valid heatmap from a dummy tensor."""
        import torch
        import numpy as np
        from backend.model_inference import get_inference_service
        from backend.gradcam_inference import get_gradcam_service

        svc = get_inference_service()
        gcam = get_gradcam_service(svc.model)

        dummy_input = torch.randn(1, 3, 224, 224).to(svc.device)
        cam = gcam.generate(dummy_input, pred_label=1)

        assert isinstance(cam, np.ndarray)
        assert cam.shape == (224, 224)
        assert cam.min() >= 0.0
        assert cam.max() <= 1.0 + 1e-6
