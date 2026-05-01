"""
FastAPI application for Brain Metastasis Classification.
Accepts a ZIP file containing patient NIfTI MRI data (.nii/.nii.gz),
processes it with the same 2.5D pipeline used during training,
and returns patient-level diagnosis + Grad-CAM heatmap.
"""

import os
import shutil
import traceback

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

try:
    from backend.model_inference import get_inference_service
    from backend.gradcam_inference import get_gradcam_service, generate_gradcam_base64, generate_original_base64
    from backend.nifti_processor import extract_zip, process_nifti_volume
    from backend.utils import setup_logger
except ModuleNotFoundError:
    from model_inference import get_inference_service
    from gradcam_inference import get_gradcam_service, generate_gradcam_base64, generate_original_base64
    from nifti_processor import extract_zip, process_nifti_volume
    from utils import setup_logger

logger = setup_logger("api")

LABELS = {0: "SCLC", 1: "NSCLC"}

app = FastAPI(
    title="Brain Metastasis Classification API",
    description="SCLC vs NSCLC classification from NIfTI MRI volumes with Grad-CAM explainability",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def warmup_model():
    """Pre-load model into memory on startup so first request is fast."""
    logger.info("Warming up model...")
    svc = get_inference_service()
    get_gradcam_service(svc.model)
    logger.info("Model ready on %s", svc.device)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Accept a ZIP file containing a patient's NIfTI MRI data.
    The ZIP should contain t1ce_img and core_seg NIfTI files.
    Returns patient-level diagnosis with Grad-CAM explanation.
    """
    filename = file.filename or ""
    if not filename.lower().endswith(".zip"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a ZIP file containing NIfTI MRI data (.nii/.nii.gz files)."
        )

    tmp_dir = None
    try:
        contents = await file.read()
        tmp_dir = extract_zip(contents)

        # Process NIfTI volume (2.5D preprocessing matching training)
        slice_tensors, display_images, z_indices = process_nifti_volume(tmp_dir)

        # Run inference on all slices
        inference = get_inference_service()
        label_id, probability, slice_probs, best_idx = inference.predict_slices(slice_tensors)
        prediction = LABELS[label_id]

        # Generate Grad-CAM on the most representative slice
        gradcam = get_gradcam_service(inference.model)
        best_tensor = slice_tensors[best_idx].to(inference.device)
        heatmap_b64 = generate_gradcam_base64(gradcam, best_tensor, display_images[best_idx], label_id)
        original_b64 = generate_original_base64(display_images[best_idx])

        logger.info("Prediction: %s (%.4f), %d slices analyzed", prediction, probability, len(slice_tensors))

        return JSONResponse(content={
            "prediction": prediction,
            "probability": round(probability, 4),
            "heatmap": heatmap_b64,
            "original_slice": original_b64,
            "num_slices": len(slice_tensors),
            "best_slice_z": int(z_indices[best_idx]),
        })

    except ValueError as exc:
        logger.error("Processing error: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc))

    except Exception as exc:
        logger.error("Prediction failed: %s", exc)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Prediction failed. Check server logs.")

    finally:
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
