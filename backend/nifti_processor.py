"""
NIfTI volume processor for inference.
Replicates the exact same 2.5D preprocessing as src/dataset.py
so that inference matches training conditions.
"""

import os
import tempfile
import zipfile
import numpy as np
import nibabel as nib
import cv2
import torch

try:
    from backend.utils import setup_logger
except ModuleNotFoundError:
    from utils import setup_logger

logger = setup_logger("nifti")

IMG_SIZE = 224


def _find_file(directory: str, target_keyword: str):
    """Walk directory to find a NIfTI file matching the keyword."""
    target_lower = target_keyword.lower()
    for root, _, files in os.walk(directory):
        for f in files:
            f_lower = f.lower()
            if target_lower in f_lower and (f_lower.endswith(".nii") or f_lower.endswith(".nii.gz")):
                return os.path.join(root, f)
    return None


def extract_zip(zip_bytes: bytes) -> str:
    """Extract a ZIP archive to a temp directory and return its path."""
    tmp_dir = tempfile.mkdtemp(prefix="neuroscan_")
    zip_path = os.path.join(tmp_dir, "upload.zip")
    with open(zip_path, "wb") as f:
        f.write(zip_bytes)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tmp_dir)
    os.remove(zip_path)
    return tmp_dir


def process_nifti_volume(patient_dir: str, t1ce_name: str = "t1ce_img", seg_name: str = "core_seg"):
    """
    Process a patient directory containing NIfTI files.
    Returns a list of (tensor [1,3,224,224], slice_metadata) for each tumor slice,
    plus a display image (middle slice) for Grad-CAM overlay.

    This replicates the exact preprocessing from src/dataset.py:
    - Find tumor bounding box from segmentation
    - Z-score normalize using tumor region mean/std
    - 2.5D strategy: 3 consecutive axial slices → 3-channel image
    - Resize to 224x224
    """
    t1ce_path = _find_file(patient_dir, t1ce_name)
    seg_path = _find_file(patient_dir, seg_name)

    if t1ce_path is None:
        raise ValueError(f"Could not find T1CE MRI file (keyword: '{t1ce_name}') in {patient_dir}")
    if seg_path is None:
        raise ValueError(f"Could not find segmentation file (keyword: '{seg_name}') in {patient_dir}")

    logger.info("Found T1CE: %s", t1ce_path)
    logger.info("Found Seg:  %s", seg_path)

    t1ce_obj = nib.load(t1ce_path)
    seg_obj = nib.load(seg_path)
    seg_data = seg_obj.get_fdata().astype(np.float32)

    # Find tumor bounding box
    tumor_coords = np.argwhere(seg_data > 0)
    if len(tumor_coords) == 0:
        raise ValueError("No tumor found in segmentation mask.")

    x_min, y_min, z_min = tumor_coords.min(axis=0)
    x_max, y_max, z_max = tumor_coords.max(axis=0)

    # Padding (same as training)
    pad = 15
    min_shape = tuple(min(a, b) for a, b in zip(t1ce_obj.shape, seg_obj.shape))
    x_min, x_max = max(0, x_min - pad), min(min_shape[0], x_max + pad)
    y_min, y_max = max(0, y_min - pad), min(min_shape[1], y_max + pad)

    # Compute mean/std for z-score normalization (same as training)
    t1ce_crop = np.array(t1ce_obj.dataobj[x_min:x_max, y_min:y_max, z_min:z_max + 1], dtype=np.float32)
    seg_crop = seg_data[x_min:x_max, y_min:y_max, z_min:z_max + 1]
    binary_mask = (seg_crop > 0)
    nonzero_voxels = t1ce_crop[binary_mask]

    if len(nonzero_voxels) == 0 or nonzero_voxels.std() == 0:
        raise ValueError("Tumor region has no usable voxel data for normalization.")

    mean_val = float(nonzero_voxels.mean())
    std_val = float(nonzero_voxels.std())
    logger.info("Tumor normalization: mean=%.2f, std=%.2f, n_voxels=%d", mean_val, std_val, len(nonzero_voxels))

    # Find all tumor slices (z indices where segmentation has tumor)
    tumor_z_indices = []
    for z in range(z_min, z_max + 1):
        if seg_data[:, :, z].max() > 0:
            tumor_z_indices.append(z)

    if not tumor_z_indices:
        raise ValueError("No tumor slices found.")

    logger.info("Found %d tumor slices (z=%d to z=%d)", len(tumor_z_indices), tumor_z_indices[0], tumor_z_indices[-1])

    # Extract 2.5D tensors for each slice (same as BrainMetDataset.__getitem__)
    slice_tensors = []
    slice_display_images = []

    for z in tumor_z_indices:
        z1 = max(z_min, z - 1)
        z3 = min(z_max, z + 1)

        chunk = np.array(t1ce_obj.dataobj[x_min:x_max, y_min:y_max, z1:z3 + 1], dtype=np.float32)
        mask_chunk = np.array(seg_obj.dataobj[x_min:x_max, y_min:y_max, z1:z3 + 1])

        # Map slice indices within chunk
        idx_z1 = 0 if z == z_min else 0
        idx_z2 = 0 if z == z_min else 1
        idx_z3 = -1

        slice_1 = chunk[:, :, idx_z1].copy()
        slice_2 = chunk[:, :, idx_z2].copy()
        slice_3 = chunk[:, :, idx_z3].copy()

        m1 = mask_chunk[:, :, idx_z1]
        m2 = mask_chunk[:, :, idx_z2]
        m3 = mask_chunk[:, :, idx_z3]

        # Normalize & mask (same as training)
        for slc, msk in zip([slice_1, slice_2, slice_3], [m1, m2, m3]):
            binary = (msk > 0).astype(np.float32)
            slc *= binary
            slc[binary > 0] = (slc[binary > 0] - mean_val) / std_val

        # Stack as 3-channel image
        img_3ch = np.stack([slice_1, slice_2, slice_3], axis=-1)

        # Debug: log slice statistics
        non_zero = img_3ch[np.any(img_3ch != 0, axis=2)]
        if len(non_zero) > 0:
            logger.debug("Slice z=%d stats: mean=%.4f, std=%.4f, min=%.4f, max=%.4f, non_zero_pixels=%d",
                        z, non_zero.mean(), non_zero.std(), non_zero.min(), non_zero.max(), len(non_zero))

        # Store display image before final resize (for Grad-CAM overlay)
        display_img = _make_display_image(img_3ch)

        # Resize to model input size
        img_3ch = cv2.resize(img_3ch, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

        # HWC -> CHW tensor
        img_tensor = torch.from_numpy(img_3ch).permute(2, 0, 1).float().unsqueeze(0)

        slice_tensors.append(img_tensor)
        slice_display_images.append(display_img)

    return slice_tensors, slice_display_images, tumor_z_indices


def _make_display_image(img_3ch: np.ndarray) -> np.ndarray:
    """Convert a 3-channel normalized slice to a displayable uint8 RGB image."""
    # Use the middle channel (the actual z slice)
    display = img_3ch[:, :, 1].copy()
    # Re-normalize to 0-255 for display
    dmin, dmax = display.min(), display.max()
    if dmax - dmin > 1e-8:
        display = (display - dmin) / (dmax - dmin)
    else:
        display = np.zeros_like(display)
    display = (display * 255).astype(np.uint8)
    # Convert grayscale to RGB
    display_rgb = np.stack([display, display, display], axis=-1)
    return display_rgb
